#!/usr/bin/env python3
"""Diagnose and remove temporal confounding without using attack labels.

Every correction below is label-free.  Labels are read only when metrics are
computed after scoring.  The script separates three questions:

1. Does a score track elapsed time?
2. Does it separate positives *within* the same window?
3. Does local or time-stratified normalisation recover a signal?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def causal_contrast(score, windows, memory):
    order = np.unique(windows)
    history = []
    out = np.empty_like(score, dtype=float)
    for w in order:
        baseline = float(np.median(history[-memory:])) if history else 0.0
        mask = windows == w
        out[mask] = score[mask] - baseline
        history.append(float(np.median(score[mask])))
    return out


def centred_contrast(score, windows, radius):
    means = {int(w): float(np.median(score[windows == w])) for w in np.unique(windows)}
    order = sorted(means)
    trend = {}
    for i, w in enumerate(order):
        lo = max(0, i - radius)
        hi = min(len(order), i + radius + 1)
        trend[w] = float(np.median([means[x] for x in order[lo:hi]]))
    return score - np.asarray([trend[int(w)] for w in windows])


def within_window_rank(score, windows):
    out = np.zeros_like(score, dtype=float)
    for w in np.unique(windows):
        mask = windows == w
        vals = score[mask]
        order = np.argsort(np.argsort(vals))
        out[mask] = order / max(1, len(vals) - 1)
    return out


def time_residual(score, windows):
    x = np.asarray(windows, dtype=float)
    x = (x - x.mean()) / (x.std() + 1e-9)
    design = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(design, score, rcond=None)
    return score - design @ coef


def recall_at_fpr(y, score, target):
    order = np.argsort(-score)
    yy = y[order]
    pos, neg = max(1, int(yy.sum())), max(1, int((yy == 0).sum()))
    tp = fp = best = 0
    for label in yy:
        tp += int(label == 1)
        fp += int(label == 0)
        if fp / neg <= target:
            best = max(best, tp / pos)
    return float(best)


def metrics(y, score):
    base = float(y.mean())
    ap = float(average_precision_score(y, score))
    return {
        "auc_roc": float(roc_auc_score(y, score)),
        "auc_pr": ap,
        "lift": ap / base,
        "r1fpr": recall_at_fpr(y, score, 0.01),
        "r01fpr": recall_at_fpr(y, score, 0.001),
    }


def within_window_auc(y, score, windows):
    """AUC on windows containing both classes, after subtracting window means."""
    keep = []
    for w in np.unique(windows):
        idx = np.flatnonzero(windows == w)
        if 0 < y[idx].sum() < len(idx):
            keep.extend(idx.tolist())
    if not keep:
        return float("nan")
    idx = np.asarray(keep)
    residual = np.zeros(len(idx), dtype=float)
    for w in np.unique(windows[idx]):
        pos = np.flatnonzero(windows[idx] == w)
        residual[pos] = score[idx][pos] - np.median(score[idx][pos])
    return float(roc_auc_score(y[idx], residual))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="theia_bh")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 2024])
    ap.add_argument("--out", default="outputs/experiments/diagnose_theia_temporal.json")
    args = ap.parse_args()

    score_names = [
        "consistency",
        "joint_manifold_two_sided",
        "joint_manifold_two_sided_causal",
        "dual_manifold",
        "text_manifold",
    ]
    results = {}
    for name in score_names:
        results[name] = {}
        transforms = {
            "raw": lambda s, w: s,
            "centred_5": lambda s, w: centred_contrast(s, w, 5),
            "causal_5": lambda s, w: causal_contrast(s, w, 5),
            "causal_10": lambda s, w: causal_contrast(s, w, 10),
            "causal_20": lambda s, w: causal_contrast(s, w, 20),
            "window_rank": within_window_rank,
            "linear_time_residual": time_residual,
        }
        for transform_name in transforms:
            values = []
            for seed in args.seeds:
                p = Path("outputs/experiments/scores") / \
                    f"{args.dataset}_aligned_s{seed}_scores.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                y = z["y"].astype(int)
                score = z[f"{name}__s"].astype(float)
                windows = z["window_index"].astype(int)
                corrected = transforms[transform_name](score, windows)
                m = metrics(y, corrected)
                m["within_window_auc"] = within_window_auc(y, corrected, windows)
                m["spearman_time"] = float(
                    np.corrcoef(np.argsort(np.argsort(windows)),
                                np.argsort(np.argsort(corrected)))[0, 1])
                values.append(m)
            if not values:
                continue
            results[name][transform_name] = {
                key: float(np.mean([v[key] for v in values]))
                for key in values[0]
            }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, transforms in results.items():
        print(f"\n[{name}]")
        for transform, m in transforms.items():
            print(f"  {transform:22s} AUC={m['auc_roc']:.4f} "
                  f"lift={m['lift']:.2f}x R1={m['r1fpr']:.3f} "
                  f"within-window AUC={m['within_window_auc']:.4f}")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
