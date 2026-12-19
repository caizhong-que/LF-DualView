#!/usr/bin/env python3
"""Compare label-free fusions of direct and causal manifold scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


def recall_at_fpr(y, s, target):
    order = np.argsort(-s)
    yy = y[order]
    pos, neg = max(1, yy.sum()), max(1, (yy == 0).sum())
    tp = fp = best = 0
    for label in yy:
        tp += int(label == 1)
        fp += int(label == 0)
        if fp / neg <= target:
            best = max(best, tp / pos)
    return float(best)


def metrics(y, s):
    base = y.mean()
    ap = average_precision_score(y, s)
    return {
        "auc_roc": float(roc_auc_score(y, s)),
        "auc_pr": float(ap),
        "lift": float(ap / base),
        "r1fpr": recall_at_fpr(y, s, 0.01),
        "r01fpr": recall_at_fpr(y, s, 0.001),
    }


def normalize(score):
    lo, hi = np.quantile(score, [0.01, 0.99])
    return (score - lo) / max(hi - lo, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cadets", "theia_sameday", "trace_bh"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 2024])
    ap.add_argument("--out", default="outputs/experiments/table_primary_fusion.json")
    args = ap.parse_args()
    out = {}
    for ds in args.datasets:
        per = {}
        for seed in args.seeds:
            p = Path("outputs/experiments/scores") / f"{ds}_aligned_s{seed}_scores.npz"
            if not p.exists():
                continue
            z = np.load(p)
            y = z["y"].astype(int)
            raw = z["joint_manifold_two_sided__s"].astype(float)
            causal = z["joint_manifold_two_sided_causal__s"].astype(float)
            r = rankdata(raw) / len(raw)
            c = rankdata(causal) / len(causal)
            variants = {
                "raw": raw,
                "causal": causal,
                "max": np.maximum(normalize(raw), normalize(causal)),
                "mean": 0.5 * (normalize(raw) + normalize(causal)),
                "rank_mean": 0.5 * (r + c),
                "rank_max": np.maximum(r, c),
            }
            for name, score in variants.items():
                per.setdefault(name, []).append(metrics(y, score))
        if not per:
            continue
        out[ds] = {
            name: {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
            for name, ms in per.items()
        }
        print(f"\n[{ds}]")
        for name, m in out[ds].items():
            print(f"  {name:10s} AUC={m['auc_roc']:.4f} "
                  f"lift={m['lift']:.2f}x R1={m['r1fpr']:.3f}")
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved ->", path)


if __name__ == "__main__":
    main()
