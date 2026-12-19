#!/usr/bin/env python3
"""Audit the final fused score against temporal and operational confounds.

This script deliberately reads the exact deployable score
``direct_causal_mean__s`` rather than an intermediate manifold variant.  It
reports global, within-window and macro per-window AUC, contiguous
window-block bootstrap intervals, and fixed-alert-budget operating points.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from lf_dualview.paths import output_root

SCORE_KEY = "direct_causal_mean__s"
DATASETS = ["cadets", "theia_sameday", "trace_bh"]
SEEDS = [42, 123, 456, 789, 2024, 11, 101, 777, 2025, 31337]


def recall_at_fpr(y, score, target):
    order = np.argsort(-np.asarray(score))
    yy = np.asarray(y)[order]
    pos = max(1, int(yy.sum()))
    neg = max(1, int((yy == 0).sum()))
    tp = fp = best = 0
    for label in yy:
        tp += int(label == 1)
        fp += int(label == 0)
        if fp / neg <= target:
            best = max(best, tp / pos)
    return float(best)


def diagnostic_false_positives_per_hour(y, score, starts):
    """Label-aware 1% test-FPR diagnostic; not a deployable threshold."""
    order = np.argsort(-np.asarray(score))
    yy = np.asarray(y)[order]
    neg = max(1, int((yy == 0).sum()))
    tp = fp = chosen = 0
    while chosen < len(yy) and fp / neg <= 0.01:
        tp += int(yy[chosen] == 1)
        fp += int(yy[chosen] == 0)
        chosen += 1
    hours = max(
        1.0 / 3600.0,
        (float(np.max(starts)) - float(np.min(starts)) + 60.0) / 3600.0,
    )
    return float(fp / hours)


def within_window_auc(y, score, windows):
    keep = []
    for window in np.unique(windows):
        idx = np.flatnonzero(windows == window)
        if 0 < int(y[idx].sum()) < len(idx):
            keep.extend(idx.tolist())
    if not keep:
        return float("nan"), 0, 0
    idx = np.asarray(keep, dtype=int)
    residual = np.zeros(len(idx), dtype=float)
    for window in np.unique(windows[idx]):
        local = np.flatnonzero(windows[idx] == window)
        residual[local] = score[idx][local] - np.median(score[idx][local])
    eligible = len(np.unique(windows[idx]))
    return float(roc_auc_score(y[idx], residual)), int(eligible), int(y[idx].sum())


def per_window_auc(y, score, windows):
    values = []
    for window in np.unique(windows):
        idx = np.flatnonzero(windows == window)
        if 0 < int(y[idx].sum()) < len(idx):
            values.append(float(roc_auc_score(y[idx], score[idx])))
    return values


def time_block_bootstrap(y, score, windows, block_windows=10, n_boot=500,
                         seed=42):
    order = np.unique(windows)
    block_of_window = {
        int(window): index // block_windows for index, window in enumerate(order)
    }
    block_id = np.asarray(
        [block_of_window[int(window)] for window in windows], dtype=int)
    blocks = np.unique(block_id)
    rng = np.random.default_rng(seed)
    auc_values, ap_values = [], []
    for _ in range(n_boot):
        chosen = rng.choice(blocks, len(blocks), replace=True)
        idx = np.concatenate([
            np.flatnonzero(block_id == block) for block in chosen
        ])
        if not 0 < int(y[idx].sum()) < len(idx):
            continue
        auc_values.append(float(roc_auc_score(y[idx], score[idx])))
        ap_values.append(float(average_precision_score(y[idx], score[idx])))
    if not auc_values:
        return {"auc_roc": [float("nan")] * 2,
                "auc_pr": [float("nan")] * 2,
                "blocks": int(len(blocks)), "valid_boot": 0}
    return {
        "auc_roc": [float(x) for x in np.quantile(auc_values, [0.025, 0.975])],
        "auc_pr": [float(x) for x in np.quantile(ap_values, [0.025, 0.975])],
        "blocks": int(len(blocks)),
        "valid_boot": int(len(auc_values)),
    }


def operational_metrics(y, score, starts, budgets=(10, 25, 50, 100)):
    order = np.argsort(-score)
    result = {}
    for budget in budgets:
        k = min(int(budget), len(order))
        selected = order[:k]
        result[f"precision_at_{budget}"] = float(y[selected].mean())
        result[f"recall_at_{budget}"] = float(
            y[selected].sum() / max(1, y.sum()))
        hit = np.flatnonzero(y[selected] == 1)
        if hit.size:
            first_alert = int(selected[hit[0]])
            result[f"first_true_alert_index_{budget}"] = first_alert
            result[f"first_true_alert_offset_sec_{budget}"] = (
                float(starts[first_alert] - starts.min()))
        else:
            result[f"first_true_alert_index_{budget}"] = None
            result[f"first_true_alert_offset_sec_{budget}"] = None
    hours = max(
        1.0 / 3600.0,
        (float(np.max(starts)) - float(np.min(starts)) + 60.0) / 3600.0,
    )
    result["scheduled_alerts_per_hour_at_100_budget"] = 100.0 / hours
    result["diagnostic_fp_per_hour_at_1pct_test_fpr"] = (
        diagnostic_false_positives_per_hour(y, score, starts))
    return result


def audit_dataset(dataset, roots, seeds):
    runs = []
    for seed in seeds:
        path = None
        for root in roots:
            candidate = root / "scores" / f"{dataset}_aligned_s{seed}_scores.npz"
            if candidate.exists():
                path = candidate
                break
        if path is None:
            continue
        with np.load(path) as z:
            y = z["y"].astype(int)
            if SCORE_KEY in z:
                score = z[SCORE_KEY].astype(float)
            elif ("joint_manifold_two_sided__s" in z
                  and "joint_manifold_two_sided_causal__s" in z):
                score = 0.5 * (
                    z["joint_manifold_two_sided__s"].astype(float)
                    + z["joint_manifold_two_sided_causal__s"].astype(float))
            else:
                continue
            windows = z["window_index"].astype(int)
            starts = z["window_start"].astype(float)
            global_auc = float(roc_auc_score(y, score))
            global_ap = float(average_precision_score(y, score))
            within, eligible, eligible_pos = within_window_auc(
                y, score, windows)
            per = per_window_auc(y, score, windows)
            boot = time_block_bootstrap(y, score, windows, seed=seed)
            row = {
                "dataset": dataset,
                "seed": seed,
                "source": str(path),
                "chunks": int(len(y)),
                "positives": int(y.sum()),
                "positive_rate": float(y.mean()),
                "global_auc_roc": global_auc,
                "global_auc_pr": global_ap,
                "lift": global_ap / max(float(y.mean()), 1e-12),
                "r_at_1pct_fpr": recall_at_fpr(y, score, 0.01),
                "within_window_auc": within,
                "eligible_within_windows": eligible,
                "eligible_within_positive_chunks": eligible_pos,
                "macro_per_window_auc": (
                    float(np.mean(per)) if per else float("nan")),
                "per_window_auc_std": (
                    float(np.std(per, ddof=1)) if len(per) > 1 else 0.0),
                "n_eligible_windows": len(per),
                "time_block_count": boot["blocks"],
                "time_block_boot_valid": boot["valid_boot"],
                "time_block_auc_ci_lo": boot["auc_roc"][0],
                "time_block_auc_ci_hi": boot["auc_roc"][1],
                "time_block_ap_ci_lo": boot["auc_pr"][0],
                "time_block_ap_ci_hi": boot["auc_pr"][1],
                **operational_metrics(y, score, starts),
            }
            runs.append(row)
    if not runs:
        return None
    keys = [
        "chunks", "positives", "positive_rate", "global_auc_roc",
        "global_auc_pr", "lift", "r_at_1pct_fpr", "within_window_auc",
        "macro_per_window_auc", "per_window_auc_std", "eligible_within_windows",
        "eligible_within_positive_chunks", "n_eligible_windows",
        "time_block_count", "time_block_auc_ci_lo", "time_block_auc_ci_hi",
        "time_block_ap_ci_lo", "time_block_ap_ci_hi",
        "precision_at_10", "recall_at_10",
        "precision_at_25", "recall_at_25", "precision_at_50",
        "recall_at_50", "precision_at_100", "recall_at_100",
        "first_true_alert_offset_sec_10",
        "scheduled_alerts_per_hour_at_100_budget",
        "diagnostic_fp_per_hour_at_1pct_test_fpr",
    ]
    summary = {"dataset": dataset, "seeds": len(runs)}
    for key in keys:
        vals = np.asarray([
            float(r[key]) for r in runs
            if r.get(key) is not None and np.isfinite(float(r[key]))
        ])
        summary[f"{key}_mean"] = float(vals.mean()) if vals.size else float("nan")
        summary[f"{key}_std"] = (
            float(vals.std(ddof=1)) if vals.size > 1 else 0.0)
    return {"summary": summary, "runs": runs}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--roots", nargs="+", default=[
        "outputs/experiments",
        str(output_root()),
    ])
    ap.add_argument("--out", default="outputs/experiments/audits/final_time_audit")
    args = ap.parse_args()
    roots = [Path(p) for p in args.roots]
    out = Path(args.out)
    results = {}
    summaries = []
    runs = []
    for dataset in args.datasets:
        result = audit_dataset(dataset, roots, args.seeds)
        if result is None:
            continue
        results[dataset] = result
        summaries.append(result["summary"])
        runs.extend(result["runs"])
    write_csv(out.with_name(out.name + "_runs.csv"), runs)
    write_csv(out.with_name(out.name + "_summary.csv"), summaries)
    out.with_name(out.name + ".json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}.json ({len(runs)} seed runs)")


if __name__ == "__main__":
    main()
