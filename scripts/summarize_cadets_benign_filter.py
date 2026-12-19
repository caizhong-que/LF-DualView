#!/usr/bin/env python3
"""Compare CADETS normal-state fitting with and without positive fit chunks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("outputs/experiments")
SEEDS = [42, 123, 456, 789, 2024]


def auc(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["scores"]["direct_causal_mean"]["auc_roc"])


def main():
    baseline = np.asarray([
        auc(ROOT / "scores" / f"cadets_aligned_s{seed}.json")
        for seed in SEEDS
    ])
    filtered = np.asarray([
        auc(ROOT / "robustness" /
            f"cadets_exclude_fit_positive_s{seed}.json")
        for seed in SEEDS
    ])
    delta = filtered - baseline
    result = {
        "seeds": SEEDS,
        "baseline_mean": float(baseline.mean()),
        "baseline_std": float(baseline.std(ddof=1)),
        "filtered_mean": float(filtered.mean()),
        "filtered_std": float(filtered.std(ddof=1)),
        "delta_mean": float(delta.mean()),
        "delta_std": float(delta.std(ddof=1)),
        "delta_ci_95": [
            float(np.quantile(delta, 0.025)),
            float(np.quantile(delta, 0.975)),
        ],
    }
    out = ROOT / "tables" / "table_cadets_benign_filter.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        handle.write("seeds,baseline_mean,baseline_std,filtered_mean,"
                     "filtered_std,delta_mean,delta_std,delta_ci_lo,delta_ci_hi\n")
        handle.write(
            f"{len(SEEDS)},{result['baseline_mean']:.8f},"
            f"{result['baseline_std']:.8f},{result['filtered_mean']:.8f},"
            f"{result['filtered_std']:.8f},{result['delta_mean']:.8f},"
            f"{result['delta_std']:.8f},{result['delta_ci_95'][0]:.8f},"
            f"{result['delta_ci_95'][1]:.8f}\n")
    (ROOT / "robustness" / "cadets_benign_filter_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
