#!/usr/bin/env python3
"""Paired seed-level analysis for component and chunking ablations."""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path("outputs/experiments/scores")
DATASETS = ["cadets", "theia_sameday", "trace_bh"]
SEEDS = [42, 123, 456, 789, 2024]
VARIANTS = [
    "untrained", "no_alignment", "no_graph", "no_text",
    "no_context_text", "no_event_attention", "no_dep_weighted_nce",
]


def load_auc(path: Path):
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return float(data["scores"]["direct_causal_mean"]["auc_roc"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def paired_summary(full, other):
    pairs = [(f, a) for f, a in zip(full, other)
             if f is not None and a is not None]
    if not pairs:
        return None
    f = np.asarray([x[0] for x in pairs], dtype=float)
    a = np.asarray([x[1] for x in pairs], dtype=float)
    delta = f - a
    n = len(delta)
    rng = np.random.default_rng(42)
    boot = np.asarray([
        rng.choice(delta, n, replace=True).mean()
        for _ in range(5000)
    ])
    if n <= 12:
        signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)))
        null = np.abs((signs * delta).mean(axis=1))
        p_value = float(np.mean(null >= abs(delta.mean()) - 1e-12))
    else:
        p_value = float("nan")
    return {
        "pairs": n,
        "full_mean": float(f.mean()),
        "other_mean": float(a.mean()),
        "delta_mean": float(delta.mean()),
        "delta_std": float(delta.std(ddof=1)) if n > 1 else 0.0,
        "delta_ci_lo": float(np.quantile(boot, 0.025)),
        "delta_ci_hi": float(np.quantile(boot, 0.975)),
        "paired_permutation_p": p_value,
    }


def main():
    rows = []
    for dataset in DATASETS:
        full = [
            load_auc(ROOT / f"{dataset}_aligned_s{seed}.json")
            for seed in SEEDS]
        for variant in VARIANTS:
            other = [
                load_auc(ROOT / f"{dataset}_{variant}_s{seed}.json")
                for seed in SEEDS]
            summary = paired_summary(full, other)
            if summary:
                rows.append({"dataset": dataset, "variant": variant, **summary})

    chunk_rows = []
    for dataset in DATASETS:
        full = [
            load_auc(ROOT / f"{dataset}_aligned_s{seed}.json")
            for seed in SEEDS]
        other = [
            load_auc(
                ROOT /
                f"{dataset}__no_dependency_aware_chunking_aligned_s{seed}.json")
            for seed in SEEDS]
        summary = paired_summary(full, other)
        if summary:
            chunk_rows.append({"dataset": dataset, **summary})

    out = Path("outputs/experiments/tables")
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (
            ("table_ablation_paired.csv", rows),
            ("table_chunking_paired.csv", chunk_rows)):
        fields = list(data[0]) if data else []
        with (out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)

    payload = {"module_ablations": rows, "chunking": chunk_rows}
    (out / "robustness_stats.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"module comparisons={len(rows)} chunk comparisons={len(chunk_rows)}")


if __name__ == "__main__":
    main()
