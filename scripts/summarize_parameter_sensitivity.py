#!/usr/bin/env python3
"""Summarize causal-memory and preprocessing-parameter sensitivity runs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from lf_dualview.paths import output_root

DATASETS = ["cadets", "theia_sameday", "trace_bh"]
SEEDS = [42, 123, 456, 789, 2024, 11, 101, 777, 2025, 31337]


def causal_contrast(score, windows, memory):
    history = []
    out = np.empty_like(score, dtype=float)
    for window in np.unique(windows):
        mask = windows == window
        baseline = float(np.median(history[-memory:])) if history else 0.0
        out[mask] = score[mask] - baseline
        history.append(float(np.median(score[mask])))
    return out


def recall_at_fpr(y, score, target=0.01):
    yy = np.asarray(y)[np.argsort(-score)]
    pos = max(1, int(yy.sum()))
    neg = max(1, int((yy == 0).sum()))
    tp = fp = best = 0
    for label in yy:
        tp += int(label == 1)
        fp += int(label == 0)
        if fp / neg <= target:
            best = max(best, tp / pos)
    return float(best)


def find_score(roots, name):
    for root in roots:
        path = root / "scores" / f"{name}.json"
        if path.exists():
            return path
    return None


def direct_memory_curve(dataset, roots, seeds, memories):
    rows = []
    for memory in memories:
        runs = []
        for seed in seeds:
            path = find_score(roots, f"{dataset}_aligned_s{seed}")
            npz = path.with_name(path.stem + "_scores.npz") if path else None
            if npz is None or not npz.exists():
                continue
            with np.load(npz) as store:
                if "joint_manifold_two_sided__s" not in store:
                    continue
                y = store["y"].astype(int)
                direct = store["joint_manifold_two_sided__s"].astype(float)
                windows = store["window_index"].astype(int)
            causal = causal_contrast(direct, windows, memory)
            fused = 0.5 * (np.abs(direct) + causal)
            ap = float(average_precision_score(y, fused))
            runs.append({
                "auc_roc": float(roc_auc_score(y, fused)),
                "auc_pr": ap,
                "lift": ap / max(float(y.mean()), 1e-12),
                "r_at_1pct_fpr": recall_at_fpr(y, fused),
            })
        if runs:
            row = {
                "dataset": dataset,
                "parameter": "causal_memory",
                "value": memory,
                "seeds": len(runs),
            }
            for key in runs[0]:
                values = np.asarray([run[key] for run in runs])
                row[f"{key}_mean"] = float(values.mean())
                row[f"{key}_std"] = (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0)
            rows.append(row)
    return rows


def variant_rows(roots, seeds):
    pattern = re.compile(
        r"^(?P<dataset>cadets|theia_sameday|trace_bh)_"
        r"(?P<parameter>window|dep_threshold|merge_dt)_(?P<value>[0-9]+)"
        r"_aligned_s(?P<seed>[0-9]+)\.json$")
    jobs = {}
    for root in roots:
        for path in (root / "scores").glob("*.json"):
            match = pattern.match(path.name)
            if not match:
                continue
            key = tuple(match.group(name)
                        for name in ("dataset", "parameter", "value"))
            jobs.setdefault(key, {})[int(match.group("seed"))] = path
    rows = []
    for (dataset, parameter, value), by_seed in jobs.items():
        runs = []
        for seed in seeds:
            path = by_seed.get(seed)
            if path is None:
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            metrics = data.get("scores", {}).get("direct_causal_mean")
            if metrics:
                runs.append(metrics)
        if not runs:
            continue
        row = {
            "dataset": dataset,
            "parameter": parameter,
            "value": int(value),
            "seeds": len(runs),
        }
        for key in ("auc_roc", "auc_pr", "lift", "recall_at_1_fpr"):
            values = np.asarray([run[key] for run in runs], dtype=float)
            row[f"{key}_mean"] = float(values.mean())
            row[f"{key}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0)
        rows.append(row)
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--memories", nargs="+", type=int,
                    default=[3, 5, 10, 20, 40])
    ap.add_argument("--roots", nargs="+", default=[
        "outputs/experiments",
        str(output_root()),
    ])
    ap.add_argument("--out",
                    default="outputs/experiments/audits/parameter_sensitivity.csv")
    args = ap.parse_args()
    roots = [Path(path) for path in args.roots]
    rows = []
    for dataset in args.datasets:
        rows.extend(direct_memory_curve(
            dataset, roots, args.seeds, args.memories))
    rows.extend(variant_rows(roots, args.seeds))
    write_csv(Path(args.out), rows)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
