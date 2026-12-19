#!/usr/bin/env python3
"""Aggregate the controlled contrastive-baseline queue into report tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METHODS = {
    "contrastmatcher": "ContrastMatcher",
    "protrap": "Pro-Trap",
    "provguard": "ProvGuard",
}
DATASETS = {
    "cadets": "CADETS (2018-04-06)",
    "theia_sameday": "THEIA same-day (2018-04-10)",
    "trace_bh": "TRACE (2018-04-13)",
}
METRICS = [
    "auc_roc", "auc_pr", "lift", "recall_at_1_fpr",
]


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt(value, digits=3):
    return "NA" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/experiments/external_baselines")
    ap.add_argument("--seeds", nargs="+", type=int,
                    default=[42, 123, 456, 789, 2024])
    ap.add_argument("--out", default="outputs/experiments/EXTERNAL_BASELINE_RESULTS.md")
    args = ap.parse_args()

    root = Path(args.root)
    main_table = read_csv(Path("outputs/experiments/tables/table_main.csv"))
    lf = {}
    for row in main_table:
        if row.get("score") == "direct_causal_mean":
            lf[row["dataset"]] = row

    rows = []
    markdown_rows = []
    for method, method_label in METHODS.items():
        for dataset, dataset_label in DATASETS.items():
            runs = []
            for seed in args.seeds:
                data = read_json(root / method / f"{dataset}_s{seed}.json")
                if data and data.get("controlled_reimplementation") is True:
                    runs.append(data)
            if not runs:
                status = f"0/{len(args.seeds)} complete"
                markdown_rows.append([
                    dataset_label, method_label, status,
                    "NA", "NA", "NA", "NA", "NA",
                ])
                continue
            summary = {
                "dataset": dataset,
                "method": method,
                "method_label": method_label,
                "seeds": len(runs),
                "expected_seeds": len(args.seeds),
                "protocol": "same split; benign-only; controlled reimplementation; "
                            "faiss exact kNN",
                "status": f"{len(runs)}/{len(args.seeds)} complete",
            }
            for metric in METRICS:
                values = np.asarray(
                    [float(run[metric]) for run in runs], dtype=float)
                summary[f"{metric}_mean"] = float(values.mean())
                summary[f"{metric}_std"] = (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0)
            lf_row = lf.get(dataset, {})
            lf_auc = (float(lf_row["auc_roc_mean"])
                      if lf_row.get("auc_roc_mean") not in (None, "", "nan")
                      else float("nan"))
            summary["lf_auc_roc_mean"] = lf_auc
            summary["delta_auc_vs_lf"] = summary["auc_roc_mean"] - lf_auc
            rows.append(summary)
            markdown_rows.append([
                dataset_label,
                method_label,
                summary["status"],
                f"{summary['auc_roc_mean']:.3f} +/- {summary['auc_roc_std']:.3f}",
                f"{summary['auc_pr_mean']:.3f} +/- {summary['auc_pr_std']:.3f}",
                f"{summary['lift_mean']:.2f}x",
                fmt(summary["recall_at_1_fpr_mean"]),
                fmt(summary["delta_auc_vs_lf"]),
            ])

    table_dir = Path("outputs/experiments/tables")
    table_dir.mkdir(parents=True, exist_ok=True)
    out_csv = table_dir / "table_external_baselines.csv"
    fields = [
        "dataset", "method", "method_label", "seeds", "expected_seeds",
        "protocol", "status",
        "auc_roc_mean", "auc_roc_std", "auc_pr_mean", "auc_pr_std",
        "lift_mean", "lift_std", "recall_at_1_fpr_mean",
        "recall_at_1_fpr_std", "lf_auc_roc_mean", "delta_auc_vs_lf",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# External-baseline results",
        "",
        "All methods use the LF-DualView train/validation/test split, "
        "benign-only contrastive fitting, dependency-preserving chunk graphs, "
        "and exact faiss kNN scoring on benign validation embeddings. The "
        "public methods were reimplemented on the shared graph object because "
        "their upstream serializations differ; these are not official outputs "
        "from the original code releases.",
        "",
        "| Dataset | Method | Progress | AUC-ROC | AUC-PR | Lift | "
        "R@1%FPR | Delta AUC vs LF |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        "| " + " | ".join(str(cell) for cell in row) + " |"
        for row in markdown_rows)
    lines += [
        "",
        "A row is complete only when progress is `5/5 complete`. Partial "
        "rows are diagnostic and must not be reported as final baseline data.",
        "",
        f"Machine-readable table: `{out_csv.as_posix()}`",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} and {out_csv}")


if __name__ == "__main__":
    main()
