#!/usr/bin/env python3
"""Assemble protocol-audit tables into a compact supplementary results report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from lf_dualview.paths import output_root

DATASETS = ["cadets", "theia_sameday", "trace_bh"]
SEEDS5 = [42, 123, 456, 789, 2024]
SEEDS10 = SEEDS5 + [11, 101, 777, 2025, 31337]


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def find_score(dataset, variant, seed, roots):
    for root in roots:
        path = Path(root) / "scores" / f"{dataset}_{variant}_s{seed}.json"
        if path.exists():
            return path
    return None


def aggregate_scores(dataset, variant, seeds, roots):
    runs = []
    for seed in seeds:
        path = find_score(dataset, variant, seed, roots)
        data = read_json(path) if path else None
        metrics = (data or {}).get("scores", {}).get(
            "direct_causal_mean")
        if metrics:
            runs.append(metrics)
    row = {"dataset": dataset, "variant": variant, "seeds": len(runs)}
    for key in (
            "auc_roc", "auc_pr", "lift", "recall_at_1_fpr",
            "recall_at_0_1_fpr"):
        values = np.asarray([run[key] for run in runs], dtype=float)
        values = values[np.isfinite(values)]
        row[f"{key}_mean"] = (
            float(values.mean()) if values.size else float("nan"))
        row[f"{key}_std"] = (
            float(values.std(ddof=1)) if values.size > 1 else 0.0)
    return row


def markdown_table(rows, columns):
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(str(row.get(column, ""))
                              for column in columns) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=[
        "outputs/experiments",
        str(output_root()),
    ])
    ap.add_argument("--work", default="outputs/experiments/audits")
    args = ap.parse_args()
    roots = [Path(path) for path in args.roots]
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    primary = [
        aggregate_scores(ds, "aligned", SEEDS10, roots)
        for ds in DATASETS
    ]
    simplified = [
        aggregate_scores(
            ds, "simplified_no_attn_no_depnce", SEEDS5, roots)
        for ds in DATASETS
    ]
    masked = []
    for ds in DATASETS:
        full = aggregate_scores(ds, "aligned", SEEDS5, roots)
        mask = aggregate_scores(f"{ds}_masked", "aligned", SEEDS5, roots)
        mask["dataset"] = ds
        if mask["seeds"]:
            mask["delta_auc_vs_full"] = (
                mask["auc_roc_mean"] - full["auc_roc_mean"])
            masked.append(mask)
    caps = [
        aggregate_scores(
            f"trace_cap{cap}", "aligned", SEEDS5, roots)
        for cap in (64, 96, 192, 256)
    ]
    caps.insert(0, aggregate_scores("trace_bh", "aligned", SEEDS5, roots))
    for row, cap in zip(caps, (128, 64, 96, 192, 256)):
        row["chunk_cap"] = cap

    write_csv(work / "table_audit_primary.csv", primary)
    write_csv(work / "table_audit_simplified.csv", simplified)
    write_csv(work / "table_audit_id_masked.csv", masked)
    write_csv(work / "table_trace_chunk_caps.csv", caps)

    time_rows = read_csv(work / "final_time_audit_summary.csv")
    entity = read_json(work / "entity_audit.json") or {}
    entity_rows = []
    for ds in DATASETS:
        entry = entity.get(ds, {})
        runs = entry.get("runs", [])
        if not runs:
            continue
        row = {
            "dataset": ds,
            "fit_test_entity_intersection": entry[
                "exact_identifier_overlap"][
                    "fit_test_entity_intersection"],
            "test_chunk_overlap_rate": entry[
                "exact_identifier_overlap"]["test_chunk_overlap_rate"],
            "seeds": len(runs),
        }
        for key in (
                "all_auc_roc", "entity_disjoint_auc_roc",
                "entity_disjoint_fraction",
                "mean_overlap_identifier_events_per_chunk"):
            values = np.asarray(
                [float(run[key]) for run in runs], dtype=float)
            values = values[np.isfinite(values)]
            row[f"{key}_mean"] = (
                float(values.mean()) if values.size else float("nan"))
        entity_rows.append(row)
    write_csv(work / "table_entity_leakage.csv", entity_rows)

    lines = [
        "# Supplementary Audit Results",
        "",
        "This report is generated from saved score artifacts. Undefined metrics "
        "are reported as missing and are not imputed.",
        "",
        "## Primary evaluation results",
        "",
    ]
    lines += markdown_table(primary, [
        "dataset", "seeds", "auc_roc_mean", "auc_pr_mean",
        "lift_mean", "recall_at_1_fpr_mean"])
    lines += ["", "## Final-score temporal audit", ""]
    if time_rows:
        lines += markdown_table(time_rows, [
            "dataset", "seeds", "global_auc_roc_mean",
            "within_window_auc_mean", "macro_per_window_auc_mean",
            "time_block_auc_ci_lo_mean", "time_block_auc_ci_hi_mean",
            "eligible_within_windows_mean"])
    else:
        lines.append("Pending.")
    lines += ["", "## Entity leakage audit", ""]
    if entity_rows:
        lines += markdown_table(entity_rows, [
            "dataset", "fit_test_entity_intersection",
            "test_chunk_overlap_rate", "entity_disjoint_auc_roc_mean",
            "mean_overlap_identifier_events_per_chunk_mean"])
    else:
        lines.append("Pending.")
    lines += ["", "## Simplified full retraining", ""]
    lines += markdown_table(simplified, [
        "dataset", "seeds", "auc_roc_mean", "auc_roc_std",
        "auc_pr_mean", "lift_mean"])
    lines += ["", "## Entity-ID masking retraining", ""]
    if masked:
        lines += markdown_table(masked, [
            "dataset", "seeds", "auc_roc_mean", "auc_pr_mean",
            "delta_auc_vs_full"])
    else:
        lines.append("Pending.")
    lines += ["", "## TRACE chunk-size sensitivity", ""]
    lines += markdown_table(caps, [
        "chunk_cap", "seeds", "auc_roc_mean", "auc_pr_mean",
        "lift_mean", "recall_at_1_fpr_mean"])
    parameter_rows = read_csv(work / "parameter_sensitivity.csv")
    lines += ["", "## Parameter sensitivity", ""]
    if parameter_rows:
        lines += markdown_table(parameter_rows, [
            "dataset", "parameter", "value", "seeds",
            "auc_roc_mean", "auc_pr_mean", "lift_mean",
            "recall_at_1_fpr_mean"])
    else:
        lines.append("Pending.")
    looe_rows = read_csv(work / "leave_one_entity_out.csv")
    lines += ["", "## Leave-one-entity-out refitting", ""]
    if looe_rows:
        looe_summary = []
        for dataset in DATASETS:
            subset = [
                row for row in looe_rows
                if row.get("dataset") == dataset
                and row.get("heldout_entity") != "none"
            ]
            baseline = [
                row for row in looe_rows
                if row.get("dataset") == dataset
                and row.get("heldout_entity") == "none"
            ]
            if not subset:
                continue
            looe_summary.append({
                "dataset": dataset,
                "heldout_runs": len(subset),
                "auc_fused_mean": float(np.mean([
                    float(row["auc_fused"]) for row in subset
                    if row.get("auc_fused") not in ("", "nan")])),
                "auc_fused_min": float(np.min([
                    float(row["auc_fused"]) for row in subset
                    if row.get("auc_fused") not in ("", "nan")])),
                "auc_fused_max": float(np.max([
                    float(row["auc_fused"]) for row in subset
                    if row.get("auc_fused") not in ("", "nan")])),
                "baseline_auc_fused": float(np.mean([
                    float(row["auc_fused"]) for row in baseline
                    if row.get("auc_fused") not in ("", "nan")])),
            })
        for row in looe_summary:
            row["delta_vs_baseline"] = (
                row["auc_fused_mean"] - row["baseline_auc_fused"])
        write_csv(work / "table_leave_one_entity_out.csv", looe_summary)
        lines += markdown_table(looe_summary, [
            "dataset", "heldout_runs", "auc_fused_mean",
            "auc_fused_min", "auc_fused_max",
            "baseline_auc_fused", "delta_vs_baseline"])
    else:
        lines.append("Pending.")
    unified = read_csv(work / "unified_scorers_summary.csv")
    lines += ["", "## Unified external readout", ""]
    if unified:
        lines += markdown_table(unified, [
            "method", "dataset", "scorer", "variant", "seeds",
            "auc_roc_mean", "auc_pr_mean", "lift_mean"])
    else:
        lines.append("Pending.")
    lines += ["", "## Operational and resource checks", ""]
    efficiency = read_csv(work / "efficiency.csv")
    if efficiency:
        lines += markdown_table(efficiency, [
            "dataset", "method", "latency_ms_per_window",
            "events_per_sec", "peak_gpu_allocated_gb", "process_rss_gb"])
    else:
        lines.append("Efficiency measurement pending.")
    if (work / "cross_dataset_availability.json").exists():
        lines += [
            "",
            "Cross-dataset extension: no additional platform has both raw "
            "telemetry and an audited processed split; see "
            "`cross_dataset_availability.json`.",
        ]
    (work / "AUDIT_RESULTS.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {work / 'AUDIT_RESULTS.md'}")


if __name__ == "__main__":
    main()
