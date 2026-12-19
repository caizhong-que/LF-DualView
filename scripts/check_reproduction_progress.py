#!/usr/bin/env python3
"""Show compact reproduction-driver and artifact progress."""

from __future__ import annotations

import json
from pathlib import Path

from lf_dualview.paths import output_root

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "outputs/experiments/audits/reproduction_state.json"
WORK = ROOT / "outputs/experiments/audits"
D_OUT = output_root()
SEEDS10 = [42, 123, 456, 789, 2024, 11, 101, 777, 2025, 31337]
DATASETS = ["cadets", "theia_sameday", "trace_bh"]


def exists(path):
    return path.is_file() and path.stat().st_size > 0


def split_count(method, dataset):
    roots = [D_OUT / "embeddings", ROOT / "outputs/experiments/audits"]
    if method == "lf":
        return sum(
            exists(Path(r) / "lf" / f"{dataset}_s{seed}.npz")
            for r in roots[:1] for seed in SEEDS10)
    return sum(
        exists(D_OUT / "embeddings" / method / f"{dataset}_s{seed}.npz")
        for seed in SEEDS10)


def main():
    if STATE.exists():
        state = json.loads(STATE.read_text(encoding="utf-8"))
        print(
            f"phase={state.get('phase')} pid={state.get('pid')} "
            f"completed={state.get('steps_completed')} "
            f"skipped={state.get('steps_skipped')} "
            f"failed={len(state.get('failed', []))}")
        print(f"current={json.dumps(state.get('current'), ensure_ascii=False)}")
    else:
        print("reproduction driver has not started")
    for dataset in DATASETS:
        new_primary = sum(
            exists(D_OUT / "scores" / f"{dataset}_aligned_s{seed}.json")
            for seed in SEEDS10)
        simplified = sum(
            exists(D_OUT / "scores" /
                   f"{dataset}_simplified_no_attn_no_depnce_s{seed}.json")
            for seed in [42, 123, 456, 789, 2024])
        caps = sum(
            exists(D_OUT / "scores" / f"trace_cap{cap}_aligned_s{seed}.json")
            for cap in (64, 96, 192, 256)
            for seed in [42, 123, 456, 789, 2024]
        ) if dataset == "trace_bh" else None
        masked = sum(
            exists(D_OUT / "scores" /
                   f"{dataset}_masked_aligned_s{seed}.json")
            for seed in [42, 123, 456, 789, 2024])
        line = (
            f"{dataset:14s} new_primary={new_primary}/5 "
            f"simplified={simplified}/5 masked={masked}/5")
        if caps is not None:
            line += f" trace_caps={caps}/20"
        print(line)
    print(
        "artifacts: "
        f"time={exists(WORK / 'final_time_audit.json')} "
        f"entity={exists(WORK / 'entity_audit.json')} "
        f"unified={exists(WORK / 'unified_scorers_summary.csv')} "
        f"looe={exists(WORK / 'leave_one_entity_out.csv')} "
        f"efficiency={exists(WORK / 'efficiency.csv')} "
        f"cases={exists(WORK / 'case_analysis.json')}")


if __name__ == "__main__":
    main()
