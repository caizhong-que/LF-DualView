#!/usr/bin/env python3
"""Run the oracle benign-filter sensitivity for all CADETS seeds."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SEEDS = [42, 123, 456, 789, 2024]
ROOT = Path("outputs/experiments/robustness")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "cadets_benign_filter.log"
    for seed in SEEDS:
        out = ROOT / f"cadets_exclude_fit_positive_s{seed}.json"
        if out.exists():
            print(f"SKIP s{seed}")
            continue
        ckpt = Path("outputs/experiments/checkpoints") / f"cadets_aligned_s{seed}.pt"
        cmd = [
            sys.executable, "scripts/label_free_manifold.py",
            "--dataset", "cadets", "--ckpt", str(ckpt),
            "--out", str(out), "--memory", "10",
            "--include-baselines", "--exclude-train-positives",
        ]
        with log_path.open("a", encoding="utf-8") as handle:
            proc = subprocess.run(
                cmd, stdout=handle, stderr=subprocess.STDOUT)
        if proc.returncode != 0 or not out.exists():
            raise SystemExit(f"CADETS benign-filter sensitivity failed at s{seed}")
        metrics = json.loads(out.read_text(encoding="utf-8"))
        print(f"s{seed} AUC={metrics['scores']['direct_causal_mean']['auc_roc']:.4f}")


if __name__ == "__main__":
    main()
