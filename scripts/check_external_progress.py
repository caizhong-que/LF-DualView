#!/usr/bin/env python3
"""Show compact progress for the controlled external-baseline queue."""

from __future__ import annotations

import json
from pathlib import Path

METHODS = ["contrastmatcher", "protrap", "provguard"]
DATASETS = ["cadets", "theia_sameday", "trace_bh"]
SEEDS = [42, 123, 456, 789, 2024]


def nonempty(path: Path):
    return path.is_file() and path.stat().st_size > 0


def main():
    root = Path("outputs/experiments/external_baselines")
    status_path = root / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) \
        if status_path.exists() else {}
    print(f"queue: completed={status.get('completed', 0)}/"
          f"{status.get('total', 45)} skipped={status.get('skipped', 0)} "
          f"failed={len(status.get('failed', []))}")
    current = status.get("current")
    print(f"current: {current or 'none'}")

    for method in METHODS:
        cells = []
        for dataset in DATASETS:
            ready = 0
            for seed in SEEDS:
                stem = root / method / f"{dataset}_s{seed}"
                if (nonempty(stem.with_suffix(".json"))
                        and nonempty(stem.parent /
                                     f"{dataset}_s{seed}_scores.npz")
                        and nonempty(stem.parent /
                                     f"{dataset}_s{seed}_model.pt")):
                    ready += 1
            cells.append(f"{dataset}={ready}/{len(SEEDS)}")
        print(f"{method:18s} " + " ".join(cells))

    log = root / "run.log"
    if log.exists():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        print("recent log:")
        for line in lines[-8:]:
            print("  " + line)


if __name__ == "__main__":
    main()
