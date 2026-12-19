#!/usr/bin/env python3
"""Re-derive train/valid/test from an existing ``samples.pt``.

Preprocessing a real capture takes tens of minutes; changing only the split
protocol should not require redoing it.  This rewrites ``train.pt``,
``valid.pt`` and ``test.pt`` in place using ``preprocessing.split_mode``.

    python scripts/resplit.py --config configs/cadets_e3.yaml --dataset cadets \
        --split-mode stratified
"""

import argparse
import copy
from pathlib import Path

import torch

from lf_dualview.common import load_config, save_json
from lf_dualview.splits import split_samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split-mode", default=None,
                    choices=[None, "chronological", "stratified", "block", "benign_holdout"])
    ap.add_argument("--attack-holdout-start", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.split_mode:
        cfg["preprocessing"]["split_mode"] = args.split_mode
    if args.attack_holdout_start is not None:
        cfg["preprocessing"]["attack_holdout_start"] = args.attack_holdout_start

    base = Path(cfg["data"]["processed_dir"]) / args.dataset
    samples = torch.load(base / "samples.pt", map_location="cpu", weights_only=False)
    train, valid, test = split_samples(samples, cfg)
    torch.save(train, base / "train.pt")
    torch.save(valid, base / "valid.pt")
    torch.save(test, base / "test.pt")

    stats_path = base / "stats.json"
    stats = {}
    if stats_path.exists():
        import json
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats.update({
        "split_mode": cfg["preprocessing"].get("split_mode"),
        "train": len(train), "valid": len(valid), "test": len(test),
        "positive_train": int(sum(s["label"] for s in train)),
        "positive_valid": int(sum(s["label"] for s in valid)),
        "positive_test": int(sum(s["label"] for s in test)),
    })
    save_json(stats, stats_path)
    print(f"  wrote split to {base}")


if __name__ == "__main__":
    main()
