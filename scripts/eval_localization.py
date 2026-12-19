#!/usr/bin/env python3
"""Chunk-level evidence-localisation evaluation.

The framework attaches a score to every dependency-preserving chunk; that is
the granularity at which the method is evaluated to localise evidence, and it has far
more positive instances than the window count.  Labels come from
``chunk_labels`` (a chunk is positive if it contains an annotated malicious
event), which the preprocessing step already stores.

    python scripts/eval_localization.py --config configs/cadets_e3.yaml \
        --dataset cadets --model proposed \
        --ckpt outputs/real_cadets/checkpoints/proposed_cadets_cadets_s42_best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lf_dualview.common import load_config
from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.metrics import binary_metrics, best_f1_threshold
from lf_dualview.trainer import build_model, move


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="proposed",
                    choices=["proposed", "graph_only", "late_fusion", "text_only"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--split", default="test", choices=["test", "valid", "train"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = Path(cfg["data"]["processed_dir"]) / args.dataset
    ds = WindowDataset(base / f"{args.split}.pt")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate_windows, num_workers=0)

    model = build_model(args.model, cfg).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    scores, labels = [], []
    for batch in loader:
        batch = move(batch, device)
        out = model(batch, return_explanation=True) if args.model == "proposed" else model(batch)
        if "chunk_scores" not in out or out["chunk_scores"].numel() == 0:
            print("model does not emit chunk scores")
            return
        scores.append(out["chunk_scores"].detach().float().cpu().numpy())
    # the loader is not shuffled, so chunk order matches the dataset
    for s in ds.samples:
        labels.extend(s.get("chunk_labels", []))
    score = np.concatenate(scores)
    label = np.asarray(labels, dtype=int)
    n = min(len(score), len(label))
    score, label = score[:n], label[:n]

    th, _ = best_f1_threshold(label, score)
    m = binary_metrics(label, score, th)
    result = {"model": args.model, "dataset": args.dataset, "split": args.split,
              "attribution": "chunk_score",
              "chunk_level": {"n_chunks": int(n), "n_positive": int(label.sum()),
                              "positive_rate": float(label.mean()), **m}}
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        np.savez_compressed(str(args.out).replace(".json", "_scores.npz"),
                            y=label.astype(np.int8), s=score.astype(np.float32))


if __name__ == "__main__":
    main()
