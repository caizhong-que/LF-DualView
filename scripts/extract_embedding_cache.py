#!/usr/bin/env python3
"""Export benign-reference and test chunk embeddings for common readouts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.trainer import build_model, move


def test_samples(dataset, processed_root):
    if dataset == "trace_bh":
        parts = []
        for name in ("trace_attack3", "trace_attack4"):
            parts.extend(torch.load(
                processed_root / name / "samples.pt",
                map_location="cpu", weights_only=False))
        parts.sort(key=lambda sample: float(sample["start"]))
        return parts
    return torch.load(
        processed_root / dataset / "test.pt",
        map_location="cpu", weights_only=False)


@torch.no_grad()
def collect_lf(model, samples, device, batch_size):
    ds = WindowDataset.__new__(WindowDataset)
    ds.samples = samples
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_windows, num_workers=0)
    chunks = []
    for batch in loader:
        batch = move(batch, device)
        hg = model.graph(batch["graphs"]).float()
        ht = model.text(
            batch["text_emb"], batch["chunk_to_window"],
            batch["num_windows"]).float()
        chunks.append(torch.cat([hg, ht], dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def collect_external(model, samples, device, batch_size):
    ds = WindowDataset.__new__(WindowDataset)
    ds.samples = samples
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_windows, num_workers=0)
    chunks = []
    for batch in loader:
        batch = move(batch, device)
        chunks.append(model.encode(batch["graphs"]).float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def metadata(samples):
    starts, windows, labels, sizes, purity = [], [], [], [], []
    for wi, sample in enumerate(samples):
        for chunk in sample["chunks"]:
            event_labels = np.asarray(
                chunk.get("event_labels", []), dtype=np.float32)
            starts.append(float(sample["start"]))
            windows.append(wi)
            labels.append(int(event_labels.size and event_labels.max() > 0))
            sizes.append(int(event_labels.size))
            purity.append(float(event_labels.mean())
                          if event_labels.size else 0.0)
    return {
        "window_start": np.asarray(starts, dtype=np.float64),
        "window_index": np.asarray(windows, dtype=np.int64),
        "y": np.asarray(labels, dtype=np.int8),
        "chunk_size": np.asarray(sizes, dtype=np.int64),
        "purity": np.asarray(purity, dtype=np.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=["lf", "contrastmatcher", "protrap", "provguard"])
    ap.add_argument("--dataset", required=True,
                    choices=["cadets", "theia_sameday", "trace_bh"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--processed-root", default="data/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    processed_root = Path(args.processed_root)
    train = torch.load(
        processed_root / args.dataset / "train.pt",
        map_location="cpu", weights_only=False)
    valid = torch.load(
        processed_root / args.dataset / "valid.pt",
        map_location="cpu", weights_only=False)
    test = test_samples(args.dataset, processed_root)

    if args.method == "lf":
        model = build_model("proposed", cfg).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        collector = collect_lf
    else:
        from run_graph_baselines import GraphContrastiveBaseline
        model = GraphContrastiveBaseline(
            cfg, cfg["model"]["hidden_dim"]).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        collector = collect_external

    arrays = {
        "train": collector(model, train, device, args.batch_size),
        "valid": collector(model, valid, device, args.batch_size),
        "test": collector(model, test, device, args.batch_size),
    }
    payload = {
        "method": np.asarray(args.method),
        "dataset": np.asarray(args.dataset),
        "seed": np.asarray(args.seed),
        "checkpoint": np.asarray(str(Path(args.ckpt).resolve())),
        **{f"{split}_x": values for split, values in arrays.items()},
        **{f"{split}_{key}": values for split in ("train", "valid", "test")
           for key, values in metadata(
               train if split == "train" else valid if split == "valid"
               else test).items()},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    print(
        f"{args.method} {args.dataset} s{args.seed}: "
        f"train={arrays['train'].shape} valid={arrays['valid'].shape} "
        f"test={arrays['test'].shape} -> {out}")


if __name__ == "__main__":
    main()
