#!/usr/bin/env python3
"""Compare chunk statistics between the dependency-preserving and the
chronological chunking variants of the same capture."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def stats(base: Path):
    s = torch.load(base / "samples.pt", map_location="cpu", weights_only=False)
    sizes = [len(c["event_ids"]) for w in s for c in w["chunks"]]
    inter = sum(int(w["chunk_edge_index"].shape[1]) for w in s)
    pw = sum(int(w["label"]) for w in s)
    meta = json.loads((base / "stats.json").read_text(encoding="utf-8"))
    return {"windows": len(s), "chunks": len(sizes),
            "mean_chunk_size": float(np.mean(sizes)),
            "max_chunk_size": int(np.max(sizes)),
            "inter_chunk_edges": inter,
            "positive_windows": pw,
            "chunking_mode": meta.get("chunking_mode")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--base", default="cadets")
    ap.add_argument("--variant", default="cadets__no_dependency_aware_chunking")
    args = ap.parse_args()

    root = Path(args.processed_dir)
    a, b = stats(root / args.base), stats(root / args.variant)
    keys = ["windows", "chunks", "mean_chunk_size", "max_chunk_size",
            "inter_chunk_edges", "positive_windows", "chunking_mode"]
    print(f"{'metric':22s}{'dependency':>14s}{'chronological':>16s}")
    for k in keys:
        print(f"{k:22s}{str(a[k]):>14s}{str(b[k]):>16s}")


if __name__ == "__main__":
    main()
