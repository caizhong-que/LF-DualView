#!/usr/bin/env python3
"""Chunk purity and temporal confound for processed datasets."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    print(f"{'dataset':13s}{'chunks':>8s}{'pos':>7s}{'pos%':>7s}"
          f"{'purity mean':>13s}{'median':>8s}{'>50%':>7s}{'timeAUC':>9s}")
    for ds in args.datasets:
        p = Path("data/processed") / ds / f"{args.split}.pt"
        if not p.exists():
            print(f"{ds:13s}  (missing {p})")
            continue
        S = torch.load(p, map_location="cpu", weights_only=False)
        chunks = [c for w in S for c in w["chunks"]]
        pur = np.array([float(np.mean(c["event_labels"])) if c["event_labels"] else 0.0
                        for c in chunks])
        starts = np.array([float(w["start"]) for w in S for _ in w["chunks"]])
        pos = pur > 0
        t = (starts - starts.min()) / (starts.max() - starts.min() + 1e-9)
        auc = roc_auc_score(pos.astype(int), t) if 0 < pos.sum() < len(pos) else float("nan")
        print(f"{ds:13s}{len(chunks):>8d}{int(pos.sum()):>7d}{100*pos.mean():>6.2f}%"
              f"{pur[pos].mean():>13.3f}{np.median(pur[pos]):>8.3f}"
              f"{int((pur[pos]>0.5).sum()):>7d}{auc:>9.4f}")


if __name__ == "__main__":
    main()
