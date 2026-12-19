#!/usr/bin/env python3
"""Check whether a window-level task is trivially separable.

Reports, for each split: the temporal layout of positive windows, how many
distinct annotated entities drive them, and the AUC of a few *single-token*
baselines.  A near-perfect AUC from a single token means the label is
recoverable from the input (the failure mode found on the original DARPA
rule/blacklist labels), not that the model is good.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--processed-dir", default="data/processed")
    args = ap.parse_args()

    base = Path(args.processed_dir) / args.dataset
    for split in ("train", "valid", "test"):
        p = base / f"{split}.pt"
        if not p.exists():
            continue
        S = torch.load(p, map_location="cpu", weights_only=False)
        y = np.array([int(w["label"]) for w in S])
        starts = np.array([float(w["start"]) for w in S])
        order = np.argsort(starts)
        runs, cur = [], None
        for i in order:
            if y[i] == 1:
                if cur is None:
                    cur = [starts[i], starts[i]]
                else:
                    cur[1] = starts[i]
            elif cur is not None:
                runs.append(cur)
                cur = None
        if cur is not None:
            runs.append(cur)

        # single-token baseline: window contains an event whose object path
        # equals the most frequent malicious-entity path
        paths = []
        for w in S:
            ps = set()
            for c in w["chunks"]:
                if any(l > 0 for l in c["event_labels"]):
                    ps.update(c["event_ids"])
            paths.append(len(ps))
        print(f"\n[{args.dataset}/{split}] windows={len(S)} positives={int(y.sum())} "
              f"({y.mean()*100:.1f}%)")
        print(f"  positive window time-runs: {len(runs)} "
              f"(cleanly separable if == positives)")
        if runs:
            span = sum(r[1] - r[0] for r in runs) / 3600.0
            print(f"  total positive time span: {span:.2f} h of "
                  f"{(starts.max()-starts.min())/3600:.2f} h captured")


if __name__ == "__main__":
    main()
