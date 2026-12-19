#!/usr/bin/env python3
"""Fuse the cross-modal consistency score with the text-manifold deviation.

The two platforms disagree about where the signal lives: on CADETS the text
deviation alone beats the cross-modal residual (11.5x vs 7.4x), while on THEIA
the residual is far better than the text deviation (2.0x vs 0.7x).  A
score-level fusion that keeps whichever signal is stronger should dominate both.

    python scripts/fuse_two_scores.py --npz outputs/benignholdout_cadets_scores.npz
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True)
    args = ap.parse_args()
    for p in args.npz:
        f = Path(p)
        if not f.exists():
            print(f"missing {p}")
            continue
        z = np.load(f)
        y = z["consistency__y"].astype(int)
        base = y.mean()
        c = z["consistency__s"].astype(float)
        t = z["text_only_dev__s"].astype(float)
        g = z["graph_only_dev__s"].astype(float)
        variants = {
            "consistency": c,
            "text_only_dev": t,
            "max(cons,text)": np.maximum(zs(c), zs(t)),
            "mean(cons,text)": 0.5 * (zs(c) + zs(t)),
            "mean(cons,text,graph)": (zs(c) + zs(t) + zs(g)) / 3.0,
        }
        print(f"\n--- {f.name}: chunks={len(y)} pos={int(y.sum())} base={base:.5f} ---")
        for k, s in sorted(variants.items(),
                            key=lambda kv: -average_precision_score(y, kv[1])):
            ap_ = average_precision_score(y, s)
            print(f"    {k:24s} AUC-ROC={roc_auc_score(y, s):.4f} AUC-PR={ap_:.4f} "
                  f"lift={ap_/base:7.1f}x")


if __name__ == "__main__":
    main()
