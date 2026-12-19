#!/usr/bin/env python3
"""Fuse the chunk-level and event-level consistency residuals.

The two granularities are complementary:

  * CADETS  -- positive chunks are 79% malicious, so the chunk-level residual
    (which averages within a pure attack chunk) is strong (75x) and the
    event-level one is weaker;
  * THEIA   -- positive chunks are 7% malicious, so the chunk-level residual is
    diluted (0.7x) while the event-level one recovers the signal (2.1x).

A robustness fix is to take the *maximum* of the two standardised scores, which
keeps whichever granularity matches the label density of the platform.

    python scripts/fuse_consistency.py --datasets cadets theia
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def metrics(y, s):
    base = y.mean()
    ap = float(average_precision_score(y, s))
    return {"auc_roc": float(roc_auc_score(y, s)), "auc_pr": ap,
            "lift": ap / base if base else float("nan")}


def load(path, key):
    z = np.load(path)
    return z[f"{key}__y"].astype(int), z[f"{key}__s"].astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cadets", "theia"])
    ap.add_argument("--out", default="outputs/fused_consistency.json")
    args = ap.parse_args()

    out = {}
    for ds in args.datasets:
        try:
            yc, sc = load(f"outputs/rq1_{ds}_scores.npz", "consistency")
            ye, se = load(f"outputs/event_consistency_{ds}_scores.npz", "event_max")
        except FileNotFoundError as e:
            print(f"[{ds}] missing {e}")
            continue
        n = min(len(yc), len(ye))
        yc, sc, ye, se = yc[:n], sc[:n], ye[:n], se[:n]
        assert (yc == ye).all(), "chunk orders differ"

        zc, ze = zs(sc), zs(se)
        variants = {
            "chunk level": sc,
            "event level": se,
            "fusion (max)": np.maximum(zc, ze),
            "fusion (mean)": 0.5 * (zc + ze),
        }
        print(f"\n[{ds}] chunks={n} positives={int(yc.sum())} "
              f"({100*yc.mean():.2f}%)")
        print(f"  {'variant':16s}{'AUC-ROC':>9}{'AUC-PR':>9}{'lift':>9}")
        row = {}
        for k, v in variants.items():
            m = metrics(yc, v)
            row[k] = m
            print(f"  {k:16s}{m['auc_roc']:>9.4f}{m['auc_pr']:>9.4f}{m['lift']:>8.1f}x")
        out[ds] = row

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
