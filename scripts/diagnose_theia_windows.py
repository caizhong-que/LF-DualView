#!/usr/bin/env python3
"""Window-level temporal diagnosis for THEIA using existing chunk scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def metric(y, s):
    base = y.mean()
    ap = average_precision_score(y, s)
    return roc_auc_score(y, s), ap, ap / base


def causal(s, memory):
    out = np.empty_like(s)
    history = []
    for i, value in enumerate(s):
        out[i] = value - (np.median(history[-memory:]) if history else 0.0)
        history.append(value)
    return out


def centred_median(s, radius):
    out = np.empty_like(s)
    for i in range(len(s)):
        out[i] = s[i] - np.median(s[max(0, i - radius):min(len(s), i + radius + 1)])
    return out


def main():
    poolings = {
        "consistency_mean": ("consistency__s", np.mean),
        "consistency_top5": ("consistency__s", lambda x: np.sort(x)[-min(5, len(x)):].mean()),
        "consistency_max": ("consistency__s", np.max),
        "joint_mean": ("joint_manifold_two_sided__s", np.mean),
        "dual_mean": ("dual_manifold__s", np.mean),
    }
    for seed in (42, 123, 456, 789, 2024):
        p = Path("outputs/experiments/scores") / f"theia_bh_aligned_s{seed}_scores.npz"
        if not p.exists():
            continue
        z = np.load(p)
        y_chunk = z["y"]
        wins = z["window_index"]
        order = np.unique(wins)
        y = np.asarray([y_chunk[wins == w].any() for w in order], dtype=int)
        time = np.asarray([z["window_start"][wins == w][0] for w in order])
        print(f"\nseed {seed}: windows={len(y)} positive={y.sum()} "
              f"time AUC={roc_auc_score(y,time):.4f}")
        for name, (key, fn) in poolings.items():
            raw = np.asarray([fn(z[key][wins == w]) for w in order])
            variants = {
                "raw": raw,
                "centred5": centred_median(raw, 5),
                "causal5": causal(raw, 5),
                "causal10": causal(raw, 10),
                "causal20": causal(raw, 20),
            }
            print(f"  {name}")
            for vn, score in variants.items():
                auc, ap, lift = metric(y, score)
                print(f"    {vn:10s} AUC={auc:.4f} AP={ap:.4f} lift={lift:.2f}x")


if __name__ == "__main__":
    main()
