#!/usr/bin/env python3
"""Add the frozen direct+causal fusion metric to existing score artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def recall_at_fpr(y, s, target):
    order = np.argsort(-s)
    yy = y[order]
    pos, neg = max(1, int(yy.sum())), max(1, int((yy == 0).sum()))
    tp = fp = best = 0
    for label in yy:
        tp += int(label == 1)
        fp += int(label == 0)
        if fp / neg <= target:
            best = max(best, tp / pos)
    return float(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="outputs/experiments/scores")
    args = ap.parse_args()
    for jp in sorted(Path(args.scores).glob("*_s*.json")):
        npz = jp.with_name(jp.stem + "_scores.npz")
        if not npz.exists():
            continue
        z = np.load(npz)
        raw_key = "joint_manifold_two_sided__s"
        causal_key = "joint_manifold_two_sided_causal__s"
        if raw_key not in z or causal_key not in z:
            continue
        y = z["y"].astype(int)
        score = 0.5 * (z[raw_key].astype(float)
                       + z[causal_key].astype(float))
        base = float(y.mean())
        ap_value = float(average_precision_score(y, score))
        data = json.loads(jp.read_text(encoding="utf-8"))
        data.setdefault("scores", {})["direct_causal_mean"] = {
            "threshold": float(np.median(score)),
            "auc_roc": float(roc_auc_score(y, score)),
            "auc_pr": ap_value,
            "lift": ap_value / base,
            "recall_at_1_fpr": recall_at_fpr(y, score, 0.01),
            "recall_at_0_1_fpr": recall_at_fpr(y, score, 0.001),
            "n": int(y.size),
            "positives": int(y.sum()),
            "positive_rate": base,
        }
        jp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"updated {jp.name}")


if __name__ == "__main__":
    main()
