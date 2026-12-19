#!/usr/bin/env python3
"""Time-controlled re-evaluation of a chunk-level score.

Motivation
----------
On CADETS the campaign sits at the very end of the capture, and
``AUC(label, window start) = 0.98``: *time alone* separates the classes.  Any
score that drifts slowly therefore scores well without detecting anything.

This script reports, for the same scores:

  * the raw AUC / AUC-PR / lift (what the earlier tables show),
  * the **time-only baseline** ``AUC(label, window start)``,
  * the same metrics after **de-trending** the score with a centred rolling
    median over window order, which removes slow drift while keeping
    within-neighbourhood discrimination.

A score whose lift survives de-trending carries information beyond time; a
score whose lift collapses to ~1x was tracking drift.

    python scripts/controlled_eval.py --dataset cadets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def load_meta(ds, split="test"):
    S = torch.load(Path("data/processed") / ds / f"{split}.pt",
                   map_location="cpu", weights_only=False)
    win_of_chunk, starts, labels = [], [], []
    for wi, w in enumerate(S):
        for c in w["chunks"]:
            win_of_chunk.append(wi)
            starts.append(float(w["start"]))
            labels.append(1 if any(l > 0 for l in c["event_labels"]) else 0)
    return np.asarray(win_of_chunk), np.asarray(starts), np.asarray(labels)


def rolling_detrend(values, groups, win=5):
    """Subtract a centred rolling median of the per-window mean."""
    idx = sorted(set(groups.tolist()))
    per_win = {i: values[groups == i].mean() for i in idx}
    order = np.array(idx)
    med = np.array([np.median([per_win[order[j]] for j in range(max(0, k - win),
                                                                  min(len(order), k + win + 1))])
                    for k in range(len(order))])
    trend = dict(zip(order.tolist(), med.tolist()))
    return values - np.array([trend[g] for g in groups])


def metrics(y, s, name):
    if len(np.unique(y)) < 2:
        return {"name": name, "auc_roc": float("nan"), "auc_pr": float("nan"),
                "lift": float("nan")}
    base = y.mean()
    ap = float(average_precision_score(y, s))
    return {"name": name, "n": int(y.size), "pos": int(y.sum()),
            "pos_rate": float(base), "auc_roc": float(roc_auc_score(y, s)),
            "auc_pr": ap, "lift": ap / base if base else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--mode", default="consistency")
    ap.add_argument("--source", default="rq1", choices=["rq1", "event"],
                    help="rq1 = chunk-level scores, event = event-level scores")
    ap.add_argument("--win", type=int, default=5, help="rolling window (windows)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    groups, starts, y_meta = load_meta(args.dataset, args.split)
    npz = Path(f"outputs/rq1_{args.dataset}_scores.npz" if args.source == "rq1"
               else f"outputs/event_consistency_{args.dataset}_scores.npz")
    if not npz.exists():
        print(f"missing {npz} -- run pilot_consistency with score saving first")
        return 1
    store = np.load(npz)
    key = f"{args.mode}__s"
    if args.source == "event" and key not in store:
        key = "event_max__s"
    if key not in store:
        print(f"{key} not in {npz}")
        return 1
    s = store[key].astype(float)
    y = store[f"{args.mode}__y"].astype(int)
    n = min(len(s), len(y_meta), len(groups))
    s, y, groups, starts = s[:n], y[:n], groups[:n], starts[:n]

    rows = []
    rows.append(metrics(y, starts, "time only (confound baseline)"))
    rows.append(metrics(y, s, "raw score"))
    s_dt = rolling_detrend(s, groups, win=args.win)
    rows.append(metrics(y, s_dt, "de-trended score"))

    print(f"[{args.dataset}] chunks={n} positives={int(y.sum())} "
          f"({100*y.mean():.2f}%)  rolling window={args.win}")
    print(f"  {'variant':34s}{'AUC-ROC':>9}{'AUC-PR':>9}{'lift':>9}")
    for r in rows:
        print(f"  {r['name']:34s}{r['auc_roc']:>9.4f}{r['auc_pr']:>9.4f}"
              f"{r['lift']:>8.1f}x")

    out = Path(args.out or f"outputs/controlled_{args.dataset}.json")
    out.write_text(json.dumps({"dataset": args.dataset, "mode": args.mode,
                               "source": args.source,
                               "variants": rows}, indent=2), encoding="utf-8")
    print("saved ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
