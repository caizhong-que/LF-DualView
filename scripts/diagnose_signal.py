#!/usr/bin/env python3
"""Why does the cross-modal consistency signal work on one platform and not another?

Consumes the raw scores saved by pilot_consistency.py together with test.pt and
tests the obvious confounders:

  * chunk size      -- is the score just a proxy for how many events a chunk has?
  * window position -- are positives clustered in time, so any drifting score
                       can separate them?
  * label density   -- how much of the AUC-PR comes from the positive rate?

    python scripts/diagnose_signal.py --dataset theia --mode consistency
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def load_chunk_meta(ds, split="test"):
    S = torch.load(Path("data/processed") / ds / f"{split}.pt",
                   map_location="cpu", weights_only=False)
    sizes, starts, labels = [], [], []
    for w in S:
        for c in w["chunks"]:
            sizes.append(len(c["event_ids"]))
            starts.append(float(w["start"]))
            labels.append(1 if any(l > 0 for l in c["event_labels"]) else 0)
    return np.asarray(sizes), np.asarray(starts), np.asarray(labels)


def auc(y, x):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sizes, starts, y = load_chunk_meta(args.dataset, args.split)
    print(f"[{args.dataset}/{args.split}] chunks={len(y)} positives={int(y.sum())} "
          f"({100*y.mean():.2f}%)")
    print(f"  window-start span: {(starts.max()-starts.min())/3600:.2f} h")

    npz = Path(f"outputs/rq1_{args.dataset}_scores.npz")
    have_scores = npz.exists()
    if not have_scores:
        print("  (no saved scores; group/score diagnostics skipped)")
    store = np.load(npz) if have_scores else None

    rep = {"dataset": args.dataset, "chunks": int(len(y)),
           "positives": int(y.sum()), "pos_rate": float(y.mean())}

    # --- confounder 1: chunk size ------------------------------------
    rep["auc_chunk_size"] = auc(y, sizes)
    print(f"  AUC(label, chunk size)        = {rep['auc_chunk_size']:.4f}")
    print(f"    size: pos mean={sizes[y==1].mean():.1f}  neg mean={sizes[y==0].mean():.1f}")

    # --- confounder 2: window position (temporal clustering) ----------
    rep["auc_window_start"] = auc(y, starts)
    print(f"  AUC(label, window start)      = {rep['auc_window_start']:.4f}"
          f"   (0.5 => no temporal confound)")

    # --- scoring diagnostics ------------------------------------------
    if have_scores:
        for mode in ("consistency", "consistency_shuffled", "text_only_dev",
                     "graph_only_dev", "fused_norm"):
            k = f"{mode}__s"
            if k not in store:
                continue
            s = store[k].astype(float)
            yy = store[f"{mode}__y"].astype(int)
            ap_ = float(average_precision_score(yy, s))
            rho_size = float(spearmanr(s, sizes[:len(s)]).statistic)
            rho_time = float(spearmanr(s, starts[:len(s)]).statistic)
            print(f"  {mode:22s} AUC-ROC={auc(yy,s):.4f} AUC-PR={ap_:.4f} "
                  f"rho(size)={rho_size:+.3f} rho(time)={rho_time:+.3f}")
            rep[mode] = {"auc_roc": auc(yy, s), "auc_pr": ap_,
                         "spearman_size": rho_size, "spearman_time": rho_time}

    # --- how much AUC-PR can a 16-positive sample produce? -------------
    if have_scores and "consistency__s" in store:
        s = store["consistency__s"].astype(float)
        yy = store["consistency__y"].astype(int)
        pos_idx = np.flatnonzero(yy == 1)
        if len(pos_idx) >= 16:
            rng = np.random.default_rng(0)
            vals = []
            for _ in range(300):
                sub_pos = rng.choice(pos_idx, 16, replace=False)
                n_neg = 200
                neg_idx = rng.choice(np.flatnonzero(yy == 0), n_neg, replace=False)
                idx = np.concatenate([sub_pos, neg_idx])
                vals.append(average_precision_score(yy[idx], s[idx]))
            vals = np.array(vals)
            print(f"\n  small-sample control: AUC-PR over 1000 random 16-positive "
                  f"subsets of {args.dataset}")
            print(f"    median={np.median(vals):.4f}  p05={np.quantile(vals,0.05):.4f}  "
                  f"p95={np.quantile(vals,0.95):.4f}  max={vals.max():.4f}")
            rep["small_sample_auc_pr"] = {"median": float(np.median(vals)),
                                          "p05": float(np.quantile(vals, 0.05)),
                                          "p95": float(np.quantile(vals, 0.95)),
                                          "max": float(vals.max())}

    out = Path(args.out or f"outputs/diagnose_{args.dataset}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("saved ->", out)


if __name__ == "__main__":
    main()
