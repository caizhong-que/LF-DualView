#!/usr/bin/env python3
"""Alternative anomaly score: distance from the benign manifold.

The consistency residual assumes anomaly == graph/text disagreement.  On
THEIA 04-10 that assumption fails: positive chunks are 90% malicious, the
encoders are well aligned, and yet malicious chunks are no less consistent than
benign ones (a browser backdoor looks like a browser).

This script reuses the *same* trained encoders but changes only the scoring
hypothesis: a chunk is anomalous if its learned representation lies far from
the distribution of the training (benign-dominated) chunks.

Scores compared:
  * kNN          -- mean distance to the k nearest reference chunks
  * mahalanobis  -- distance under a diagonal Gaussian fitted on the reference
  * consistency  -- the original residual, as a control

Representations tried: the fused chunk vector, and the concatenated
graph/text projections.

    python scripts/pilot_manifold_score.py --datasets cadets theia_subj
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.metrics import binary_metrics, best_f1_threshold
from lf_dualview.trainer import build_model, move


def chunk_labels(dataset):
    """Per-chunk labels, in dataset order (the loader is not shuffled)."""
    out = []
    for w in dataset.samples:
        for c in w["chunks"]:
            out.append(1 if any(l > 0 for l in c["event_labels"]) else 0)
    return np.asarray(out, dtype=int)


@torch.no_grad()
def representations(model, loader, device):
    """Return fused / graph / text chunk representations."""
    fused, zg, zt = [], [], []
    for b in loader:
        b = move(b, device)
        hg = model.graph(b["graphs"])
        ht = model.text(b["text_emb"], b["chunk_to_window"], b["num_windows"])
        hf = model.fuse(torch.cat([hg, ht, (hg - ht).abs(), hg * ht], dim=-1))
        fused.append(hf.float().cpu().numpy())
        zg.append(F.normalize(model.pg(hg), dim=-1).float().cpu().numpy())
        zt.append(F.normalize(model.pt(ht), dim=-1).float().cpu().numpy())
    return np.concatenate(fused), np.concatenate(zg), np.concatenate(zt)


def knn_score(ref, q, k=5, block=256):
    """Mean distance to the k nearest reference points (blocked, O(block*ref))."""
    kk = min(k, ref.shape[0])
    out = np.empty(q.shape[0], dtype=np.float32)
    for i in range(0, q.shape[0], block):
        d = np.linalg.norm(q[i:i + block, None, :] - ref[None, :, :], axis=-1)
        out[i:i + block] = np.sort(d, axis=1)[:, :kk].mean(axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cadets", "theia_subj"])
    ap.add_argument("--ref-max", type=int, default=4000)
    ap.add_argument("--knn-k", type=int, default=5)
    ap.add_argument("--out", default="outputs/manifold_score.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for ds in args.datasets:
        ckpt = Path(f"outputs/pilot_model_{ds}_full_trained_ev.pt")
        if not ckpt.exists():
            ckpt = Path(f"outputs/pilot_model_{ds}_full_trained.pt")
        if not ckpt.exists():
            print(f"{ds}: no checkpoint"); continue
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = state["cfg"]
        model = build_model("proposed", cfg).to(device)
        model.load_state_dict(state["model"]); model.eval()
        base = Path("data/processed") / ds
        tr_name = "train_ev.pt" if (base / "train_ev.pt").exists() else "train.pt"
        te_name = "test_ev.pt" if (base / "test_ev.pt").exists() else "test.pt"
        tr = WindowDataset(base / tr_name); te = WindowDataset(base / te_name)
        trl = DataLoader(tr, batch_size=4, shuffle=False, collate_fn=collate_windows)
        tel = DataLoader(te, batch_size=4, shuffle=False, collate_fn=collate_windows)

        ftr, gtr, ttr = representations(model, trl, device)
        fte, gte, tte = representations(model, tel, device)
        y = chunk_labels(te)
        pos_rate = y.mean()
        rng = np.random.default_rng(0)
        idx = rng.choice(len(ftr), min(args.ref_max, len(ftr)), replace=False)

        rows = {}
        variants = {
            "fused": (ftr[idx], fte),
            "graph+text": (np.concatenate([gtr[idx], ttr[idx]], 1),
                           np.concatenate([gte, tte], 1)),
        }
        for name, (ref, q) in variants.items():
            s = knn_score(ref, q, k=args.knn_k)
            th, _ = best_f1_threshold(y, s)
            m = binary_metrics(y, s, th)
            rows[f"knn_{name}"] = {**m, "lift": m["auc_pr"] / pos_rate}
            mu, sd = ref.mean(0), ref.std(0) + 1e-6
            s2 = (((q - mu) / sd) ** 2).sum(1)
            th, _ = best_f1_threshold(y, s2)
            m2 = binary_metrics(y, s2, th)
            rows[f"mahalanobis_{name}"] = {**m2, "lift": m2["auc_pr"] / pos_rate}
        s3 = 1.0 - (gte * tte).sum(-1)
        th, _ = best_f1_threshold(y, s3)
        m3 = binary_metrics(y, s3, th)
        rows["consistency_control"] = {**m3, "lift": m3["auc_pr"] / pos_rate}

        print(f"\n[{ds}] test chunks={len(y)} positives={int(y.sum())} "
              f"({100*pos_rate:.2f}%)")
        for k, v in sorted(rows.items(), key=lambda kv: -kv[1]["lift"]):
            print(f"    {k:26s} AUC-ROC={v['auc_roc']:.4f} AUC-PR={v['auc_pr']:.4f} "
                  f"lift={v['lift']:8.1f}x R@1%FPR={v['recall_at_1_fpr']:.4f}")
        out[ds] = {"pos_rate": float(pos_rate), "scores": rows}

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
