#!/usr/bin/env python3
"""Diagnose why cross-modal consistency works on one platform and not another.

Two mechanisms are tested directly, using the encoders saved by
pilot_consistency.py:

  (1) **Alignment** -- after training, are the graph and text embeddings of the
      SAME chunk closer than those of different chunks?  If the
      matched-minus-unmatched cosine gap is ~0, the encoders never learned a
      shared space and the residual cannot mean anything.

  (2) **Positive-chunk purity** -- what fraction of the events inside a
      positive chunk is actually malicious?  A chunk counted as "positive"
      because one of 73 events touches an annotated file is a very different
      target from a chunk that is mostly malicious activity.

    python scripts/diagnose_c1.py --datasets cadets theia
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
from lf_dualview.trainer import build_model, move


@torch.no_grad()
def analyse(ds, split="test", batch_size=4):
    ckpt = Path(f"outputs/pilot_model_{ds}_full_trained.pt")
    if not ckpt.exists():
        print(f"  no checkpoint {ckpt}")
        return None
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("proposed", cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    ds_test = WindowDataset(Path("data/processed") / ds / f"{split}.pt")
    loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_windows, num_workers=0)

    gaps, sizes, purity, scores = [], [], [], []
    for batch in loader:
        batch = move(batch, device)
        hg = model.graph(batch["graphs"])
        ht = model.text(batch["text_emb"], batch["chunk_to_window"], batch["num_windows"])
        zg = F.normalize(model.pg(hg), dim=-1)
        zt = F.normalize(model.pt(ht), dim=-1)
        S = zg @ zt.t()
        n = S.size(0)
        if n > 1:
            gaps.append(float(S.diag().mean() - S[~torch.eye(n, dtype=torch.bool, device=S.device)].mean()))
        scores.append((1.0 - (zg * zt).sum(-1)).float().cpu().numpy())

    # per-chunk metadata, in the same (unshuffled) order
    for w in ds_test.samples:
        for c in w["chunks"]:
            lbl = np.asarray(c["event_labels"], dtype=float)
            sizes.append(len(lbl))
            purity.append(float(lbl.mean()))
    scores = np.concatenate(scores)
    sizes = np.asarray(sizes)
    purity = np.asarray(purity)
    which = purity > 0

    out = {
        "dataset": ds, "split": split, "chunks": int(len(sizes)),
        "positive_chunks": int(which.sum()),
        "pos_rate": float(which.mean()),
        "alignment_gap": float(np.mean(gaps)) if gaps else float("nan"),
        "pos_chunk_mean_size": float(sizes[which].mean()) if which.any() else float("nan"),
        "neg_chunk_mean_size": float(sizes[~which].mean()),
        "pos_chunk_mean_purity": float(purity[which].mean()) if which.any() else float("nan"),
        "pos_chunk_median_purity": float(np.median(purity[which])) if which.any() else float("nan"),
        "pos_chunks_mostly_attack": int((purity[which] > 0.5).sum()) if which.any() else 0,
    }
    if which.any():
        from scipy.stats import spearmanr
        out["spearman_score_vs_purity"] = float(spearmanr(scores, purity).statistic)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cadets", "theia"])
    ap.add_argument("--out", default="outputs/diagnose_c1.json")
    args = ap.parse_args()

    rows = {}
    for ds in args.datasets:
        r = analyse(ds)
        if not r:
            continue
        rows[ds] = r
        print(f"\n[{ds}] chunks={r['chunks']}  positive={r['positive_chunks']} "
              f"({100*r['pos_rate']:.2f}%)")
        print(f"  alignment gap (matched - unmatched cosine) = {r['alignment_gap']:+.4f}")
        print(f"  chunk size   : pos {r['pos_chunk_mean_size']:.1f} vs neg "
              f"{r['neg_chunk_mean_size']:.1f}")
        print(f"  pos purity   : mean {r['pos_chunk_mean_purity']:.3f} "
              f"median {r['pos_chunk_median_purity']:.3f}  "
              f"(chunks >50% attack: {r['pos_chunks_mostly_attack']})")
        if "spearman_score_vs_purity" in r:
            print(f"  spearman(score, purity) = {r['spearman_score_vs_purity']:+.3f}")

    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
