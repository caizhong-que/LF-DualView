#!/usr/bin/env python3
"""Event-level cross-modal consistency residual.

Motivation
----------
The chunk-level residual ``1 - cos(z_g, z_t)`` aggregates the *whole* chunk:
the text view is the mean+max of the chunk's event embeddings and the graph
view is attention-pooled over its event nodes.  On THEIA a "positive" chunk
holds on average only 7.3% malicious events (median 2.6%), so one anomalous
event is averaged away and the residual describes the benign majority -- which
is why the signal disappears there while it works on CADETS (positive chunks
79% malicious, median 100%).

This script scores **each event** with the same residual and pools per chunk:

    s(e) = 1 - cos( p_g(h_g(e)) , p_t(proj(text(e))) )
    s(C) = max_e s(e)            (+ mean of the top-k events)

Per-event text embeddings are rebuilt from the stored event table with the same
encoder preprocessing used, so no re-preprocessing is required.  Windows are
scored one at a time so chunk membership comes straight from the sample.

    python scripts/pilot_event_consistency.py --dataset cadets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.metrics import best_f1_threshold, binary_metrics
from lf_dualview.preprocess_core import EventTextEmbedder, event_text_static, nonempty
from lf_dualview.trainer import build_model, move


def _risk_from_row(r):
    risk = []
    if "/tmp" in str(r.get("object", "")) or "/var/tmp" in str(r.get("object", "")):
        risk.append("tmp_path")
    m = r.get("metadata", {})
    if isinstance(m, dict):
        txt = " ".join(str(m.get(k, "")) for k in
                       ["exec", "process_path", "cmdLine", "address", "port", "prot"])
        if "PROT_EXEC" in txt.upper():
            risk.append("exec_mem")
        if m.get("address"):
            risk.append("network")
        if nonempty(m.get("attack_evidence")):
            risk.append("ioc")
    return "|".join(risk) if risk else "none"


def build_event_embeddings(ds, cfg, dim, needed_ids, split="test",
                           cache_dir="outputs/event_emb"):
    """Per-event text embeddings for the events that actually appear in ``split``.

    Only the needed ids are encoded: a full event table is 3.7M x 384 floats
    (~5.6 GB fp32) which does not fit alongside the rest of the pipeline.
    """
    cache = Path(cache_dir) / f"{ds}_{split}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        print(f"  loaded cached event embeddings ({len(z['ids'])} events)")
        return {str(k): v for k, v in zip(z["ids"], z["emb"])}

    # stream row groups and keep only the rows we need: materialising the whole
    # event table costs ~3 GB per million events because of the metadata dicts
    import pyarrow.parquet as pq
    pqf = pq.ParquetFile(Path("data/processed") / ds / "events.parquet")
    keep = []
    for rg in range(pqf.metadata.num_row_groups):
        t = pqf.read_row_group(rg)
        df = t.to_pandas()
        df = df[df["event_id"].astype(str).isin(needed_ids)]
        if len(df):
            keep.append(df)
    ev = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame()
    print(f"  {len(ev)} of the capture's events appear in the {split} split")
    ev["_risk"] = [_risk_from_row(r) for r in ev["metadata"].to_numpy()]
    enc = EventTextEmbedder(
        model_name=None,
        device=str(cfg.get("darpa_tc", {}).get("text_device", "cuda")),
        backend=str(cfg.get("preprocessing", {}).get("text_backend", "auto")),
        dim=dim, seed=int(cfg.get("seed", 42)))

    ids_all, parts = [], []
    step = 100_000
    rows = list(ev.itertuples(index=False))
    for i in range(0, len(rows), step):
        chunk = rows[i:i + step]
        texts = [event_text_static(r._asdict()) for r in chunk]
        parts.append(enc.encode(texts).numpy().astype(np.float16))
        ids_all.extend(str(r.event_id) for r in chunk)
    mat = np.concatenate(parts, axis=0) if parts else np.zeros((0, dim), np.float16)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, ids=np.asarray(ids_all), emb=mat)
    print(f"  cached -> {cache}")
    return {str(i): mat[k] for k, i in enumerate(ids_all)}


@torch.no_grad()
def run(ds, topk=3, limit=None):
    ckpt = Path(f"outputs/pilot_model_{ds}_full_trained.pt")
    alt = Path(f"outputs/pilot_model_{ds}_full_trained_ev.pt")
    if alt.exists():
        ckpt = alt
        print(f"  using event-alignment checkpoint {ckpt.name}")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("proposed", cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    ds_test = WindowDataset(Path("data/processed") / ds / "test.pt")
    dim = int(cfg["model"].get("text_dim", 384))
    needed = {str(e) for s in ds_test.samples for c in s["chunks"] for e in c["event_ids"]}
    lut = build_event_embeddings(ds, cfg, dim, needed)
    loader = DataLoader(ds_test, batch_size=1, shuffle=False,
                        collate_fn=collate_windows, num_workers=0)
    zero = np.zeros(dim, dtype=np.float16)

    chunk_scores, chunk_labels, chunk_sizes, chunk_purity = [], [], [], []
    for wi, (b, sample) in enumerate(zip(loader, ds_test.samples)):
        if limit and wi >= limit:
            break
        b = move(b, device)
        model.graph(b["graphs"])
        node_emb = model.graph.last_node_embedding
        enodes = b["graphs"].event_nodes
        pg_e, pt_e = (model.event_heads() if hasattr(model, "event_heads")
                      else (model.pg, model.pt))
        zg = F.normalize(pg_e(node_emb[enodes]), dim=-1).float().cpu().numpy()

        ids, off = [], 0
        for ch in sample["chunks"]:
            ids.extend(ch["event_ids"])
        tmat = np.stack([lut.get(str(i), zero) for i in ids]).astype(np.float32)
        tmat = torch.as_tensor(tmat, device=device)
        zt = F.normalize(pt_e(model.text.proj(tmat)), dim=-1).float().cpu().numpy()
        s = 1.0 - (zg * zt).sum(-1)

        for ch in sample["chunks"]:
            k = len(ch["event_ids"])
            sc = s[off:off + k]
            off += k
            kk = min(topk, len(sc))
            chunk_scores.append({"max": float(sc.max()),
                                 "topk": float(np.sort(sc)[-kk:].mean()),
                                 "mean": float(sc.mean())})
            lbl = np.asarray(ch["event_labels"], dtype=float)
            chunk_labels.append(int(lbl.sum() > 0))
            chunk_sizes.append(k)
            chunk_purity.append(float(lbl.mean()))

    y = np.asarray(chunk_labels)
    sizes = np.asarray(chunk_sizes)
    purity = np.asarray(chunk_purity)
    res = {"dataset": ds, "n_chunks": int(len(y)), "n_positive": int(y.sum()),
           "pos_rate": float(y.mean()),
           "pos_chunk_mean_purity": float(purity[y == 1].mean()) if y.any() else float("nan"),
           "pos_chunk_mean_size": float(sizes[y == 1].mean()) if y.any() else float("nan")}
    store = {}
    for key in ("max", "topk", "mean"):
        sc = np.asarray([c[key] for c in chunk_scores])
        th, _ = best_f1_threshold(y, sc)
        m = binary_metrics(y, sc, th)
        res[f"event_{key}"] = m
        store[f"event_{key}__y"] = y.astype(np.int8)
        store[f"event_{key}__s"] = sc.astype(np.float32)
        print(f"  event-{key:4s}  AUC-ROC={m['auc_roc']:.4f} AUC-PR={m['auc_pr']:.4f} "
              f"lift={m['auc_pr']/y.mean():7.1f}x  R@1%FPR={m['recall_at_1_fpr']:.4f}")
    return res, store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cadets", "theia"])
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="outputs/event_consistency.json")
    args = ap.parse_args()

    allres = {}
    for ds in args.datasets:
        print(f"\n[{ds}]")
        res, store = run(ds, topk=args.topk, limit=args.limit)
        allres[ds] = res
        np.savez_compressed(f"outputs/event_consistency_{ds}_scores.npz", **store)
        print(f"  chunks={res['n_chunks']} positive={res['n_positive']} "
              f"({100*res['pos_rate']:.2f}%)  pos purity={res['pos_chunk_mean_purity']:.3f}")
    Path(args.out).write_text(json.dumps(allres, indent=2), encoding="utf-8")
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
