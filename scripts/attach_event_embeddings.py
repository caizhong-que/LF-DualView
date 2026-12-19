#!/usr/bin/env python3
"""Attach per-event text embeddings to an already processed dataset.

The event-level alignment objective needs, for every chunk, the text embedding
of each of its events (not just the aggregated chunk vector).  Recomputing the
whole preprocessing pipeline for that would cost ~40 min per dataset and a lot
of RAM, so this script only:

  1. collects the event ids of the three splits,
  2. streams ``events.parquet`` row-group by row-group (never materialising the
     full table) and encodes just those events with the same hashing encoder the
     preprocessing used,
  3. writes ``train_ev.pt`` / ``valid_ev.pt`` / ``test_ev.pt`` with
     ``event_text_emb`` attached to every chunk.

    python scripts/attach_event_embeddings.py --dataset cadets
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from lf_dualview.preprocess_core import EventTextEmbedder, event_text_static, nonempty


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--text-backend", default="auto",
                    help="auto resolves to the in-repo all-MiniLM-L6-v2 copy")
    args = ap.parse_args()

    root = Path(args.processed_dir) / args.dataset
    splits = {}
    needed = set()
    for sp in args.splits:
        p = root / f"{sp}.pt"
        if not p.exists():
            continue
        samples = torch.load(p, map_location="cpu", weights_only=False)
        splits[sp] = samples
        for w in samples:
            for c in w["chunks"]:
                needed.update(str(e) for e in c["event_ids"])
    print(f"[{args.dataset}] {sum(len(s) for s in splits.values())} windows, "
          f"{len(needed):,} distinct events")

    t0 = time.time()
    enc = EventTextEmbedder(model_name=None, device=args.device,
                            backend=args.text_backend, dim=args.dim, seed=args.seed)
    print(f"  text backend: {enc.backend}")
    lut: dict[str, np.ndarray] = {}
    pf = pq.ParquetFile(root / "events.parquet")
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg).to_pandas()
        df = df[df["event_id"].astype(str).isin(needed)]
        if not len(df):
            continue
        df = df.copy()
        df["_risk"] = [_risk_from_row(r) for r in df["metadata"].to_numpy()]
        texts = [event_text_static(r._asdict()) for r in df.itertuples(index=False)]
        mat = enc.encode(texts).numpy().astype(np.float16)
        for k, eid in enumerate(df["event_id"].astype(str)):
            lut[eid] = mat[k]
        print(f"  row group {rg}: +{len(df)} events ({len(lut):,}/{len(needed):,})")
    print(f"  encoded {len(lut):,} events in {time.time()-t0:.1f}s")

    zero = np.zeros(args.dim, dtype=np.float16)
    for sp, samples in splits.items():
        miss = 0
        for w in samples:
            for c in w["chunks"]:
                rows = []
                for e in c["event_ids"]:
                    v = lut.get(str(e))
                    if v is None:
                        v = zero
                        miss += 1
                    rows.append(v)
                c["event_text_emb"] = torch.from_numpy(np.stack(rows))
        torch.save(samples, root / f"{sp}_ev.pt")
        print(f"  wrote {sp}_ev.pt ({len(samples)} windows, {miss} missing embeddings)")

    (root / "event_emb_meta.json").write_text(
        json.dumps({"dataset": args.dataset, "dim": args.dim,
                    "events": len(lut), "splits": list(splits)}, indent=2),
        encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
