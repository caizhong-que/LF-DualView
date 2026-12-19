#!/usr/bin/env python3
"""Merge per-segment processed datasets into one evaluation set.

The preprocessing pipeline holds ~3.3 GB of RAM per million events, so a
23 GB machine cannot build a wide evaluation set in one pass (the THEIA
4-segment run died with 0 GB free).  Processing one segment at a time and
concatenating the resulting window samples keeps the peak at a single-segment
level while still yielding a wide evaluation set.

    python scripts/merge_processed.py \
        --parts theia_seg6 theia_seg7 theia_seg8 theia_seg9 \
        --out theia_wide --config configs/theia_e3_wide.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lf_dualview.common import load_config, save_json  # noqa: E402
from lf_dualview.splits import split_samples  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True,
                    help="processed dataset names to concatenate, in time order")
    ap.add_argument("--out", required=True, help="merged processed dataset name")
    ap.add_argument("--config", required=True, help="config supplying split settings")
    ap.add_argument("--processed-dir", default="data/processed")
    args = ap.parse_args()

    root = Path(args.processed_dir)
    samples = []
    part_stats = []
    for part in args.parts:
        p = root / part / "samples.pt"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        s = torch.load(p, map_location="cpu", weights_only=False)
        kept = [w for w in s if 1e8 < float(w.get("start", 0.0)) < 4e9]
        dropped = len(s) - len(kept)
        if dropped:
            print(f"  {part}: dropping {dropped} windows with invalid timestamps")
        samples.extend(kept)
        st = root / part / "stats.json"
        part_stats.append(json.loads(st.read_text(encoding="utf-8"))
                          if st.exists() else {})
        print(f"  {part}: {len(s)} windows")

    samples.sort(key=lambda w: float(w["start"]))
    print(f"merged {len(samples)} windows over "
          f"{(max(w['end'] for w in samples)-min(w['start'] for w in samples))/3600:.2f} h")

    cfg = load_config(args.config)
    train, valid, test = split_samples(samples, cfg)

    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)

    # Preserve the normalized event table so preprocessing-level ablations can
    # rebuild chunks from the merged audit stream without re-reading raw CDM.
    event_tables = [root / part / "events.parquet" for part in args.parts]
    event_tables = [p for p in event_tables if p.exists()]
    if event_tables:
        readers = [pq.ParquetFile(p) for p in event_tables]
        unified = pa.unify_schemas(
            [r.schema_arrow for r in readers], promote_options="permissive")
        with pq.ParquetWriter(out / "events.parquet", unified,
                              compression="zstd") as writer:
            for pf in readers:
                for rg in range(pf.metadata.num_row_groups):
                    table = pf.read_row_group(rg)
                    if not table.schema.equals(unified):
                        table = table.cast(unified)
                    writer.write_table(table)
        print(f"  merged normalized events -> {out / 'events.parquet'}")

    torch.save(samples, out / "samples.pt")
    torch.save(train, out / "train.pt")
    torch.save(valid, out / "valid.pt")
    torch.save(test, out / "test.pt")

    merged = dict(part_stats[0] if part_stats else {})
    raw_events = int(sum(int(s.get("events", 0)) for s in part_stats))
    raw_positive_events = int(sum(int(s.get("positive_events", 0))
                                  for s in part_stats))
    raw_dependencies = int(sum(int(s.get("dependencies", 0))
                               for s in part_stats))
    merged.update({
        "dataset": args.out, "variant": "merged", "merged_from": args.parts,
        "windows": len(samples),
        "events": raw_events,
        "positive_events": raw_positive_events,
        "dependencies": raw_dependencies,
        "chunk_event_memberships": int(sum(
            sum(len(c["event_ids"]) for c in w["chunks"]) for w in samples)),
        "train": len(train), "valid": len(valid), "test": len(test),
        "positive_windows": int(sum(w["label"] for w in samples)),
        "split_mode": cfg["preprocessing"].get("split_mode"),
    })
    save_json(merged, out / "stats.json")

    print(f"wrote merged dataset -> {out}")
    print(f"  positives: train={sum(w['label'] for w in train)} "
          f"valid={sum(w['label'] for w in valid)} test={sum(w['label'] for w in test)}")


if __name__ == "__main__":
    main()
