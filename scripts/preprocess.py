import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from collections import defaultdict
from array import array

from lf_dualview.common import load_config, save_json, set_seed
from lf_dualview.darpa_adapter import DarpaTCReader, READER_MAP
from lf_dualview.ablation import apply_ablation, label_of
from lf_dualview.splits import split_samples
from lf_dualview.preprocess_core import (
    DependencyBuilder,
    EventTextEmbedder,
    GraphBuilder,
    TextEmbedder,
    WindowChunkBuilder,
    aggregate_event_embeddings,
    chunk_edge_tensors,
    dep_negative_weights,
    event_text,
    event_text_static,
    nonempty,
    sanitize,
)
from lf_dualview.preprocess_core import _PAT_IP, _PAT_NUM, _PAT_WS
from lf_dualview.synthetic import HashingTextEmbedder, SyntheticProvenanceGenerator


# ---------------------------------------------------------------------------
#  Reader registry: dataset name → (reader_class, raw_subdir)
# ---------------------------------------------------------------------------
DATASET_READERS = {
    "darpa_tc": (DarpaTCReader, "darpa_tc"),          # combined (all platforms)
    "cadets": (READER_MAP["CADETS"], "cadets"),
    "theia":  (READER_MAP["THEIA"],  "theia"),
    "trace":  (READER_MAP["TRACE"],  "trace"),
    "optc":   (READER_MAP["OPTC"],   "optc"),
    "synthetic": (None, "synthetic"),                 # generated locally
}

import time as _time

def _risk_from_row(r):
    """Compute a comma-separated risk feature string from an event row dict."""
    risk = []
    if "/tmp" in str(r.get("object", "")) or "/var/tmp" in str(r.get("object", "")):
        risk.append("tmp_path")
    m = r.get("metadata", {})
    if isinstance(m, dict):
        txt = " ".join(str(m.get(k, "")) for k in ["exec", "process_path", "cmdLine",
                                                    "address", "port", "prot"])
        if "PROT_EXEC" in txt.upper():
            risk.append("exec_mem")
        if m.get("address"):
            risk.append("network")
        if nonempty(m.get("attack_evidence")):
            risk.append("ioc")
    return "|".join(risk) if risk else "none"


def preprocess_dataset(cfg, mode, rebuild, dataset, source="darpa", from_cache=False,
                       skip_dependencies=False, cache_dataset=None,
                       event_cache=None, dependency_cache=None,
                       write_events=True, write_samples=True):
    """Run the full preprocessing pipeline for a single dataset."""
    dcfg = cfg.get("darpa_tc", {})
    if dataset in DATASET_READERS:
        reader_cls, raw_sub = DATASET_READERS[dataset]
    else:
        # allow config-defined dataset variants (e.g. a multi-segment subset of
        # a platform) that reuse an existing reader
        key = str(dcfg.get("reader", "")).upper()
        if key not in READER_MAP:
            raise SystemExit(f"unknown dataset {dataset!r}; set darpa_tc.reader "
                             f"to one of {sorted(READER_MAP)}")
        reader_cls = READER_MAP[key]
        raw_sub = dcfg.get("raw_subdir", dataset)
    raw_dir = Path(cfg["data"]["raw_dir"]) / raw_sub
    variant = cfg.get("_ablation")
    out_name = dataset if not variant else f"{dataset}__{variant}"
    out = Path(cfg["data"]["processed_dir"]) / out_name
    out.mkdir(parents=True, exist_ok=True)

    out_file = out / "samples.pt"
    if out_file.exists() and not rebuild:
        print(f"{out_file} exists; use --rebuild to overwrite")
        return

    max_events = dcfg.get("max_events_debug", 250000) if mode == "debug" else dcfg.get("max_events_main", 4000000)

    # ---- cache path: reuse the parsed event table of the base dataset so a
    # *chunking* ablation does not have to re-read 12.9M raw log lines.
    # (The dependency parquet is ~12 GB and cannot be held in RAM, so it is
    # rebuilt from the cached events instead of being loaded.)
    cache_dir = None
    if from_cache and source != "synthetic":
        candidates = [
            Path(cfg["data"]["processed_dir"]) / (cache_dataset or dataset),
        ]
        project_default = Path(__file__).resolve().parent.parent / "data" / "processed"
        candidates.append(project_default / (cache_dataset or dataset))
        for cand in candidates:
            if (cand / "events.parquet").exists():
                cache_dir = cand
                break
        if cache_dir is None:
            raise FileNotFoundError(
                "from-cache requested but no events.parquet found in: "
                + ", ".join(str(p) for p in candidates))

    if cache_dir is not None:
        print(f"  [cache] loading events from {cache_dir}/events.parquet")
        events = pd.read_parquet(cache_dir / "events.parquet")
        dep_cache_path = Path(dependency_cache) if dependency_cache else None
        if skip_dependencies:
            deps = pd.DataFrame(columns=["src", "dst", "rel", "weight"])
            print(f"  [cache] {len(events)} events; dependency graph skipped")
        elif dep_cache_path is not None and dep_cache_path.exists():
            print(f"  [cache] loading dependencies from {dep_cache_path}")
            deps = pd.read_parquet(dep_cache_path)
            print(f"  [cache] loaded {len(deps)} dependency edges")
        else:
            print(f"  [cache] {len(events)} events; rebuilding dependencies")
            dep_th = cfg["preprocessing"].get("dependency_threshold", 0.58)
            deps = DependencyBuilder(cfg).build(events, threshold=dep_th)
            print(f"  [cache] {len(deps)} dependency edges rebuilt")
            if dep_cache_path is not None:
                dep_cache_path.parent.mkdir(parents=True, exist_ok=True)
                partial = dep_cache_path.with_suffix(".tmp.parquet")
                deps.to_parquet(partial, index=False)
                partial.replace(dep_cache_path)
                print(f"  [cache] saved dependencies to {dep_cache_path}")
    elif source == "synthetic":
        n_events = max_events if mode == "debug" else None
        print(f"  Generating synthetic provenance stream ...")
        events = SyntheticProvenanceGenerator(cfg, seed=cfg.get("seed", 42)).generate()
        if n_events is not None:
            events = events.head(int(n_events)).reset_index(drop=True)
    else:
        print(f"  Reading events from {raw_dir} (max_events={max_events}) ...")
        reader = reader_cls(raw_dir, cfg)
        events = reader.parse_events(max_events=max_events)
    if events.empty:
        print("  No events parsed; skipping.")
        return
    events = events.sort_values("timestamp").reset_index(drop=True)
    if cache_dir is None:
        if write_events:
            events.to_parquet(out / "events.parquet", index=False)
        print(f"  Parsed {len(events)} events")

        if skip_dependencies:
            deps = pd.DataFrame(columns=["src", "dst", "rel", "weight"])
            print("  Dependency graph skipped for dependency-free ablation")
        else:
            dep_th = cfg["preprocessing"].get("dependency_threshold", 0.58)
            deps = DependencyBuilder(cfg).build(events, threshold=dep_th)
            if cfg["preprocessing"].get("write_dependencies", True):
                deps.to_parquet(out / "dependencies.parquet", index=False)
            print(f"  Built {len(deps)} dependency edges")
    else:
        # dependencies are identical to the base dataset's; do not duplicate
        # the 12 GB parquet for a chunking-only variant
        if write_events:
            events.to_parquet(out / "events.parquet", index=False)

    text_model = dcfg.get("text_model") or "sentence-transformers/all-MiniLM-L6-v2"
    text_dim = int(cfg["model"].get("text_dim", 384))
    text_backend = str(cfg["preprocessing"].get("text_backend", "auto"))
    if source == "synthetic":
        embedder = HashingTextEmbedder(dim=text_dim, seed=int(cfg.get("seed", 42)))
        per_event = False
    else:
        embedder = EventTextEmbedder(
            model_name=text_model,
            device=dcfg.get("text_device", "cuda"),
            batch_size=dcfg.get("text_batch_size", 256),
            dim=text_dim,
            backend=text_backend,
            seed=int(cfg.get("seed", 42)),
        )
        per_event = True
        print(f"  Text backend: {embedder.backend} (dim={text_dim})")
    chunking_mode = str(cfg["preprocessing"].get("chunking_mode", "dependency")).lower()
    wc = WindowChunkBuilder(cfg)
    mask_identifiers = bool(cfg["preprocessing"].get("mask_identifiers", False))
    gb = GraphBuilder(mod=cfg["model"]["node_vocab_size"],
                      mask_identifiers=mask_identifiers)
    windows = wc.windows(events)
    event_index = events.drop_duplicates("event_id").set_index("event_id", drop=False)

    # Precompute _risk column (list comprehension: ``apply(axis=1)`` is
    # minutes-slow on a multi-million-row frame)
    event_index["_risk"] = [_risk_from_row(r) for r in event_index["metadata"].to_numpy()]

    # Pre-built indices for fast dependency lookups
    _event_ids_set = set(event_index.index)
    _src_idx = defaultdict(lambda: array("I"))
    _dst_idx = defaultdict(lambda: array("I"))
    for i, (s, d) in enumerate(zip(deps["src"], deps["dst"])):
        _src_idx[s].append(i)
        _dst_idx[d].append(i)

    # Pre-compute timestamps for time-range-limited closure
    event_times = event_index["timestamp"].to_dict()
    segment_sec_blk = cfg["preprocessing"].get("segment_sec", 300)
    closure_lookahead = cfg["preprocessing"].get("closure_lookahead_sec", None)

    # Pre-sanitize text columns (vectorised pandas string ops)
    def _sanitize_series(s):
        s = s.astype(str).str.replace("\\", "/", regex=False)
        s = s.str.replace(_PAT_IP, "<IP>", regex=True)
        s = s.str.replace(_PAT_NUM, "<NUM>", regex=True)
        s = s.str.replace(_PAT_WS, " ", regex=True)
        return s.str.slice(0, 256)

    for col in ["event_type", "action", "object", "host", "subject", "object_type"]:
        event_index[col] = _sanitize_series(event_index[col])

    # ---- per-event text (encoded once for the whole capture) ------------
    event_index["_row"] = np.arange(len(event_index))
    if per_event:
        # Encode in bounded text slices.  Building a list of 7M strings before
        # tokenisation pushed the 23 GB host into an avoidable OOM on TRACE.
        print(f"  Encoding {len(event_index)} event texts in bounded batches ...")
        encode_step = 100_000
        use_memmap = bool(cfg["preprocessing"].get("text_memmap", False))
        memmap_path = (Path(event_cache) if event_cache
                       else out / "event_embeddings.f16")
        encoded_parts = []
        event_embs_np = None
        if memmap_path.exists() and event_cache:
            expected = (len(event_index) * text_dim
                        * np.dtype(np.float16).itemsize)
            if memmap_path.stat().st_size != expected:
                raise ValueError(
                    f"event embedding cache has {memmap_path.stat().st_size} "
                    f"bytes; expected {expected}. Remove or choose another path.")
            print(f"  [cache] reusing event embeddings from {memmap_path}")
            event_embs = np.memmap(
                memmap_path, mode="r", dtype=np.float16,
                shape=(len(event_index), text_dim))
        else:
            if use_memmap or event_cache:
                memmap_path.parent.mkdir(parents=True, exist_ok=True)
                event_embs_np = np.memmap(
                    memmap_path, mode="w+", dtype=np.float16,
                    shape=(len(event_index), text_dim))
            for start in tqdm(range(0, len(event_index), encode_step), desc="text"):
                block = event_index.iloc[start:start + encode_step]
                texts = [event_text_static(
                    r._asdict(), mask_identifiers=mask_identifiers)
                    for r in block.itertuples(index=False)]
                encoded = embedder.encode(texts).numpy().astype(
                    np.float16, copy=False)
                if event_embs_np is not None:
                    event_embs_np[start:start + len(encoded)] = encoded
                else:
                    encoded_parts.append(torch.from_numpy(encoded.copy()))
            if event_embs_np is not None:
                event_embs_np.flush()
                event_embs = event_embs_np
            else:
                event_embs = torch.cat(encoded_parts, dim=0)
            del encoded_parts
        print(f"  event embeddings: {tuple(event_embs.shape)} "
              f"dtype={event_embs.dtype} storage="
              f"{'memmap' if use_memmap else 'ram'}")

    # None -> omega = 1 - a_ij ; float -> exp(-gamma * a)
    gamma = cfg["model"].get("dep_negative_gamma", None)
    samples = []
    all_texts = []
    text_window_offsets = []
    graph_build_times = []
    for w in tqdm(windows, desc="samples"):
        ids = [x for x in w["event_ids"] if x in _event_ids_set]
        if wc.dep_hops > 0 and len(ids) > 1:
            block_start = int(float(w["start"]) / segment_sec_blk) * segment_sec_blk
            block_end = block_start + segment_sec_blk
            if closure_lookahead is not None:
                block_end = min(block_end, float(w["end"]) + float(closure_lookahead))
            ids = wc.closure_fast(ids, deps, _src_idx, _dst_idx,
                                   time_range=(block_start, block_end),
                                   event_timestamps=event_times)
        ids = [x for x in ids if x in _event_ids_set]
        if not ids:
            continue

        ev = event_index.loc[ids]
        if isinstance(ev, pd.Series):
            ev = ev.to_frame().T
        ev = ev.sort_values("timestamp").reset_index(drop=True)
        ids_set = set(ids)
        src_rows = set()
        dst_rows = set()
        for eid in ids:
            src_rows.update(_src_idx.get(eid, ()))
            dst_rows.update(_dst_idx.get(eid, ()))
        dep_sub = deps.iloc[list(src_rows & dst_rows)]
        chunks, inter = wc.chunks(ev, dep_sub, mode=chunking_mode)

        texts = []
        chunk_frames = []
        chunk_vecs = []
        for ch in chunks:
            cev = event_index.loc[ch]
            if isinstance(cev, pd.Series):
                cev = cev.to_frame().T
            cev = cev.sort_values("timestamp").reset_index(drop=True)
            chunk_frames.append(cev)
            if per_event:
                rows = cev["_row"].to_numpy()
                dense = np.asarray(event_embs[rows])
                chunk_vecs.append(aggregate_event_embeddings(
                    torch.from_numpy(dense).float()))
            else:
                base_ts = float(cev.timestamp.min())
                lines = [
                    event_text(r._asdict(), base_ts, i, len(cev))
                    for i, r in enumerate(cev.itertuples(index=False))
                ]
                texts.append(" [SEP] ".join(lines[:96]))

        if not chunk_frames:
            continue

        sample_chunks = []
        for i, cev in enumerate(chunk_frames):
            ch_ids = cev.event_id.astype(str).tolist()
            ch_set = set(ch_ids)
            cdep = dep_sub[dep_sub["src"].isin(ch_set) & dep_sub["dst"].isin(ch_set)]
            start = _time.perf_counter()
            gr = gb.build(cev, cdep)
            graph_build_times.append(_time.perf_counter() - start)
            sample_chunks.append({
                "event_ids": ch_ids,
                "graph": gr,
                "text_emb": None if not per_event else chunk_vecs[i],
                "label": int(cev.label.max()),
                "event_labels": cev.label.astype(int).tolist(),
            })

        cei, cea = chunk_edge_tensors(len(sample_chunks), inter)
        if not per_event:
            text_window_offsets.append((len(all_texts), len(texts)))
            all_texts.extend(texts)
        # Interpretability ground truth
        chunk_labels = [ch["label"] for ch in sample_chunks]
        attack_ev = ev[ev.label > 0] if "label" in ev.columns and ev.label.sum() > 0 else ev.iloc[:0]
        if not attack_ev.empty:
            attack_event_ids = attack_ev.event_id.astype(str).tolist()
            attack_entities = set()
            for _, r in attack_ev.iterrows():
                attack_entities.add(str(r.get("subject", "")))
                attack_entities.add(str(r.get("object", "")))
            attack_path = attack_ev.sort_values("timestamp").event_id.astype(str).tolist()
        else:
            attack_event_ids = []
            attack_entities = set()
            attack_path = []
        samples.append({
                "window_id": w["window_id"],
                "start": float(w["start"]),
                "end": float(w["end"]),
                "label": int(ev.label.max()),
                "chunks": sample_chunks,
                "chunk_edge_index": cei,
                "chunk_edge_attr": cea,
                "dep_neg_weights": dep_negative_weights(len(sample_chunks), inter, gamma=gamma),
                "chunk_labels": chunk_labels,
                "attack_event_indices": attack_event_ids,
                "attack_entity_ids": list(attack_entities),
                "attack_path": attack_path,
            })
    # Single large-batch text encoding (saves repeated CUDA launch overhead)
    if not per_event and all_texts:
        all_embs = embedder.encode(all_texts)
        for si, (offset, n) in enumerate(text_window_offsets):
            for ci, ch in enumerate(samples[si]["chunks"]):
                ch["text_emb"] = all_embs[offset + ci]
    avg_graph_time = sum(graph_build_times) / len(graph_build_times) if graph_build_times else 0
    print(f"Average graph construction time per window: {avg_graph_time:.4f}s")

    train, valid, test = split_samples(samples, cfg)
    if write_samples:
        torch.save(samples, out / "samples.pt")
    torch.save(train, out / "train.pt")
    torch.save(valid, out / "valid.pt")
    torch.save(test, out / "test.pt")
    save_json({
        "dataset": dataset,
        "variant": variant or "full",
        "events": len(events),
        "dependencies": len(deps),
        "windows": len(samples),
        "train": len(train),
        "valid": len(valid),
        "test": len(test),
        "positive_events": int(events.label.sum()),
        "positive_windows": int(sum(x["label"] for x in samples)),
        "split_mode": cfg["preprocessing"].get("split_mode", "chronological"),
        "chunking_mode": chunking_mode,
        "closure_mode": wc.closure_mode,
        "closure_hops": wc.dep_hops,
        "relations": gb.rel_vocab,
    }, out / "stats.json")
    if (per_event and bool(cfg["preprocessing"].get("text_memmap", False))
            and not event_cache):
        try:
            memmap_path.unlink(missing_ok=True)
        except Exception:
            pass
    print(f"  Done: {len(train)} train / {len(valid)} valid / {len(test)} test samples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True,
                    help="dataset key (see DATASET_READERS) or a config-defined "
                         "variant that sets darpa_tc.reader / darpa_tc.raw_subdir")
    ap.add_argument("--mode", choices=["debug", "main"], default="debug")
    ap.add_argument("--source", choices=["darpa", "synthetic"], default=None,
                    help="Override the data source (default: darpa, or synthetic "
                         "when --dataset synthetic).")
    ap.add_argument("--ablation", default=None,
                    help="Preprocessing-level ablation name (see lf_dualview.ablation)")
    ap.add_argument("--from-cache", action="store_true",
                    help="Reuse <processed_dir>/<dataset>/{events,dependencies}.parquet "
                         "instead of re-parsing the raw logs (for chunking ablations)")
    ap.add_argument("--skip-dependencies", action="store_true",
                    help="dependency-free ablation: no closure and no dependency edges")
    ap.add_argument("--members", nargs="+", default=None,
                    help="Override darpa_tc.include_members (process one segment "
                         "at a time; combine later with scripts/merge_processed.py)")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--processed-dir", default=None,
                    help="override cfg.data.processed_dir for derived datasets")
    ap.add_argument("--cache-dataset", default=None,
                    help="base dataset to read when --from-cache is used")
    ap.add_argument("--event-cache", default=None,
                    help="persistent float16 per-event embedding cache")
    ap.add_argument("--dependency-cache", default=None,
                    help="persistent parquet cache for the dependency edge set")
    ap.add_argument("--no-write-events", action="store_true",
                    help="do not duplicate events.parquet in a derived dataset")
    ap.add_argument("--no-write-samples", action="store_true",
                    help="skip the aggregate samples.pt for derived datasets; "
                         "train/valid/test remain available")
    ap.add_argument("--mask-identifiers", action="store_true",
                    help="replace entity IDs with type placeholders in text "
                         "and graph tokens")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.processed_dir:
        cfg.setdefault("data", {})["processed_dir"] = args.processed_dir
    if args.mask_identifiers:
        cfg.setdefault("preprocessing", {})["mask_identifiers"] = True
    if args.members:
        cfg.setdefault("darpa_tc", {})["include_members"] = list(args.members)
    if args.ablation:
        cfg = apply_ablation(cfg, args.ablation)
        print(f"  Applied preprocessing ablation: {label_of(args.ablation)}")
    if args.skip_dependencies:
        cfg["preprocessing"]["dependency_hops"] = 0
        cfg["preprocessing"]["chunking_mode"] = "chronological"
    set_seed(cfg.get("seed", 42))
    if args.dataset == "optc":
        cfg['preprocessing']['window_sizes_sec'] = [2, 5, 7]
        cfg['preprocessing']['window_stride_sec'] = 2

    source = args.source or ("synthetic" if args.dataset == "synthetic" else "darpa")
    print(f"Preprocessing dataset={args.dataset}  mode={args.mode}  source={source}")
    preprocess_dataset(cfg, args.mode, args.rebuild, args.dataset, source=source,
                       from_cache=args.from_cache,
                       skip_dependencies=args.skip_dependencies,
                       cache_dataset=args.cache_dataset,
                       event_cache=args.event_cache,
                       dependency_cache=args.dependency_cache,
                       write_events=not args.no_write_events,
                       write_samples=not args.no_write_samples)


if __name__ == "__main__":
    main()
