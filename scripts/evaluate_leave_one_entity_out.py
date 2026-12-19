#!/usr/bin/env python3
"""Leave-one-entity-out refitting of the benign normal manifold."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from lf_dualview.paths import output_root

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from audit_entity_identifiers import (  # noqa: E402
    load_test_samples,
    metadata_values,
    nonempty_array,
    read_events,
)
from extract_embedding_cache import collect_lf  # noqa: E402

DATASETS = ["cadets", "theia_sameday", "trace_bh"]
SEEDS = [42, 123, 456, 789, 2024, 11, 101, 777, 2025, 31337]


def fit_manifold(x):
    model = LedoitWolf(assume_centered=False).fit(x)
    return model.location_, model.precision_


def mw_score(x, mean, precision):
    delta = x - mean
    return np.sqrt(np.maximum(np.einsum(
        "ij,jk,ik->i", delta, precision, delta), 0.0))


def calibrate(reference, query):
    med = float(np.median(reference))
    scale = 1.4826 * float(np.median(np.abs(reference - med)))
    if not np.isfinite(scale) or scale < 1e-9:
        scale = float(np.std(reference))
    return (query - med) / max(scale, 1e-9)


def causal_contrast(score, windows, memory=10):
    history = []
    out = np.empty_like(score, dtype=float)
    for window in np.unique(windows):
        mask = windows == window
        baseline = float(np.median(history[-memory:])) if history else 0.0
        out[mask] = score[mask] - baseline
        history.append(float(np.median(score[mask])))
    return out


def safe_auc(y, score):
    if not 0 < int(y.sum()) < len(y):
        return float("nan")
    return float(roc_auc_score(y, score))


def checkpoint_for(dataset, seed, roots):
    for root in roots:
        path = root / "checkpoints" / f"{dataset}_aligned_s{seed}.pt"
        if path.exists():
            return path
    return None


def entity_structure(dataset, processed_root):
    base = processed_root / dataset
    train = torch.load(
        base / "train.pt", map_location="cpu", weights_only=False)
    valid = torch.load(
        base / "valid.pt", map_location="cpu", weights_only=False)
    test = load_test_samples(dataset, processed_root)
    events = read_events(base)
    fit_samples = list(train) + list(valid)
    fit_ids = {
        str(eid) for sample in fit_samples
        for chunk in sample["chunks"] for eid in chunk["event_ids"]
    }
    fit_events = events[
        events["event_id"].astype(str).isin(fit_ids)
    ].reset_index(drop=True)
    del events
    lengths = np.asarray([
        len(chunk["event_ids"])
        for sample in fit_samples for chunk in sample["chunks"]
    ], dtype=np.int64)
    n_fit_chunks = len(lengths)
    chunk_ids = np.repeat(np.arange(n_fit_chunks, dtype=np.int64), lengths)
    occurrence_ids = np.asarray([
        str(eid)
        for sample in fit_samples for chunk in sample["chunks"]
        for eid in chunk["event_ids"]
    ], dtype=object)
    indexer = pd.Index(
        fit_events["event_id"].astype(str)).get_indexer(occurrence_ids)
    valid_occurrence = indexer >= 0
    row_index = indexer[valid_occurrence]
    row_chunk = chunk_ids[valid_occurrence]
    metadata = fit_events["metadata"].to_numpy()
    fields = {
        "subject_uuid": metadata_values(metadata, "subject_uuid"),
        "object_uuid": metadata_values(metadata, "object_uuid"),
        "address": metadata_values(metadata, "address"),
    }
    candidates = []
    for field, values in fields.items():
        clean = nonempty_array(values)
        counts = pd.Series(values[clean]).astype(str).value_counts().head(30)
        candidates.extend((field, str(token), int(count))
                          for token, count in counts.items())
    candidates = [
        candidate for candidate in candidates
        if 10 <= candidate[2] < max(11, int(0.90 * n_fit_chunks))
    ]
    candidates.sort(key=lambda item: item[2], reverse=True)
    masks = {}
    eligible = []
    for field, token, _ in candidates:
        hits = fields[field][row_index] == token
        mask = np.bincount(
            row_chunk[hits], minlength=n_fit_chunks) > 0
        count = int(mask.sum())
        if 10 <= count < max(11, int(0.90 * n_fit_chunks)):
            key = f"{field}:{token}"
            masks[key] = mask
            eligible.append((key, count))
        if len(eligible) >= 10:
            break
    test_y = np.asarray([
        int(np.asarray(chunk.get("event_labels", [])).max() > 0)
        if chunk.get("event_labels") else 0
        for sample in test for chunk in sample["chunks"]
    ], dtype=int)
    del fit_events, metadata, fields, occurrence_ids, indexer
    return train, valid, test, masks, test_y, eligible


def audit_dataset(dataset, processed_root, checkpoint_roots, seeds,
                  top_entities=10, memory=10):
    train, valid, test, entity_masks, test_y, eligible = (
        entity_structure(dataset, processed_root))
    eligible = eligible[:top_entities]
    rows = []
    for seed in seeds:
        checkpoint = checkpoint_for(dataset, seed, checkpoint_roots)
        if checkpoint is None:
            continue
        state = torch.load(
            checkpoint, map_location="cpu", weights_only=False)
        from lf_dualview.trainer import build_model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model("proposed", state["cfg"]).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        train_x = collect_lf(model, train, device, batch_size=1)
        valid_x = collect_lf(model, valid, device, batch_size=1)
        test_x = collect_lf(model, test, device, batch_size=1)
        windows = np.repeat(
            np.arange(len(test)),
            [len(sample["chunks"]) for sample in test])
        result = {"dataset": dataset, "seed": seed, "entity": "none"}
        candidates = [("none", -1)] + eligible
        for entity_index, (entity, _) in enumerate(candidates):
            if entity == "none":
                train_mask = np.ones(len(train_x), dtype=bool)
                valid_mask = np.ones(len(valid_x), dtype=bool)
            else:
                split = len(train_x)
                train_mask = ~entity_masks[entity][:split]
                valid_mask = ~entity_masks[entity][split:]
            if (train_mask.sum() < max(32, train_x.shape[1] + 2)
                    or valid_mask.sum() < 8):
                continue
            mean, precision = fit_manifold(train_x[train_mask])
            valid_raw = mw_score(valid_x[valid_mask], mean, precision)
            test_raw = mw_score(test_x, mean, precision)
            direct = np.abs(calibrate(valid_raw, test_raw))
            causal = causal_contrast(direct, windows, memory=memory)
            fused = 0.5 * (direct + causal)
            entity_hash = (
                "none" if entity == "none"
                else f"heldout-{entity_index:03d}")
            rows.append({
                "dataset": dataset,
                "seed": seed,
                "heldout_entity": entity_hash,
                "fit_train_chunks": int(train_mask.sum()),
                "fit_valid_chunks": int(valid_mask.sum()),
                "test_chunks": int(len(test_y)),
                "test_positives": int(test_y.sum()),
                "auc_direct": safe_auc(test_y, direct),
                "auc_causal": safe_auc(test_y, causal),
                "auc_fused": safe_auc(test_y, fused),
            })
    return rows, eligible


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--processed-root", default="data/processed")
    ap.add_argument("--checkpoint-roots", nargs="+", default=[
        "outputs/experiments",
        str(output_root()),
    ])
    ap.add_argument("--top-entities", type=int, default=10)
    ap.add_argument("--out", default="outputs/experiments/audits/leave_one_entity_out")
    args = ap.parse_args()
    processed_root = Path(args.processed_root)
    checkpoint_roots = [Path(path) for path in args.checkpoint_roots]
    all_rows, manifest = [], {}
    for dataset in args.datasets:
        rows, entities = audit_dataset(
            dataset, processed_root, checkpoint_roots, args.seeds,
            top_entities=args.top_entities)
        all_rows.extend(rows)
        manifest[dataset] = {
            "heldout_entities_hashed": [
                {"entity_hash": f"entity-{i:03d}",
                 "fit_chunks": int(count)}
                for i, (_, count) in enumerate(entities, start=1)
            ],
            "completed_rows": len(rows),
        }
    out = Path(args.out)
    write_csv(out.with_name(out.name + ".csv"), all_rows)
    out.with_name(out.name + ".json").write_text(
        json.dumps({"manifest": manifest, "rows": all_rows}, indent=2) + "\n",
        encoding="utf-8")
    print(f"wrote {out.with_name(out.name + '.csv')} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
