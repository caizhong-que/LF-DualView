#!/usr/bin/env python3
"""Audit exact entity-identifier reuse and entity-disjoint test performance."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from lf_dualview.paths import output_root

SCORE_KEY = "direct_causal_mean__s"
DATASETS = ["cadets", "theia_sameday", "trace_bh"]
SEEDS = [42, 123, 456, 789, 2024, 11, 101, 777, 2025, 31337]


def nonempty(value):
    if value is None:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    text = str(value).strip()
    return text not in {"", "None", "nan", "object:None", "unknown_process"}


def event_entities(row):
    md = row.metadata if isinstance(row.metadata, dict) else {}
    out = set()
    for prefix, value in (
        ("subj-uuid", md.get("subject_uuid")),
        ("obj-uuid", md.get("object_uuid")),
        ("addr", md.get("address")),
    ):
        if nonempty(value):
            out.add(f"{prefix}:{value}")
    return out


def event_descriptors(row):
    md = row.metadata if isinstance(row.metadata, dict) else {}
    out = set()
    for prefix, value in (
        ("subj-str", row.subject),
        ("obj-str", row.object),
        ("host", row.host),
        ("path", md.get("process_path")),
    ):
        if nonempty(value):
            out.add(f"{prefix}:{value}")
    return out


def load_test_samples(dataset, processed_root):
    root = processed_root / dataset
    if dataset == "trace_bh":
        samples = []
        for name in ("trace_attack3", "trace_attack4"):
            samples.extend(torch.load(
                processed_root / name / "samples.pt",
                map_location="cpu", weights_only=False))
        samples.sort(key=lambda sample: float(sample["start"]))
        return samples
    return torch.load(root / "test.pt", map_location="cpu", weights_only=False)


def read_events(root):
    columns = ["event_id", "subject", "object", "host", "metadata"]
    return pd.read_parquet(root / "events.parquet", columns=columns)


def entity_sets_for_samples(samples, events, wanted_ids=None,
                            return_descriptors=False):
    if wanted_ids is not None:
        events = events[events["event_id"].isin(wanted_ids)]
    by_id = events.set_index("event_id", drop=False)
    chunk_sets = []
    descriptor_sets = []
    chunk_labels = []
    missing_events = 0
    for sample in samples:
        for chunk in sample["chunks"]:
            ids = [str(eid) for eid in chunk["event_ids"]]
            present = by_id.reindex(ids).dropna(subset=["event_id"])
            missing_events += len(ids) - len(present)
            entities = set()
            descriptors = set()
            for row in present.itertuples(index=False):
                entities.update(event_entities(row))
                descriptors.update(event_descriptors(row))
            chunk_sets.append(entities)
            descriptor_sets.append(descriptors)
            labels = np.asarray(
                chunk.get("event_labels", []), dtype=np.float32)
            chunk_labels.append(int(labels.size and labels.max() > 0))
    labels = np.asarray(chunk_labels, dtype=int)
    if return_descriptors:
        return chunk_sets, descriptor_sets, labels, missing_events
    return chunk_sets, labels, missing_events


def score_candidates(dataset, seed, roots):
    for root in roots:
        path = root / "scores" / f"{dataset}_aligned_s{seed}_scores.npz"
        if path.exists():
            with np.load(path) as store:
                if SCORE_KEY in store:
                    return path, store[SCORE_KEY].astype(float)
                if ("joint_manifold_two_sided__s" in store
                        and "joint_manifold_two_sided_causal__s" in store):
                    score = 0.5 * (
                        store["joint_manifold_two_sided__s"].astype(float)
                        + store[
                            "joint_manifold_two_sided_causal__s"
                        ].astype(float))
                    return path, score
    return None, None


def safe_auc(y, score):
    if not 0 < int(y.sum()) < len(y):
        return float("nan")
    return float(roc_auc_score(y, score))


def metadata_values(metadata, key):
    return np.fromiter(
        (m.get(key) if isinstance(m, dict) else None
         for m in metadata),
        dtype=object,
        count=len(metadata),
    )


def nonempty_array(values):
    return np.asarray([
        nonempty(value) for value in values
    ], dtype=bool)


def unique_values(values, mask=None):
    if mask is not None:
        values = values[mask]
    return {
        str(value) for value in values
        if nonempty(value)
    }


def compute_dataset_structure(dataset, processed_root):
    train = torch.load(
        processed_root / dataset / "train.pt",
        map_location="cpu", weights_only=False)
    valid = torch.load(
        processed_root / dataset / "valid.pt",
        map_location="cpu", weights_only=False)
    test = load_test_samples(dataset, processed_root)
    fit_samples = list(train) + list(valid)
    fit_window_count = len(fit_samples)
    fit_chunk_count = sum(
        len(sample["chunks"]) for sample in fit_samples)

    base_events = read_events(processed_root / dataset).reset_index(drop=True)
    fit_ids = {
        str(eid) for sample in fit_samples
        for chunk in sample["chunks"] for eid in chunk["event_ids"]
    }
    fit_mask = base_events["event_id"].astype(str).isin(fit_ids).to_numpy()
    fit_events = base_events.loc[fit_mask]
    fit_event_count = int(len(fit_events))
    fit_meta = fit_events["metadata"].to_numpy()
    fit_subject_uuid = metadata_values(fit_meta, "subject_uuid")
    fit_object_uuid = metadata_values(fit_meta, "object_uuid")
    fit_address = metadata_values(fit_meta, "address")
    fit_subject = fit_events["subject"].to_numpy()
    fit_object = fit_events["object"].to_numpy()
    fit_host = fit_events["host"].to_numpy()
    fit_process_path = metadata_values(fit_meta, "process_path")
    fit_strong = {
        "subject_uuid": unique_values(fit_subject_uuid),
        "object_uuid": unique_values(fit_object_uuid),
        "address": unique_values(fit_address),
    }
    fit_descriptors = {
        "subject": unique_values(fit_subject),
        "object": unique_values(fit_object),
        "host": unique_values(fit_host),
        "process_path": unique_values(fit_process_path),
    }
    del (train, valid, fit_samples, fit_events, fit_meta,
         fit_subject_uuid, fit_object_uuid, fit_address, fit_subject,
         fit_object, fit_host, fit_process_path)

    test_ids = {
        str(eid) for sample in test
        for chunk in sample["chunks"] for eid in chunk["event_ids"]
    }
    base_test_mask = base_events["event_id"].astype(str).isin(test_ids)
    if dataset == "trace_bh":
        test_frames = [base_events.loc[base_test_mask]]
        missing_extra = set(test_ids) - set(base_events["event_id"].astype(str))
        if missing_extra:
            for name in ("trace_attack3", "trace_attack4"):
                frame = read_events(processed_root / name)
                frame = frame[frame["event_id"].astype(str).isin(missing_extra)]
                test_frames.append(frame)
        test_events = pd.concat(test_frames, ignore_index=True).drop_duplicates(
            "event_id")
    else:
        test_events = base_events.loc[base_test_mask].copy()
    del base_events, base_test_mask
    if dataset == "trace_bh":
        del test_frames
    test_events = test_events.reset_index(drop=True)
    n_chunks = sum(len(sample["chunks"]) for sample in test)
    lengths = np.asarray([
        len(chunk["event_ids"])
        for sample in test for chunk in sample["chunks"]
    ], dtype=np.int64)
    chunk_ids = np.repeat(np.arange(n_chunks, dtype=np.int64), lengths)
    all_ids = np.asarray([
        str(eid)
        for sample in test for chunk in sample["chunks"]
        for eid in chunk["event_ids"]
    ], dtype=object)
    indexer = pd.Index(
        test_events["event_id"].astype(str)).get_indexer(all_ids)
    valid = indexer >= 0
    row = indexer[valid]
    chunk_valid = chunk_ids[valid]
    test_meta = test_events["metadata"].to_numpy()
    test_subject_uuid = metadata_values(test_meta, "subject_uuid")
    test_object_uuid = metadata_values(test_meta, "object_uuid")
    test_address = metadata_values(test_meta, "address")
    test_subject = test_events["subject"].to_numpy()
    test_object = test_events["object"].to_numpy()
    test_host = test_events["host"].to_numpy()
    test_process_path = metadata_values(test_meta, "process_path")

    def membership_hits(values, reference):
        series = pd.Series(values).astype(str)
        return series.isin(reference).to_numpy()

    strong_hits = np.zeros(len(test_events), dtype=bool)
    for values, reference in (
            (test_subject_uuid, fit_strong["subject_uuid"]),
            (test_object_uuid, fit_strong["object_uuid"]),
            (test_address, fit_strong["address"])):
        strong_hits |= membership_hits(values, reference)
    descriptor_hits = np.zeros(len(test_events), dtype=bool)
    for values, reference in (
            (test_subject, fit_descriptors["subject"]),
            (test_object, fit_descriptors["object"]),
            (test_host, fit_descriptors["host"]),
            (test_process_path, fit_descriptors["process_path"])):
        descriptor_hits |= membership_hits(values, reference)
    test_strong_hits = strong_hits[row]
    test_descriptor_hits = descriptor_hits[row]
    overlaps = np.bincount(
        chunk_valid[test_strong_hits], minlength=n_chunks)
    disjoint = overlaps == 0
    descriptor_overlap_chunks = np.bincount(
        chunk_valid[test_descriptor_hits], minlength=n_chunks) > 0
    labels = np.asarray([
        int(np.asarray(chunk.get("event_labels", [])).max() > 0)
        if chunk.get("event_labels") else 0
        for sample in test for chunk in sample["chunks"]
    ], dtype=int)
    test_strong = {
        "subject_uuid": unique_values(test_subject_uuid),
        "object_uuid": unique_values(test_object_uuid),
        "address": unique_values(test_address),
    }
    test_descriptors = {
        "subject": unique_values(test_subject),
        "object": unique_values(test_object),
        "host": unique_values(test_host),
        "process_path": unique_values(test_process_path),
    }
    fit_entity_count = sum(len(values) for values in fit_strong.values())
    test_entity_count = sum(len(values) for values in test_strong.values())
    strong_intersection = sum(
        len(fit_strong[key] & test_strong[key]) for key in fit_strong)
    descriptor_intersection = sum(len(
        fit_descriptors[key] & test_descriptors[key])
        for key in fit_descriptors)
    ranked_entities = sorted(
        ((key, len(values)) for key, values in fit_strong.items()),
        key=lambda item: item[1], reverse=True)
    return {
        "labels": labels,
        "disjoint": disjoint,
        "overlaps": overlaps,
        "dataset": dataset,
        "fit": {
            "windows": fit_window_count,
            "chunks": fit_chunk_count,
            "events": fit_event_count,
            "unique_entities": int(fit_entity_count),
            "missing_event_rows": 0,
        },
        "test": {
            "windows": len(test),
            "chunks": int(n_chunks),
            "events": int(sum(
                len(chunk["event_ids"]) for sample in test
                for chunk in sample["chunks"])),
            "unique_entities": int(test_entity_count),
            "missing_event_rows": int((~valid).sum()),
        },
        "exact_identifier_overlap": {
            "fit_test_entity_intersection": int(strong_intersection),
            "fit_entity_fraction_seen_in_test": (
                strong_intersection / max(1, fit_entity_count)),
            "test_entity_fraction_seen_in_fit": (
                strong_intersection / max(1, test_entity_count)),
            "test_chunks_with_any_fit_entity": int((~disjoint).sum()),
            "test_chunk_overlap_rate": float((~disjoint).mean()),
            "fit_test_descriptor_intersection": int(
                descriptor_intersection),
            "test_chunks_with_any_fit_descriptor": int(
                descriptor_overlap_chunks.sum()),
            "test_chunk_descriptor_overlap_rate": float(
                descriptor_overlap_chunks.mean()),
        },
        "top_fit_entities": [
            {"entity_hash": f"entity-{i:03d}",
             "fit_unique_identifiers": int(count)}
            for i, (_, count) in enumerate(ranked_entities[:20], start=1)
        ],
    }


def audit_dataset(dataset, processed_root, score_roots, seeds,
                  cache_path=None):
    if cache_path is not None and Path(cache_path).exists():
        cached = torch.load(
            cache_path, map_location="cpu", weights_only=False)
    else:
        cached = compute_dataset_structure(dataset, processed_root)
        if cache_path is not None:
            cache_path = Path(cache_path)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cached, cache_path)
    labels = np.asarray(cached["labels"], dtype=int)
    disjoint = np.asarray(cached["disjoint"], dtype=bool)
    overlaps = np.asarray(cached["overlaps"], dtype=int)
    run_rows = []
    for seed in seeds:
        path, score = score_candidates(dataset, seed, score_roots)
        if score is None or len(score) != len(labels):
            continue
        run_rows.append({
            "dataset": dataset,
            "seed": seed,
            "source": str(path),
            "chunks": int(len(labels)),
            "positives": int(labels.sum()),
            "all_auc_roc": safe_auc(labels, score),
            "entity_disjoint_chunks": int(disjoint.sum()),
            "entity_disjoint_positives": int(labels[disjoint].sum()),
            "entity_disjoint_fraction": float(disjoint.mean()),
            "entity_disjoint_auc_roc": safe_auc(
                labels[disjoint], score[disjoint]),
            "entity_overlap_chunks": int((~disjoint).sum()),
            "entity_overlap_fraction": float((~disjoint).mean()),
            "mean_overlap_identifier_events_per_chunk": float(overlaps.mean()),
            "max_overlap_identifier_events_per_chunk": int(overlaps.max()),
        })
    result = {key: value for key, value in cached.items()
              if key not in {"labels", "disjoint", "overlaps"}}
    result["runs"] = run_rows
    return result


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
    ap.add_argument("--score-roots", nargs="+", default=[
        "outputs/experiments",
        str(output_root()),
    ])
    ap.add_argument("--out", default="outputs/experiments/audits/entity_audit")
    ap.add_argument("--cache-root", default="outputs/experiments/audits")
    args = ap.parse_args()
    processed_root = Path(args.processed_root)
    score_roots = [Path(path) for path in args.score_roots]
    results = {}
    rows = []
    for dataset in args.datasets:
        result = audit_dataset(
            dataset, processed_root, score_roots, args.seeds,
            cache_path=Path(args.cache_root) /
            f"entity_structure_{dataset}.pt")
        results[dataset] = result
        rows.extend(result["runs"])
    out = Path(args.out)
    out.with_name(out.name + ".json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_csv(out.with_name(out.name + "_runs.csv"), rows)
    print(f"wrote {out}.json ({len(rows)} seed runs)")


if __name__ == "__main__":
    main()
