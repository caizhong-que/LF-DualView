#!/usr/bin/env python3
"""Select auditable true-positive and false-positive cases from saved scores."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lf_dualview.paths import output_root

SCORE_KEY = "direct_causal_mean__s"
DATASETS = ["cadets", "theia_sameday", "trace_bh"]


def test_samples(dataset, processed_root):
    if dataset == "trace_bh":
        samples = []
        for name in ("trace_attack3", "trace_attack4"):
            samples.extend(torch.load(
                processed_root / name / "samples.pt",
                map_location="cpu", weights_only=False))
        samples.sort(key=lambda sample: float(sample["start"]))
        return samples
    return torch.load(
        processed_root / dataset / "test.pt",
        map_location="cpu", weights_only=False)


def score_path(dataset, seed, roots):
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


def event_rows(dataset, processed_root, ids):
    ids = set(str(eid) for eid in ids)
    frames = []
    roots = [processed_root / dataset]
    if dataset == "trace_bh":
        roots.extend([
            processed_root / "trace_attack3",
            processed_root / "trace_attack4",
        ])
    remaining = set(ids)
    for root in roots:
        path = root / "events.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(
            path, columns=[
                "event_id", "timestamp", "host", "subject", "subject_type",
                "object", "object_type", "action", "event_type", "metadata",
                "label", "attack_id",
            ],
            filters=[("event_id", "in", list(remaining))],
        )
        if len(frame):
            frames.append(frame)
            remaining -= set(frame["event_id"].astype(str))
        if not remaining:
            break
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def hash_id(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:12]


def case_payload(dataset, processed_root, sample, score, rank, outcome):
    chunks = sample["chunks"]
    chunk_index = int(rank)
    chunk = chunks[chunk_index]
    ids = [str(eid) for eid in chunk["event_ids"]]
    events = event_rows(dataset, processed_root, ids)
    labels = np.asarray(chunk.get("event_labels", []), dtype=int)
    relations = {}
    stats_path = processed_root / dataset / "stats.json"
    if stats_path.exists():
        relations = json.loads(stats_path.read_text(encoding="utf-8")).get(
            "relations", {})
    rel_names = {int(value): key for key, value in relations.items()}
    graph = chunk["graph"]
    edge_types = Counter(
        rel_names.get(int(value), f"rel-{int(value)}")
        for value in graph.edge_type.cpu().numpy())
    event_types = Counter(
        str(value) for value in events.get("event_type", pd.Series(dtype=str)))
    evidence = []
    for row in events.head(12).itertuples(index=False):
        md = row.metadata if isinstance(row.metadata, dict) else {}
        flags = []
        if md.get("attack_evidence") is not None and len(md.get("attack_evidence")) > 0:
            flags.append("official-evidence-linked")
        if "PROT_EXEC" in str(md.get("prot", "")).upper():
            flags.append("executable-memory")
        if md.get("address"):
            flags.append("network")
        if "/tmp" in str(row.object):
            flags.append("temporary-path")
        evidence.append({
            "event_id": hash_id(row.event_id),
            "event_type": str(row.event_type),
            "action": str(row.action),
            "subject_type": str(row.subject_type),
            "object_type": str(row.object_type),
            "evidence_flags": flags,
            "annotated_event": bool(int(row.label)),
        })
    return {
        "outcome": outcome,
        "dataset": dataset,
        "window_id": sample.get("window_id"),
        "window_start": float(sample["start"]),
        "window_positive": bool(sample.get("label", 0)),
        "chunk_index": chunk_index,
        "chunk_score": float(score),
        "chunk_size": len(ids),
        "annotated_events": int(labels.sum()),
        "chunk_purity": float(labels.mean()) if labels.size else 0.0,
        "graph_nodes": int(graph.num_nodes),
        "graph_edges": int(graph.edge_index.size(1)),
        "dependency_relation_counts": dict(edge_types.most_common()),
        "event_type_counts": dict(event_types.most_common(8)),
        "audit_events": evidence,
        "manual_review_status": (
            "candidate selected automatically; researcher confirmation required"),
    }


def analyze_dataset(dataset, processed_root, roots, seed):
    path, scores = score_path(dataset, seed, roots)
    if scores is None:
        return None
    samples = test_samples(dataset, processed_root)
    chunk_refs = [
        (wi, ci, chunk)
        for wi, sample in enumerate(samples)
        for ci, chunk in enumerate(sample["chunks"])
    ]
    if len(chunk_refs) != len(scores):
        raise RuntimeError(
            f"{dataset}: {len(chunk_refs)} chunks but {len(scores)} scores")
    labels = np.asarray([
        int(np.asarray(chunk.get("event_labels", [])).max() > 0)
        if len(chunk.get("event_labels", [])) else 0
        for _, _, chunk in chunk_refs
    ], dtype=int)
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    top_positive = positives[np.argmax(scores[positives])]
    top_false_positive = negatives[np.argmax(scores[negatives])]
    missed_positive = positives[np.argmin(scores[positives])]

    def build(index, outcome):
        wi, ci, _ = chunk_refs[index]
        return case_payload(
            dataset, processed_root, samples[wi], scores[index], ci, outcome)

    return {
        "dataset": dataset,
        "seed": seed,
        "score_source": str(path),
        "true_positive": build(top_positive, "highest-scored true positive"),
        "false_positive": build(
            top_false_positive, "highest-scored benign chunk"),
        "false_negative": build(
            missed_positive, "lowest-scored positive chunk"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--processed-root", default="data/processed")
    ap.add_argument("--score-roots", nargs="+", default=[
        "outputs/experiments",
        str(output_root()),
    ])
    ap.add_argument("--out", default="outputs/experiments/audits/case_analysis.json")
    args = ap.parse_args()
    processed_root = Path(args.processed_root)
    roots = [Path(path) for path in args.score_roots]
    result = {}
    for dataset in args.datasets:
        payload = analyze_dataset(
            dataset, processed_root, roots, args.seed)
        if payload:
            result[dataset] = payload
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Case Audit",
        "",
        "Cases are selected from saved seed-42 scores. Event identifiers are "
        "hashed. Automatic evidence flags are audit aids and require "
        "researcher confirmation before being treated as a verified narrative.",
        "",
    ]
    for dataset, entry in result.items():
        lines.extend([f"## {dataset}", ""])
        for key in ("true_positive", "false_positive", "false_negative"):
            case = entry[key]
            lines.append(
                f"- {key}: window `{case['window_id']}`, chunk "
                f"{case['chunk_index']}, score {case['chunk_score']:.4f}, "
                f"size {case['chunk_size']}, purity "
                f"{case['chunk_purity']:.3f}, graph "
                f"{case['graph_nodes']} nodes/{case['graph_edges']} edges.")
        lines.append("")
    out.with_suffix(".md").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"wrote {out} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
