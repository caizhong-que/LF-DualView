#!/usr/bin/env python3
"""Controlled, same-protocol reimplementations of three graph baselines.

The upstream repositories are available under ``baselines/`` but two depend on
DGL/faiss and hard-coded data layouts, and ContrastMatcher's delivered tree is
missing its training entrypoint.  This script ports the *specified learning
objective* onto the same chunk graphs and benign-only split used by the main
study:

  contrastmatcher: GraphCL-style augmentation contrastive learning
  protrap:         temporal/dependency-view contrastive learning
  provguard:       stronger multi-view feature/edge augmentation contrastive learning

All methods use k-nearest-neighbour distance to benign validation chunk
embeddings for scoring. This is a controlled mechanism comparison, not an
assertion that the upstream package results are reproduced.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lf_dualview.common import load_config
from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.models import GraphEncoder
from lf_dualview.trainer import move


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dependency_edge_ids(dataset):
    path = Path("data/processed") / dataset / "stats.json"
    if not path.exists():
        return set()
    rels = json.loads(path.read_text(encoding="utf-8")).get("relations", {})
    return {int(v) for k, v in rels.items() if str(k).startswith("dep_")}


def augment_batch(batch, method, dep_ids):
    graph = batch["graphs"].clone()
    edge_index = graph.edge_index
    edge_type = graph.edge_type
    n_edges = edge_index.size(1)
    if n_edges == 0:
        return graph
    if method in ("contrastmatcher", "provguard"):
        p = 0.15 if method == "contrastmatcher" else 0.25
        keep = torch.rand(n_edges, device=edge_index.device) > p
        graph.edge_index = edge_index[:, keep]
        graph.edge_type = edge_type[keep]
        if method == "provguard":
            mask = torch.rand(graph.x_token.numel(), device=graph.x_token.device) < 0.25
            graph.x_token = graph.x_token.clone()
            graph.x_token[mask] = 0
        return graph

    # Pro-Trap-style temporal/dependency views: keep all entity edges and
    # split only dependency edges into earlier and later subsets.
    is_dep = torch.zeros(n_edges, dtype=torch.bool, device=edge_type.device)
    for rel_id in dep_ids:
        is_dep |= edge_type == rel_id
    dep_pos = torch.nonzero(is_dep, as_tuple=False).view(-1)
    if dep_pos.numel() <= 1:
        return graph
    half = dep_pos.numel() // 2
    drop = dep_pos[:half] if random.random() < 0.5 else dep_pos[half:]
    keep = torch.ones(n_edges, dtype=torch.bool, device=edge_type.device)
    keep[drop] = False
    graph.edge_index = edge_index[:, keep]
    graph.edge_type = edge_type[keep]
    return graph


class GraphContrastiveBaseline(nn.Module):
    def __init__(self, cfg, hidden_dim=192):
        super().__init__()
        self.encoder = GraphEncoder(cfg)
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def encode(self, batch):
        return self.encoder(batch)

    def forward_one(self, batch):
        return self.projection(self.encode(batch))

    def forward_two(self, g1, g2):
        return self.forward_one(g1), self.forward_one(g2)


def info_nce(z1, z2, temperature=0.12, max_n=512):
    n = z1.size(0)
    if n < 2:
        return torch.tensor(0.0, device=z1.device)
    if n > max_n:
        idx = torch.randperm(n, device=z1.device)[:max_n]
        z1, z2 = z1[idx], z2[idx]
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / temperature
    target = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, target)
                  + F.cross_entropy(logits.t(), target))


@torch.no_grad()
def collect(model, samples, device, batch_size=1):
    ds = WindowDataset.__new__(WindowDataset)
    ds.samples = samples
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_windows, num_workers=0)
    out = []
    labels = []
    for batch in loader:
        batch = move(batch, device)
        out.append(model.encode(batch["graphs"]).float().cpu().numpy())
        for sample in batch.get("_samples", []):
            pass
    # collate does not retain samples; derive labels in original order.
    labels = [int(any(x > 0 for x in ch["event_labels"]))
              for sample in samples for ch in sample["chunks"]]
    x = np.concatenate(out, axis=0)
    y = np.asarray(labels, dtype=int)
    if len(x) != len(y):
        raise RuntimeError(f"embedding/label mismatch: {len(x)} != {len(y)}")
    return x, y


def faiss_knn_score(reference, query, k=10):
    """Mean exact-L2 distance to the k nearest benign reference chunks."""
    import faiss

    reference = np.ascontiguousarray(reference, dtype=np.float32)
    query = np.ascontiguousarray(query, dtype=np.float32)
    index = faiss.IndexFlatL2(reference.shape[1])
    index.add(reference)
    distances, _ = index.search(query, min(k, len(reference)))
    return distances.mean(axis=1)


def metric(y, score):
    base = float(y.mean())
    ap = float(average_precision_score(y, score))
    order = np.argsort(-score)
    yy = y[order]
    pos, neg = max(1, int(yy.sum())), max(1, int((yy == 0).sum()))
    tp = fp = best = 0
    for label in yy:
        tp += int(label == 1)
        fp += int(label == 0)
        if fp / neg <= 0.01:
            best = max(best, tp / pos)
    return {
        "n": int(y.size), "positives": int(y.sum()), "positive_rate": base,
        "auc_roc": float(roc_auc_score(y, score)), "auc_pr": ap,
        "lift": ap / base if base else float("nan"),
        "recall_at_1_fpr": float(best),
    }


def load_external_tests(dataset, processed_dir):
    root = Path(processed_dir)
    if dataset == "trace_bh":
        samples = []
        for name in ("trace_attack3", "trace_attack4"):
            samples.extend(torch.load(root / name / "samples.pt",
                                      map_location="cpu", weights_only=False))
        samples.sort(key=lambda w: float(w["start"]))
        return samples
    return torch.load(root / dataset / "test.pt", map_location="cpu",
                      weights_only=False)


def limit_training_samples(samples, max_chunks=64, max_windows=None, seed=42):
    """Bound graph activation memory without touching the test set."""
    rng = np.random.default_rng(seed)
    if max_windows is not None:
        samples = samples[:max(1, int(max_windows))]
    out = []
    for source in samples:
        sample = dict(source)
        chunks = list(source["chunks"])
        if len(chunks) > max_chunks:
            idx = np.sort(rng.choice(len(chunks), max_chunks, replace=False))
            chunks = [chunks[int(i)] for i in idx]
        sample["chunks"] = chunks
        sample["chunk_labels"] = [c.get("label", 0) for c in chunks]
        sample["chunk_edge_index"] = torch.empty((2, 0), dtype=torch.long)
        sample["chunk_edge_attr"] = torch.empty((0, 1), dtype=torch.float32)
        sample["dep_neg_weights"] = torch.zeros(
            (len(chunks), len(chunks)), dtype=torch.float32)
        out.append(sample)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True,
                    choices=["contrastmatcher", "protrap", "provguard"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-train-chunks", type=int, default=64)
    ap.add_argument("--max-train-windows", type=int, default=None)
    ap.add_argument("--max-eval-windows", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()
    set_seed(args.seed)

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = Path(cfg["data"]["processed_dir"]) / args.dataset
    train = torch.load(base / "train.pt", map_location="cpu", weights_only=False)
    train = limit_training_samples(
        train, max_chunks=args.max_train_chunks,
        max_windows=args.max_train_windows, seed=args.seed)
    valid = torch.load(base / "valid.pt", map_location="cpu", weights_only=False)
    test = load_external_tests(args.dataset, cfg["data"]["processed_dir"])
    if args.max_eval_windows is not None:
        valid = valid[:max(1, int(args.max_eval_windows))]
        test = test[:max(1, int(args.max_eval_windows))]

    model = GraphContrastiveBaseline(cfg, cfg["model"]["hidden_dim"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]),
                            weight_decay=float(cfg["training"]["weight_decay"]))
    train_ds = WindowDataset.__new__(WindowDataset)
    train_ds.samples = train
    loader = DataLoader(train_ds, batch_size=args.batch_size,
                        shuffle=True, collate_fn=collate_windows, num_workers=0)
    dep_ids = dependency_edge_ids(args.dataset)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            batch = move(batch, device)
            g1 = augment_batch(batch, args.method, dep_ids)
            g2 = augment_batch(batch, args.method, dep_ids)
            z1, z2 = model.forward_two(g1, g2)
            loss = info_nce(z1, z2,
                            float(cfg["model"].get("temperature", 0.12)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach())
            count += 1
        print(f"epoch {epoch:02d} loss={total/max(1,count):.4f}")

    model.eval()
    ref_x, _ = collect(model, valid, device, args.batch_size)
    test_x, y = collect(model, test, device, args.batch_size)
    mean, std = ref_x.mean(0), ref_x.std(0) + 1e-6
    ref_x = (ref_x - mean) / std
    test_x = (test_x - mean) / std
    score = faiss_knn_score(ref_x, test_x, k=10)
    result = {"dataset": args.dataset, "method": args.method,
              "seed": args.seed, "epochs": args.epochs,
              "controlled_reimplementation": True,
              "adaptation": f"{args.method}-style contrastive objective on "
                            "LF-DualView dependency-preserving chunk graphs",
              "score_type": "mean exact-L2 distance to 10 benign kNN",
              "max_train_chunks": args.max_train_chunks,
              "train_windows": len(train),
              "train_chunks": sum(len(w["chunks"]) for w in train),
              "valid_chunks": sum(len(w["chunks"]) for w in valid),
              "test_chunks": sum(len(w["chunks"]) for w in test),
              **metric(y, score)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(str(out).replace(".json", "_scores.npz"),
                        y=y.astype(np.int8), score=score.astype(np.float32))
    ckpt = Path(args.ckpt or str(out).replace(".json", "_model.pt"))
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg,
                "method": args.method, "seed": args.seed}, ckpt)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
