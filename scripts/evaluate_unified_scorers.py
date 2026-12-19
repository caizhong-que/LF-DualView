#!/usr/bin/env python3
"""Apply identical kNN and shrunk-Mahalanobis readouts to every representation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from lf_dualview.paths import output_root

METHODS = ["lf", "contrastmatcher", "protrap", "provguard"]
DATASETS = ["cadets", "theia_sameday", "trace_bh"]
SEEDS = [42, 123, 456, 789, 2024, 11, 101, 777, 2025, 31337]


def robust_location_scale(x):
    med = float(np.median(x))
    scale = 1.4826 * float(np.median(np.abs(x - med)))
    if not np.isfinite(scale) or scale < 1e-9:
        scale = float(np.std(x))
    return med, max(scale, 1e-9)


def calibrate(reference, query):
    med, scale = robust_location_scale(reference)
    return (query - med) / scale


def causal_contrast(score, windows, memory=10):
    order = np.unique(windows)
    history = []
    out = np.empty_like(score, dtype=float)
    for window in order:
        baseline = float(np.median(history[-memory:])) if history else 0.0
        mask = windows == window
        out[mask] = score[mask] - baseline
        history.append(float(np.median(score[mask])))
    return out


def recall_at_fpr(y, score, target):
    order = np.argsort(-np.asarray(score))
    yy = np.asarray(y)[order]
    pos = max(1, int(yy.sum()))
    neg = max(1, int((yy == 0).sum()))
    tp = fp = best = 0
    for label in yy:
        tp += int(label == 1)
        fp += int(label == 0)
        if fp / neg <= target:
            best = max(best, tp / pos)
    return float(best)


def within_window_auc(y, score, windows):
    keep = []
    for window in np.unique(windows):
        idx = np.flatnonzero(windows == window)
        if 0 < int(y[idx].sum()) < len(idx):
            keep.extend(idx.tolist())
    if not keep:
        return float("nan")
    idx = np.asarray(keep, dtype=int)
    residual = np.zeros(len(idx), dtype=float)
    for window in np.unique(windows[idx]):
        local = np.flatnonzero(windows[idx] == window)
        residual[local] = score[idx][local] - np.median(score[idx][local])
    return float(roc_auc_score(y[idx], residual))


def metrics(y, score, windows):
    base = float(y.mean())
    ap = float(average_precision_score(y, score))
    return {
        "chunks": int(len(y)),
        "positives": int(y.sum()),
        "positive_rate": base,
        "auc_roc": float(roc_auc_score(y, score)),
        "auc_pr": ap,
        "lift": ap / max(base, 1e-12),
        "r_at_1pct_fpr": recall_at_fpr(y, score, 0.01),
        "within_window_auc": within_window_auc(y, score, windows),
    }


def eval_embedding(path, k=10, memory=10):
    with np.load(path) as z:
        train_x = z["train_x"].astype(np.float64)
        valid_x = z["valid_x"].astype(np.float64)
        test_x = z["test_x"].astype(np.float64)
        y = z["test_y"].astype(int)
        windows = z["test_window_index"].astype(int)
    scaler = StandardScaler().fit(train_x)
    train_x = scaler.transform(train_x)
    valid_x = scaler.transform(valid_x)
    test_x = scaler.transform(test_x)

    n_neighbors = min(int(k), len(train_x))
    knn = NearestNeighbors(
        n_neighbors=n_neighbors, metric="euclidean",
        algorithm="brute", n_jobs=-1).fit(train_x)
    knn_valid = knn.kneighbors(valid_x, return_distance=True)[0].mean(1)
    knn_test = knn.kneighbors(test_x, return_distance=True)[0].mean(1)

    covariance = LedoitWolf(assume_centered=False).fit(train_x)
    mean = covariance.location_
    precision = covariance.precision_
    valid_delta = valid_x - mean
    test_delta = test_x - mean
    mw_valid = np.sqrt(np.maximum(np.einsum(
        "ij,jk,ik->i", valid_delta, precision, valid_delta), 0.0))
    mw_test = np.sqrt(np.maximum(np.einsum(
        "ij,jk,ik->i", test_delta, precision, test_delta), 0.0))

    rows = []
    for name, valid_score, test_score in (
            ("knn", knn_valid, knn_test),
            ("mahalanobis", mw_valid, mw_test)):
        direct = np.abs(calibrate(valid_score, test_score))
        causal = causal_contrast(direct, windows, memory=memory)
        fused = 0.5 * (direct + causal)
        for variant, score in (
                ("direct", direct), ("causal", causal), ("fused", fused)):
            rows.append({
                "scorer": name,
                "variant": variant,
                **metrics(y, score, windows),
            })
    return rows, float(covariance.shrinkage_), n_neighbors


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding-root", default=(
        str(output_root() / "embeddings")))
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--memory", type=int, default=10)
    ap.add_argument("--out", default="outputs/experiments/audits/unified_scorers")
    args = ap.parse_args()
    root = Path(args.embedding_root)
    all_rows, runs = [], []
    for method in args.methods:
        for dataset in args.datasets:
            for seed in args.seeds:
                path = root / method / f"{dataset}_s{seed}.npz"
                if not path.exists():
                    continue
                metrics_rows, shrinkage, used_k = eval_embedding(
                    path, k=args.k, memory=args.memory)
                for row in metrics_rows:
                    item = {
                        "method": method,
                        "dataset": dataset,
                        "seed": seed,
                        "k": used_k,
                        "memory_windows": args.memory,
                        "ledoit_wolf_shrinkage": shrinkage,
                        **row,
                    }
                    runs.append(item)
    for method in args.methods:
        for dataset in args.datasets:
            for scorer in ("knn", "mahalanobis"):
                for variant in ("direct", "causal", "fused"):
                    selected = [
                        row for row in runs
                        if (row["method"], row["dataset"], row["scorer"],
                            row["variant"]) ==
                        (method, dataset, scorer, variant)]
                    if not selected:
                        continue
                    summary = {
                        "method": method,
                        "dataset": dataset,
                        "scorer": scorer,
                        "variant": variant,
                        "seeds": len(selected),
                    }
                    for key in (
                            "auc_roc", "auc_pr", "lift", "r_at_1pct_fpr",
                            "within_window_auc"):
                        values = np.asarray(
                            [row[key] for row in selected], dtype=float)
                        values = values[np.isfinite(values)]
                        summary[f"{key}_mean"] = (
                            float(values.mean()) if values.size else float("nan"))
                        summary[f"{key}_std"] = (
                            float(values.std(ddof=1))
                            if values.size > 1 else 0.0)
                    all_rows.append(summary)
    out = Path(args.out)
    write_csv(out.with_name(out.name + "_runs.csv"), runs)
    write_csv(out.with_name(out.name + "_summary.csv"), all_rows)
    out.with_name(out.name + ".json").write_text(
        json.dumps({"runs": runs, "summary": all_rows}, indent=2) + "\n",
        encoding="utf-8")
    print(f"wrote {out.with_name(out.name + '_summary.csv')} "
          f"({len(runs)} seed-level rows)")


if __name__ == "__main__":
    main()
