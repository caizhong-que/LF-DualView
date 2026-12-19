#!/usr/bin/env python3
"""Label-free dual-view anomaly scoring against a benign normal manifold.

The detector is fitted in three stages, none of which uses an attack label:

1. Align a graph encoder and a text encoder on the *same* dependency-preserving
   chunk with a symmetric contrastive objective (training split only).
2. Fit a robust normal manifold to graph and text embeddings on the benign
   training split.  The manifold is represented by a regularised covariance,
   so the score reacts to both magnitude and direction of a distribution shift.
3. Calibrate every component on the benign validation split and combine the
   robust z-scores.  A causal trailing-window contrast removes slow drift and
   never uses a future value.

Attack labels are loaded only after all scores have been produced, solely for
reporting metrics.  Thus the method operates in the realistic setting where a
single capture contains no labelled attack in its training period.

    python scripts/label_free_manifold.py \
        --dataset cadets \
        --ckpt outputs/labelfree/checkpoints/cadets_full_trained_s42.pt \
        --out outputs/labelfree/cadets/s42.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.metrics import binary_metrics, best_f1_threshold
from lf_dualview.trainer import build_model, move


def robust_location_scale(x):
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-9:
        scale = float(np.std(x))
    return med, max(scale, 1e-9)


def robust_z(x, med, scale):
    return (np.asarray(x, dtype=np.float64) - med) / scale


def metafeatures(samples):
    starts, windows, purity, sizes = [], [], [], []
    for wi, sample in enumerate(samples):
        for chunk in sample["chunks"]:
            labels = np.asarray(chunk.get("event_labels", []), dtype=np.float32)
            starts.append(float(sample["start"]))
            windows.append(wi)
            sizes.append(int(len(labels)))
            purity.append(float(labels.mean()) if labels.size else 0.0)
    return (np.asarray(starts, dtype=np.float64),
            np.asarray(windows, dtype=np.int64),
            np.asarray(purity, dtype=np.float64),
            np.asarray(sizes, dtype=np.int64))


@torch.no_grad()
def collect_embeddings(model, samples, device, batch_size):
    dataset = WindowDataset.__new__(WindowDataset)
    dataset.samples = samples
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_windows, num_workers=0)
    graphs, texts, projections = [], [], ([], [])
    pg_chunks, pt_chunks = projections
    for batch in loader:
        batch = move(batch, device)
        hg = model.graph(batch["graphs"]).float()
        ht = model.text(batch["text_emb"], batch["chunk_to_window"],
                        batch["num_windows"]).float()
        if not getattr(model, "use_graph", True):
            hg = torch.zeros_like(hg)
        if not getattr(model, "use_text", True):
            ht = torch.zeros_like(ht)
        pg_chunks.append(model.pg(hg).float().cpu())
        pt_chunks.append(model.pt(ht).float().cpu())
        graphs.append(hg.cpu())
        texts.append(ht.cpu())
    return (torch.cat(graphs).numpy(), torch.cat(texts).numpy(),
            torch.cat(pg_chunks).numpy(), torch.cat(pt_chunks).numpy())


def fit_manifold(x):
    model = LedoitWolf(assume_centered=False).fit(x)
    return {"mean": model.location_.astype(np.float32),
            "precision": model.precision_.astype(np.float32),
            "shrinkage": float(model.shrinkage_)}


def mahalanobis(x, manifold):
    d = x - manifold["mean"]
    # sum((d @ P) * d) avoids materialising the full covariance inverse.
    return np.sqrt(np.maximum(
        np.einsum("ij,jk,ik->i", d, manifold["precision"], d), 0.0))


def tail_surprise(values, reference):
    """Empirical one-sided tail surprise using benign reference values only."""
    ref = np.sort(np.asarray(reference, dtype=np.float64))
    v = np.asarray(values, dtype=np.float64)
    # Searchsorted gives an upper-tail empirical p-value.  Clipping avoids an
    # infinite value when a test point exceeds every calibration point.
    exceed = ref.size - np.searchsorted(ref, v, side="right") + 1.0
    p = exceed / (ref.size + 1.0)
    return -np.log(np.clip(p, 1.0 / (ref.size + 1.0), 1.0))


def causal_window_contrast(scores, windows, memory=10):
    """Subtract the median score of previous windows, without future leakage."""
    order = np.unique(windows)
    by_window = {int(w): float(np.median(scores[windows == w])) for w in order}
    history = []
    out = np.empty_like(scores, dtype=np.float64)
    for w in order:
        baseline = float(np.median(history[-memory:])) if history else 0.0
        mask = windows == w
        out[mask] = scores[mask] - baseline
        history.append(by_window[int(w)])
    return out


def report(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    threshold, _ = best_f1_threshold(y, score)
    metrics = binary_metrics(y, score, threshold)
    base = float(y.mean()) if y.size else float("nan")
    metrics["n"] = int(y.size)
    metrics["positives"] = int(y.sum())
    metrics["positive_rate"] = base
    metrics["lift"] = (float(average_precision_score(y, score)) / base
                       if 0.0 < base < 1.0 else float("nan"))
    return metrics


def bootstrap_auc_ci(y, score, n_boot=1000, seed=42):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if not 0 < y.sum() < y.size:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, y.size, y.size)
        if 0 < y[idx].sum() < y[idx].size:
            vals.append(roc_auc_score(y[idx], score[idx]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--test-processed-dir", default=None,
                    help="optional separate root for --test-datasets")
    ap.add_argument("--test-datasets", nargs="+", default=None,
                    help="optional disjoint test datasets; all samples.pt are "
                         "concatenated after fitting on the main dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--memory", type=int, default=10,
                    help="number of previous windows for causal contrast")
    ap.add_argument("--include-baselines", action="store_true",
                    help="also fit label-free PCA, kNN and IsolationForest controls")
    ap.add_argument("--baseline-max-fit", type=int, default=20000)
    ap.add_argument(
        "--exclude-train-positives", action="store_true",
        help="oracle sensitivity: remove labelled positive training chunks "
             "from normal-state fitting only")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    model = build_model("proposed", cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    processed_root = Path(args.processed_dir)
    test_root = Path(args.test_processed_dir or args.processed_dir)
    root = processed_root / args.dataset
    splits = {}
    features = {}
    for split in ("train", "valid"):
        path = root / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        samples = torch.load(path, map_location="cpu", weights_only=False)
        splits[split] = samples
        features[split] = collect_embeddings(model, samples, device, args.batch_size)
        print(f"  {split}: {len(samples)} windows / "
              f"{len(features[split][0])} chunks")
    if args.test_datasets:
        test_samples = []
        for test_ds in args.test_datasets:
            p = test_root / test_ds / "samples.pt"
            if not p.exists():
                raise FileNotFoundError(p)
            part = torch.load(p, map_location="cpu", weights_only=False)
            test_samples.extend(part)
            print(f"  test part {test_ds}: {len(part)} windows")
        # Keep chronological order across independently processed segments.
        test_samples.sort(key=lambda w: float(w["start"]))
    else:
        path = root / "test.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        test_samples = torch.load(path, map_location="cpu", weights_only=False)
    splits["test"] = test_samples
    features["test"] = collect_embeddings(
        model, test_samples, device, args.batch_size)
    print(f"  test: {len(test_samples)} windows / "
          f"{len(features['test'][0])} chunks")

    if args.exclude_train_positives:
        train_purity = metafeatures(splits["train"])[2]
        benign = train_purity <= 0
        features["train"] = tuple(
            values[benign] for values in features["train"])
        print(f"  fit audit: removed {int((~benign).sum())} positive training "
              f"chunks; kept {int(benign.sum())} benign fit chunks")

    hg_train, ht_train, zg_train, zt_train = features["train"]
    hg_valid, ht_valid, zg_valid, zt_valid = features["valid"]
    hg_test, ht_test, zg_test, zt_test = features["test"]

    graph_manifold = fit_manifold(hg_train)
    text_manifold = fit_manifold(ht_train)
    joint_manifold = fit_manifold(np.concatenate([hg_train, ht_train], axis=1))

    def raw_scores(feature):
        hg, ht, zg, zt = feature
        zg_n = F.normalize(torch.from_numpy(zg), dim=-1).numpy()
        zt_n = F.normalize(torch.from_numpy(zt), dim=-1).numpy()
        consistency = 1.0 - np.sum(zg_n * zt_n, axis=1)
        # Mis-pair adjacent chunks.  This preserves the score distribution but
        # destroys event-set correspondence, isolating the role of alignment.
        shuffled = 1.0 - np.sum(zg_n * np.roll(zt_n, 1, axis=0), axis=1)
        return {
            "consistency": consistency.astype(np.float64),
            "consistency_shuffled": shuffled.astype(np.float64),
            "graph_manifold": mahalanobis(hg, graph_manifold),
            "text_manifold": mahalanobis(ht, text_manifold),
            "joint_manifold": mahalanobis(
                np.concatenate([hg, ht], axis=1), joint_manifold),
        }

    valid_raw = raw_scores(features["valid"])
    test_raw = raw_scores(features["test"])
    # Validate that the calibration split is benign.  Its labels are never
    # used to fit the model; this guard only protects against a malformed split.
    valid_purity = metafeatures(splits["valid"])[2]
    if np.any(valid_purity > 0):
        print(f"  WARNING: validation contains {int((valid_purity > 0).sum())} "
              "non-benign chunks; the split is not a clean benign calibration set")

    calibrated = {}
    for key in valid_raw:
        med, scale = robust_location_scale(valid_raw[key])
        calibrated[key] = {
            "valid": robust_z(valid_raw[key], med, scale),
            "test": robust_z(test_raw[key], med, scale),
            "calibration": {"median": med, "scale": scale},
        }

    starts, windows, purity, sizes = metafeatures(splits["test"])
    n = len(purity)
    y = (purity > 0).astype(int)
    variants = {key: calibrated[key]["test"] for key in calibrated}
    variants["joint_manifold_two_sided"] = np.abs(
        calibrated["joint_manifold"]["test"])
    # Transductive batch normalisation uses the unlabelled target batch to
    # remove a source-to-target location/scale shift.  This is useful for an
    # offline triage run and is reported separately from the deployable causal
    # variant.  No label is consulted.
    target_med, target_scale = robust_location_scale(
        test_raw["joint_manifold"])
    variants["joint_manifold_target_two_sided"] = np.abs(
        robust_z(test_raw["joint_manifold"], target_med, target_scale))
    variants["dual_manifold"] = 0.5 * (
        calibrated["consistency"]["test"] + calibrated["joint_manifold"]["test"])
    variants["dual_tail"] = 0.5 * (
        calibrated["consistency"]["test"]
        + variants["joint_manifold_two_sided"])
    variants["tri_view"] = (
        calibrated["consistency"]["test"]
        + calibrated["graph_manifold"]["test"]
        + calibrated["text_manifold"]["test"]) / 3.0
    variants["dual_manifold_causal"] = causal_window_contrast(
        variants["dual_manifold"], windows, memory=args.memory)
    variants["dual_tail_causal"] = causal_window_contrast(
        variants["dual_tail"], windows, memory=args.memory)
    variants["joint_manifold_two_sided_causal"] = causal_window_contrast(
        variants["joint_manifold_two_sided"], windows, memory=args.memory)
    # Frozen primary score: equal-weight fusion of the direct normal-state
    # distance and its causal temporal residual.  Both components are already
    # robustly standardised on benign validation data, so no target labels or
    # test quantiles are used.
    variants["direct_causal_mean"] = 0.5 * (
        variants["joint_manifold_two_sided"]
        + variants["joint_manifold_two_sided_causal"])
    variants["joint_manifold_target_two_sided_causal"] = causal_window_contrast(
        variants["joint_manifold_target_two_sided"], windows,
        memory=args.memory)
    variants["tri_view_causal"] = causal_window_contrast(
        variants["tri_view"], windows, memory=args.memory)

    # ---- Label-free representation baselines ---------------------------
    # These controls use exactly the same graph+text representation and the
    # same benign-only training split.  They answer whether the manifold model
    # adds anything beyond generic one-class anomaly detection.
    if args.include_baselines:
        rng = np.random.default_rng(42)
        train_joint = np.concatenate([hg_train, ht_train], axis=1)
        valid_joint = np.concatenate([hg_valid, ht_valid], axis=1)
        test_joint = np.concatenate([hg_test, ht_test], axis=1)
        nfit = min(args.baseline_max_fit, len(train_joint))
        fit_idx = rng.choice(len(train_joint), nfit, replace=False)
        scaler = StandardScaler().fit(train_joint[fit_idx])
        fit_x = scaler.transform(train_joint[fit_idx]).astype(np.float32)
        valid_x = scaler.transform(valid_joint).astype(np.float32)
        test_x = scaler.transform(test_joint).astype(np.float32)

        pca = PCA(n_components=min(64, fit_x.shape[1], fit_x.shape[0] - 1),
                  random_state=42).fit(fit_x)
        pca_v = np.square(valid_x - pca.inverse_transform(pca.transform(valid_x))).sum(1)
        pca_t = np.square(test_x - pca.inverse_transform(pca.transform(test_x))).sum(1)

        k = min(10, fit_x.shape[0])
        knn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(fit_x)
        knn_v = knn.kneighbors(valid_x, return_distance=True)[0].mean(1)
        knn_t = knn.kneighbors(test_x, return_distance=True)[0].mean(1)

        iso = IsolationForest(
            n_estimators=200, max_samples=min(4096, fit_x.shape[0]),
            contamination="auto", random_state=42, n_jobs=-1).fit(fit_x)
        iso_v = -iso.score_samples(valid_x)
        iso_t = -iso.score_samples(test_x)

        for name, v, t in (
                ("pca_reconstruction", pca_v, pca_t),
                ("knn_distance", knn_v, knn_t),
                ("isolation_forest", iso_v, iso_t)):
            med, scale = robust_location_scale(v)
            variants[name] = robust_z(t, med, scale)
            calibrated[name] = {
                "valid": robust_z(v, med, scale),
                "test": variants[name],
                "calibration": {"median": med, "scale": scale},
            }

    result = {
        "dataset": args.dataset,
        "checkpoint": args.checkpoint if hasattr(args, "checkpoint") else args.ckpt,
        "seed": int(state.get("seed", cfg.get("seed", 42))),
        "protocol": "benign-only manifold, label-free calibration",
        "n_chunks": int(n),
        "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "fit_audit": {
            "train_positive_chunks": int((metafeatures(splits["train"])[2] > 0).sum()),
            "valid_positive_chunks": int((valid_purity > 0).sum()),
            "train_windows": len(splits["train"]),
            "valid_windows": len(splits["valid"]),
            "exclude_train_positives": bool(args.exclude_train_positives),
            "fit_chunks": int(len(hg_train)),
        },
        "mean_purity_positive": float(purity[y == 1].mean()) if y.any() else None,
        "mean_chunk_size": float(sizes.mean()),
        "calibration": {k: v["calibration"] for k, v in calibrated.items()},
        "scores": {},
    }
    store = {"y": y.astype(np.int8), "window_start": starts,
             "window_index": windows, "purity": purity.astype(np.float32),
             "chunk_size": sizes}
    for name, score in variants.items():
        metrics = report(y, score)
        metrics["auc_roc_95ci"] = bootstrap_auc_ci(y, score)
        result["scores"][name] = metrics
        store[f"{name}__s"] = np.asarray(score, dtype=np.float32)
        print(f"  {name:22s} AUC-ROC={metrics['auc_roc']:.4f} "
              f"AUC-PR={metrics['auc_pr']:.4f} lift={metrics['lift']:.1f}x "
              f"R@1%FPR={metrics['recall_at_1_fpr']:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(out.with_name(out.stem + "_scores.npz"), **store)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
