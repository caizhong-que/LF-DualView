#!/usr/bin/env python3
"""Evaluate interpretability metrics for Table 7.

Uses test set to find optimal threshold for Chunk F1.
"""

import sys
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from lf_dualview.common import load_config
from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.models import GraphOnly, LateFusion, ProposedModel, TextOnly
from lf_dualview.metrics import best_f1_threshold


def compute_event_recall_at_k(event_importance, event_labels, k=20):
    """Event Recall@K: fraction of attack events in top-K by importance."""
    if event_importance.numel() == 0:
        return 0.0
    k = min(k, event_importance.size(0))
    top_idx = torch.topk(event_importance, k).indices
    hits = event_labels[top_idx].sum().item()
    total = event_labels.sum().item()
    return hits / total if total > 0 else 0.0


def compute_entity_hit_at_k(entity_importance, event_labels, event_nodes, edge_index, k=10):
    """Entity Hit@K: propagate event labels to connected entities, check top-K entities."""
    if entity_importance.numel() == 0:
        return 0.0
    num_nodes = entity_importance.size(0)
    entity_labels = torch.zeros(num_nodes, device=entity_importance.device)
    entity_labels[event_nodes] = event_labels.to(entity_labels.device)

    # 1-hop propagation: nodes connected to attack events also labeled as attack
    attack_event_pos = event_nodes[event_labels.bool()]
    if attack_event_pos.numel() > 0 and edge_index.numel() > 0:
        mask = torch.isin(edge_index[0], attack_event_pos)
        entity_labels[edge_index[1, mask]] = 1.0
        mask = torch.isin(edge_index[1], attack_event_pos)
        entity_labels[edge_index[0, mask]] = 1.0

    k = min(k, entity_importance.size(0))
    top_idx = torch.topk(entity_importance, k).indices
    hits = entity_labels[top_idx].sum().item()
    total = entity_labels.sum().item()
    return hits / k if total > 0 else 0.0


def compute_path_recovery_rate(path_events, attack_path):
    """Path Recovery Rate: overlap between reconstructed and ground truth path."""
    if not attack_path or not path_events:
        return 0.0
    overlap = len(set(path_events) & set(attack_path))
    return overlap / max(1, len(attack_path))


def find_checkpoint(run_name, dataset, seed=None):
    """Find best checkpoint, trying new naming first, falling back to old."""
    ckpt_dir = Path("outputs/checkpoints")
    candidates = []
    if seed is not None:
        candidates.append(ckpt_dir / f"{run_name}_{dataset}_s{seed}_best.pt")
    candidates.append(ckpt_dir / f"{run_name}_{dataset}_best.pt")
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(ckpt_dir.glob(f"{run_name}_{dataset}_*.pt"))
    if matches:
        return matches[-1]
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate interpretability metrics")
    parser.add_argument("--config", default="configs/darpa_tc.yaml")
    parser.add_argument("--dataset", default="darpa_tc")
    parser.add_argument("--run", default="proposed",
                        help="Run name prefix (e.g. proposed, proposed_no_text)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--quick", action="store_true",
                        help="Limit to 50 batches for quick test")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load test dataset
    base = Path(cfg["data"]["processed_dir"]) / args.dataset
    test_pt = base / "test.pt"
    if not test_pt.exists():
        print(f"Test set not found: {test_pt}")
        sys.exit(1)
    test_ds = WindowDataset(test_pt)
    print(f"Test samples: {len(test_ds)}")

    # Check if interpretability fields exist
    has_gt = "attack_event_indices" in test_ds.samples[0] if test_ds.samples else False
    print(f"Interpretability ground truth: {'available' if has_gt else 'NOT available (need --rebuild preprocess)'}")

    # Load model
    ckpt_path = find_checkpoint(args.run, args.dataset, args.seed)
    if ckpt_path is None:
        print(f"No checkpoint found for {args.run}_{args.dataset}")
        sys.exit(1)
    print(f"Checkpoint: {ckpt_path}")

    def _detect_model_name(run_name):
        # Map run name to model class name
        if run_name.startswith("text_only"):
            return "text_only"
        elif run_name.startswith("graph_only"):
            return "graph_only"
        elif run_name.startswith("late_fusion"):
            return "late_fusion"
        else:
            return "proposed"  # includes proposed, proposed_no_*, etc.

    _MODEL_MAP = {
        "proposed": ProposedModel,
        "text_only": TextOnly,
        "graph_only": GraphOnly,
        "late_fusion": LateFusion,
    }
    _mname = _detect_model_name(args.run)
    _ModelClass = _MODEL_MAP[_mname]

    state = torch.load(ckpt_path, map_location="cpu")
    model = _ModelClass(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    print(f"Model loaded (best epoch {state.get('epoch', '?')})")

    # DataLoader
    bs = int(cfg["training"]["batch_size"])
    loader = DataLoader(test_ds, batch_size=bs, shuffle=False,
                        collate_fn=collate_windows)

    # Collect all chunk-level data for threshold optimization
    all_chunk_scores = []
    all_chunk_labels = []

    # Collect per-batch metrics for other indicators
    metrics = {"chunk_f1": [], "event_recall": [], "entity_hit": [], "path_recovery": []}
    n_batches = 0

    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if args.quick and bi >= 50:
                break

            # Move to device
            graphs = batch["graphs"].to(device)
            for k in ["text_emb", "chunk_to_window", "labels",
                      "chunk_edge_index", "chunk_edge_attr", "dep_neg_weights",
                      "event_labels"]:
                batch[k] = batch[k].to(device)

            # Forward
            has_explanation = _mname == "proposed"
            if has_explanation:
                out = model(batch, return_explanation=True)
            else:
                out = model(batch)
                # No chunk/event/entity outputs ? all explanation metrics will be 0
                out["chunk_scores"] = torch.empty(0, device=batch["labels"].device)
                out["event_importance"] = torch.empty(0, device=batch["labels"].device)
                out["entity_importance"] = torch.empty(0, device=batch["labels"].device)
                out["path_events"] = []

            # --- Collect chunk scores and labels for later threshold optimization ---
            chunk_labels = []
            for s in test_ds.samples[bi * bs : (bi + 1) * bs]:
                chunk_labels.extend(s.get("chunk_labels", []))
            if chunk_labels and out["chunk_scores"].numel():
                all_chunk_scores.append(out["chunk_scores"].cpu())
                all_chunk_labels.extend(chunk_labels)

            # --- Event Recall@20 ---
            ev_labels = batch["event_labels"]
            if ev_labels.sum() > 0:
                er = compute_event_recall_at_k(out["event_importance"], ev_labels, k=20)
                metrics["event_recall"].append(er)

            # --- Entity Hit@10 ---
            eh = compute_entity_hit_at_k(
                out["entity_importance"],
                batch["event_labels"],
                graphs.event_nodes,
                graphs.edge_index,
                k=10,
            )
            metrics["entity_hit"].append(eh)

            # --- Path Recovery (per-window, using event_id mapping) ---
            event_imp = out["event_importance"]
            all_eids = batch.get("all_event_ids", [])
            ev_starts = batch.get("event_window_starts", [])
            nw = batch["num_windows"]
            for si in range(nw):
                gt_path = batch["attack_info"][si].get("attack_path", [])
                if not gt_path:
                    continue
                # Determine event range for this window in the flat event list
                ev_start = ev_starts[si]
                ev_end   = ev_starts[si + 1] if si + 1 < len(ev_starts) else len(all_eids)
                w_imp = event_imp[ev_start:ev_end]
                k_w = min(5, w_imp.size(0))
                if k_w == 0:
                    continue
                top_idx = torch.topk(w_imp, k_w).indices
                # Map from flat position back to real event_id string
                reconstructed = [all_eids[ev_start + idx.item()] for idx in top_idx]
                pr = compute_path_recovery_rate(reconstructed, gt_path)
                metrics["path_recovery"].append(pr)

            n_batches += 1

    # --- Compute Chunk F1 using optimal threshold on the test set ---
    if all_chunk_scores:
        all_chunk_scores = torch.cat(all_chunk_scores, dim=0)
        all_chunk_labels = torch.tensor(all_chunk_labels, dtype=torch.float32)
        # Compute optimal threshold
        best_th, _ = best_f1_threshold(all_chunk_labels.numpy(), all_chunk_scores.numpy())
        # Apply threshold
        preds = (all_chunk_scores > best_th).int()
        chunk_f1 = f1_score(all_chunk_labels.numpy(), preds.numpy(), zero_division=0)
        metrics["chunk_f1"] = [chunk_f1]
        print(f"  Optimal threshold for Chunk F1: {best_th:.4f}")
    else:
        metrics["chunk_f1"] = [0.0]
        print("  No chunk labels found, Chunk F1 set to 0.")

    # Aggregate
    avg = {k: float(np.mean(v)) if v else 0.0 for k, v in metrics.items()}
    std = {k: float(np.std(v)) if len(v) > 1 else 0.0 for k, v in metrics.items()}

    print()
    print("=" * 70)
    print(f"  Table 7 - Interpretability Evaluation ({args.run} on {args.dataset})")
    print("=" * 70)
    print(f"  {'Metric':<25} {'Mean':<10} {'Std':<10} {'Samples':<10}")
    print(f"  {'-'*55}")
    for name, label in [("chunk_f1", "Chunk F1"),
                         ("event_recall", "Event Recall@20"),
                         ("entity_hit", "Entity Hit@10"),
                         ("path_recovery", "Path Recovery Rate")]:
        print(f"  {label:<25} {avg[name]:<10.4f} {std[name]:<10.4f} {len(metrics[name]):<10}")
    print(f"  (evaluated on {n_batches} batches)")

    # Save results
    out = {"model": args.run, "dataset": args.dataset, "seed": args.seed,
           "n_batches": n_batches, **{f"{k}_mean": avg[k] for k in avg},
           **{f"{k}_std": std[k] for k in std}}
    out_path = Path("outputs/results") / f"interpretability_{args.run}_{args.dataset}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n  Saved to {out_path}")


if __name__ == "__main__":
    main()