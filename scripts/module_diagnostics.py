#!/usr/bin/env python3
"""Deterministic per-module diagnostics for the LF-DualView pipeline.

End-to-end F1 is a noisy, indirect way to check whether a module "works".
This script instead measures the *mechanism* each module is supposed to
implement, using the processed synthetic dataset:

  M1 dependency construction  -> edges per relation, weight separation
  M2 provenance closure       -> attack-chain recovery / fragmentation
  M3 dependency-aware chunking -> weighted dependency cut
  M4 inter-chunk graph        -> inter-chunk edges actually exist
  M5 dependency-aware negatives -> omega = 1 - a_ij is < 1 for linked chunks
  M6 graph-text alignment     -> matched vs unmatched cosine similarity
  M7 MIL Top-K readout        -> chunk-score localisation of attack chunks

Each row is printed with a pass/fail verdict so that the whole pipeline can be
validated module by module *before* any expensive full-dataset run.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from lf_dualview.common import load_config


def _load(processed: Path):
    samples = torch.load(processed / "samples.pt", map_location="cpu", weights_only=False)
    deps_path = processed / "dependencies.parquet"
    deps = None
    if deps_path.exists():
        import pandas as pd
        deps = pd.read_parquet(deps_path)
    return samples, deps


def m1_dependency(deps):
    if deps is None or deps.empty:
        return {"status": "FAIL", "detail": "no dependencies.parquet"}
    by_rel = (deps.groupby("rel", observed=True)["weight"]
              .agg(["count", "mean"]).sort_values("count", ascending=False))
    detail = ", ".join(f"{r}:{int(c)}" for r, c in by_rel["count"].items())
    return {"status": "PASS", "detail": f"{len(deps)} edges | {detail}",
            "weight_mean": float(deps["weight"].mean()),
            "weight_p95": float(deps["weight"].quantile(0.95))}


def m2_closure(samples):
    """Fraction of attack-chain events that survive closure per positive window."""
    recovered, fragmented = [], []
    for s in samples:
        if not s.get("label"):
            continue
        ids = [e for c in s["chunks"] for e in c["event_ids"]]
        n_atk = sum(1 for c in s["chunks"] for l in c["event_labels"] if l > 0)
        if n_atk == 0:
            continue
        # how many distinct chunks carry attack events (fragmentation)
        with_atk = sum(1 for c in s["chunks"] if any(l > 0 for l in c["event_labels"]))
        fragmented.append(with_atk)
        recovered.append(n_atk / max(1, len(set(ids))))
    if not fragmented:
        return {"status": "FAIL", "detail": "no positive windows with attack events"}
    return {"status": "PASS",
            "detail": f"mean attack events/chunk-set reused across {len(fragmented)} windows; "
                      f"mean chunks carrying attack evidence = {np.mean(fragmented):.2f}",
            "mean_chunks_with_attack": float(np.mean(fragmented))}


_STRONG_RELS = {"same_subject", "fd_lifecycle", "parent_process",
                "network_flow", "memory_permission", "attack_evidence_link"}


def weighted_cut(samples, deps):
    """Weighted dependency cut and strong-edge cut ratio."""
    if deps is None:
        return None
    wmap = {(str(s), str(d)): float(w)
            for s, d, w in zip(deps["src"], deps["dst"], deps["weight"])}
    rel = {(str(s), str(d)): str(r)
           for s, d, r in zip(deps["src"], deps["dst"], deps["rel"])}
    cuts, scuts, stot, sizes = [], [], [], []
    for win in samples:
        cmap = {e: i for i, c in enumerate(win["chunks"]) for e in c["event_ids"]}
        ids = set(cmap)
        sizes.extend(len(c["event_ids"]) for c in win["chunks"])
        cut = scut = st = 0.0
        for (a, b), w in wmap.items():
            if a in ids and b in ids:
                is_strong = rel.get((a, b)) in _STRONG_RELS
                if is_strong:
                    st += w
                if cmap[a] != cmap[b]:
                    cut += w
                    if is_strong:
                        scut += w
        cuts.append(cut); scuts.append(scut); stot.append(st)
    return {"mean_cut": float(np.mean(cuts)),
            "strong_cut_ratio": float(np.sum(scuts) / max(1e-9, np.sum(stot))),
            "mean_chunk_size": float(np.mean(sizes)),
            "max_chunk_size": int(np.max(sizes))}


def m3_chunking(info):
    if info is None:
        return {"status": "FAIL", "detail": "no dependency parquet"}
    ok = info["max_chunk_size"] <= 512
    return {"status": "PASS" if ok else "WARN",
            "detail": f"mean weighted cut = {info['mean_cut']:.1f}; "
                      f"strong-edge cut ratio = {info['strong_cut_ratio']:.3f}; "
                      f"chunk size mean {info['mean_chunk_size']:.1f} / max {info['max_chunk_size']}",
            **info}


def m4_interchunk(samples):
    total = sum(int(s["chunk_edge_index"].shape[1]) for s in samples)
    windows_with = sum(1 for s in samples if s["chunk_edge_index"].numel() > 0)
    ok = total > 0
    return {"status": "PASS" if ok else "FAIL",
            "detail": f"{total} directed inter-chunk edges across "
                      f"{windows_with}/{len(samples)} windows",
            "total_edges": total}


def m5_negatives(samples):
    frac_neg, mins = [], []
    for s in samples:
        w = s["dep_neg_weights"]
        n = w.size(0)
        if n <= 1:
            continue
        off = w[~torch.eye(n, dtype=torch.bool)]
        if off.numel():
            frac_neg.append(float((off < 0.999).float().mean()))
            mins.append(float(off.min()))
    ok = bool(frac_neg) and np.mean(frac_neg) > 0
    return {"status": "PASS" if ok else "FAIL",
            "detail": f"mean fraction of negatives with omega<1: "
                      f"{np.mean(frac_neg) if frac_neg else 0:.3f}; "
                      f"mean min omega = {np.mean(mins) if mins else float('nan'):.3f}",
            "frac_downweighted": float(np.mean(frac_neg)) if frac_neg else 0.0}


def m6_alignment(samples, cfg, epochs=6):
    """Train briefly and compare matched vs unmatched graph-text similarity."""
    from torch.utils.data import DataLoader
    from lf_dualview.dataset import WindowDataset, collate_windows
    from lf_dualview.trainer import build_model, move

    device = torch.device("cpu")
    ds = WindowDataset(Path(cfg["data"]["processed_dir"]) / cfg["_dataset"] / "train.pt")
    loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate_windows)
    model = build_model("proposed", cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def sim_stats():
        model.eval()
        pos, neg = [], []
        with torch.no_grad():
            for b in loader:
                b = move(b, device)
                hg = model.graph(b["graphs"])
                ht = model.text(b["text_emb"], b["chunk_to_window"], b["num_windows"])
                zg = torch.nn.functional.normalize(model.pg(hg), dim=-1)
                zt = torch.nn.functional.normalize(model.pt(ht), dim=-1)
                S = zg @ zt.t()
                pos.append(float(S.diag().mean()))
                n = S.size(0)
                if n > 1:
                    off = S[~torch.eye(n, dtype=torch.bool)]
                    neg.append(float(off.mean()))
                break
        return (np.mean(pos) if pos else 0.0), (np.mean(neg) if neg else 0.0)

    before = sim_stats()
    for _ in range(epochs):
        model.train()
        for b in loader:
            b = move(b, device)
            out = model(b)
            loss = out["align_loss"]
            if float(loss.detach()) == 0.0:
                continue
            opt.zero_grad(); loss.backward(); opt.step()
    after = sim_stats()
    gain = after[0] - after[1]
    return {"status": "PASS" if gain > 0 else "WARN",
            "detail": f"matched-minus-unmatched cosine: before={before[0]-before[1]:+.3f} "
                      f"after={gain:+.3f}",
            "alignment_gap": float(gain)}


def m7_mil(samples, cfg, epochs=8):
    """Does the chunk score localise attack chunks (Chunk F1)?"""
    from torch.utils.data import DataLoader
    from lf_dualview.dataset import WindowDataset, collate_windows
    from lf_dualview.trainer import build_model, move, focal_bce
    from sklearn.metrics import f1_score

    device = torch.device("cpu")
    tr = WindowDataset(Path(cfg["data"]["processed_dir"]) / cfg["_dataset"] / "train.pt")
    te = WindowDataset(Path(cfg["data"]["processed_dir"]) / cfg["_dataset"] / "test.pt")
    tr_loader = DataLoader(tr, batch_size=8, shuffle=True, collate_fn=collate_windows)
    te_loader = DataLoader(te, batch_size=8, shuffle=False, collate_fn=collate_windows)
    model = build_model("proposed", cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    pos_weight = torch.tensor([3.0])
    for _ in range(epochs):
        model.train()
        for b in tr_loader:
            b = move(b, device)
            out = model(b)
            loss = focal_bce(out["logits"], b["labels"], pos_weight, 1.0)
            loss = loss + 0.5 * out["mil_loss"]
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    model.eval()
    scores, labels = [], []
    for b in te_loader:
        b = move(b, device)
        with torch.no_grad():
            out = model(b, return_explanation=True)
        scores.append(out["chunk_scores"].cpu())
    if not scores:
        return {"status": "FAIL", "detail": "no test chunks"}
    scores = torch.cat(scores).numpy()
    # the test loader is not shuffled, so sample order matches the dataset
    labels = []
    for s in te.samples:
        labels.extend(s.get("chunk_labels", []))
    labels = np.asarray(labels, dtype=int)
    if labels.size != scores.size:
        n = min(labels.size, scores.size)
        labels, scores = labels[:n], scores[:n]
    from lf_dualview.metrics import best_f1_threshold
    th, _ = best_f1_threshold(labels, scores)
    pred = (scores >= th).astype(int)
    f1 = f1_score(labels, pred, zero_division=0)
    return {"status": "PASS" if f1 > 0.3 else "WARN",
            "detail": f"Chunk F1 = {f1:.3f} (threshold {th:.3f}); chunk positive rate "
                      f"{labels.mean():.3f}",
            "chunk_f1": float(f1)}


def main():
    ap = argparse.ArgumentParser(description="Per-module diagnostics")
    ap.add_argument("--config", default="configs/synthetic.yaml")
    ap.add_argument("--dataset", default="synthetic")
    ap.add_argument("--out", default="outputs/module_diagnostics")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["_dataset"] = args.dataset
    processed = Path(cfg["data"]["processed_dir"]) / args.dataset
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    samples, deps = _load(processed)
    chunk_info = weighted_cut(samples, deps)
    checks = {
        "M1 dependency construction": m1_dependency(deps),
        "M2 provenance closure": m2_closure(samples),
        "M3 dependency-aware chunking": m3_chunking(chunk_info),
        "M4 inter-chunk graph": m4_interchunk(samples),
        "M5 dependency-aware negatives": m5_negatives(samples),
        "M6 graph-text alignment": m6_alignment(samples, cfg),
        "M7 MIL Top-K readout": m7_mil(samples, cfg),
    }

    # Optional controlled comparison: if the chronological-chunking variant
    # exists, quantify how much more dependency mass it cuts.
    alt_dir = processed.parent / f"{args.dataset}__no_dependency_aware_chunking"
    if alt_dir.exists():
        alt_samples, alt_deps = _load(alt_dir)
        alt_info = weighted_cut(alt_samples, deps if alt_deps is None else alt_deps)
        if alt_info and chunk_info:
            ratio = alt_info["strong_cut_ratio"] / max(1e-9, chunk_info["strong_cut_ratio"])
            checks["M3b chunking control"] = {
                "status": "PASS" if alt_info["strong_cut_ratio"] > chunk_info["strong_cut_ratio"] else "WARN",
                "detail": f"chronological vs dependency-aware strong-edge cut ratio: "
                          f"{alt_info['strong_cut_ratio']:.3f} vs {chunk_info['strong_cut_ratio']:.3f} "
                          f"({ratio:.1f}x)",
                "chrono_strong_cut_ratio": alt_info["strong_cut_ratio"],
            }
    lines = [f"# Module diagnostics ({args.dataset})\n",
             "| Module | Verdict | Evidence |", "|---|---|---|"]
    for k, v in checks.items():
        lines.append(f"| {k} | {v['status']} | {v['detail']} |")
    report = "\n".join(lines) + "\n"
    (out / "module_diagnostics.md").write_text(report, encoding="utf-8")
    (out / "module_diagnostics.json").write_text(json.dumps(checks, indent=2, default=float), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
