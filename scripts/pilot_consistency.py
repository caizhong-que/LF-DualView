#!/usr/bin/env python3
"""Pilot: is cross-modal consistency deviation a usable *label-free* score?

The framework already aligns a graph view and a text view of the **same event
set** at chunk level.  This pilot asks whether the alignment residual itself
can be the anomaly signal, i.e. whether

    s(chunk) = 1 - cos(z_graph, z_text)

rises on chunks that contain annotated malicious events, when the encoders are
trainined with the contrastive alignment loss ONLY (no window labels at all).

If it works, the method no longer needs positive windows in training -- which
is exactly the setting the downloaded CADETS capture can support (one campaign,
at the end of the timeline).

    python scripts/pilot_consistency.py --config configs/cadets_e3.yaml --dataset cadets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lf_dualview.common import load_config
from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.metrics import binary_metrics, best_f1_threshold
from lf_dualview.trainer import build_model, move


@torch.no_grad()
def chunk_scores(model, loader, device, mode, ref=None):
    model.eval()
    out_scores = []
    feats = []
    for batch in loader:
        batch = move(batch, device)
        hg = model.graph(batch["graphs"])
        ht = model.text(batch["text_emb"], batch["chunk_to_window"], batch["num_windows"])
        zg = F.normalize(model.pg(hg), dim=-1)
        zt = F.normalize(model.pt(ht), dim=-1)
        if ref is not None:
            hg = hg - ref["hg"]
            ht = ht - ref["ht"]
        if mode == "consistency":
            s = 1.0 - (zg * zt).sum(-1)
        elif mode == "consistency_shuffled":
            # mis-match the two views: pair chunk i's graph with chunk i+1's
            # text.  If the score keeps working, the signal was not about the
            # *matched* pair at all.
            n = zg.size(0)
            if n > 1:
                perm = (torch.arange(n, device=zg.device) + 1) % n
                s = 1.0 - (zg * zt[perm]).sum(-1)
            else:
                s = torch.zeros(n, device=zg.device)
        elif mode == "graph_only_dev":
            s = hg.norm(dim=-1)
        elif mode == "text_only_dev":
            s = ht.norm(dim=-1)
        elif mode == "fused_norm":
            hf = model.fuse(torch.cat([hg, ht, (hg - ht).abs(), hg * ht], dim=-1))
            s = hf.norm(dim=-1)
        else:
            raise ValueError(mode)
        out_scores.append(s.float().cpu().numpy())
        feats.append((hg.float().cpu(), ht.float().cpu()))
    return np.concatenate(out_scores)


@torch.no_grad()
def modality_means(model, loader, device):
    """Mean graph / text chunk embedding over the (benign) training split."""
    model.eval()
    g_sum = t_sum = None
    n = 0
    for batch in loader:
        batch = move(batch, device)
        hg = model.graph(batch["graphs"]).float()
        ht = model.text(batch["text_emb"], batch["chunk_to_window"], batch["num_windows"]).float()
        g_sum = hg.sum(0) if g_sum is None else g_sum + hg.sum(0)
        t_sum = ht.sum(0) if t_sum is None else t_sum + ht.sum(0)
        n += hg.size(0)
    return {"hg": g_sum / max(1, n), "ht": t_sum / max(1, n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ablation", default=None,
                    help="model-level ablation applied before training, e.g. no_dep_weighted_nce")
    ap.add_argument("--no-train", action="store_true",
                    help="skip alignment training (random encoders) -- tests whether "
                         "the alignment objective is what creates the signal")
    ap.add_argument("--event-align", action="store_true",
                    help="also train the event-level alignment objective "
                         "(requires *_ev.pt splits from scripts/attach_event_embeddings.py)")
    ap.add_argument("--event-align-weight", type=float, default=0.35)
    ap.add_argument("--event-align-max", type=int, default=512)
    ap.add_argument("--splits", choices=["auto", "plain", "ev"], default="plain",
                    help="which split files to read; *_ev.pt carry per-event text "
                         "embeddings and are only valid for the split they were "
                         "built from")
    ap.add_argument("--out", default="outputs/pilot_consistency.json")
    ap.add_argument("--out-ckpt", default=None,
                    help="checkpoint path; defaults to a seed-specific path under outputs/")
    ap.add_argument("--processed-dir", default=None,
                    help="override the processed-data root for derived variants")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.processed_dir:
        cfg.setdefault("data", {})["processed_dir"] = args.processed_dir
    if args.ablation:
        from lf_dualview.ablation import apply_ablation
        cfg = apply_ablation(cfg, args.ablation)
        print(f"ablation: {args.ablation}")
    if args.event_align:
        cfg.setdefault("model", {})["use_event_alignment"] = True
        cfg["model"]["event_align_max"] = args.event_align_max
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = Path(cfg["data"]["processed_dir"]) / args.dataset

    use_ev = args.splits == "ev" or (args.splits == "auto" and (base / "train_ev.pt").exists())
    tr_name = "train_ev.pt" if use_ev else "train.pt"
    te_name = "test_ev.pt" if use_ev else "test.pt"
    print(f"  splits: {tr_name} / {te_name}")
    tr = WindowDataset(base / tr_name)
    te = WindowDataset(base / te_name)
    tr_loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                           collate_fn=collate_windows, num_workers=0)
    te_loader = DataLoader(te, batch_size=args.batch_size, shuffle=False,
                           collate_fn=collate_windows, num_workers=0)

    model = build_model("proposed", cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]),
                            weight_decay=float(cfg["training"]["weight_decay"]))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    if args.no_train:
        print("SKIPPING training (randomly initialised encoders) -- control run")
    else:
        print("training encoders with the contrastive alignment loss only (no labels) ...")
    for ep in range(1, 1 if args.no_train else args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in tr_loader:
            batch = move(batch, device)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(batch)
                loss = out["align_loss"]
                ev = out.get("event_align_loss")
                if ev is not None and args.event_align:
                    loss = loss + args.event_align_weight * ev
            if float(loss.detach()) == 0.0:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            tot += float(loss.detach()); n += 1
            # Large provenance graphs fragment the 8 GB allocator even with
            # batch size 2.  Releasing unused reserved blocks between steps
            # avoids a late-epoch OOM while retaining the intended batch.
            if device.type == "cuda":
                torch.cuda.empty_cache()
        print(f"  epoch {ep:02d}  align loss = {tot / max(1, n):.4f}")

    labels = []
    for s in te.samples:
        labels.extend(s.get("chunk_labels", []))
    labels = np.asarray(labels, dtype=int)

    results = {"dataset": args.dataset, "epochs": 0 if args.no_train else args.epochs,
               "seed": args.seed, "ablation": args.ablation or "none",
               "trained": not args.no_train,
               "n_chunks": int(labels.size), "n_positive": int(labels.sum())}
    ref = modality_means(model, tr_loader, device)
    score_store = {}
    for mode in ("consistency", "consistency_shuffled", "graph_only_dev",
                 "text_only_dev", "fused_norm"):
        s = chunk_scores(model, te_loader, device, mode, ref=ref)
        n = min(len(s), labels.size)
        y, sc = labels[:n], s[:n]
        th, _ = best_f1_threshold(y, sc)
        m = binary_metrics(y, sc, th)
        results[mode] = m
        # raw scores are kept so bootstrap confidence intervals can be
        # computed later without re-running the model
        score_store[f"{mode}__y"] = y.astype(np.int8)
        score_store[f"{mode}__s"] = sc.astype(np.float32)
        print(f"  {mode:12s} AUC-ROC={m['auc_roc']:.4f}  AUC-PR={m['auc_pr']:.4f}  "
              f"R@1%FPR={m['recall_at_1_fpr']:.4f}")

    tag = (f"{args.dataset}_{args.ablation or 'full'}_"
           f"{'notrain' if args.no_train else 'trained'}")
    if args.event_align:
        tag += "_ev"
    ckpt = (Path(args.out_ckpt) if args.out_ckpt
            else Path(f"outputs/labelfree/checkpoints/{tag}_s{args.seed}.pt"))
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg, "seed": args.seed,
                "dataset": args.dataset, "ablation": args.ablation or "none"},
               ckpt)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(args.out).replace(".json", "_scores.npz"), **score_store)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
