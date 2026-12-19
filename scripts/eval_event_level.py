#!/usr/bin/env python3
"""Event-level evaluation of evidence localisation.

Window-level accuracy is a poor measurement unit on a capture that holds a
single campaign: the whole campaign may occupy a handful of windows, so the
positive count collapses (on CADETS E3: 3 positive test windows).  Event-level
ranking, by contrast, has 1,021 malicious events in the same test split, and it
is exactly what the framework's "fine-grained evidence" claim is about.

For each event the score is the node importance assigned by the graph encoder
(``||h_v||``), which is the framework's own event-level explanation signal.
Because an event can be pulled into several windows by dependency closure, the
**maximum** score over its occurrences is used.

    python scripts/eval_event_level.py --config configs/cadets_e3.yaml \
        --dataset cadets --ckpt outputs/real_cadets/checkpoints/proposed_cadets_cadets_s42_best.pt \
        --model proposed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lf_dualview.common import load_config
from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.metrics import binary_metrics, best_f1_threshold
from lf_dualview.trainer import build_model, move


@torch.no_grad()
def _event_importance(model, batch, mode):
    """Event-level attribution: node-norm or gradient x input."""
    graph = getattr(model, "graph", None)
    if graph is None:
        return None
    event_nodes = batch["graphs"].event_nodes
    if mode == "norm":
        imp = getattr(graph, "last_node_importance", None)
        return None if imp is None else imp[event_nodes].detach().float().cpu().numpy()
    emb = getattr(graph, "last_node_embedding", None)
    if emb is None or emb.grad is None:
        return None
    g = emb.grad.detach() * emb.detach()
    return g.abs().sum(-1)[event_nodes].float().cpu().numpy()


def collect_event_scores(model, loader, device, mode="norm"):
    model.eval()
    best = {}
    order = []
    win_scores, win_labels = [], []
    for batch in loader:
        batch = move(batch, device)
        if mode == "grad":
            # attribute each window's own logit (batch_size must be 1)
            model.zero_grad(set_to_none=True)
            out = model(batch)
            graph = getattr(model, "graph", None)
            emb = getattr(graph, "last_node_embedding", None)
            if emb is not None:
                emb.retain_grad()
                out["logits"].max().backward()
            torch.cuda.empty_cache()
        else:
            with torch.no_grad():
                out = model(batch)
        win_scores.extend(out["scores"].detach().cpu().numpy().tolist())
        win_labels.extend(batch["labels"].detach().cpu().numpy().tolist())

        ev_imp = _event_importance(model, batch, mode)
        if ev_imp is None:
            continue
        eids = batch["all_event_ids"]
        evlbl = batch["event_labels"].detach().cpu().numpy()
        starts = batch["event_window_starts"]
        nw = batch["num_windows"]
        for wi in range(nw):
            a = starts[wi]
            b = starts[wi + 1] if wi + 1 < len(starts) else len(eids)
            for eid, sc, lb in zip(eids[a:b], ev_imp[a:b], evlbl[a:b]):
                cur = best.get(eid)
                if cur is None or sc > cur[0]:
                    best[eid] = (float(sc), float(lb))
                if cur is None:
                    order.append(eid)
    return best, order, np.asarray(win_scores), np.asarray(win_labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="proposed",
                    choices=["proposed", "graph_only", "late_fusion", "text_only"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--attribution", choices=["norm", "grad"], default="norm",
                    help="event-level attribution method")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = Path(cfg["data"]["processed_dir"]) / args.dataset
    ds = WindowDataset(base / "test.pt")
    bs = 1 if args.attribution == "grad" else args.batch_size
    loader = DataLoader(ds, batch_size=bs, shuffle=False,
                        collate_fn=collate_windows, num_workers=0)

    model = build_model(args.model, cfg).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    if args.attribution == "grad" and getattr(model, "graph", None) is not None:
        model.graph.force_checkpoint = True
        model.graph.use_checkpoint = True

    best, order, ws, wl = collect_event_scores(model, loader, device, mode=args.attribution)
    result = {"model": args.model, "ckpt": args.ckpt, "dataset": args.dataset,
              "attribution": args.attribution}

    if order:
        y = np.array([best[e][1] for e in order], dtype=int)
        s = np.array([best[e][0] for e in order], dtype=float)
        # scale-free: z-normalise across the pooled test events
        s = (s - s.mean()) / (s.std() + 1e-9)
        th, _ = best_f1_threshold(y, s)
        em = binary_metrics(y, s, th)
        result["event_level"] = {"n_events": int(len(y)), "n_positive": int(y.sum()),
                                 "positive_rate": float(y.mean()), **em}

    if len(wl):
        wth, _ = best_f1_threshold(wl, ws)
        result["window_level"] = {"n_windows": int(len(wl)), "n_positive": int(wl.sum()),
                                  **binary_metrics(wl, ws, wth)}

    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        store = {}
        if order:
            store["y"] = np.array([best[e][1] for e in order], dtype=np.int8)
            store["s"] = np.array([best[e][0] for e in order], dtype=np.float32)
        if len(wl):
            store["w_y"] = wl.astype(np.int8)
            store["w_s"] = ws.astype(np.float32)
        if store:
            np.savez_compressed(str(args.out).replace(".json", "_scores.npz"), **store)


if __name__ == "__main__":
    main()
