"""Training / evaluation entry point.

Extracted from ``scripts/train.py`` so that it can be driven in-process by the
module-validation harness and by the experiment launchers, instead of only
through ``subprocess``.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from lf_dualview.ablation import apply_ablation
from lf_dualview.common import save_json, set_seed
from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.metrics import best_f1_threshold, binary_metrics
from lf_dualview.models import GraphOnly, LateFusion, ProposedModel, TextOnly


MODEL_CLASSES = {
    "proposed": ProposedModel,
    "text_only": TextOnly,
    "graph_only": GraphOnly,
    "late_fusion": LateFusion,
}


def move(batch, device):
    nb = device.type == "cuda"
    batch["graphs"] = batch["graphs"].to(device)
    for k in ["text_emb", "chunk_to_window", "labels", "chunk_edge_index",
              "chunk_edge_attr", "dep_neg_weights", "event_labels"]:
        batch[k] = batch[k].to(device, non_blocking=nb)
    if batch.get("event_text_emb") is not None:
        batch["event_text_emb"] = batch["event_text_emb"].to(device, non_blocking=nb)
    return batch


def build_model(name, cfg):
    if name not in MODEL_CLASSES:
        raise ValueError(name)
    return MODEL_CLASSES[name](cfg)


def focal_bce(logits, labels, pos_weight, gamma):
    bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * labels + (1 - p) * (1 - labels)
    return (bce * ((1 - pt).clamp_min(1e-6) ** gamma)).mean()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y, s = [], []
    for batch in loader:
        batch = move(batch, device)
        out = model(batch)
        y.extend(batch["labels"].detach().cpu().numpy().tolist())
        s.extend(out["scores"].detach().cpu().numpy().tolist())
    return y, s


@torch.no_grad()
def validation_loss(model, loader, cfg, device, pos_weight):
    """Mean total training-style loss on a loader (used for model selection
    when the validation split contains a single class)."""
    model.eval()
    gamma = float(cfg["training"].get("focal_gamma", 1.5))
    la = float(cfg["training"].get("lambda_align", 0.08))
    lm = float(cfg["training"].get("lambda_mil", 0.35))
    total, n = 0.0, 0
    for batch in loader:
        batch = move(batch, device)
        out = model(batch)
        loss = focal_bce(out["logits"], batch["labels"], pos_weight, gamma)
        loss = loss + la * out["align_loss"] + lm * out["mil_loss"]
        total += float(loss.detach())
        n += 1
    return total / max(1, n)


def train_epoch(model, loader, opt, scaler, cfg, device, pos_weight, quiet=True):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    total = 0.0
    acc = int(cfg["training"].get("grad_accum_steps", 1))
    amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    gamma = float(cfg["training"].get("focal_gamma", 1.5))
    la = float(cfg["training"].get("lambda_align", 0.08))
    lm = float(cfg["training"].get("lambda_mil", 0.35))
    opt.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, 1):
        batch = move(batch, device)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            out = model(batch)
            loss = focal_bce(out["logits"], batch["labels"], pos_weight, gamma)
            loss = loss + la * out["align_loss"] + lm * out["mil_loss"]
            loss = loss / acc
        scaler.scale(loss).backward()
        if step % acc == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        total += loss.item() * acc
    peak_mem = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
    return total / max(1, len(loader)), peak_mem


def append_csv(row, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def run_training(cfg, dataset, model_name="proposed", ablation=None, seed=None,
                 tag=None, output_root="outputs", verbose=False):
    """Train one (model, ablation, seed) configuration and return the metrics."""
    cfg = apply_ablation(cfg, ablation)
    if seed is not None:
        cfg["seed"] = seed
    set_seed(cfg.get("seed", 42))
    device = torch.device(
        "cuda" if torch.cuda.is_available() and cfg["training"].get("device", "cuda") == "cuda" else "cpu"
    )
    output_root = Path(output_root)

    base = Path(cfg["data"]["processed_dir"]) / dataset
    train_ds = WindowDataset(base / "train.pt")
    valid_ds = WindowDataset(base / "valid.pt")
    test_ds = WindowDataset(base / "test.pt")

    bs = int(cfg["training"]["batch_size"])
    nw = cfg["training"].get("num_workers", 0)
    # PyG graph batching is CPU-heavy; overlapping it with GPU compute via
    # worker processes is the difference between minutes and hours per epoch
    # on a multi-million-event capture.
    loader_kw = dict(collate_fn=collate_windows, num_workers=nw, pin_memory=True)
    if nw and int(nw) > 0:
        loader_kw.update(persistent_workers=True,
                         prefetch_factor=int(cfg["training"].get("prefetch_factor", 2)))
    labels = torch.tensor([float(x["label"]) for x in train_ds.samples])
    pos = max(1.0, float(labels.sum()))
    neg = max(1.0, float(len(labels) - labels.sum()))
    # Class imbalance is handled once, through the positive weight of the
    # weighted binary cross entropy. A WeightedRandomSampler is available but
    # off by default: combining sampler + pos_weight + focal loss applies the
    # same correction three times and biases the operating point.
    if bool(cfg["training"].get("use_weighted_sampler", False)):
        sample_w = torch.where(labels > 0, torch.tensor(neg / pos), torch.tensor(1.0))
        sampler = WeightedRandomSampler(sample_w.double(), num_samples=len(sample_w), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, **loader_kw)
    else:
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, **loader_kw)
    valid_loader = DataLoader(valid_ds, batch_size=bs, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, **loader_kw)

    model = build_model(model_name, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]),
                            weight_decay=float(cfg["training"]["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(cfg["training"]["epochs"]))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and cfg["training"].get("amp", True))
    pos_weight = torch.tensor([neg / pos], device=device)

    run = model_name if not ablation else f"{model_name}_{ablation}"
    if tag:
        run = f"{run}_{tag}"
    seed_suffix = f"_s{cfg['seed']}"
    ckpt_dir = output_root / "checkpoints"
    res_dir = output_root / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run}_{dataset}{seed_suffix}_best.pt"

    # Model selection metric: validation F1 is very noisy when the validation
    # split contains few positive windows, so we checkpoint on AUC-PR
    # (average precision) by default.  The *decision threshold* is still chosen
    # to maximise validation F1.
    sel_key = str(cfg["training"].get("model_selection", "auc_pr")).lower()
    sel_metric = {"f1": "f1", "auc_pr": "auc_pr", "auc_roc": "auc_roc"}.get(sel_key, "auc_pr")
    select_by_loss = sel_key in ("loss", "val_loss")
    best = -1.0
    stale = 0
    patience = int(cfg["training"].get("patience", 7))
    history = []
    t0 = time.time()
    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        loss, peak_mem = train_epoch(model, train_loader, opt, scaler, cfg, device, pos_weight)
        sched.step()
        vy, vs = predict(model, valid_loader, device)
        th, _ = best_f1_threshold(vy, vs)
        vm = binary_metrics(vy, vs, th)
        vloss = validation_loss(model, valid_loader, cfg, device, pos_weight)
        history.append({"epoch": epoch, "loss": loss, "valid_loss": vloss,
                        "peak_mem": peak_mem,
                        **{f"valid_{k}": v for k, v in vm.items()}})
        if verbose:
            print(f"    epoch {epoch:02d} loss={loss:.4f} valF1={vm['f1']:.4f}")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        score = -vloss if select_by_loss else float(vm.get(sel_metric, vm["f1"]))
        if score > best:
            best = score
            stale = 0
            torch.save({"model": model.state_dict(), "threshold": th,
                        "epoch": epoch, "cfg": cfg,
                        "selection": {"metric": sel_metric if not select_by_loss else "loss",
                                      "value": score}}, ckpt_path)
        else:
            stale += 1
            if stale >= patience:
                break

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    ty, ts = predict(model, test_loader, device)
    tm = binary_metrics(ty, ts, state["threshold"])
    final = {"dataset": dataset, "method": run, "ablation": ablation or "none",
             "seed": cfg["seed"], "best_epoch": state["epoch"],
             "train_time_sec": time.time() - t0, **tm}
    save_json({"history": history, "final": final}, res_dir / f"{run}_{dataset}{seed_suffix}.json")
    append_csv(final, output_root / "tables" / "overall_performance.csv")
    return final
