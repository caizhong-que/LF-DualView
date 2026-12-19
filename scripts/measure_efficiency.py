#!/usr/bin/env python3
"""Measure inference throughput, latency, memory and resource use."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lf_dualview.paths import output_root

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lf_dualview.dataset import WindowDataset, collate_windows
from lf_dualview.trainer import build_model, move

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


def checkpoint(method, dataset, seed, roots):
    if method == "lf":
        for root in roots:
            path = root / "checkpoints" / f"{dataset}_aligned_s{seed}.pt"
            if path.exists():
                return path
    else:
        for root in roots:
            path = (root / "external_baselines" / method /
                    f"{dataset}_s{seed}_model.pt")
            if path.exists():
                return path
    return None


def build(method, path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    if method == "lf":
        model = build_model("proposed", cfg)
    else:
        from run_graph_baselines import GraphContrastiveBaseline
        model = GraphContrastiveBaseline(cfg, cfg["model"]["hidden_dim"])
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def measure(model, method, samples, device, max_windows=30, warmup=3):
    ds = WindowDataset.__new__(WindowDataset)
    ds.samples = samples[:max_windows]
    loader = DataLoader(
        ds, batch_size=1, shuffle=False, collate_fn=collate_windows,
        num_workers=0, pin_memory=device.type == "cuda")
    with torch.no_grad():
        for index, batch in enumerate(loader):
            batch = move(batch, device)
            if method == "lf":
                model(batch)
            else:
                model.encode(batch["graphs"])
            if index + 1 >= warmup:
                break
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    try:
        import psutil
        process = psutil.Process(os.getpid())
        rss_before = process.memory_info().rss
        cpu_before = process.cpu_times()
    except Exception:
        process = None
        rss_before = 0
        cpu_before = None
    started = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            batch = move(batch, device)
            if method == "lf":
                model(batch)
            else:
                model.encode(batch["graphs"])
    elapsed = time.perf_counter() - started
    if device.type == "cuda":
        torch.cuda.synchronize()
    if process is not None:
        rss_after = process.memory_info().rss
        cpu_after = process.cpu_times()
        rss_peak = max(rss_before, rss_after)
        cpu_seconds = ((cpu_after.user + cpu_after.system)
                       - (cpu_before.user + cpu_before.system))
    else:
        rss_peak = 0
        cpu_seconds = float("nan")
    n_windows = len(ds)
    n_chunks = sum(len(sample["chunks"]) for sample in ds.samples)
    n_events = sum(len(chunk["event_ids"])
                   for sample in ds.samples for chunk in sample["chunks"])
    gpu_peak = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
        if device.type == "cuda" else 0.0)
    return {
        "windows": n_windows,
        "chunks": n_chunks,
        "events": n_events,
        "elapsed_sec": elapsed,
        "latency_ms_per_window": 1000.0 * elapsed / max(1, n_windows),
        "windows_per_sec": n_windows / max(elapsed, 1e-12),
        "chunks_per_sec": n_chunks / max(elapsed, 1e-12),
        "events_per_sec": n_events / max(elapsed, 1e-12),
        "peak_gpu_allocated_gb": float(gpu_peak),
        "process_rss_gb": float(rss_peak / (1024 ** 3)),
        "cpu_seconds": float(cpu_seconds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--methods", nargs="+", default=[
        "lf", "contrastmatcher", "protrap", "provguard"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--processed-root", default="data/processed")
    ap.add_argument("--checkpoint-roots", nargs="+", default=[
        "outputs/experiments",
        str(output_root()),
    ])
    ap.add_argument("--max-windows", type=int, default=30)
    ap.add_argument("--out", default="outputs/experiments/audits/efficiency")
    args = ap.parse_args()
    processed_root = Path(args.processed_root)
    roots = [Path(path) for path in args.checkpoint_roots]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for dataset in args.datasets:
        samples = test_samples(dataset, processed_root)
        for method in args.methods:
            path = checkpoint(method, dataset, args.seed, roots)
            if path is None:
                continue
            model = build(method, path, device)
            values = measure(
                model, method, samples, device,
                max_windows=args.max_windows)
            rows.append({
                "dataset": dataset,
                "method": method,
                "seed": args.seed,
                "checkpoint": str(path),
                "device": str(device),
                "torch_version": torch.__version__,
                **values,
            })
            print(f"{dataset:14s} {method:16s} "
                  f"{values['latency_ms_per_window']:.1f} ms/window "
                  f"{values['events_per_sec']:.0f} events/s")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(dict.fromkeys(
                key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    out.with_suffix(".json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
