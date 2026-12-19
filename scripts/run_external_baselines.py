#!/usr/bin/env python3
"""Resumable same-protocol queue for three controlled contrastive baselines."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = {
    "cadets": "configs/cadets_e3_holdout.yaml",
    "theia_sameday": "configs/theia_e3_sameday.yaml",
    "trace_bh": "configs/trace_e3_bh.yaml",
}
METHODS = ["contrastmatcher", "protrap", "provguard"]
DATASETS = ["cadets", "theia_sameday", "trace_bh"]
SEEDS = [42, 123, 456, 789, 2024]


def nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def job_paths(root: Path, method: str, dataset: str, seed: int):
    stem = root / method / f"{dataset}_s{seed}"
    return {
        "json": stem.with_suffix(".json"),
        "npz": stem.parent / f"{dataset}_s{seed}_scores.npz",
        "ckpt": stem.parent / f"{dataset}_s{seed}_model.pt",
    }


def valid_result(path: Path, method: str, dataset: str, seed: int) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    if (data.get("method"), data.get("dataset"), int(data.get("seed", -1))) != (
            method, dataset, seed):
        return False
    for key in ("auc_roc", "auc_pr", "lift", "recall_at_1_fpr"):
        value = data.get(key)
        if value is None or not math.isfinite(float(value)):
            return False
    return True


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-train-chunks", type=int, default=64)
    ap.add_argument("--max-train-windows", type=int, default=None)
    ap.add_argument("--output-root", default="outputs/experiments/external_baselines")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / "run.log"
    status_path = root / "status.json"
    pid_path = root / "queue.pid"
    pid_path.write_text(str(os.getpid()), encoding="ascii")

    def log(message: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    jobs = [(m, d, s) for m in args.methods
            for d in args.datasets for s in args.seeds]
    state = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pid": os.getpid(),
        "epochs": args.epochs,
        "max_train_chunks": args.max_train_chunks,
        "total": len(jobs),
        "completed": 0,
        "skipped": 0,
        "failed": [],
        "current": None,
        "finished": None,
    }
    write_json(status_path, state)
    log("=" * 78)
    log(f"external baseline queue total={len(jobs)} epochs={args.epochs} "
        f"max_train_chunks={args.max_train_chunks}")

    try:
        for index, (method, dataset, seed) in enumerate(jobs, start=1):
            paths = job_paths(root, method, dataset, seed)
            if (not args.force and all(nonempty(paths[k])
                                       for k in ("json", "npz", "ckpt"))
                    and valid_result(paths["json"], method, dataset, seed)):
                state["skipped"] += 1
                state["completed"] = index
                write_json(status_path, state)
                log(f"SKIP {index}/{len(jobs)} {method} {dataset} s{seed}")
                continue

            state["current"] = {
                "method": method, "dataset": dataset, "seed": seed,
                "index": index, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            write_json(status_path, state)
            log(f"RUN  {index}/{len(jobs)} {method} {dataset} s{seed}")
            cmd = [
                sys.executable, "scripts/run_graph_baselines.py",
                "--config", CONFIGS[dataset],
                "--dataset", dataset,
                "--method", method,
                "--seed", str(seed),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--max-train-chunks", str(args.max_train_chunks),
                "--out", str(paths["json"]),
                "--ckpt", str(paths["ckpt"]),
            ]
            if args.max_train_windows is not None:
                cmd += ["--max-train-windows", str(args.max_train_windows)]
            env = os.environ.copy()
            env.update({
                "PYTHONUNBUFFERED": "1",
            })
            started = time.time()
            with log_path.open("a", encoding="utf-8") as handle:
                proc = subprocess.run(
                    cmd, cwd=ROOT, env=env, stdout=handle,
                    stderr=subprocess.STDOUT)
            elapsed = (time.time() - started) / 60.0
            ok = (proc.returncode == 0
                  and valid_result(paths["json"], method, dataset, seed)
                  and nonempty(paths["npz"]) and nonempty(paths["ckpt"]))
            if ok:
                log(f"DONE {method} {dataset} s{seed} ({elapsed:.1f} min)")
            else:
                failure = {
                    "method": method, "dataset": dataset, "seed": seed,
                    "returncode": proc.returncode,
                    "elapsed_minutes": round(elapsed, 2),
                }
                state["failed"].append(failure)
                log(f"FAIL {method} {dataset} s{seed} "
                    f"rc={proc.returncode} ({elapsed:.1f} min)")
            state["completed"] = index
            state["current"] = None
            write_json(status_path, state)
    finally:
        state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        state["current"] = None
        write_json(status_path, state)
        pid_path.unlink(missing_ok=True)
        log(f"finished completed={state['completed']}/{state['total']} "
            f"skipped={state['skipped']} failed={len(state['failed'])}")
    return 1 if state["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
