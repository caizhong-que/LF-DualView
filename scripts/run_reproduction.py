#!/usr/bin/env python3
"""Resumable reproduction driver with per-step state and logs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from lf_dualview.paths import work_root

ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = work_root()
PROCESSED = WORK_ROOT / "processed"
OUTPUT = WORK_ROOT / "outputs"
CHECKPOINTS = OUTPUT / "checkpoints"
SCORES = OUTPUT / "scores"
ALIGNMENT = OUTPUT / "alignment"
SHARED = WORK_ROOT / "shared"
CONFIGS = WORK_ROOT / "configs"
LOGS = OUTPUT / "logs"
EXTERNAL = OUTPUT / "external_baselines"
EMBEDDINGS = OUTPUT / "embeddings"
WORK_AUDITS = ROOT / "outputs" / "experiments" / "audits"

BASE_CONFIGS = {
    "cadets": ROOT / "configs" / "cadets_e3_holdout.yaml",
    "theia_sameday": ROOT / "configs" / "theia_e3_sameday.yaml",
    "trace_bh": ROOT / "configs" / "trace_e3_bh.yaml",
}
READERS = {
    "cadets": ("CADETS", "cadets"),
    "theia_sameday": ("THEIA", "theia"),
    "trace_bh": ("TRACE", "trace"),
}
DATASETS = ["cadets", "theia_sameday", "trace_bh"]
SEEDS5 = [42, 123, 456, 789, 2024]
NEW_SEEDS = [11, 101, 777, 2025, 31337]
SEEDS10 = SEEDS5 + NEW_SEEDS
METHODS = ["contrastmatcher", "protrap", "provguard"]


def nonempty(path):
    path = Path(path)
    return path.is_file() and path.stat().st_size > 0


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def write_config(name, overrides=None, mask_identifiers=False,
                 base_name=None):
    if base_name is None:
        base_name = next(
            (key for key in BASE_CONFIGS if name.startswith(key)), None)
    if base_name is None:
        raise ValueError(f"cannot infer base config for {name}")
    with BASE_CONFIGS[base_name].open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    cfg.setdefault("data", {})["processed_dir"] = str(PROCESSED)
    cfg.setdefault("darpa_tc", {})
    reader, raw_subdir = READERS[base_name]
    cfg["darpa_tc"]["reader"] = reader
    cfg["darpa_tc"]["raw_subdir"] = raw_subdir
    cfg.setdefault("preprocessing", {})["mask_identifiers"] = bool(
        mask_identifiers)
    for section, values in (overrides or {}).items():
        cfg.setdefault(section, {}).update(values)
    path = CONFIGS / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


class Queue:
    def __init__(self):
        for path in (
                PROCESSED, OUTPUT, CHECKPOINTS, SCORES, ALIGNMENT,
                SHARED, CONFIGS, LOGS, EXTERNAL, EMBEDDINGS, WORK_AUDITS):
            path.mkdir(parents=True, exist_ok=True)
        self.state_path = WORK_AUDITS / "reproduction_state.json"
        self.log_path = WORK_AUDITS / "run.log"
        self.launcher_path = WORK_AUDITS / "launcher.log"
        self.state = {
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pid": os.getpid(),
            "workspace": str(ROOT),
            "work_root": str(WORK_ROOT),
            "phase": "initializing",
            "current": None,
            "steps_completed": 0,
            "steps_skipped": 0,
            "failed": [],
            "finished": None,
        }
        atomic_json(self.state_path, self.state)

    def log(self, message):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def event(self, phase, current=None):
        self.state["phase"] = phase
        self.state["current"] = current
        atomic_json(self.state_path, self.state)

    def command(self, name, outputs, cmd, allow_fail=False):
        outputs = [Path(path) for path in outputs]
        if outputs and all(nonempty(path) for path in outputs):
            self.state["steps_skipped"] += 1
            atomic_json(self.state_path, self.state)
            self.log(f"SKIP {name}")
            return True
        self.event("running", {"name": name, "command": cmd,
                               "started": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.log(f"RUN  {name}")
        started = time.time()
        env = os.environ.copy()
        env.update({
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        })
        with self.launcher_path.open("a", encoding="utf-8") as handle:
            proc = subprocess.run(
                cmd, cwd=ROOT, env=env, stdout=handle,
                stderr=subprocess.STDOUT)
        elapsed = (time.time() - started) / 60.0
        ok = proc.returncode == 0 and (
            not outputs or all(nonempty(path) for path in outputs))
        if ok:
            self.state["steps_completed"] += 1
            self.log(f"OK   {name} ({elapsed:.1f} min)")
        else:
            failure = {
                "name": name,
                "returncode": proc.returncode,
                "elapsed_minutes": round(elapsed, 2),
                "outputs": [str(path) for path in outputs],
                "command": cmd,
            }
            self.state["failed"].append(failure)
            self.log(f"FAIL {name} rc={proc.returncode} ({elapsed:.1f} min)")
            if not allow_fail:
                self.event("failed", failure)
                raise RuntimeError(f"required step failed: {name}")
        atomic_json(self.state_path, self.state)
        return ok


def training_paths(dataset, variant, seed):
    return {
        "ckpt": CHECKPOINTS / f"{dataset}_{variant}_s{seed}.pt",
        "align": ALIGNMENT / f"{dataset}_{variant}_s{seed}.json",
        "score": SCORES / f"{dataset}_{variant}_s{seed}.json",
        "npz": SCORES / f"{dataset}_{variant}_s{seed}_scores.npz",
    }


def train_and_score(queue, name, dataset, config, seed, variant="aligned",
                    processed_dir=None, ablation=None, batch_size=None):
    paths = training_paths(dataset, variant, seed)
    align_cmd = [
        sys.executable, "scripts/pilot_consistency.py",
        "--config", str(config), "--dataset", dataset,
        "--epochs", "8", "--seed", str(seed), "--splits", "plain",
        "--out", str(paths["align"]), "--out-ckpt", str(paths["ckpt"]),
    ]
    if processed_dir is not None:
        align_cmd += ["--processed-dir", str(processed_dir)]
    if ablation:
        align_cmd += ["--ablation", ablation]
    if batch_size is not None:
        align_cmd += ["--batch-size", str(batch_size)]
    elif dataset.startswith("trace"):
        align_cmd += ["--batch-size", "1"]
    queue.command(
        f"{name}:train", [paths["ckpt"]], align_cmd, allow_fail=False)

    score_cmd = [
        sys.executable, "scripts/label_free_manifold.py",
        "--dataset", dataset, "--ckpt", str(paths["ckpt"]),
        "--out", str(paths["score"]), "--memory", "10",
    ]
    if processed_dir is not None:
        score_cmd += ["--processed-dir", str(processed_dir)]
    if dataset.startswith("trace"):
        score_cmd += [
            "--test-datasets", "trace_attack3", "trace_attack4",
            "--test-processed-dir", str(ROOT / "data" / "processed"),
        ]
    queue.command(
        f"{name}:score", [paths["score"], paths["npz"]],
        score_cmd, allow_fail=False)
    return paths


def prepare_variant(queue, base, name, overrides, mask_identifiers=False):
    config = write_config(
        name, overrides=overrides, mask_identifiers=mask_identifiers,
        base_name=base)
    cache_suffix = "_masked" if mask_identifiers else ""
    event_cache = SHARED / f"{base}_events{cache_suffix}.f16"
    # The full dependency edge sets are >10 GB on disk and pandas expands them
    # beyond the machine's RAM. Rebuild them from the cached event table; this
    # is bounded and avoids a late OOM in every derived experiment.
    dependency_cache = None
    out = PROCESSED / name
    cmd = [
        sys.executable, "scripts/preprocess.py",
        "--config", str(config), "--dataset", name, "--mode", "main",
        "--from-cache", "--cache-dataset", base,
        "--processed-dir", str(PROCESSED),
        "--event-cache", str(event_cache),
        "--no-write-events", "--no-write-samples", "--rebuild",
    ]
    if dependency_cache is not None:
        cmd += ["--dependency-cache", str(dependency_cache)]
    queue.command(
        f"prepare:{name}",
        [out / "train.pt", out / "valid.pt", out / "test.pt"],
        cmd, allow_fail=False)
    return config


def release_processed(dataset):
    """Delete a completed derived split while preserving scores/checkpoints."""
    root = PROCESSED / dataset
    for filename in (
            "samples.pt", "train.pt", "valid.pt", "test.pt", "stats.json",
            "events.parquet", "dependencies.parquet"):
        path = root / filename
        if path.exists():
            path.unlink()
    if root.exists() and not any(root.iterdir()):
        root.rmdir()


def run_snapshot_audits(queue):
    queue.event("audit:snapshot-inputs")
    queue.command(
        "audit:final-score-time",
        [WORK_AUDITS / "final_time_audit.json"],
        [sys.executable, "scripts/audit_final_score_time.py"],
        allow_fail=True)
    queue.command(
        "audit:entity-identifiers",
        [WORK_AUDITS / "entity_audit.json"],
        [sys.executable, "scripts/audit_entity_identifiers.py"],
        allow_fail=True)
    queue.command(
        "audit:cross-dataset-availability",
        [WORK_AUDITS / "cross_dataset_availability.json"],
        [sys.executable, "scripts/audit_cross_dataset_availability.py"],
        allow_fail=True)


def run_primary_seeds(queue):
    queue.event("primary:ten-seed-evaluation")
    for dataset in DATASETS:
        for seed in NEW_SEEDS:
            train_and_score(
                queue, f"primary:{dataset}:s{seed}", dataset,
                BASE_CONFIGS[dataset], seed, variant="aligned")


def run_simplified(queue):
    queue.event("controls:simplified-retraining")
    ablation = "simplified_no_attn_no_depnce"
    for dataset in DATASETS:
        for seed in SEEDS5:
            train_and_score(
                queue, f"simplified:{dataset}:s{seed}", dataset,
                BASE_CONFIGS[dataset], seed, variant=ablation,
                ablation=ablation)


def run_trace_chunk_caps(queue):
    queue.event("sensitivity:trace-chunk-cap")
    base = "trace_bh"
    for cap in (64, 96, 192, 256):
        dataset = f"trace_cap{cap}"
        completed_scores = [
            training_paths(dataset, "aligned", seed)["score"]
            for seed in SEEDS5
        ]
        if all(nonempty(path) for path in completed_scores):
            queue.log(
                f"SKIP trace cap {cap}: all five score artifacts exist; "
                "processed cache was released after completion")
            continue
        config = prepare_variant(
            queue, base, dataset,
            {"preprocessing": {"max_chunk_size": cap}},
            mask_identifiers=False)
        for seed in SEEDS5:
            train_and_score(
                queue, f"cap{cap}:s{seed}", dataset, config, seed,
                processed_dir=PROCESSED)


def run_masked_identity(queue):
    queue.event("controls:entity-id-masking")
    for base in DATASETS:
        dataset = f"{base}_masked"
        completed_scores = [
            training_paths(dataset, "aligned", seed)["score"]
            for seed in SEEDS5
        ]
        if all(nonempty(path) for path in completed_scores):
            queue.log(
                f"SKIP masked {base}: all score artifacts exist; "
                "processed cache was released after completion")
            continue
        config = prepare_variant(
            queue, base, dataset, {}, mask_identifiers=True)
        for seed in SEEDS5:
            train_and_score(
                queue, f"masked:{base}:s{seed}", dataset, config, seed,
                processed_dir=PROCESSED)


def run_external_seeds(queue):
    queue.event("baselines:external-seeds")
    queue.command(
        "external:new-seeds",
        [EXTERNAL / "status.json"],
        [
            sys.executable, "scripts/run_external_baselines.py",
            "--methods", *METHODS,
            "--datasets", *DATASETS,
            "--seeds", *map(str, NEW_SEEDS),
            "--epochs", "8", "--max-train-chunks", "64",
            "--output-root", str(EXTERNAL),
        ],
        allow_fail=True)


def external_checkpoint(method, dataset, seed):
    candidate = EXTERNAL / method / f"{dataset}_s{seed}_model.pt"
    if candidate.exists():
        return candidate
    fallback = (
        ROOT / "outputs" / "experiments" / "external_baselines" / method /
        f"{dataset}_s{seed}_model.pt")
    return fallback if fallback.exists() else None


def lf_checkpoint(dataset, seed):
    candidate = CHECKPOINTS / f"{dataset}_aligned_s{seed}.pt"
    if candidate.exists():
        return candidate
    fallback = (
        ROOT / "outputs" / "experiments" / "checkpoints" /
        f"{dataset}_aligned_s{seed}.pt")
    return fallback if fallback.exists() else None


def export_embeddings(queue):
    queue.event("baselines:common-scorer-export")
    for dataset in DATASETS:
        for seed in SEEDS10:
            ckpt = lf_checkpoint(dataset, seed)
            if ckpt is None:
                continue
            out = EMBEDDINGS / "lf" / f"{dataset}_s{seed}.npz"
            queue.command(
                f"embed:lf:{dataset}:s{seed}", [out],
                [
                    sys.executable, "scripts/extract_embedding_cache.py",
                    "--method", "lf", "--dataset", dataset,
                    "--seed", str(seed), "--ckpt", str(ckpt),
                    "--processed-root", str(ROOT / "data" / "processed"),
                    "--out", str(out),
                ],
                allow_fail=True)
        for method in METHODS:
            for seed in SEEDS10:
                ckpt = external_checkpoint(method, dataset, seed)
                if ckpt is None:
                    continue
                out = EMBEDDINGS / method / f"{dataset}_s{seed}.npz"
                queue.command(
                    f"embed:{method}:{dataset}:s{seed}", [out],
                    [
                        sys.executable,
                        "scripts/extract_embedding_cache.py",
                        "--method", method, "--dataset", dataset,
                        "--seed", str(seed), "--ckpt", str(ckpt),
                        "--processed-root", str(ROOT / "data" / "processed"),
                        "--out", str(out),
                    ],
                    allow_fail=True)


def run_parameter_sensitivity(queue):
    queue.event("sensitivity:parameter-grid")
    alternatives = {
        "window": {
            "cadets": (150, 600),
            "theia_sameday": (30, 120),
            "trace_bh": (30, 120),
        },
        "dep_threshold": {
            "cadets": (48, 68),
            "theia_sameday": (48, 68),
            "trace_bh": (48, 68),
        },
        "merge_dt": {
            "cadets": (60, 600),
            "theia_sameday": (60, 600),
            "trace_bh": (60, 600),
        },
    }
    for parameter, by_dataset in alternatives.items():
        for base, values in by_dataset.items():
            for value in values:
                dataset = f"{base}_{parameter}_{value}"
                completed_scores = [
                    training_paths(dataset, "aligned", seed)["score"]
                    for seed in SEEDS5
                ]
                if all(nonempty(path) for path in completed_scores):
                    queue.log(
                        f"SKIP parameter {dataset}: all score artifacts exist")
                    continue
                if parameter == "window":
                    overrides = {"preprocessing": {
                        "window_sizes_sec": [int(value)],
                        "window_stride_sec": int(value),
                    }}
                elif parameter == "dep_threshold":
                    overrides = {"preprocessing": {
                        "dependency_threshold": float(value) / 100.0,
                    }}
                else:
                    overrides = {"preprocessing": {
                        "chunk_merge_max_dt_sec": int(value),
                    }}
                config = prepare_variant(
                    queue, base, dataset, overrides,
                    mask_identifiers=False)
                for seed in SEEDS5:
                    train_and_score(
                        queue, f"{parameter}:{dataset}:s{seed}",
                        dataset, config, seed, processed_dir=PROCESSED,
                        batch_size=(
                            1 if parameter == "window" and int(value) >= 120
                            else None))
                if all(nonempty(training_paths(
                        dataset, "aligned", seed)["score"])
                       for seed in SEEDS5):
                    release_processed(dataset)


def run_posthoc(queue):
    queue.event("audit:post-hoc-statistics")
    queue.command(
        "summary:final-score-time-10seed",
        [WORK_AUDITS / "final_time_audit_summary.csv"],
        [sys.executable, "scripts/audit_final_score_time.py"],
        allow_fail=True)
    queue.command(
        "summary:entity-audit-10seed",
        [WORK_AUDITS / "entity_audit_runs.csv"],
        [sys.executable, "scripts/audit_entity_identifiers.py"],
        allow_fail=True)
    queue.command(
        "summary:unified-scorers",
        [WORK_AUDITS / "unified_scorers_summary.csv"],
        [
            sys.executable, "scripts/evaluate_unified_scorers.py",
            "--embedding-root", str(EMBEDDINGS),
            "--out", str(WORK_AUDITS / "unified_scorers"),
        ],
        allow_fail=True)
    queue.command(
        "summary:leave-one-entity-out",
        [WORK_AUDITS / "leave_one_entity_out.csv"],
        [
            sys.executable, "scripts/evaluate_leave_one_entity_out.py",
            "--out", str(WORK_AUDITS / "leave_one_entity_out"),
        ],
        allow_fail=True)
    queue.command(
        "summary:parameter-sensitivity",
        [],
        [
            sys.executable, "scripts/summarize_parameter_sensitivity.py",
            "--out", str(WORK_AUDITS / "parameter_sensitivity.csv"),
        ],
        allow_fail=True)
    queue.command(
        "summary:efficiency",
        [WORK_AUDITS / "efficiency.csv"],
        [
            sys.executable, "scripts/measure_efficiency.py",
            "--checkpoint-roots", str(ROOT / "outputs" / "experiments"),
            str(OUTPUT),
            "--out", str(WORK_AUDITS / "efficiency"),
        ],
        allow_fail=True)
    queue.command(
        "summary:case-analysis",
        [WORK_AUDITS / "case_analysis.json"],
        [
            sys.executable, "scripts/analyze_audit_cases.py",
            "--score-roots", str(ROOT / "outputs" / "experiments"),
            str(OUTPUT),
            "--out", str(WORK_AUDITS / "case_analysis.json"),
        ],
        allow_fail=True)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run the resumable LF-DualView training, audit and aggregation "
            "workflow."
        )
    )
    parser.parse_args()
    queue = Queue()
    queue.log("=" * 78)
    queue.log(
        f"reproduction driver pid={os.getpid()} output={WORK_ROOT}")
    try:
        run_snapshot_audits(queue)
        run_primary_seeds(queue)
        run_simplified(queue)
        run_external_seeds(queue)
        run_trace_chunk_caps(queue)
        run_masked_identity(queue)
        export_embeddings(queue)
        run_posthoc(queue)
        run_parameter_sensitivity(queue)
        # Re-run the audit block after sensitivity checks; completed artifacts are skipped,
        # while the corrected leave-one-entity-out analysis is retried.
        run_posthoc(queue)
        queue.command(
            "summary:assemble-audit-report",
            [],
            [sys.executable, "scripts/assemble_audit_results.py"],
            allow_fail=True)
        queue.event("completed", None)
        queue.state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_json(queue.state_path, queue.state)
        queue.log(
            f"finished completed={queue.state['steps_completed']} "
            f"skipped={queue.state['steps_skipped']} "
            f"failed={len(queue.state['failed'])}")
    except Exception as exc:
        queue.state["fatal_error"] = f"{type(exc).__name__}: {exc}"
        queue.state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_json(queue.state_path, queue.state)
        queue.log(f"FATAL {queue.state['fatal_error']}")
        raise
    return 0 if not queue.state["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
