#!/usr/bin/env python3
"""Run the full experiment suite in order, resuming where it left off.

Every stage is guarded by an artifact check, so the script can be stopped at
any point (crash, power loss, closed window) and restarted: completed work is
skipped and only the missing pieces are recomputed.

    python scripts/run_all_experiments.py --datasets cadets theia trace --seeds 42
    python scripts/run_all_experiments.py --datasets theia --stages preprocess resplit
    python scripts/run_all_experiments.py --datasets cadets --force

The companion `run_all_experiments.bat` is a thin wrapper so it can be
double-clicked on Windows.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODELS = ["text_only", "graph_only", "late_fusion", "proposed"]
ABLATIONS = ["no_graph", "no_event_attention", "no_chunk_gnn", "no_text",
             "no_context_text", "no_alignment", "no_dep_weighted_nce", "no_mil"]
CHUNKING_ABL = "no_dependency_aware_chunking"

CONFIGS = {
    "cadets": "configs/cadets_e3.yaml",
    "theia": "configs/theia_e3.yaml",
    # wide, temporally controlled THEIA evaluation: 4 contiguous segments,
    # campaign interior, 9.5 h of benign activity after it
    "theia_wide": "configs/theia_e3_wide.yaml",
    # 04-10 campaign with the same audited label rule as every other platform
    "theia_subj": "configs/theia_e3_subj.yaml",
    # two-campaign (chronological) protocol: train on the 04-10 campaign,
    # test on the 04-12 campaign -- the cross-campaign generalisation result
    "theia_dual": "configs/theia_e3_dual.yaml",
    "trace": "configs/trace_e3.yaml",
    "synthetic": "configs/synthetic.yaml",
}

# dataset name -> folder under data/raw (variants share a platform's raw data)
RAW_DIRS = {"theia_dual": "theia", "theia_wide": "theia", "theia_subj": "theia"}


class Runner:
    def __init__(self, log_path: Path, force=False):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.force = force
        self.failures = []
        self.skipped = 0
        self.ran = 0

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def done(self, paths):
        return all(Path(p).exists() and Path(p).stat().st_size > 0 for p in paths)

    def step(self, name, done_paths, cmd, allow_fail=True):
        if not self.force and self.done(done_paths):
            self.skipped += 1
            self.log(f"SKIP  {name}")
            return True
        self.log(f"RUN   {name}")
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=str(ROOT))
            code = proc.returncode
        except Exception as exc:                      # noqa: BLE001
            self.log(f"ERROR {name}: {exc}")
            code = -1
        dt = time.time() - t0
        if code == 0 and self.done(done_paths):
            self.ran += 1
            self.log(f"OK    {name}  ({dt/60:.1f} min)")
            return True
        self.log(f"FAIL  {name}  rc={code}  ({dt/60:.1f} min)")
        self.failures.append(name)
        if not allow_fail:
            raise SystemExit(f"required stage failed: {name}")
        return False


def plan_for(ds, seeds, stages):
    cfg = CONFIGS[ds]
    proc = Path("data/processed") / ds
    runs = Path("outputs") / f"real_{ds}" / "results"
    steps = []

    # platform-level audits only: a *variant* dataset (e.g. theia_dual) shares
    # another platform's raw data, and the audit scripts resolve ground truth
    # from the platform name.
    if "audit" in stages and ds not in RAW_DIRS:
        steps.append((f"{ds}:audit",
                      [f"outputs/audit/profile_{ds}.json"],
                      [sys.executable, "scripts/profile_archives.py", "--dataset", ds]))
        steps.append((f"{ds}:ground-truth-audit",
                      [f"outputs/audit/gt_{ds}/ground_truth_audit.json"],
                      [sys.executable, "scripts/audit_ground_truth.py", "--dataset", ds,
                       "--out", f"outputs/audit/gt_{ds}"]))

    if "preprocess" in stages:
        steps.append((f"{ds}:preprocess",
                      [str(proc / "samples.pt")],
                      [sys.executable, "scripts/preprocess.py", "--config", cfg,
                       "--dataset", ds, "--mode", "main", "--rebuild"]))

    if "resplit" in stages:
        steps.append((f"{ds}:resplit",
                      [str(proc / "train.pt"), str(proc / "valid.pt"), str(proc / "test.pt")],
                      [sys.executable, "scripts/resplit.py", "--config", cfg, "--dataset", ds]))

    if "main" in stages:
        for model in MODELS:
            for seed in seeds:
                out = runs / f"{model}_{ds}_{ds}_s{seed}.json"
                steps.append((f"{ds}:main:{model}:s{seed}", [str(out)],
                              [sys.executable, "scripts/train.py", "--config", cfg,
                               "--dataset", ds, "--model", model, "--seed", str(seed),
                               "--tag", ds, "--output-root", f"outputs/real_{ds}"]))

    if "ablation" in stages:
        for abl in ABLATIONS:
            for seed in seeds[:1]:
                out = runs / f"proposed_{abl}_{ds}_{ds}_s{seed}.json"
                steps.append((f"{ds}:ablation:{abl}", [str(out)],
                              [sys.executable, "scripts/train.py", "--config", cfg,
                               "--dataset", ds, "--model", "proposed",
                               "--ablation", abl, "--seed", str(seed),
                               "--tag", ds, "--output-root", f"outputs/real_{ds}"]))

    if "chunking" in stages:
        alt = Path("data/processed") / f"{ds}__{CHUNKING_ABL}"
        steps.append((f"{ds}:preprocess:{CHUNKING_ABL}",
                      [str(alt / "samples.pt")],
                      [sys.executable, "scripts/preprocess.py", "--config", cfg,
                       "--dataset", ds, "--mode", "main", "--rebuild",
                       "--from-cache", "--ablation", CHUNKING_ABL]))
        steps.append((f"{ds}:resplit:{CHUNKING_ABL}",
                      [str(alt / "test.pt")],
                      [sys.executable, "scripts/resplit.py", "--config", cfg,
                       "--dataset", f"{ds}__{CHUNKING_ABL}"]))

    if "consistency" in stages:
        steps.append((f"{ds}:rq1-consistency",
                      [f"outputs/rq1_{ds}.json"],
                      [sys.executable, "scripts/pilot_consistency.py", "--config", cfg,
                       "--dataset", ds, "--epochs", "8", "--seed", str(seeds[0]),
                       "--out", f"outputs/rq1_{ds}.json"]))
        # event-level alignment training (multi-granularity objective)
        steps.append((f"{ds}:attach-event-embeddings",
                      [str(proc / "train_ev.pt"), str(proc / "test_ev.pt")],
                      [sys.executable, "scripts/attach_event_embeddings.py",
                       "--dataset", ds]))
        steps.append((f"{ds}:rq1-event-alignment",
                      [f"outputs/pilot_model_{ds}_full_trained_ev.pt"],
                      [sys.executable, "scripts/pilot_consistency.py", "--config", cfg,
                       "--dataset", ds, "--epochs", "8", "--seed", str(seeds[0]),
                       "--event-align", "--out", f"outputs/ec_{ds}.json"]))
        steps.append((f"{ds}:event-consistency",
                      [f"outputs/event_consistency_{ds}.json"],
                      [sys.executable, "scripts/pilot_event_consistency.py",
                       "--datasets", ds, "--out", f"outputs/event_consistency_{ds}.json"]))
        steps.append((f"{ds}:time-controlled",
                      [f"outputs/controlled_{ds}.json"],
                      [sys.executable, "scripts/controlled_eval.py",
                       "--dataset", ds, "--out", f"outputs/controlled_{ds}.json"]))
        steps.append((f"{ds}:rq2-chrono",
                      [f"outputs/rq2_{ds}.json"],
                      [sys.executable, "scripts/pilot_consistency.py", "--config", cfg,
                       "--dataset", f"{ds}__{CHUNKING_ABL}", "--epochs", "8",
                       "--seed", str(seeds[0]), "--out", f"outputs/rq2_{ds}.json"]))
        steps.append((f"{ds}:rq3-random",
                      [f"outputs/rq3_random_{ds}.json"],
                      [sys.executable, "scripts/pilot_consistency.py", "--config", cfg,
                       "--dataset", ds, "--no-train", "--seed", str(seeds[0]),
                       "--out", f"outputs/rq3_random_{ds}.json"]))
        steps.append((f"{ds}:rq3-no-dep-nce",
                      [f"outputs/rq3_nodepnce_{ds}.json"],
                      [sys.executable, "scripts/pilot_consistency.py", "--config", cfg,
                       "--dataset", ds, "--epochs", "8", "--seed", str(seeds[0]),
                       "--ablation", "no_dep_weighted_nce",
                       "--out", f"outputs/rq3_nodepnce_{ds}.json"]))

    if "localize" in stages:
        ckpt = Path("outputs") / f"real_{ds}" / "checkpoints" / f"proposed_{ds}_{ds}_s{seeds[0]}_best.pt"
        steps.append((f"{ds}:chunk-localization",
                      [f"outputs/localization_{ds}.json"],
                      [sys.executable, "scripts/eval_localization.py", "--config", cfg,
                       "--dataset", ds, "--model", "proposed", "--ckpt", str(ckpt),
                       "--out", f"outputs/localization_{ds}.json"]))
        steps.append((f"{ds}:event-localization",
                      [f"outputs/event_level_{ds}.json"],
                      [sys.executable, "scripts/eval_event_level.py", "--config", cfg,
                       "--dataset", ds, "--model", "proposed", "--ckpt", str(ckpt),
                       "--attribution", "grad",
                       "--out", f"outputs/event_level_{ds}.json"]))

    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["cadets", "theia", "theia_subj", "trace"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--stages", nargs="+", default=[
        "audit", "preprocess", "resplit", "main", "ablation",
        "chunking", "consistency", "localize"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--log", default="outputs/run_all.log")
    args = ap.parse_args()

    r = Runner(Path(args.log), force=args.force)
    r.log("=" * 70)
    r.log(f"datasets={args.datasets} seeds={args.seeds} stages={args.stages}")
    for ds in args.datasets:
        if ds not in CONFIGS:
            r.log(f"unknown dataset {ds}, skipping")
            continue
        raw = Path("data/raw") / RAW_DIRS.get(ds, ds)
        if not raw.exists():
            r.log(f"SKIP  {ds}: no raw data at {raw}")
            continue
        r.log(f"--- dataset {ds} ---")
        for name, done_paths, cmd in plan_for(ds, args.seeds, set(args.stages)):
            r.step(name, done_paths, cmd)

    r.log("-" * 70)
    r.log(f"done. ran={r.ran} skipped={r.skipped} failed={len(r.failures)}")
    if r.failures:
        r.log("failed stages: " + ", ".join(r.failures))
    return 1 if r.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
