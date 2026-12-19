#!/usr/bin/env python3
"""Wait for the running experiment suite to finish, then run the rest.

Used to queue additional work (e.g. the two-campaign THEIA protocol) behind a
long-running suite without touching it.  The follow-up invocation uses the same
idempotent orchestrator, so everything already completed is skipped and only
the missing stages run.

    python scripts/run_after_suite.py --datasets cadets theia theia_dual trace
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BUSY_KEYS = ("run_all_experiments.py", "scripts/train.py", "scripts/preprocess.py",
             "pilot_consistency.py", "eval_localization.py", "eval_event_level.py",
             "resplit.py", "profile_archives.py", "audit_ground_truth.py")

PS_QUERY = ("Get-CimInstance Win32_Process -Filter \"Name like '%python%'\" | "
            "Select-Object -ExpandProperty CommandLine")


def suite_busy() -> bool:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", PS_QUERY],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return False
    for line in out.splitlines():
        if "run_after_suite.py" in line:
            continue
        if any(k in line for k in BUSY_KEYS):
            return True
    return False


def log(path: Path, msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["cadets", "theia", "theia_dual", "trace"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--poll-sec", type=int, default=60)
    ap.add_argument("--log", default="outputs/run_all.log")
    ap.add_argument("--report", action="store_true",
                    help="after the suite finishes, assemble the final tables "
                         "(summarize_study + check_purity + controlled_eval)")
    args = ap.parse_args()

    logpath = Path(args.log)
    log(logpath, "watcher: waiting for the running suite to finish ...")
    waited = 0
    while suite_busy():
        time.sleep(args.poll_sec)
        waited += args.poll_sec
        if waited % 600 == 0:
            log(logpath, f"watcher: still waiting ({waited//60} min)")
    log(logpath, "watcher: suite idle, starting follow-up run")

    if args.report:
        cmd = [sys.executable, "scripts/final_report.py", "--datasets", *args.datasets]
        log(logpath, "watcher: assembling final report")
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        log(logpath, f"watcher: report finished rc={rc} -> outputs/summary/FINAL_REPORT.md")
        return rc

    cmd = [sys.executable, "scripts/run_all_experiments.py",
           "--datasets", *args.datasets, "--seeds", *[str(s) for s in args.seeds]]
    log(logpath, "watcher: " + " ".join(cmd))
    rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
    log(logpath, f"watcher: follow-up finished rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
