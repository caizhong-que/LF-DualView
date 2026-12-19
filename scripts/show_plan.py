#!/usr/bin/env python3
"""Print the concrete steps the orchestrator will run."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_all_experiments import plan_for  # noqa: E402

ALL = {"audit", "preprocess", "resplit", "main", "ablation",
       "chunking", "consistency", "localize"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cadets", "theia_subj"])
    args = ap.parse_args()
    for ds in args.datasets:
        print(f"=== {ds} ===")
        for name, done, cmd in plan_for(ds, [42], ALL):
            script = next((c for c in cmd if isinstance(c, str) and c.endswith(".py")), "?")
            print(f"  {name:44s} {Path(script).name:26s} -> {Path(str(done[0])).name}")
        print()


if __name__ == "__main__":
    main()
