#!/usr/bin/env python3
"""Print the metric blocks of any consistency-result JSON (path given)."""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args()
    for p in args.paths:
        f = Path(p)
        if not f.exists():
            print(f"missing {p}")
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(d, dict) and "n_chunks" not in d:
            d = next((v for v in d.values() if isinstance(v, dict) and "n_chunks" in v), d)
        base = d["n_positive"] / d["n_chunks"]
        print(f"--- {f.name}: chunks={d['n_chunks']} pos={d['n_positive']} "
              f"base={base:.5f} ---")
        rows = [(k, v) for k, v in d.items() if isinstance(v, dict) and "auc_pr" in v]
        for k, v in sorted(rows, key=lambda kv: -kv[1]["auc_pr"]):
            print(f"    {k:22s} AUC-ROC={v['auc_roc']:.4f} AUC-PR={v['auc_pr']:.4f} "
                  f"lift={v['auc_pr']/base:7.1f}x R@1%FPR={v['recall_at_1_fpr']:.4f}")


if __name__ == "__main__":
    main()
