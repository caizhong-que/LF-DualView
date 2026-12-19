#!/usr/bin/env python3
"""Dump the rq1 / rq2 / rq3 metric blocks for a dataset."""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    args = ap.parse_args()
    for ds in args.datasets:
        for tag in ("rq1", "rq2", "rq3_random", "rq3_nodepnce"):
            p = Path(f"outputs/{tag}_{ds}.json")
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            n, pos = d["n_chunks"], d["n_positive"]
            base = pos / n
            print(f"--- {tag}_{ds}: chunks={n} pos={pos} base={base:.5f} "
                  f"trained={d.get('trained')} ---")
            for k in ("consistency", "consistency_shuffled", "graph_only_dev",
                      "text_only_dev", "fused_norm"):
                m = d.get(k)
                if m:
                    print(f"    {k:22s} AUC-ROC={m['auc_roc']:.4f} "
                          f"AUC-PR={m['auc_pr']:.4f} lift={m['auc_pr']/base:8.1f}x "
                          f"R@1%FPR={m['recall_at_1_fpr']:.4f}")
        print()


if __name__ == "__main__":
    main()
