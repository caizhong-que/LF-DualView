#!/usr/bin/env python3
"""Dump the event-level consistency results."""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    args = ap.parse_args()
    for ds in args.datasets:
        p = Path(f"outputs/event_consistency_{ds}.json")
        if not p.exists():
            print(f"{ds}: missing {p}")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if ds in d:                     # pilot_event_consistency nests by dataset
            d = d[ds]
        base = d["n_positive"] / d["n_chunks"]
        print(f"--- {ds}: chunks={d['n_chunks']} pos={d['n_positive']} "
              f"base={base:.5f} purity={d.get('pos_chunk_mean_purity')} ---")
        for k in ("event_max", "event_topk", "event_mean"):
            m = d.get(k)
            if m:
                print(f"    {k:12s} AUC-ROC={m['auc_roc']:.4f} AUC-PR={m['auc_pr']:.4f} "
                      f"lift={m['auc_pr']/base:7.1f}x R@1%FPR={m['recall_at_1_fpr']:.4f}")


if __name__ == "__main__":
    main()
