#!/usr/bin/env python3
"""Summarize primary metrics for every completed dataset run."""

import argparse
import glob
import json
import os
from pathlib import Path


def jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def show(path, title):
    d = jload(path)
    if not d:
        return
    n, pos = d.get("n_chunks"), d.get("n_positive")
    if not n:
        return
    base = pos / n
    print(f"  {title}: chunks={n} pos={pos} ({100*base:.2f}%)")
    rows = [(k, v) for k, v in d.items() if isinstance(v, dict) and "auc_pr" in v]
    rows.sort(key=lambda kv: -max(kv[1].get("auc_pr", 0), 0))
    for k, v in rows:
        print(f"      {k:22s} AUC-ROC={v['auc_roc']:.4f} AUC-PR={v['auc_pr']:.4f} "
              f"lift={v['auc_pr']/base:8.1f}x  R@1%FPR={v['recall_at_1_fpr']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["cadets", "theia", "theia_subj", "trace"])
    args = ap.parse_args()

    for ds in args.datasets:
        print(f"\n================ {ds} ================")
        show(f"outputs/rq1_{ds}.json", "rq1 chunk-level consistency")
        show(f"outputs/rq2_{ds}.json", "rq2 chronological chunking")
        show(f"outputs/rq3_random_{ds}.json", "rq3 untrained encoders")
        show(f"outputs/rq3_nodepnce_{ds}.json", "rq3 no dependency-aware negatives")
        show(f"outputs/event_consistency_{ds}.json", "event-level residual")
        for f in sorted(glob.glob(f"outputs/controlled_{ds}_*.json")):
            d = jload(f)
            if not d:
                continue
            print(f"  {os.path.basename(f)} (source={d.get('source')}):")
            for v in d.get("variants", []):
                print(f"      {v['name']:32s} AUC-ROC={v['auc_roc']:.4f} "
                      f"AUC-PR={v['auc_pr']:.4f} lift={v['lift']:8.1f}x")
        wl = Path(f"outputs/real_{ds}/results")
        if wl.exists():
            print("  window-level supervised baselines:")
            for f in sorted(wl.glob("*.json")):
                d = jload(f)
                x = (d or {}).get("final")
                if x:
                    print(f"      {x['method']:42s} F1={x['f1']:.4f} "
                          f"AUC-ROC={x['auc_roc']:.4f} AUC-PR={x['auc_pr']:.4f}")


if __name__ == "__main__":
    main()
