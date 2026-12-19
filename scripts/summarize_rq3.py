#!/usr/bin/env python3
"""Summarise the RQ3 modality / alignment ablation runs."""

import argparse
import glob
import json
import os

MODES = ["consistency", "consistency_shuffled", "graph_only_dev",
         "text_only_dev", "fused_norm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs")
    ap.add_argument("--pattern", default="rq3_*.json")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(args.dir, args.pattern))):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        rows.append((os.path.basename(f)[:-5], d))
    if not rows:
        print("no runs found")
        return

    if args.markdown:
        print("| Run | Score | AUC-ROC | AUC-PR | pos rate | lift | R@1%FPR |")
        print("|---|---|---|---|---|---|---|")
        for name, d in rows:
            pr = d["n_positive"] / max(1, d["n_chunks"])
            for mode in MODES:
                m = d.get(mode)
                if not m:
                    continue
                print(f"| {name} | {mode} | {m['auc_roc']:.4f} | {m['auc_pr']:.4f} | "
                      f"{pr:.5f} | {m['auc_pr']/pr:.1f}x | {m['recall_at_1_fpr']:.4f} |")
        return

    print(f"{'run':20s}{'score':22s}{'AUC-ROC':>9s}{'AUC-PR':>9s}{'lift':>8s}{'R@1%FPR':>9s}")
    for name, d in rows:
        pr = d["n_positive"] / max(1, d["n_chunks"])
        for mode in MODES:
            m = d.get(mode)
            if not m:
                continue
            print(f"{name[:19]:20s}{mode:22s}{m['auc_roc']:>9.4f}{m['auc_pr']:>9.4f}"
                  f"{m['auc_pr']/pr:>7.1f}x{m['recall_at_1_fpr']:>9.4f}")
        print()


if __name__ == "__main__":
    main()
