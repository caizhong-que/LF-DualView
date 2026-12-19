#!/usr/bin/env python3
"""Module-by-module validation of the LF-DualView framework.

The DARPA TC corpora are not part of the repository, so this harness runs the
*complete* pipeline -- dependency construction, closure, chunking, graph and
text encoding, alignment, aggregation, MIL -- on a controllable synthetic
provenance stream (:mod:`lf_dualview.synthetic`).  It answers the single
question the ablation analysis requires:

    does turning module X off measurably hurt detection?

and it produces a ready-to-paste Markdown table.  Run it before any
full-dataset experiment: a module that does nothing on synthetic data will not
do anything on THEIA either.

Usage
-----
    python scripts/module_validation.py --config configs/synthetic.yaml \
        --dataset synthetic --seeds 42 123 456
"""

from __future__ import annotations

import argparse
import json
import statistics as stats
import sys
from pathlib import Path

import numpy as np

# allow "python scripts/module_validation.py" as well as "-m scripts.module_validation"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lf_dualview.ablation import (
    ABLATIONS,
    apply_ablation,
    label_of,
    model_ablation_names,
    preprocess_ablation_names,
)
from lf_dualview.common import load_config
from lf_dualview.trainer import run_training
from scripts.preprocess import preprocess_dataset


METRICS = ["auc_roc", "auc_pr", "f1", "precision", "recall",
           "recall_at_1_fpr", "recall_at_0_1_fpr", "mcc"]

BASELINES = [
    ("text_only", None, "Transformer (text-only)"),
    ("graph_only", None, "R-GCN (graph-only)"),
    ("late_fusion", None, "Full-window graph-text (late fusion)"),
]


def _aggregate(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))


def _fmt(rows, key, dec=4):
    m, s = _aggregate(rows, key)
    if np.isnan(m):
        return "-"
    if s < 1e-9:
        return f"{m:.{dec}f}"
    return f"{m:.{dec}f}±{s:.{dec}f}"


def main():
    ap = argparse.ArgumentParser(description="Module-by-module validation on synthetic provenance data")
    ap.add_argument("--config", default="configs/synthetic.yaml")
    ap.add_argument("--dataset", default="synthetic")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--out", default="outputs/module_validation")
    ap.add_argument("--source", default=None, choices=[None, "synthetic", "darpa"],
                    help="Data source (default: synthetic for dataset 'synthetic', else darpa)")
    ap.add_argument("--skip-preprocess", action="store_true")
    ap.add_argument("--only", default=None,
                    help="Comma-separated subset of configurations to run "
                         "(keys: full, baselines, model_ablation, preprocess_ablation)")
    ap.add_argument("--emit-attack-evidence", action="store_true",
                    help="Reproduce the DARPA label-leakage setting as a control.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = args.source or ("synthetic" if args.dataset == "synthetic" else "darpa")
    only = {x.strip() for x in args.only.split(",")} if args.only else {"full", "baselines",
                                                                       "model_ablation",
                                                                       "preprocess_ablation"}
    if args.emit_attack_evidence:
        cfg.setdefault("synthetic", {})["emit_attack_evidence"] = True
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1) Preprocess the full configuration and each preprocessing ablation
    # ------------------------------------------------------------------ #
    variants = [None] + (preprocess_ablation_names() if "preprocess_ablation" in only else [])
    if not args.skip_preprocess:
        for name in variants:
            vcfg = apply_ablation(cfg, name) if name else cfg
            print(f"\n[preprocess] variant={name or 'full'}")
            preprocess_dataset(vcfg, mode="main", rebuild=True,
                               dataset=args.dataset, source=source)

    # ------------------------------------------------------------------ #
    # 2) Train every configuration
    # ------------------------------------------------------------------ #
    results = {}

    def run(label, model, ablation, dataset_name, tag=None):
        rows = []
        for seed in args.seeds:
            print(f"\n[train] {label} seed={seed}")
            final = run_training(cfg, dataset_name, model_name=model, ablation=ablation,
                                 seed=seed, tag=tag, output_root=str(out_root))
            rows.append(final)
            print(f"    -> F1={final['f1']:.4f}  AUC-PR={final['auc_pr']:.4f}")
        results[label] = rows

    # baselines (single-modality / naive fusion)
    tag = args.dataset
    if "baselines" in only:
        for model, abl, label in BASELINES:
            run(label, model, abl, args.dataset, tag=tag)

    # full model
    run("Proposed (full)", "proposed", None, args.dataset, tag=tag)

    # model-level ablations
    if "model_ablation" in only:
        for name in model_ablation_names():
            run(f"Proposed {label_of(name)}", "proposed", name, args.dataset, tag=tag)

    # preprocessing-level ablations
    if "preprocess_ablation" in only:
        for name in preprocess_ablation_names():
            run(f"Proposed {label_of(name)}", "proposed", None, f"{args.dataset}__{name}",
                tag=f"{tag}_{name}")

    # ------------------------------------------------------------------ #
    # 3) Report
    # ------------------------------------------------------------------ #
    full_f1 = _aggregate(results["Proposed (full)"], "f1")[0]
    order = (["Proposed (full)"]
             + [f"Proposed {label_of(n)}" for n in preprocess_ablation_names()]
             + [f"Proposed {label_of(n)}" for n in model_ablation_names()]
             + [label for _, _, label in BASELINES])

    lines = []
    lines.append(f"# Module validation on synthetic provenance data\n")
    lines.append(f"- seeds: {args.seeds}")
    lines.append(f"- label leakage mode: {'ON (DARPA-style, control)' if args.emit_attack_evidence else 'OFF'}\n")
    header = "| Configuration | F1 | AUC-PR | AUC-ROC | Recall@1%FPR | Recall@0.1%FPR | ΔF1 |"
    sep = "|---|---|---|---|---|---|---|"
    lines.append(header)
    lines.append(sep)
    for k in order:
        if k not in results:
            continue
        rows = results[k]
        f1m = _aggregate(rows, "f1")[0]
        delta = "-" if (k == "Proposed (full)" or np.isnan(f1m)) else f"{f1m - full_f1:+.4f}"
        lines.append(
            f"| {k} | {_fmt(rows, 'f1')} | {_fmt(rows, 'auc_pr')} | {_fmt(rows, 'auc_roc')} | "
            f"{_fmt(rows, 'recall_at_1_fpr')} | {_fmt(rows, 'recall_at_0_1_fpr')} | {delta} |"
        )
    report = "\n".join(lines) + "\n"
    (out_root / "module_validation.md").write_text(report, encoding="utf-8")
    (out_root / "module_validation.json").write_text(
        json.dumps({k: v for k, v in results.items()}, indent=2, default=float), encoding="utf-8")
    print("\n" + report)
    print(f"Saved -> {out_root/'module_validation.md'}")


if __name__ == "__main__":
    main()
