#!/usr/bin/env python3
"""CLI wrapper around :func:`lf_dualview.trainer.run_training`."""

import argparse

from lf_dualview.ablation import model_ablation_names, preprocess_ablation_names
from lf_dualview.common import load_config
from lf_dualview.trainer import run_training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", choices=["proposed", "text_only", "graph_only", "late_fusion"],
                    default="proposed")
    ap.add_argument("--ablation", choices=model_ablation_names(), default=None,
                    help="Model-level ablation. Preprocessing-level ablations "
                         "(re-preprocess first): " + ", ".join(preprocess_ablation_names()))
    ap.add_argument("--seed", type=int, default=None, help="Random seed (overrides config)")
    ap.add_argument("--tag", default=None, help="Optional run-name suffix")
    ap.add_argument("--output-root", default="outputs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    final = run_training(cfg, args.dataset, model_name=args.model, ablation=args.ablation,
                         seed=args.seed, tag=args.tag, output_root=args.output_root, verbose=True)
    print(final)


if __name__ == "__main__":
    main()
