#!/usr/bin/env python3
"""How large a lift can a *random* scorer achieve with only a few positives?

Given a positive count and prevalence, this script simulates a scorer with no
signal and reports the distribution of the resulting AUC-PR lift.
"""

import argparse

import numpy as np
from sklearn.metrics import average_precision_score


def sim(n_pos, n_neg, n_iter, seed=0):
    rng = np.random.default_rng(seed)
    base = n_pos / (n_pos + n_neg)
    lifts = []
    for _ in range(n_iter):
        y = np.concatenate([np.ones(n_pos, int), np.zeros(n_neg, int)])
        s = rng.random(y.size)                       # pure noise
        lifts.append(average_precision_score(y, s) / base)
    return np.array(lifts), base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", type=int, default=16)
    ap.add_argument("--neg", type=int, default=14401)
    ap.add_argument("--iter", dest="n_iter", type=int, default=4000)
    args = ap.parse_args()

    lifts, base = sim(args.pos, args.neg, args.n_iter)
    print(f"random scorer, n_pos={args.pos}, n_neg={args.neg} "
          f"(base rate {base:.5f}), {args.n_iter} draws")
    for q in (50, 75, 90, 95, 99, 99.9):
        print(f"  p{q:<5} lift = {np.quantile(lifts, q/100):8.1f}x")
    print(f"  max    lift = {lifts.max():8.1f}x")
    print(f"  P(lift >= 80.7x) = {np.mean(lifts >= 80.7):.4f}")


if __name__ == "__main__":
    main()
