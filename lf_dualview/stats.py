"""Significance testing and confidence intervals for experiment tables.

High-impact venues expect more than mean +/- std: they expect paired tests
between methods evaluated on the same seeds and an effect size.  The
underlying unit of observation here is one (dataset, method, seed) run.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def bootstrap_ci(values: Sequence[float], n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0):
    """Percentile bootstrap confidence interval for the mean."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta effect size in [-1, 1]."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    gt = sum((x > y) for x in a for y in b)
    lt = sum((x < y) for x in a for y in b)
    return (gt - lt) / (a.size * b.size)


def paired_test(a: Sequence[float], b: Sequence[float]):
    """Wilcoxon signed-rank test on paired seeds (``a`` vs ``b``).

    Returns ``(statistic, p_value, n_pairs)``.  If SciPy is unavailable, or the
    sample is degenerate, a NaN p-value is returned rather than a fabricated
    one.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = min(a.size, b.size)
    if n < 5:
        return float("nan"), float("nan"), n
    try:
        from scipy.stats import wilcoxon
    except Exception:
        return float("nan"), float("nan"), n
    diff = a[:n] - b[:n]
    if np.allclose(diff, 0.0):
        return 0.0, 1.0, n
    try:
        res = wilcoxon(a[:n], b[:n])
        return float(res.statistic), float(res.pvalue), n
    except Exception:
        return float("nan"), float("nan"), n


def format_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-3:
        return "<0.001"
    return f"{p:.3f}"


def significance_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""
