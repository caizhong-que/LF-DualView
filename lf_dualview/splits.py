"""Train, validation and test splitting strategies.

The chronological strategy orders windows by time and assigns contiguous
training, validation and test intervals. A blocked randomized strategy is
also available for cases where the available campaign coverage requires class
preservation. Both strategies are explicit so their temporal properties can
be measured separately.
"""

from __future__ import annotations

import random
from typing import List, Sequence


def chronological_split(samples: Sequence[dict], test_size=0.20, valid_size=0.15):
    """Split by window start time without shuffling."""
    ordered = sorted(samples, key=lambda s: float(s["start"]))
    n = len(ordered)
    if n <= 2:
        return list(ordered), [], []
    n_test = max(1, round(n * test_size))
    n_valid = max(1, round(n * valid_size))
    n_train = max(1, n - n_test - n_valid)
    train = ordered[:n_train]
    valid = ordered[n_train:n_train + n_valid]
    test = ordered[n_train + n_valid:]
    return _report(train, valid, test, "chronological")


def block_split(samples: Sequence[dict], test_size=0.20, valid_size=0.15,
                random_state=42, block_sec=300):
    """Legacy randomized block-stratified split (retained for comparison)."""
    n = len(samples)
    if n <= 1:
        return list(samples), [], []
    block_map = {}
    for idx, s in enumerate(samples):
        bid = int(float(s["start"]) / block_sec)
        block_map.setdefault(bid, []).append(idx)

    def _stratum(r):
        if r == 0.0:
            return 0
        if r < 0.1:
            return 1
        if r < 0.3:
            return 2
        if r < 0.6:
            return 3
        return 4

    strata = {}
    for bid, indices in block_map.items():
        pos = sum(1 for i in indices if samples[i]["label"] == 1)
        ratio = pos / len(indices) if indices else 0.0
        strata.setdefault(_stratum(ratio), []).append({"indices": indices})

    rng = random.Random(random_state)
    train_idx, val_idx, test_idx = [], [], []
    for sid in sorted(strata):
        blocks = strata[sid]
        if len(blocks) < 3 and len(strata) > 1:
            others = [k for k in strata if k != sid and len(strata[k]) >= 3]
            if others:
                target = min(others, key=lambda k: abs(k - sid))
                strata[target].extend(blocks)
                continue
        rng.shuffle(blocks)
        nb = len(blocks)
        n_tr = max(1, round(nb * (1 - test_size - valid_size)))
        n_vl = max(1, round(nb * valid_size))
        for i, b in enumerate(blocks):
            if i < n_tr:
                train_idx.extend(b["indices"])
            elif i < n_tr + n_vl:
                val_idx.extend(b["indices"])
            else:
                test_idx.extend(b["indices"])
    train = [samples[i] for i in train_idx]
    valid = [samples[i] for i in val_idx]
    test = [samples[i] for i in test_idx]
    return _report(train, valid, test, "block-stratified")


def _report(train: List[dict], valid: List[dict], test: List[dict], name: str):
    def pos(x):
        return sum(int(s.get("label", 0)) for s in x)

    print(f"  {name} split: train={len(train)}(+{pos(train)})"
          f"  valid={len(valid)}(+{pos(valid)})"
          f"  test={len(test)}(+{pos(test)})")
    return train, valid, test


def split_samples(samples, cfg):
    """Dispatch on ``preprocessing.split_mode`` (default: chronological)."""
    p = cfg.get("preprocessing", {})
    mode = str(p.get("split_mode", "chronological")).lower()
    kw = dict(test_size=float(p.get("test_size", 0.20)),
              valid_size=float(p.get("valid_size", 0.15)))
    if mode in ("stratified", "random_stratified"):
        return stratified_split(samples, random_state=int(cfg.get("seed", 42)), **kw)
    if mode in ("benign_holdout", "attack_holdout", "campaign_holdout"):
        return benign_holdout_split(samples, p)
    if mode in ("post_attack_holdout", "reverse_benign_holdout"):
        return post_attack_holdout_split(samples, p)
    if mode in ("block", "random", "block_stratified"):
        return block_split(samples, random_state=int(cfg.get("seed", 42)), **kw)
    return chronological_split(samples, **kw)


def stratified_split(samples: Sequence[dict], test_size=0.20, valid_size=0.15,
                     random_state=42):
    """Random split stratified by label.

    Needed when a capture contains a single attack campaign: any *temporal*
    split then leaves one side of the boundary with no positive windows, so the
    supervised protocol cannot be trained or threshold-selected at all.  The
    use of this protocol should make clear that it does not exclude temporal
    proximity between train and test windows.
    """
    rng = random.Random(random_state)
    pos = [s for s in samples if int(s.get("label", 0)) == 1]
    neg = [s for s in samples if int(s.get("label", 0)) == 0]
    for group in (pos, neg):
        rng.shuffle(group)

    def cut(group):
        n = len(group)
        n_test = int(round(n * test_size))
        n_valid = int(round(n * valid_size))
        return group[n_test + n_valid:], group[n_test:n_test + n_valid], group[:n_test]

    tr_p, va_p, te_p = cut(pos)
    tr_n, va_n, te_n = cut(neg)
    train = tr_p + tr_n
    valid = va_p + va_n
    test = te_p + te_n
    rng.shuffle(train); rng.shuffle(valid); rng.shuffle(test)
    return _report(train, valid, test, "stratified-random")


def benign_holdout_split(samples: Sequence[dict], p: dict):
    """Train on windows before the campaign, test on windows during it.

    ``preprocessing.attack_holdout_start`` is an epoch timestamp; windows whose
    start is earlier go to train/valid, the rest to test.  This is the standard
    "train on normal, test on the intrusion" protocol used by provenance-based
    detectors and it stays valid when a capture holds a single campaign.
    """
    start = float(p.get("attack_holdout_start", 0.0))
    if not start:
        raise ValueError("split_mode=benign_holdout requires preprocessing.attack_holdout_start")
    before = [s for s in samples if float(s["start"]) < start]
    after = [s for s in samples if float(s["start"]) >= start]
    n = len(before)
    n_valid = max(1, int(round(n * float(p.get("valid_size", 0.15)))))
    train = before[:n - n_valid]
    valid = before[n - n_valid:]
    test = after
    return _report(train, valid, test, "benign-holdout")


def post_attack_holdout_split(samples: Sequence[dict], p: dict):
    """Train and calibrate on benign activity after a campaign.

    This protocol is needed when a release begins inside an attack and contains
    benign post-campaign traffic but no pre-campaign capture.  Windows before
    ``attack_holdout_end`` form the test interval; windows after it form a
    benign pool.  The final 15% of that pool is validation/calibration, leaving
    a strictly earlier benign-training block and a later benign-calibration
    block.  The protocol is explicitly temporal, although it evaluates backward
    in time and should be reported as a stress test rather than as the preferred
    pre/post deployment protocol.
    """
    end = float(p.get("attack_holdout_end", 0.0))
    if not end:
        raise ValueError(
            "split_mode=post_attack_holdout requires "
            "preprocessing.attack_holdout_end")
    before = sorted(
        [s for s in samples if float(s["start"]) < end],
        key=lambda s: float(s["start"]))
    after = sorted(
        [s for s in samples if float(s["start"]) >= end],
        key=lambda s: float(s["start"]))
    if not after:
        raise ValueError("post_attack_holdout has no benign post-campaign windows")
    n_valid = max(1, int(round(len(after) * float(p.get("valid_size", 0.15)))))
    train = after[:-n_valid] if n_valid < len(after) else []
    valid = after[-n_valid:]
    test = before
    return _report(train, valid, test, "post-attack-holdout")
