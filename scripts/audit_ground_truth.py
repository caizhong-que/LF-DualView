#!/usr/bin/env python3
"""Audit the official DARPA TC ground truth against the raw logs.

Answers, for every raw file:
  * how many events exist, and their time span;
  * how many events touch an annotated entity, split by entity kind
    (subject / netflow / file) and by matching rule;
  * where in time the positives actually fall.

This is what settles the labelling convention: matching on ``file`` UUIDs
over-labels catastrophically (a single long-lived file can be touched tens of
thousands of times outside the attack), so an evaluation must justify whichever
rule it adopts.  Output: ``outputs/audit/ground_truth_audit.json``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from lf_dualview.ground_truth import GroundTruthIndex, resolve_ground_truth_dir
from lf_dualview.base_adapter import iter_lines


def uw(x):
    if isinstance(x, dict):
        if "string" in x:
            return x["string"]
        if len(x) == 1:
            return next(iter(x.values()))
    return x


def ts_seconds(v):
    try:
        v = int(v)
    except Exception:
        return None
    if v > 1e15:                     # nanoseconds since epoch
        v = v / 1e9
    # reject zero / 1970 / bogus values: fromtimestamp() raises on Windows for
    # out-of-range epochs and some TC segments do contain them
    if v <= 1e8 or v > 4e9:
        return None
    return v


def audit_file(path: Path, gt: GroundTruthIndex, members=None, max_lines=None):
    subj_uuids = {u for u, k in gt.uuid_to_kind.items() if k == "subject"}
    flow_uuids = {u for u, k in gt.uuid_to_kind.items() if k == "netflow"}
    file_uuids = {u for u, k in gt.uuid_to_kind.items() if k == "file"}
    stats = {
        "file": path.name,
        "events": 0,
        "t_min": None, "t_max": None,
        "pos_subject": 0,
        "pos_flow": 0,
        "pos_file": 0,
        "pos_subject_or_flow": 0,
        "hits_by_attack": Counter(),
        "events_by_day": Counter(),
        "pos_by_day": Counter(),
        "pos_by_day_subject_or_flow": Counter(),
    }
    n_line = 0
    for line in iter_lines(path, set(members) if members else None):
            n_line += 1
            if max_lines and n_line > max_lines:
                break
            try:
                obj = json.loads(line)
            except Exception:
                continue
            datum = obj.get("datum") or {}
            if not datum:
                continue
            k, b = next(iter(datum.items()))
            if k.split(".")[-1] != "Event" or not isinstance(b, dict):
                continue
            stats["events"] += 1
            ts = ts_seconds(uw(b.get("timestampNanos")))
            if ts:
                if stats["t_min"] is None or ts < stats["t_min"]:
                    stats["t_min"] = ts
                if stats["t_max"] is None or ts > stats["t_max"]:
                    stats["t_max"] = ts
                day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
                stats["events_by_day"][day] += 1
            s = uw(b.get("subject"))
            o = uw(b.get("predicateObject"))
            hit_s = s in subj_uuids
            hit_f = o in flow_uuids
            hit_fl = o in file_uuids
            if hit_s:
                stats["pos_subject"] += 1
                stats["hits_by_attack"][gt.uuid_to_attack[s]] += 1
            if hit_f:
                stats["pos_flow"] += 1
            if hit_fl:
                stats["pos_file"] += 1
            if hit_s or hit_f:
                stats["pos_subject_or_flow"] += 1
            if ts:
                day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
                if hit_s or hit_f or hit_fl:
                    stats["pos_by_day"][day] += 1
                if hit_s or hit_f:
                    stats["pos_by_day_subject_or_flow"][day] += 1
    stats["hits_by_attack"] = dict(stats["hits_by_attack"])
    stats["events_by_day"] = dict(sorted(stats["events_by_day"].items()))
    stats["pos_by_day"] = dict(sorted(stats["pos_by_day"].items()))
    stats["pos_by_day_subject_or_flow"] = dict(sorted(stats["pos_by_day_subject_or_flow"].items()))
    if stats["t_min"]:
        stats["span"] = [datetime.fromtimestamp(stats["t_min"], tz=timezone.utc).isoformat(),
                         datetime.fromtimestamp(stats["t_max"], tz=timezone.utc).isoformat()]
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cadets")
    ap.add_argument("--engagement", default="E3")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--limit-files", type=int, default=None)
    ap.add_argument("--members", nargs="*", default=None,
                    help="restrict to these tar members (segment names)")
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--out", default="outputs/audit")
    args = ap.parse_args()

    gt_dir = resolve_ground_truth_dir("data/Ground_Truth", args.dataset, args.engagement)
    gt = GroundTruthIndex(gt_dir)
    print(f"Ground truth: {gt_dir}  attacks={gt.n_attacks}  entities={len(gt)}")
    print(json.dumps(gt.summary()["kinds"], indent=0))

    raw_dir = Path(args.raw_dir) if args.raw_dir else Path("data/raw") / args.dataset
    files = [p for p in sorted(raw_dir.iterdir())
             if p.is_file() and args.dataset in p.name.lower()
             and not p.name.lower().endswith((".zip", ".7z", ".rar"))]
    if args.limit_files:
        files = files[:args.limit_files]
    print("raw files:", [f.name for f in files])

    results = [audit_file(p, gt, members=args.members, max_lines=args.max_lines) for p in files]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ground_truth_audit.json").write_text(
        json.dumps({"ground_truth": gt.summary(), "files": results}, indent=2), encoding="utf-8")

    tot = sum(r["events"] for r in results)
    print(f"\ntotal events: {tot:,}")
    for r in results:
        print(f"\n{r['file']}")
        print(f"  events={r['events']:,}  span={r.get('span')}")
        print(f"  positives: subject={r['pos_subject']:,}  flow={r['pos_flow']:,} "
              f"file={r['pos_file']:,}  subject|flow={r['pos_subject_or_flow']:,}")
        print(f"  pos by day (subj|flow): {r['pos_by_day_subject_or_flow']}")
    print(f"\nsaved -> {out/'ground_truth_audit.json'}")


if __name__ == "__main__":
    main()
