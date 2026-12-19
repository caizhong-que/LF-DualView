#!/usr/bin/env python3
"""Count official TRACE subject hits per tar member in one streaming pass."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from lf_dualview.base_adapter import get_uuid, iter_member_lines, record
from lf_dualview.ground_truth import GroundTruthIndex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="data/raw/trace/ta1-trace-e3-official-1.json.tar.gz")
    ap.add_argument("--gt", default="data/Ground_Truth/E3-TRACE")
    ap.add_argument("--out", default="outputs/experiments/trace_member_hits.json")
    args = ap.parse_args()

    gt = GroundTruthIndex(args.gt)
    subjects = {u for u, kind in gt.uuid_to_kind.items() if kind == "subject"}
    counts = Counter()
    totals = Counter()
    for member, line in iter_member_lines(args.archive):
        typ, body, _ = record(line)
        if typ != "Event" or not isinstance(body, dict):
            continue
        totals[member] += 1
        if get_uuid(body.get("subject")) in subjects:
            counts[member] += 1
    payload = {
        "members": {
            member: {"events": totals[member], "subject_hits": counts[member]}
            for member in sorted(totals)
        }
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for member, rec in payload["members"].items():
        print(f"{member}: events={rec['events']:,} hits={rec['subject_hits']:,}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
