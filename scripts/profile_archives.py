#!/usr/bin/env python3
"""Profile the raw DARPA TC archives, segment by segment.

The THEIA E3 archive is ~46 GB uncompressed and does not fit on a workstation
with a small SSD, so the pipeline must be pointed at the segments that actually
contain the engagement.  This script streams each archive once and reports, per
member: line count, event count and time span.

    python scripts/profile_archives.py --dataset theia
    python scripts/profile_archives.py --dataset trace
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from lf_dualview.base_adapter import iter_member_lines, record, unwrap, ts_nanos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-lines", type=int, default=None,
                    help="stop after this many lines per archive (quick probe)")
    args = ap.parse_args()

    raw = Path(args.raw_dir or f"data/raw/{args.dataset}")
    files = sorted(p for p in raw.iterdir()
                   if p.is_file() and not p.name.lower().endswith((".zip", ".7z", ".rar")))
    print("archives:", [f.name for f in files])

    out = Path(args.out or f"outputs/audit/profile_{args.dataset}.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    per_member = defaultdict(lambda: {"lines": 0, "events": 0, "types": Counter(),
                                      "t_min": None, "t_max": None})
    for fp in files:
        n = 0
        it = iter_member_lines(fp)
        for member, line in tqdm(it, desc=f"profile {fp.name}"):
            n += 1
            if args.max_lines and n > args.max_lines:
                break
            rec = per_member[member]
            rec["lines"] += 1
            typ, body, source = record(line)
            if not typ:
                continue
            rec["types"][typ] += 1
            if typ != "Event" or not isinstance(body, dict):
                continue
            rec["events"] += 1
            ts = ts_nanos(unwrap(body.get("timestampNanos")))
            if ts > 0:
                if rec["t_min"] is None or ts < rec["t_min"]:
                    rec["t_min"] = ts
                if rec["t_max"] is None or ts > rec["t_max"]:
                    rec["t_max"] = ts

    result = {"dataset": args.dataset, "archives": [f.name for f in files], "members": {}}
    for member, rec in sorted(per_member.items()):
        span = None
        if rec["t_min"]:
            span = [datetime.fromtimestamp(rec["t_min"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                    datetime.fromtimestamp(rec["t_max"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M")]
        result["members"][member] = {
            "lines": rec["lines"], "events": rec["events"],
            "t_min": rec["t_min"], "t_max": rec["t_max"], "span": span,
            "top_types": dict(rec["types"].most_common(6)),
        }
        print(f"{member:44s} events={rec['events']:>10,}  span={span}")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved ->", out)


if __name__ == "__main__":
    main()
