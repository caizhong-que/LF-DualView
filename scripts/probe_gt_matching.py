#!/usr/bin/env python3
"""Why do ground-truth UUIDs fail to match?  Count where each GT uuid appears.

For every annotated entity kind we count how often its UUID shows up as
  * the ``uuid`` of a record (the entity's own declaration),
  * an event's ``subject`` (the acting process),
  * an event's ``predicateObject`` (the object acted upon).

    python scripts/probe_gt_matching.py --dataset trace --members ta1-trace-e3-official-1.json
"""

import argparse
from collections import Counter
from pathlib import Path

from lf_dualview.base_adapter import iter_member_lines, record, unwrap
from lf_dualview.ground_truth import GroundTruthIndex, resolve_ground_truth_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--engagement", default="E3")
    ap.add_argument("--members", nargs="+", default=None)
    ap.add_argument("--raw-dir", default=None)
    args = ap.parse_args()

    gt = GroundTruthIndex(resolve_ground_truth_dir("data/Ground_Truth", args.dataset,
                                                   args.engagement))
    by_kind = {}
    for u, k in gt.uuid_to_kind.items():
        by_kind.setdefault(k, set()).add(u)
    allu = set(gt.uuid_to_attack)
    print(f"ground truth: { {k: len(v) for k, v in by_kind.items()} }")

    raw = Path(args.raw_dir or f"data/raw/{args.dataset}")
    files = [p for p in raw.iterdir()
             if p.is_file() and not p.name.lower().endswith((".zip", ".7z", ".rar"))]
    members = set(args.members) if args.members else None

    cnt = {k: Counter() for k in by_kind}
    seen_decl = Counter()
    for fp in files:
        for _member, line in iter_member_lines(fp, members):
            typ, body, _ = record(line)
            if not isinstance(body, dict):
                continue
            own = unwrap(body.get("uuid"))
            if own in allu:
                seen_decl[own] += 1
                k = gt.uuid_to_kind.get(own)
                if k:
                    cnt[k]["as_record_uuid"] += 1
            if typ != "Event":
                continue
            for field, label in (("subject", "as_event_subject"),
                                 ("predicateObject", "as_event_object")):
                v = unwrap(body.get(field))
                if v in allu:
                    k = gt.uuid_to_kind.get(v)
                    if k:
                        cnt[k][label] += 1

    for k, c in cnt.items():
        print(f"\n{k}: {len(by_kind[k])} annotated uuids")
        for label in ("as_record_uuid", "as_event_subject", "as_event_object"):
            hit_uuids = 0
            print(f"    {label:18s} occurrences={c[label]:>9d}")
    print(f"\ndistinct GT uuids that appear at least once as a record uuid: {len(seen_decl)}"
          f" / {len(allu)}")


if __name__ == "__main__":
    main()
