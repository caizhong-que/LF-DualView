#!/usr/bin/env python3
"""Probe a causal-footprint labelling rule on one raw segment.

Compares, for events whose object is an annotated file UUID, how many are
state-changing (WRITE/CREATE/RENAME/EXECUTE/MMAP/CONNECT/SEND) versus
read-only.  If most are read-only, the ``file`` rule labels benign accesses as
malicious -- which is exactly what drops chunk purity to 0.073 on THEIA 04-12.

    python scripts/probe_label_rule.py --dataset theia \
        --members ta1-theia-e3-official-6r.json.7
"""

import argparse
from collections import Counter
from pathlib import Path

from lf_dualview.base_adapter import iter_member_lines, record, unwrap
from lf_dualview.ground_truth import GroundTruthIndex, resolve_ground_truth_dir

STATE_CHANGING = ("WRITE", "CREATE", "RENAME", "LINK", "UNLINK", "EXECUTE",
                  "MMAP", "MPROTECT", "CONNECT", "SEND", "SENDTO", "RECV",
                  "RECVFROM", "TRUNCATE", "CHMOD", "CHOWN", "SETATTR")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--engagement", default="E3")
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--raw-dir", default=None)
    args = ap.parse_args()

    gt = GroundTruthIndex(resolve_ground_truth_dir("data/Ground_Truth", args.dataset,
                                                   args.engagement))
    kinds = {}
    for u, k in gt.uuid_to_kind.items():
        kinds.setdefault(k, set()).add(u)
    print(f"ground truth: { {k: len(v) for k, v in kinds.items()} }")

    raw = Path(args.raw_dir or f"data/raw/{args.dataset}")
    files = [p for p in raw.iterdir()
             if p.is_file() and not p.name.lower().endswith((".zip", ".7z", ".rar"))]
    members = set(args.members)

    per_kind = {k: Counter() for k in kinds}
    stateful = {k: 0 for k in kinds}
    for fp in files:
        for member, line in iter_member_lines(fp, members):
            typ, body, _ = record(line)
            if typ != "Event" or not isinstance(body, dict):
                continue
            o = unwrap(body.get("predicateObject"))
            et = str(unwrap(body.get("type")) or "").upper()
            for k, uuids in kinds.items():
                if o in uuids:
                    per_kind[k][et] += 1
                    if any(t in et for t in STATE_CHANGING):
                        stateful[k] += 1
                    break

    for k, c in per_kind.items():
        tot = sum(c.values())
        if not tot:
            continue
        print(f"\nobject annotated as {k}: {tot} events")
        print(f"  state-changing: {stateful[k]} ({100*stateful[k]/tot:.1f}%)")
        print("  top event types:", c.most_common(8))


if __name__ == "__main__":
    main()
