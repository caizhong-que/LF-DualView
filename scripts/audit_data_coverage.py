#!/usr/bin/env python3
"""Reconcile raw data on disk against the segments actually used."""

import json
from pathlib import Path

USED = {
    "cadets": ["ta1-cadets-e3-official.json.2"],
    "theia": ["ta1-theia-e3-official-6r.json.7"],
    "trace": ["ta1-trace-e3-official-1.json"],
}

# from scripts/audit_ground_truth.py (CADETS ships as plain segments, not tar
# members, so there is no profile_archives json for it)
KNOWN = {
    "cadets": {"segments": ["ta1-cadets-e3-official.json",
                            "ta1-cadets-e3-official.json.1",
                            "ta1-cadets-e3-official.json.2"],
               "events": {"ta1-cadets-e3-official.json": 4_600_591,
                          "ta1-cadets-e3-official.json.1": 4_652_587,
                          "ta1-cadets-e3-official.json.2": 3_662_418},
               "span": ("2018-04-02 22:07", "2018-04-06 16:09")},
}

GT_ATTACKS = {
    "cadets": ["Nginx_Backdoor_06 (0406)", "Nginx_Backdoor_11 (0411)",
               "Nginx_Backdoor_12 (0412)", "Nginx_Backdoor_13 (0413)"],
    "theia": ["Firefox_Backdoor_Drakon (0410)", "Browser_Extension_Dropper (0412)"],
    "trace": ["trace_e3_firefox (0410)", "trace_e3_pine (0413)",
              "trace_e3_phishing_executable (0413)"],
}


def main():
    tot_disk = tot_used = 0
    print(f"{'dataset':9s}{'segs':>5s}{'events on disk':>16s}{'used':>12s}{'%':>8s}"
          f"  span")
    for ds in ("cadets", "theia", "trace"):
        p = Path(f"outputs/audit/profile_{ds}.json")
        if p.exists() and p.stat().st_size > 0:
            mem = json.loads(p.read_text(encoding="utf-8"))["members"]
            events = {k: v["events"] for k, v in mem.items()}
            spans = [(v["span"][0], v["span"][1]) for v in mem.values() if v.get("span")]
            lo = min(s[0] for s in spans) if spans else "-"
            hi = max(s[1] for s in spans) if spans else "-"
            n_seg = len(mem)
        elif ds in KNOWN:
            events = KNOWN[ds]["events"]
            n_seg = len(KNOWN[ds]["segments"])
            lo, hi = KNOWN[ds]["span"]
        else:
            print(f"{ds:9s}  (no profile -- run scripts/profile_archives.py --dataset {ds})")
            continue
        disk = sum(events.values())
        used = sum(v for k, v in events.items() if k in USED[ds])
        print(f"{ds:9s}{n_seg:>5d}{disk:>16,}{used:>12,}"
              f"{100*used/disk:>7.1f}%  {lo} -> {hi}")
        tot_disk += disk
        tot_used += used
    print(f"{'TOTAL':9s}{'':>5s}{tot_disk:>16,}{tot_used:>12,}"
          f"{100*tot_used/tot_disk:>7.1f}%")

    print("\nGround-truth campaigns present in the downloaded capture:")
    for ds, atk in GT_ATTACKS.items():
        print(f"  {ds:9s} gt lists {len(atk)}: {', '.join(atk)}")


if __name__ == "__main__":
    main()
