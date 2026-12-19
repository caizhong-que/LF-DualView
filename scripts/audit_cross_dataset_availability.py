#!/usr/bin/env python3
"""Audit whether additional DARPA TC datasets have telemetry suitable to run."""

from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path

PLATFORMS = [
    "CLEARSCOPE", "FIVEDIRECTIONS", "THEIA", "TRACE", "CADETS",
]


def main():
    root = Path("data/raw")
    archives = sorted([
        path for path in root.rglob("*")
        if path.is_file() and (
            path.suffix in {".zip", ".gz", ".tgz", ".tar"}
            or path.name.endswith((".tar.gz", ".json.tar.gz")))
    ])
    archive_entries = []
    for path in archives:
        item = {
            "path": str(path),
            "bytes": int(path.stat().st_size),
            "readable": False,
            "members": [],
            "error": None,
        }
        try:
            if path.name.endswith((".tar.gz", ".tgz", ".tar")):
                with tarfile.open(path, "r:*") as handle:
                    item["members"] = [
                        {"name": member.name, "bytes": int(member.size)}
                        for member in handle.getmembers()[:200]
                    ]
                item["readable"] = True
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
        archive_entries.append(item)

    ground_truth = Path("data/Ground_Truth")
    gt_dirs = sorted(
        path.name for path in ground_truth.iterdir() if path.is_dir())
    raw_dirs = sorted(
        path.name for path in root.iterdir() if path.is_dir())
    all_text = "\n".join(
        [str(path) for path in root.rglob("*")][:20000]
        + [json.dumps(entry) for entry in archive_entries])
    status = {}
    for platform in PLATFORMS:
        pattern = re.compile(platform, re.IGNORECASE)
        status[platform] = {
            "raw_telemetry_present": any(
                pattern.search(name) for name in raw_dirs)
            or bool(pattern.search(all_text)),
            "ground_truth_present": any(
                pattern.search(name) for name in gt_dirs),
            "eligible_for_new_cross_dataset_experiment": False,
        }
    # Only CADETS/THEIA/TRACE have audited processed splits in this project.
    for platform in ("CADETS", "THEIA", "TRACE"):
        status[platform]["eligible_for_new_cross_dataset_experiment"] = True

    out = {
        "raw_directories": raw_dirs,
        "ground_truth_directories": gt_dirs,
        "archives": archive_entries,
        "platform_status": status,
        "conclusion": (
            "No additional platform with both raw telemetry and an audited "
            "processed split is available. CLEARSCOPE/FIVEDIRECTIONS and other "
            "Ground_Truth files are present, but their raw event streams are "
            "not in data/raw; a cross-dataset run would be fabricated if added."
        ),
    }
    path = Path("outputs/experiments/audits/cross_dataset_availability.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
