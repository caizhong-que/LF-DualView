#!/usr/bin/env python3
"""Print the processes the watcher sees, to verify its busy-detection."""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_after_suite import PS_QUERY, suite_busy  # noqa: E402


def main():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", PS_QUERY],
                         capture_output=True, text=True).stdout
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    print(f"python-like processes seen: {len(lines)}")
    for l in lines:
        print("  ", l[:120])
    print("suite_busy =", suite_busy())


if __name__ == "__main__":
    main()
