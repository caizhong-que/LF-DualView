"""Unified factory for all DARPA TC dataset readers (CADETS, THEIA, TRACE, OPTC).

Usage
-----
    from lf_dualview.darpa_adapter import DarpaTCReader

    reader = DarpaTCReader(raw_dir, cfg)
    events = reader.parse_events(max_events=100000)
"""

import pandas as pd

from lf_dualview.cadets import CadetsReader
from lf_dualview.theia import TheiaReader
from lf_dualview.trace import TraceReader
from lf_dualview.optc import OptcReader

# Re-export per‑dataset readers for direct use
__all__ = [
    "DarpaTCReader",
    "CadetsReader",
    "TheiaReader",
    "TraceReader",
    "OptcReader",
]

READER_MAP = {
    "CADETS": CadetsReader,
    "THEIA": TheiaReader,
    "TRACE": TraceReader,
    "OPTC": OptcReader,
}


class DarpaTCReader:
    """Factory that creates per‑platform readers and merges their results.

    Config expects ``cfg["darpa_tc"]["include_platforms"]`` (a list of
    platform names), defaulting to ``["CADETS", "THEIA"]``.
    """

    def __init__(self, raw_dir, cfg):
        self.raw_dir = raw_dir
        self.cfg = cfg
        dcfg = cfg.get("darpa_tc", {})
        self.include_platforms = {x.upper() for x in
                                  dcfg.get("include_platforms", ["CADETS", "THEIA"])}

    def parse_events(self, max_events=None):
        frames = []
        remaining = max_events
        for platform in sorted(self.include_platforms):
            if platform not in READER_MAP:
                print(f"  [DarpaTCReader] unknown platform {platform!r}, skipping")
                continue
            reader = READER_MAP[platform](self.raw_dir, self.cfg)
            df = reader.parse_events(max_events=remaining)
            if df.empty:
                continue
            frames.append(df)
            if remaining is not None:
                remaining -= len(df)
                if remaining <= 0:
                    break
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)
