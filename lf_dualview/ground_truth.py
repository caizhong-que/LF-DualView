"""DARPA TC ground-truth loading.

The `data/Ground_Truth/` tree holds the *official* per-attack annotations from
the TC engagement reports.  Each line is::

    <uuid>,{'subject'|'netflow'|'file': <description>},<timestamp>

where ``uuid`` is the CDM UUID of a **malicious entity** (a Subject, a
NetFlowObject or a FileObject).

This module provides:

* labels that do **not** depend on any feature the model can read;
* an explicit, citable provenance for every positive event;
* per-attack identifiers, so per-attack recall can be reported.

The default event-level convention marks an event positive if its subject or
object UUID is annotated as malicious. ``GroundTruthIndex.label_event`` also
exposes stricter entity-selection modes for sensitivity analysis.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple


class GroundTruthIndex:

    # Event types that *change* object state; a benign process merely opening a
    # file the attack once touched is not attack evidence.  On THEIA 04-12,
    # 7,306 of the 7,638 file-annotated events are EVENT_OPEN (95.7%): counting
    # them drops chunk purity to 0.073 and hides the signal.
    STATE_CHANGING = ("WRITE", "CREATE", "RENAME", "LINK", "UNLINK", "EXECUTE",
                      "MMAP", "MPROTECT", "CONNECT", "SEND", "TRUNCATE",
                      "CHMOD", "CHOWN", "SETATTR", "UNLINK")

    @classmethod
    def is_state_changing(cls, event_type) -> bool:
        et = str(event_type or "").upper()
        return any(t in et for t in cls.STATE_CHANGING)
    """Maps entity UUIDs to (attack_id, entity_kind)."""

    def __init__(self, gt_dir: Path | str):
        self.gt_dir = Path(gt_dir)
        self.uuid_to_attack: Dict[str, str] = {}
        self.uuid_to_kind: Dict[str, str] = {}
        self.attack_files: Dict[str, str] = {}
        self.n_rows = 0
        self.n_attacks = 0
        if self.gt_dir.exists():
            self._load()

    def _load(self) -> None:
        for fp in sorted(self.gt_dir.glob("*.csv")):
            attack_id = fp.stem.replace("node_", "")
            self.attack_files[attack_id] = fp.name
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(",", 2)
                    if len(parts) < 2:
                        continue
                    uuid = parts[0].strip()
                    if not uuid:
                        continue
                    try:
                        ann = ast.literal_eval(parts[1])
                        kind = next(iter(ann.keys())) if isinstance(ann, dict) and ann else "?"
                    except Exception:
                        kind = "?"
                    self.uuid_to_attack[uuid] = attack_id
                    self.uuid_to_kind[uuid] = kind
                    self.n_rows += 1
        self.n_attacks = len(self.attack_files)

    # -- queries ---------------------------------------------------------- #
    def __len__(self) -> int:
        return self.n_rows

    def lookup(self, uuid: Optional[str]) -> Optional[Tuple[str, str]]:
        if not uuid:
            return None
        aid = self.uuid_to_attack.get(str(uuid))
        if aid is None:
            return None
        return aid, self.uuid_to_kind.get(str(uuid), "?")

    def lookup_kind(self, uuid, kinds):
        hit = self.lookup(uuid)
        if hit is None:
            return None
        return hit if (kinds is None or hit[1] in kinds) else None

    def label_event_by_kinds(self, event_uuid, subject_uuid, object_uuid, kinds,
                             event_type="", object_state_change_only=False):
        """Positive iff an annotated entity of an allowed kind is involved.

        ``kinds`` is the *audited* set of annotation kinds for this platform;
        the explosion observed for e.g. THEIA netflows means a single global
        rule cannot be used across engagements (see scripts/audit_ground_truth.py).

        With ``object_state_change_only`` a *file/netflow* annotation only counts
        when the event changes object state, which removes the benign accesses
        that otherwise dilute positive chunks (see scripts/probe_label_rule.py).
        """
        hit = self.lookup_kind(subject_uuid, kinds)
        if hit is None:
            obj = self.lookup_kind(object_uuid, kinds)
            if obj is not None:
                if (not object_state_change_only or obj[1] == "subject"
                        or self.is_state_changing(event_type)):
                    hit = obj
        if hit is None:
            return 0, None, None
        return 1, hit[0], hit[1]

    def label_event(self, event_uuid, subject_uuid, object_uuid,
                    mode: str = "subject_or_object"):
        """Return ``(label, attack_id, gt_kind)`` for one event.

        mode:
          ``subject_or_flow``   (default) -- malicious process *or* annotated
                                            malicious network flow.  This is
                                            the default convention: file
                                            annotations are long-lived entities
                                            and over-label by ~20x (see
                                            scripts/audit_ground_truth.py).
          ``subject``                     -- only the acting process counts
          ``subject_or_object``           -- include file annotations as well
                                            (reported as a sensitivity check)
          ``event_uuid``                  -- only the event's own UUID counts
        """
        if mode == "event_uuid":
            hit = self.lookup(event_uuid)
        elif mode == "subject":
            hit = self.lookup(subject_uuid)
        elif mode == "subject_or_flow":
            hit = self.lookup(subject_uuid)
            if hit is None:
                o = self.lookup(object_uuid)
                hit = o if (o is not None and o[1] == "netflow") else None
        else:
            hit = self.lookup(subject_uuid) or self.lookup(object_uuid)
        if hit is None:
            return 0, None, None
        return 1, hit[0], hit[1]

    # -- reporting -------------------------------------------------------- #
    def summary(self) -> dict:
        from collections import Counter
        return {
            "dir": str(self.gt_dir),
            "attacks": self.n_attacks,
            "annotated_entities": self.n_rows,
            "kinds": dict(Counter(self.uuid_to_kind.values())),
            "files": sorted(self.attack_files),
        }


def resolve_ground_truth_dir(gt_root: Path | str, dataset: str, engagement: str = "E3") -> Path:
    """Map a dataset name to its ground-truth folder.

    ``E3-CADETS``/``E3-THEIA``/``E3-TRACE`` hold the TC E3 engagement;
    ``E5-*`` holds the follow-on (OpTC) engagement.
    """
    root = Path(gt_root)
    name = f"{engagement}-{dataset.upper()}"
    p = root / name
    if p.exists():
        return p
    # fall back to any folder that mentions the dataset
    for cand in sorted(root.glob(f"*{dataset.upper()}*")):
        if cand.is_dir():
            return cand
    return p
