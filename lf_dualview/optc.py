import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def _parse_ts(s):
    """Parse ECAR ISO-8601 timestamp to epoch float."""
    if not s:
        return 0.0
    try:
        dt = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f%z")
        return dt.timestamp()
    except Exception:
        try:
            dt = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z")
            return dt.timestamp()
        except Exception:
            return 0.0


def _exec_name(image_path):
    if not image_path:
        return ""
    return image_path.replace("\\", "/").rstrip("/").split("/")[-1].lower()


def _short_host(hostname):
    if not hostname:
        return "unknown_host"
    return hostname.split(".")[0].lower()


# ---------- OpTC attack windows ----------
OPTC_ATTACK_WINDOWS = [
    {"attack_id": "optc_day1_powershell_empire",
     "start": _parse_ts("2019-09-23T11:00:00-04:00"),
     "end":   _parse_ts("2019-09-23T15:30:00-04:00")},
    {"attack_id": "optc_day2_custom_empire",
     "start": _parse_ts("2019-09-24T10:00:00-04:00"),
     "end":   _parse_ts("2019-09-24T15:45:00-04:00")},
    {"attack_id": "optc_day3_malicious_upgrade",
     "start": _parse_ts("2019-09-25T10:00:00-04:00"),
     "end":   _parse_ts("2019-09-25T14:30:00-04:00")},
]

OPTC_KNOWN_IPS = {
    "132.197.158.98",   # news.com – Empire C2 / file download server
    "202.6.172.98",     # sports.com – custom Empire server
    "53.192.68.50",     # notepadplus-sourceforge / microsoft.com – Meterpreter payload
}


class OptcReader:
    """Standalone reader for OpTC ECAR-format dataset (DARPA TC E5)."""

    PLATFORM = "OPTC"

    def __init__(self, raw_dir, cfg):
        self.raw_dir = Path(raw_dir)
        self._actors = {}     # actorID -> {pid, ppid, principal, hostname, image_path, cmdline}

    # ---- file discovery ---------------------------------------------------
    def _files(self):
        files = sorted([
            p for p in self.raw_dir.iterdir()
            if p.is_file() and "ecar" in p.name.lower() and p.name.endswith(".json.gz")
        ])
        if not files:
            files = sorted([
                p for p in self.raw_dir.iterdir()
                if p.is_file() and p.name.endswith(".json.gz")
            ])
        if not files:
            raise FileNotFoundError(f"No ECAR json.gz files in {self.raw_dir}")
        return files

    # ---- actor index (entity resolution) ----------------------------------
    def _index_record(self, r):
        aid = r.get("actorID")
        if not aid:
            return
        if aid not in self._actors:
            self._actors[aid] = {
                "pid": r.get("pid"),
                "ppid": r.get("ppid"),
                "principal": str(r.get("principal", "")),
                "hostname": str(r.get("hostname", "")),
                "image_path": "",
                "cmdline": "",
            }
        props = r.get("properties") or {}
        if props.get("image_path") and not self._actors[aid]["image_path"]:
            self._actors[aid]["image_path"] = str(props["image_path"])
        if props.get("command_line") and not self._actors[aid]["cmdline"]:
            self._actors[aid]["cmdline"] = str(props["command_line"])

    # ---- main parsing (streaming, two-pass per file) ----------------------
    def parse_events(self, max_events=None):
        rows = []
        n = 0

        for fp in self._files():
            # ---------- Pass 1: build actor index ----------
            with gzip.open(fp, "rt", encoding="utf-8") as f:
                for line in tqdm(f, desc=f"index {fp.name}"):
                    try:
                        r = json.loads(line)
                        self._index_record(r)
                    except json.JSONDecodeError:
                        continue

            # ---------- Pass 2: generate event rows ----------
            with gzip.open(fp, "rt", encoding="utf-8") as f:
                for line in tqdm(f, desc=f"events {fp.name}"):
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    row = self._event_row(r)
                    if row is not None:
                        rows.append(row)
                        n += 1
                        if max_events and n >= max_events:
                            return pd.DataFrame(rows)

        return pd.DataFrame(rows)

    def _event_row(self, r):
        action = r.get("action", "")
        obj = r.get("object", "")
        eid = r.get("id")
        if not eid:
            return None

        timestamp = _parse_ts(r.get("timestamp", ""))
        hostname = str(r.get("hostname", ""))
        short_host = _short_host(hostname)
        pid = r.get("pid", 0)
        ppid = r.get("ppid", 0)
        principal = str(r.get("principal", ""))
        actor_id = r.get("actorID", "")

        # ---- Defense: ensure props is a dict ----
        props = r.get("properties")
        if not isinstance(props, dict):
            props = {}

        actor = self._actors.get(actor_id, {})

        # Actor command / image
        image_path = str(props.get("image_path", "")) or actor.get("image_path", "")
        cmdline    = str(props.get("command_line", "")) or actor.get("cmdline", "")
        exec_name  = _exec_name(image_path) or "unknown_process"

        # Object info
        object_id = r.get("objectID", "")
        object_str = f"{obj.lower()}:{object_id}" if object_id else obj.lower()
        object_type = obj.lower()

        # Network fields
        dest_ip = str(props.get("dest_ip", "")) or ""
        src_ip  = str(props.get("src_ip", "")) or ""
        dest_port = str(props.get("dest_port", "")) or ""
        src_port  = str(props.get("src_port", "")) or ""
        l4proto = str(props.get("l4protocol", "")) or ""

        # File fields
        file_path = str(props.get("file_path", "")) or ""
        start_time = str(props.get("start_time", "")) or ""
        end_time   = str(props.get("end_time", "")) or ""

        ip   = dest_ip or src_ip
        port = dest_port or src_port

        # Label this event
        y, attack_id, evidence, in_window = self.label_event(
            timestamp, self.PLATFORM,
            f"{action}_{obj}",
            exec_name,
            image_path,
            cmdline,
            ip,
            port,
            props,
        )

        metadata = {
            "source": "ecar", "platform": self.PLATFORM, "file_name": "",
            "subject_uuid": actor_id, "object_uuid": object_id,
            "exec": exec_name, "cmdLine": cmdline,
            "process_path": image_path or "",
            "pid": str(pid), "ppid": str(ppid), "tgid": "", "fd": "",
            "address": ip, "port": port, "prot": l4proto,
            "rc": "", "flags": "", "mode": "",
            "principal": principal,
            "start_time": start_time, "end_time": end_time,
            "file_path": file_path,
            "attack_evidence": evidence,
            "in_covered_attack_window": in_window,
        }

        return {
            "event_id": eid,
            "timestamp": timestamp,
            "host": short_host,
            "subject": f"{exec_name}|pid={pid}|ppid={ppid}",
            "subject_type": "process",
            "object": object_str,
            "object_type": object_type,
            "action": action,
            "event_type": f"{action}_{obj}",
            "metadata": metadata,
            "label": int(y),
            "attack_id": attack_id,
        }

    # ---- OpTC-specific labeling (with strong evidence) --------------------
    def label_event(self, timestamp, platform, event_type,
                    exec_name, process_path, cmdline, ip, port, props):
        exec_name = str(exec_name or "").lower()
        ip = str(ip) if ip else None

        attack_id = None
        in_window = False
        for w in OPTC_ATTACK_WINDOWS:
            if w["start"] <= float(timestamp) <= w["end"]:
                attack_id = w["attack_id"]
                in_window = True
                break

        evidence = []

        # ---- Strong evidence: IP blacklist (independent of window) ----
        if ip in OPTC_KNOWN_IPS:
            evidence.append(f"optc_c2_ip:{ip}")

        # ---- Weak evidence: only evaluated if inside attack window ----
        if in_window:
            evidence.append("in_attack_window")

            suspicious = {
                "powershell", "mimikatz", "wmic", "plink", "nc",
                "filetransfer1000", "runme.bat", "update.exe",
                "deathstar", "invoke_wmi",
            }
            if exec_name in suspicious:
                evidence.append(f"suspicious_exec:{exec_name}")

            text = (cmdline + " " + process_path).lower()
            if any(p in text for p in ["runme.bat", "payroll.docx", "export.zip", "allgone.zip"]):
                evidence.append("suspicious_file_name")
            if "bypassuac" in text:
                evidence.append("privilege_escalation")
            if "invoke_wmi" in text or "wmic" in text:
                evidence.append("lateral_movement")
            if "netcat" in text or "nc.exe" in text:
                evidence.append("data_exfiltration")

        # ---- Final label: strong OR (in_window AND any evidence) ----
        strong = any(e.startswith("optc_c2_ip") for e in evidence)
        label = int(bool(strong) or (in_window and bool(evidence)))

        return label, attack_id if label else None, evidence, in_window