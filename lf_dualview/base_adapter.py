import gzip
import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
from tqdm import tqdm

CDM = "com.bbn.tc.schema.avro.cdm18."

def unwrap(x):
    if x is None:
        return None
    if isinstance(x, dict):
        if "map" in x:
            return x["map"]
        if len(x) == 1:
            k, v = next(iter(x.items()))
            if k in {"string", "long", "int", "double", "float", "boolean"} or k.endswith("UUID") or k.startswith(CDM):
                return v
    return x

def get_uuid(x):
    v = unwrap(x)
    return None if v is None else str(v)

def get_str(x, default=""):
    v = unwrap(x)
    return default if v is None else str(v)

def get_map(x):
    v = unwrap(x)
    return v if isinstance(v, dict) else {}

def ts_nanos(x):
    v = unwrap(x)
    return float(int(v) / 1000000000.0) if v is not None else 0.0

def open_text(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, "r", encoding="utf-8", errors="ignore")


def iter_member_lines(path, member_filter=None):
    """Yield ``(member_name, line)`` from a plain file, .gz or tar.gz."""
    name = str(path).lower()
    if name.endswith((".tar.gz", ".tgz", ".tar")):
        # streaming mode ("r|gz"): iterate members sequentially.  Non-streaming
        # "r:gz" calls getmembers(), which decompresses the *entire* archive
        # just to build the index -- for the 46 GB THEIA archive that alone
        # dominates runtime.
        mode = "r|gz" if name.endswith((".tar.gz", ".tgz")) else "r|"
        with tarfile.open(path, mode) as tf:
            for m in tf:
                if not m.isfile():
                    continue
                if member_filter is not None and m.name not in member_filter:
                    continue
                fh = tf.extractfile(m)
                if fh is None:
                    continue
                # stream members don't support TextIOWrapper (no seekable());
                # decode in large chunks and split lines manually
                buf = b""
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    buf += chunk
                    parts = buf.split(b"\n")
                    buf = parts.pop()
                    for p in parts:
                        yield m.name, p.decode("utf-8", errors="ignore")
                if buf:
                    yield m.name, buf.decode("utf-8", errors="ignore")
    else:
        with open_text(path) as f:
            for line in f:
                yield Path(path).name, line


def iter_lines(path, member_filter=None):
    """Yield decoded lines from a plain file, a .gz, or a .tar.gz archive.

    The DARPA TC releases ship as multi-gigabyte tar.gz archives; the THEIA E3
    engagement alone is ~46 GB uncompressed, which does not fit on a normal
    workstation.  Streaming the members keeps the on-disk footprint at the
    archive size.
    """
    for _, line in iter_member_lines(path, member_filter=member_filter):
        yield line

def record(line):
    try:
        obj = json.loads(line)
    except Exception:
        return None, None, ""
    datum = obj.get("datum", {})
    if not datum:
        return None, None, obj.get("source", "")
    k, body = next(iter(datum.items()))
    return k.split(".")[-1], body, obj.get("source", "")


@dataclass
class Subject:
    uuid: str
    cid: str = ""
    cmdline: str = ""
    path: str = ""
    ppid: str = ""
    tgid: str = ""
    host: str = ""

@dataclass
class Obj:
    uuid: str
    kind: str
    path: str = ""
    address: str = ""
    port: str = ""
    raw_type: str = ""


class DarpaBaseReader:
    """Base reader for DARPA Transparent Computing datasets."""

    PLATFORM = "UNKNOWN"

    def __init__(self, raw_dir, cfg):
        self.raw_dir = Path(raw_dir)
        self.cfg = cfg or {}
        self.include_members = set(
            (self.cfg.get("darpa_tc") or {}).get("include_members") or []
        ) or None
        self.subjects = {}
        self.objects = {}
        # ---- ground truth ------------------------------------------------
        # When an official annotation folder is available we label events from
        # it and *stop* using the rule/blacklist label_event(), whose evidence
        # used to be copied into the text input (label leakage).
        gtcfg = (self.cfg.get("ground_truth") or {})
        self.gt = None
        self.label_mode = str(gtcfg.get("label_mode", "subject_or_object"))
        self.label_kinds = gtcfg.get("label_kinds")
        if self.label_kinds is not None:
            self.label_kinds = {str(k) for k in self.label_kinds}
        self.object_state_change_only = bool(gtcfg.get("object_state_change_only", False))
        self.use_ground_truth = bool(gtcfg.get("enabled", True))
        if self.use_ground_truth:
            try:
                from lf_dualview.ground_truth import GroundTruthIndex, resolve_ground_truth_dir
                gtdir = resolve_ground_truth_dir(gtcfg.get("dir", "data/Ground_Truth"),
                                                 self.PLATFORM,
                                                 gtcfg.get("engagement", "E3"))
                if gtdir.exists():
                    self.gt = GroundTruthIndex(gtdir)
                    if len(self.gt) == 0:
                        self.gt = None
            except Exception as exc:  # never let GT loading break parsing
                print(f"  [gt] disabled ({exc})")
                self.gt = None

    def files(self):
        files = sorted([
            p for p in self.raw_dir.iterdir()
            if p.is_file() and ("json" in p.name or p.name.endswith(".gz"))
        ])
        # .tar.gz / .tgz hold JSONL members and are read by streaming (see
        # iter_lines); unrelated archives are ignored.
        files = [f for f in files
                 if not f.name.lower().endswith((".zip", ".7z", ".rar"))]
        # optional whitelist, e.g. to evaluate a single capture segment
        inc = (self.cfg.get("darpa_tc") or {}).get("include_files")
        if inc:
            wanted = {str(x) for x in inc}
            files = [f for f in files if f.name in wanted]
        if not files:
            raise FileNotFoundError(self.raw_dir)
        plat = self.PLATFORM.lower()
        matching = [f for f in files if plat in f.name.lower()]
        return matching if matching else files

    def platform(self, source, name):
        plat = self.PLATFORM.lower()
        s = f"{source} {name}".lower()
        if plat in s:
            return self.PLATFORM
        for known in ("cadets", "theia", "trace", "optc"):
            if known in s:
                return known.upper()
        return "UNKNOWN"

    def allowed(self, platform):
        return platform == self.PLATFORM

    def base(self, s):
        return Path(str(s).split()[0]).name if s else ""

    def build_index(self):
        for fp in self.files():
            for line in tqdm(iter_lines(fp, self.include_members), desc=f"index {fp.name}"):
                typ, body, source = record(line)
                if not typ or not isinstance(body, dict):
                    continue
                plat = self.platform(source, fp.name)
                if not self.allowed(plat):
                    continue
                if typ == "Subject":
                    self.index_subject(body)
                elif typ in {"FileObject", "NetFlowObject", "MemoryObject",
                             "SrcSinkObject", "UnnamedPipeObject"}:
                    self.index_object(typ, body)

    def index_subject(self, b):
        uuid = get_uuid(b.get("uuid"))
        if not uuid:
            return
        props = get_map(b.get("properties"))
        self.subjects[uuid] = Subject(
            uuid=uuid,
            cid=get_str(b.get("cid")),
            cmdline=get_str(b.get("cmdLine")) or str(props.get("cmdLine", "")),
            path=str(props.get("path", "")),
            ppid=str(props.get("ppid", "")),
            tgid=str(props.get("tgid", "")),
            host=get_str(b.get("hostId")) or str(props.get("host", "")),
        )

    def index_object(self, typ, b):
        uuid = get_uuid(b.get("uuid"))
        if not uuid:
            return
        props = get_map(b.get("properties"))
        kind = {"NetFlowObject": "socket", "MemoryObject": "memory",
                "UnnamedPipeObject": "pipe", "SrcSinkObject": "srcsink"}.get(typ, "file")
        path = (get_str(b.get("filename")) or get_str(b.get("path"))
                or str(props.get("path", "") or props.get("partial_path", "")))
        self.objects[uuid] = Obj(
            uuid=uuid,
            kind=kind,
            path=path,
            address=str(props.get("address", ""))
                     or get_str(b.get("remoteAddress"))
                     or get_str(b.get("localAddress")),
            port=str(props.get("port", ""))
                 or get_str(b.get("remotePort"))
                 or get_str(b.get("localPort")),
            raw_type=typ,
        )

    def infer_object_type(self, event_type, path):
        e = str(event_type).upper()
        p = str(path).lower()
        if any(x in e for x in ["CONNECT", "SEND", "RECV", "SOCKET"]):
            return "socket"
        if any(x in e for x in ["MMAP", "MPROTECT"]) or "mem" in p:
            return "memory"
        if "pipe" in p:
            return "pipe"
        if "/" in p:
            return "file"
        return "entity"

    def parse_events(self, max_events=None):
        self.build_index()
        rows = []
        n = 0
        for fp in self.files():
            for line in tqdm(iter_lines(fp, self.include_members), desc=f"events {fp.name}"):
                typ, b, source = record(line)
                if typ != "Event" or not isinstance(b, dict):
                    continue
                plat = self.platform(source, fp.name)
                if not self.allowed(plat):
                    continue
                row = self.event_row(b, source, plat, fp.name)
                if row:
                    rows.append(row)
                    n += 1
                    if max_events and n >= max_events:
                        return pd.DataFrame(rows)
        return pd.DataFrame(rows)

    def event_row(self, b, source, platform, file_name):
        event_id = get_uuid(b.get("uuid"))
        if not event_id:
            return None
        event_type = str(b.get("type", "UNKNOWN"))
        timestamp = ts_nanos(b.get("timestampNanos"))
        # A small number of TC records contain placeholder or corrupt
        # timestampNanos values (for example 3,935 seconds after the epoch).
        # Keeping them makes the sliding-window generator enumerate decades of
        # empty windows.  They carry no usable temporal provenance and are
        # excluded before indexing.
        if timestamp <= 1e8 or timestamp > 4e9:
            return None
        props = get_map(b.get("properties"))
        subj_id = get_uuid(b.get("subject"))
        obj_id = get_uuid(b.get("predicateObject"))
        subj = self.subjects.get(subj_id)
        obj = self.objects.get(obj_id)

        exec_name = str(props.get("exec", ""))
        if not exec_name and subj:
            exec_name = self.base(subj.path) or self.base(subj.cmdline)
        if not exec_name:
            exec_name = "unknown_process"

        if subj and platform == "THEIA":
            subject = f"{subj.path or exec_name}|pid={subj.cid}|tgid={subj.tgid}"
        else:
            subject = f"{exec_name}|pid={subj.cid if subj else ''}"
        host = (get_str(b.get("hostId"))
                or str(props.get("host", ""))
                or (subj.host if subj else "")
                or "unknown_host")
        obj_path = (get_str(b.get("predicateObjectPath"))
                    or str(props.get("partial_path", ""))
                    or (obj.path if obj else "")
                    or f"object:{obj_id}")
        obj_type = obj.kind if obj else self.infer_object_type(event_type, obj_path)
        ip = str(props.get("address", "")) or (obj.address if obj else "")
        port = str(props.get("port", "")) or (obj.port if obj else "")
        cmdline = str(props.get("cmdLine", "")) or (subj.cmdline if subj else "")
        process_path = subj.path if subj else ""

        if self.gt is not None:
            # official annotation; no evidence token is written into the text
            if self.label_kinds is not None:
                y, attack_id, gt_kind = self.gt.label_event_by_kinds(
                    event_id, subj_id, obj_id, self.label_kinds,
                    event_type=event_type,
                    object_state_change_only=self.object_state_change_only)
            else:
                y, attack_id, gt_kind = self.gt.label_event(
                    event_id, subj_id, obj_id, mode=self.label_mode)
            evidence = []
            in_window = (y == 1)
        else:
            y, attack_id, evidence, in_window = self.label_event(
                timestamp, platform, event_type,
                exec_name, process_path, cmdline, ip, port, props,
            )
            gt_kind = None
        m = {
            "source": source, "platform": platform, "file_name": file_name,
            "subject_uuid": subj_id, "object_uuid": obj_id,
            "exec": exec_name, "cmdLine": cmdline, "process_path": process_path,
            "pid": subj.cid if subj else "",
            "ppid": str(props.get("ppid", "")) or (subj.ppid if subj else ""),
            "tgid": subj.tgid if subj else "",
            "fd": str(props.get("fd", "")),
            "address": ip, "port": port, "prot": str(props.get("prot", "")),
            "rc": str(props.get("rc", "")) or str(props.get("return_value", "")),
            "flags": str(props.get("flags", "")), "mode": str(props.get("mode", "")),
            "attack_evidence": evidence, "in_covered_attack_window": in_window,
            "gt_kind": gt_kind, "gt_source": ("official" if self.gt is not None else "rule"),
        }
        return {
            "event_id": event_id, "timestamp": timestamp, "host": host,
            "subject": subject, "subject_type": "process",
            "object": obj_path, "object_type": obj_type,
            "action": event_type, "event_type": event_type,
            "metadata": m, "label": int(y), "attack_id": attack_id,
        }

    def label_event(self, timestamp, platform, event_type,
                    exec_name, process_path, cmdline, ip, port, props):
        """Override in subclasses with dataset-specific labeling."""
        return 0, None, [], False
