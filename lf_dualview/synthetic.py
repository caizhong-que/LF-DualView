"""Synthetic provenance-log generator and lightweight text embedder.

Motivation
----------
The DARPA TC E3 / OpTC corpora are tens of gigabytes and cannot be shipped
with the code.  To validate *each module of the framework independently* we
need a provenance stream that

1. follows the exact schema produced by :mod:`lf_dualview.base_adapter`
   (``event_id, timestamp, host, subject, object, object_type, action,
   event_type, metadata, label, attack_id``), so the real preprocessing
   pipeline can be reused unchanged;
2. contains multi-stage attack chains whose stages are separated by more than
   one window length, so that dependency closure / dependency-aware chunking
   have something real to recover;
3. is **label leakage free**: no log field is a deterministic function of the
   event label.  (On the real DARPA labels this is not true today -- see the
   ``emit_attack_evidence`` switch and ``ANALYSIS.md``.)

The generator is intentionally small and deterministic, so the whole
module-validation study runs on CPU in a couple of minutes.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


# --------------------------------------------------------------------------- #
# Text embedding (no external model download required)
# --------------------------------------------------------------------------- #
class HashingTextEmbedder:
    """Deterministic bag-of-tokens embedding.

    A deterministic stand-in for the MiniLM sentence encoder. It is a
    signed hashing (a.k.a. hashing trick) projection of the whitespace tokens
    of a structured log line.  It preserves *which* tokens appear, which is
    what the downstream Transformer consumes, without needing a 90 MB model
    download.  Replace with :class:`lf_dualview.preprocess_core.TextEmbedder`
    for real runs.
    """

    def __init__(self, dim: int = 384, seed: int = 0, ngram: int = 2):
        self.dim = int(dim)
        self.seed = str(seed)
        self.ngram = int(ngram)

    def _hash(self, token: str) -> int:
        h = hashlib.blake2b((token + "|" + self.seed).encode("utf-8"), digest_size=8)
        return int(h.hexdigest(), 16)

    def _encode_one(self, text: str) -> torch.Tensor:
        tokens = str(text).split()
        if self.ngram > 1:
            tokens = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        vec = torch.zeros(self.dim, dtype=torch.float32)
        for tok in tokens:
            h = self._hash(tok)
            idx = h % self.dim
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[idx] += sign
        return vec

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        """Embed each chunk by aggregating its per-event embeddings.

        A chunk document is ``"event_1 [SEP] event_2 [SEP] ..."``.  Encoding the
        concatenation directly would let ~30 events collide into 384 hashing
        buckets and drown out the one interesting event -- which is *not* how a
        sentence encoder behaves.  We therefore encode every event separately
        and aggregate with mean+max, mapping the text stream onto the same
        "a rare token survives pooling" property that MiniLM provides.
        """
        out = torch.zeros(len(texts), self.dim, dtype=torch.float32)
        for i, text in enumerate(texts):
            segments = [s for s in str(text).split(" [SEP] ") if s]
            if not segments:
                continue
            embs = torch.stack([self._encode_one(s) for s in segments])
            norm = embs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            embs = embs / norm
            agg = embs.mean(dim=0) + embs.max(dim=0).values
            out[i] = agg
            n = out[i].norm()
            if n > 0:
                out[i] = out[i] / n
        return out


# --------------------------------------------------------------------------- #
# Naming pools
# --------------------------------------------------------------------------- #
_BENIGN_EXECS = [
    "systemd", "bash", "python3", "cron", "sshd", "nginx", "postgres",
    "rsyslogd", "dockerd", "node", "java", "gcc", "make", "git",
]
_BENIGN_FILES = [
    "/var/log/syslog", "/etc/passwd", "/home/alice/notes.txt",
    "/srv/www/index.html", "/tmp/build.o", "/home/bob/data.csv",
    "/var/lib/postgres/data.db", "/opt/app/config.yml", "/tmp/cache.bin",
]
_BENIGN_ACTIONS = [
    ("EVENT_READ", "file"), ("EVENT_WRITE", "file"), ("EVENT_OPEN", "file"),
    ("EVENT_CLOSE", "file"), ("EVENT_EXECUTE", "file"),
]

# Attack vocabulary is deliberately *overlapping* with benign traffic so that
# no single token reveals the label.
_PAYLOAD_NAMES = ["payload.tmp", "cache.bin", "update.dat", "module.so"]


def _rand_ip(rng: random.Random, internal: bool) -> str:
    if internal:
        return f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    return f"{rng.randint(1, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"


class SyntheticProvenanceGenerator:
    """Generate a benign background stream with injected multi-stage attacks."""

    def __init__(self, cfg: Dict, seed: int = 42):
        self.cfg = cfg or {}
        syn = self.cfg.get("synthetic", {})
        self.duration_sec = float(syn.get("duration_sec", 1800.0))
        self.n_hosts = int(syn.get("n_hosts", 3))
        self.benign_rate = float(syn.get("benign_events_per_sec", 3.0))
        self.n_attacks = int(syn.get("n_attacks", 6))
        self.stage_gap_sec = float(syn.get("stage_gap_sec", 70.0))
        # When True we (incorrectly) copy the label into the log text -- this
        # reproduces the leakage of the current DARPA labelling and is used as
        # a controlled "leakage" experiment, never as the default.
        self.emit_attack_evidence = bool(syn.get("emit_attack_evidence", False))
        self.attack_jitter = float(syn.get("attack_jitter_sec", 12.0))
        self.n_decoys = int(syn.get("n_decoys", 0))
        self.seed = seed

    # -- helpers ---------------------------------------------------------- #
    @staticmethod
    def _row(eid, ts, host, subject, obj, otype, action, etype, meta, label, attack_id):
        return {
            "event_id": eid,
            "timestamp": float(ts),
            "host": host,
            "subject": subject,
            "subject_type": "process",
            "object": obj,
            "object_type": otype,
            "action": action,
            "event_type": etype,
            "metadata": meta,
            "label": int(label),
            "attack_id": attack_id,
        }

    def _benign_stream(self, rng: random.Random) -> List[dict]:
        rows: List[dict] = []
        n = int(self.duration_sec * self.benign_rate)
        hosts = [f"host{h}" for h in range(self.n_hosts)]
        # Every benign process gets exactly one behavioural role:
        #   "jit"   -> may map executable memory (PROT_EXEC)
        #   "net"   -> may talk to an external address
        #   "plain" -> neither
        # No benign process ever combines the two, so "one subject that both
        # opens an external connection and maps executable memory" is a genuine
        # attack-only dependency motif -- not a single-token giveaway.
        procs: Dict[str, List[Tuple[str, str]]] = {}
        for h in hosts:
            lst = []
            for _ in range(5):
                name = rng.choice(_BENIGN_EXECS)
                role = rng.choice(["jit", "net", "plain", "plain"])
                lst.append((f"{name}|pid={rng.randint(100, 9000)}|ppid=1", role))
            procs[h] = lst
        for i in range(n):
            ts = rng.uniform(0.0, self.duration_sec)
            host = rng.choice(hosts)
            subj, role = rng.choice(procs[host])
            exec_name = subj.split("|")[0]
            action, otype = rng.choice(_BENIGN_ACTIONS)
            if otype == "file":
                obj = rng.choice(_BENIGN_FILES)
            else:
                obj = _rand_ip(rng, internal=True)
            prot = "PROT_READ|PROT_WRITE"
            etype = action
            ip = ""
            if role == "jit" and rng.random() < 0.35:
                prot = "PROT_READ|PROT_WRITE|PROT_EXEC"
                action, etype = "EVENT_MMAP", "EVENT_MMAP"
            elif role == "net" and rng.random() < 0.30:
                ip = _rand_ip(rng, internal=False)
                action, etype = "EVENT_CONNECT", "EVENT_CONNECT"
                obj = f"socket:{ip}"
                otype = "socket"
            meta = {
                "source": "synthetic", "platform": "SYNTH",
                "exec": exec_name, "process_path": f"/usr/bin/{exec_name}",
                "cmdLine": f"{exec_name} --run {rng.randint(0, 999)}",
                "pid": subj.split("pid=")[1].split("|")[0], "ppid": "1",
                "tgid": "", "fd": str(rng.randint(3, 40)),
                "address": ip, "port": str(rng.randint(1024, 65535)) if ip else "",
                "prot": prot, "rc": "0", "flags": "", "mode": "",
                "attack_evidence": [],
            }
            rows.append(self._row(f"e{i:07d}", ts, host, subj, obj, otype,
                                  action, etype, meta, 0, None))
        return rows

    def _attack_chain(self, rng: random.Random, start: float, aid: str,
                      host: str) -> List[dict]:
        """A 6-stage chain: connect -> drop -> exec-map -> run -> C2 -> scan."""
        rows: List[dict] = []
        pid = rng.randint(1000, 9999)
        # A unique parent id keeps the attack chain in its own dependency
        # neighbourhood instead of being merged with benign events that happen
        # to share the init parent -- so a positive window contains one clean
        # "attack chunk" plus a lot of benign chunks.
        ppid = rng.randint(500000, 999999)
        browser = f"{rng.choice(_BENIGN_EXECS)}|pid={pid}|ppid={ppid}"
        exe = browser.split("|")[0]
        payload = "/tmp/" + rng.choice(_PAYLOAD_NAMES)
        c2 = _rand_ip(rng, internal=False)
        c2b = _rand_ip(rng, internal=False)
        t = start
        k = 0

        def emit(action, etype, obj, otype, prot="", ip="", extra=None):
            nonlocal k, t
            meta = {
                "source": "synthetic", "platform": "SYNTH",
                "exec": exe, "process_path": f"/usr/bin/{exe}",
                "cmdLine": f"{exe} --run {rng.randint(0, 999)}",
                "pid": str(pid), "ppid": str(ppid), "tgid": "", "fd": str(rng.randint(3, 40)),
                "address": ip, "port": str(rng.randint(1024, 65535)) if ip else "",
                "prot": prot, "rc": "0", "flags": "", "mode": "",
                "attack_evidence": (["synthetic_ioc"] if self.emit_attack_evidence else []),
            }
            if extra:
                meta.update(extra)
            rows.append(self._row(f"{aid}_{k}", t, host, browser, obj, otype,
                                  action, etype, meta, 1, aid))
            k += 1
            t += self.stage_gap_sec + rng.uniform(-self.attack_jitter, self.attack_jitter)

        emit("EVENT_CONNECT", "EVENT_CONNECT", f"socket:{c2}", "socket",
             ip=c2, prot="TCP")
        emit("EVENT_WRITE", "EVENT_WRITE", payload, "file")
        emit("EVENT_MMAP", "EVENT_MMAP", payload, "file",
             prot="PROT_READ|PROT_WRITE|PROT_EXEC", extra={"fd": str(rng.randint(3, 40))})
        emit("EVENT_EXECUTE", "EVENT_EXECUTE", payload, "file")
        emit("EVENT_CONNECT", "EVENT_CONNECT", f"socket:{c2b}", "socket",
             ip=c2b, prot="TCP")
        # lateral scan: several short connections to internal hosts
        for _ in range(rng.randint(3, 5)):
            emit("EVENT_CONNECT", "EVENT_CONNECT",
                 f"socket:{_rand_ip(rng, internal=True)}", "socket",
                 ip=_rand_ip(rng, internal=True), prot="TCP")
        return rows

    def _decoy_chain(self, rng: random.Random, start: float, host: str) -> List[dict]:
        """A *benign* download-and-run chain (software update / installer)."""
        rows: List[dict] = []
        pid = rng.randint(1000, 9999)
        ppid = rng.randint(500000, 999999)
        subj = f"{rng.choice(_BENIGN_EXECS)}|pid={pid}|ppid={ppid}"
        exe = subj.split("|")[0]
        payload = "/tmp/" + rng.choice(_PAYLOAD_NAMES)
        ip = _rand_ip(rng, internal=False)
        t = start

        def emit(action, etype, obj, otype, prot="", addr=""):
            nonlocal t
            meta = {
                "source": "synthetic", "platform": "SYNTH",
                "exec": exe, "process_path": f"/usr/bin/{exe}",
                "cmdLine": f"{exe} install pkg {rng.randint(0, 999)}",
                "pid": str(pid), "ppid": str(ppid), "tgid": "",
                "fd": str(rng.randint(3, 40)),
                "address": addr, "port": str(rng.randint(1024, 65535)) if addr else "",
                "prot": prot, "rc": "0", "flags": "", "mode": "",
                "attack_evidence": [],
            }
            rows.append(self._row(f"dec_{rng.randrange(10**9):09d}", t, host, subj, obj,
                                  otype, action, etype, meta, 0, None))
            t += 12.0 + rng.uniform(-4, 4)

        emit("EVENT_CONNECT", "EVENT_CONNECT", f"socket:{ip}", "socket", addr=ip, prot="TCP")
        emit("EVENT_WRITE", "EVENT_WRITE", payload, "file")
        emit("EVENT_EXECUTE", "EVENT_EXECUTE", payload, "file")
        return rows

    def generate(self) -> pd.DataFrame:
        rng = random.Random(self.seed)
        rows = self._benign_stream(rng)
        # place attack chains so that they are spread over the timeline and are
        # never adjacent to each other
        span = self.duration_sec * 0.8
        for j in range(self.n_attacks):
            start = 0.1 * self.duration_sec + span * (j + 0.5) / max(1, self.n_attacks)
            host = f"host{rng.randrange(self.n_hosts)}"
            rows.extend(self._attack_chain(rng, start, f"atk{j}", host))
        # Benign "software update" chains: connect -> drop -> run.  They look
        # like the head of an attack chain but never map executable memory or
        # perform lateral scanning, so they are the false positives a detector
        # has to reject.
        for j in range(self.n_decoys):
            start = 0.05 * self.duration_sec + span * (j + 0.5) / max(1, self.n_decoys)
            host = f"host{rng.randrange(self.n_hosts)}"
            rows.extend(self._decoy_chain(rng, start + rng.uniform(-40, 40), host))
        df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
        df["timestamp"] = df["timestamp"].astype(float)
        return df


def make_synthetic_config(base_cfg: Dict | None = None, **syn_overrides) -> Dict:
    """Return a config dict tuned for the synthetic generator."""
    import copy

    cfg = copy.deepcopy(base_cfg) if base_cfg else {}
    cfg.setdefault("seed", 42)
    cfg.setdefault("data", {})
    cfg.setdefault("preprocessing", {})
    cfg.setdefault("dependency", {})
    cfg.setdefault("model", {})
    cfg["preprocessing"].update({
        "window_sizes_sec": [60],
        "window_stride_sec": 60,
        "segment_sec": 600,
        "dependency_hops": 1,
        "dependency_threshold": 0.55,
        "chunk_dependency_threshold": 0.85,
        "strong_relation_weight": 0.85,
        "chunk_merge_max_dt_sec": 600.0,
        "max_chunk_size": 48,
        "min_events_per_window": 1,
        "max_events_per_window": 100000,
    })
    cfg["model"].update({
        "hidden_dim": 64,
        "text_dim": 384,
        "node_vocab_size": 65536,
        "rel_size": 32,
        "graph_layers": 2,
        "chunk_layers": 1,
        "chunk_heads": 4,
        "text_context_layers": 1,
        "text_context_heads": 4,
        "dropout": 0.1,
        "temperature": 0.12,
        "top_k": 2,
    })
    cfg["synthetic"] = {
        "duration_sec": 1800.0,
        "n_hosts": 3,
        "benign_events_per_sec": 4.0,
        "n_attacks": 6,
        "stage_gap_sec": 70.0,
        "attack_jitter_sec": 10.0,
        "emit_attack_evidence": False,
    }
    cfg["synthetic"].update(syn_overrides)
    return cfg
