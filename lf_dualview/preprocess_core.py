import hashlib
import math
import re
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

_RELATIONS = ["same_subject", "same_object", "fd_lifecycle", "parent_process",
              "same_exec", "network_flow", "memory_permission", "attack_evidence_link"]
_REL_CODE = {r: i for i, r in enumerate(_RELATIONS)}
_REL_NAME = np.array(_RELATIONS, dtype=object)

def meta(row):
    m = row.get("metadata", {})
    return m if isinstance(m, dict) else {}

# Precompiled regex patterns for sanitize
_PAT_IP = re.compile(r"([0-9]{1,3}\.){3}[0-9]{1,3}")
_PAT_NUM = re.compile(r"\b\d+\b")
_PAT_WS = re.compile(r"\s+")


def nonempty(x) -> bool:
    """Truthiness that also works for numpy arrays read back from parquet.

    ``attack_evidence`` is a list in the reader but round-trips through
    parquet as an ndarray, where ``if arr:`` raises "truth value of an empty
    array is ambiguous".
    """
    if x is None:
        return False
    if isinstance(x, str):
        return x != ""
    try:
        return len(x) > 0
    except TypeError:
        return bool(x)


def sanitize(x):
    s = "" if x is None else str(x)
    s = s.replace("\\", "/")
    s = _PAT_IP.sub("<IP>", s)
    s = _PAT_NUM.sub("<NUM>", s)
    s = _PAT_WS.sub(" ", s)
    return s[:256]

def risk_feature(row):
    m = meta(row)
    text = " ".join(str(m.get(k, "")) for k in ["exec", "process_path", "cmdLine", "address", "port", "prot"])
    path = str(row.get("object", ""))
    risk = []
    if "/tmp" in path or "/var/tmp" in path:
        risk.append("tmp_path")
    if "PROT_EXEC" in text.upper():
        risk.append("exec_mem")
    if nonempty(m.get("address")):
        risk.append("network")
    if nonempty(m.get("attack_evidence")):
        risk.append("ioc")
    return "|".join(risk) if risk else "none"

def event_text(row, base_ts, pos, n):
    m = meta(row)
    dt = float(row.get("timestamp", 0.0)) - float(base_ts)
    dq = pos / max(1, n - 1)
    parts = [
        f"type={sanitize(row.get('event_type'))}",
        f"action={sanitize(row.get('action'))}",
        f"exec={sanitize(m.get('exec'))}",
        f"path={sanitize(row.get('object'))}",
        f"dt={dt:.3f}",
        f"dq={dq:.3f}",
        f"risk={row.get('_risk', risk_feature(row))}",
        f"host={sanitize(row.get('host'))}",
        f"subject={sanitize(row.get('subject'))}",
        f"object_type={sanitize(row.get('object_type'))}",
    ]
    for k in ["platform", "process_path", "cmdLine", "pid", "ppid", "tgid", "fd", "address", "port", "prot", "rc", "flags", "mode"]:
        if m.get(k) not in [None, "", [], {}]:
            parts.append(f"{k}={sanitize(m.get(k))}")
    return " ".join(parts)


def event_text_static(row, mask_identifiers=False):
    """Event text *without* window-relative fields (dt/dq).

    Dropping dt/dq makes the per-event text independent of the window, so it
    can be embedded **once** for the whole capture and reused across every
    window -- which is what makes preprocessing tractable on a 13M-event
    capture.  Relative position is still available to the model through the
    chunk structure and the chunk-level Transformer.
    """
    m = meta(row)
    if mask_identifiers:
        subject_type = sanitize(row.get("subject_type") or "entity")
        object_type = sanitize(row.get("object_type") or "entity")
        parts = [
            f"type={sanitize(row.get('event_type'))}",
            f"action={sanitize(row.get('action'))}",
            f"exec={sanitize(m.get('exec'))}",
            f"path=<OBJECT:{object_type}>",
            f"risk={row.get('_risk', risk_feature(row))}",
            "host=<HOST>",
            f"subject=<SUBJECT:{subject_type}>",
            f"object_type={object_type}",
        ]
        for k in ["platform", "prot", "rc", "flags", "mode"]:
            if m.get(k) not in [None, "", [], {}]:
                parts.append(f"{k}={sanitize(m.get(k))}")
        return " ".join(parts)
    parts = [
        f"type={sanitize(row.get('event_type'))}",
        f"action={sanitize(row.get('action'))}",
        f"exec={sanitize(m.get('exec'))}",
        f"path={sanitize(row.get('object'))}",
        f"risk={row.get('_risk', risk_feature(row))}",
        f"host={sanitize(row.get('host'))}",
        f"subject={sanitize(row.get('subject'))}",
        f"object_type={sanitize(row.get('object_type'))}",
    ]
    for k in ["platform", "process_path", "cmdLine", "pid", "ppid", "tgid", "fd",
              "address", "port", "prot", "rc", "flags", "mode"]:
        if m.get(k) not in [None, "", [], {}]:
            parts.append(f"{k}={sanitize(m.get(k))}")
    return " ".join(parts)

class DependencyBuilder:
    def __init__(self, cfg):
        d = cfg.get("dependency", {})
        self.beta = float(d.get("beta", 0.25))
        self.lam = float(d.get("lambda_time", 0.01))
        self.max_hist = int(d.get("max_history_per_key", 3))
        self.base = d.get("relation_base_weights", {})

    def w(self, rel, dt):
        a = float(self.base.get(rel, 0.6))
        return 1.0 / (1.0 + math.exp(-(a + self.beta * math.exp(-self.lam * max(0.0, dt)))))

    def _weights(self, rel, dt):
        a = float(self.base.get(rel, 0.6))
        dt = np.maximum(0.0, np.asarray(dt, dtype=np.float64))
        return 1.0 / (1.0 + np.exp(-(a + self.beta * np.exp(-self.lam * dt))))

    def _family_edges(self, keys, mask, rel, ts):
        """Vectorised: link each event to its <=max_hist predecessors per key."""
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return None
        d = pd.DataFrame({
            "key": np.asarray(keys, dtype=object)[idx],
            "pos": idx,
            "ts": ts[idx],
        })
        d = d.sort_values(["key", "ts"], kind="mergesort").reset_index(drop=True)
        src, dst, dt = [], [], []
        grp = d.groupby("key", sort=False)
        for s in range(1, self.max_hist + 1):
            prev_pos = grp["pos"].shift(s).to_numpy()
            prev_ts = grp["ts"].shift(s).to_numpy()
            ok = ~pd.isna(prev_pos)
            if not ok.any():
                break
            src.append(prev_pos[ok].astype(np.int64))
            dst.append(d["pos"].to_numpy()[ok])
            dt.append(d["ts"].to_numpy()[ok] - prev_ts[ok])
        if not src:
            return None
        src = np.concatenate(src); dst = np.concatenate(dst); dt = np.concatenate(dt)
        # positional indices + float32 keep peak memory low (a 13M-event
        # capture produces tens of millions of edges)
        return pd.DataFrame({
            "src": src.astype(np.int32),
            "dst": dst.astype(np.int32),
            "rel": np.int8(_REL_CODE[rel]),
            "weight": self._weights(rel, dt).astype(np.float32),
        })

    def build(self, events, threshold=None):
        """Build the event-level dependency edge set.

        Rewritten as a vectorised group-by-shift over each relation family.
        The previous ``DataFrame.iterrows()`` implementation was unusable on
        real captures (millions of events).
        """
        ev = events.sort_values("timestamp").reset_index(drop=True)
        n = len(ev)
        if n == 0:
            return pd.DataFrame(columns=["src", "dst", "rel", "weight"])

        eid = ev["event_id"].astype(str).to_numpy()
        ts = ev["timestamp"].to_numpy(dtype=np.float64)
        host = ev["host"].astype(str).to_numpy()
        subj = ev["subject"].astype(str).to_numpy()
        obj = ev["object"].astype(str).to_numpy()
        otype = ev["object_type"].astype(str).to_numpy()
        etype = ev["event_type"].astype(str).str.upper().to_numpy()

        # single pass over metadata
        fd = np.full(n, "", dtype=object)
        parent = np.full(n, "", dtype=object)
        exe = np.full(n, "", dtype=object)
        ipa = np.full(n, "", dtype=object)
        port = np.full(n, "", dtype=object)
        prot = np.full(n, "", dtype=object)
        evidence = [[] for _ in range(n)]
        for i, m in enumerate(ev["metadata"].to_numpy()):
            if not isinstance(m, dict):
                continue
            fd[i] = m.get("fd") or ""
            parent[i] = m.get("ppid") or m.get("tgid") or ""
            exe[i] = m.get("exec") or m.get("process_path") or ""
            ipa[i] = m.get("address") or ""
            port[i] = m.get("port") or ""
            prot[i] = str(m.get("prot") or "").upper()
            ev_list = m.get("attack_evidence")
            if nonempty(ev_list):
                evidence[i] = list(ev_list)

        host_key = pd.Series(host, dtype="object")

        families = []
        families.append(self._family_edges(subj, np.ones(n, bool), "same_subject", ts))
        families.append(self._family_edges(obj, np.ones(n, bool), "same_object", ts))
        families.append(self._family_edges(
            host_key + "|" + pd.Series(subj, dtype="object") + "|" + pd.Series(fd, dtype="object"),
            np.char.not_equal(fd.astype(str), ""), "fd_lifecycle", ts))
        families.append(self._family_edges(
            host_key + "|" + pd.Series(parent, dtype="object"),
            np.char.not_equal(parent.astype(str), ""), "parent_process", ts))
        families.append(self._family_edges(
            host_key + "|" + pd.Series(exe, dtype="object"),
            np.char.not_equal(exe.astype(str), ""), "same_exec", ts))

        is_net = np.array([("CONNECT" in t or "SEND" in t or "RECV" in t or "SOCKET" in t)
                           for t in etype]) | (otype == "socket")
        families.append(self._family_edges(
            host_key + "|" + pd.Series(ipa, dtype="object") + "|" + pd.Series(port, dtype="object"),
            is_net & (np.asarray(ipa, dtype=str) != ""), "network_flow", ts))

        is_mem = np.array([("MPROTECT" in t or "MMAP" in t) for t in etype]) | (otype == "memory")
        exec_prot = np.array(["EXEC" in p for p in prot.astype(str)])
        families.append(self._family_edges(
            host_key + "|" + pd.Series(subj, dtype="object"),
            is_mem & exec_prot, "memory_permission", ts))

        has_ev = np.array([len(e) > 0 for e in evidence])
        if has_ev.any():
            flat_key, flat_pos = [], []
            for i in np.flatnonzero(has_ev):
                for e in evidence[i]:
                    flat_key.append(f"{host[i]}|{e}")
                    flat_pos.append(i)
            keys = np.empty(n, dtype=object); keys[:] = ""
            # build a dedicated family table for the exploded evidence keys
            d = pd.DataFrame({"key": flat_key, "pos": np.array(flat_pos), "ts": ts[np.array(flat_pos)]})
            d = d.sort_values(["key", "ts"], kind="mergesort").reset_index(drop=True)
            src, dst, dt = [], [], []
            grp = d.groupby("key", sort=False)
            for s in range(1, self.max_hist + 1):
                pp = grp["pos"].shift(s).to_numpy(); pt = grp["ts"].shift(s).to_numpy()
                ok = ~pd.isna(pp)
                if not ok.any():
                    break
                src.append(pp[ok].astype(np.int64)); dst.append(d["pos"].to_numpy()[ok])
                dt.append(d["ts"].to_numpy()[ok] - pt[ok])
            if src:
                families.append(pd.DataFrame({
                    "src": np.concatenate(src).astype(np.int32),
                    "dst": np.concatenate(dst).astype(np.int32),
                    "rel": np.int8(_REL_CODE["attack_evidence_link"]),
                    "weight": self._weights("attack_evidence_link", np.concatenate(dt)).astype(np.float32),
                }))

        families = [f for f in families if f is not None and len(f)]
        if not families:
            return pd.DataFrame(columns=["src", "dst", "rel", "weight"])
        result = pd.concat(families, ignore_index=True)
        del families
        if threshold is not None:
            result = result[result["weight"].to_numpy() >= float(threshold)].reset_index(drop=True)
        # positions -> event ids only at the very end (memory)
        result["src"] = pd.Categorical(eid[result["src"].to_numpy()])
        result["dst"] = pd.Categorical(eid[result["dst"].to_numpy()])
        result["rel"] = pd.Categorical(_REL_NAME[result["rel"].to_numpy()])
        return result

class WindowChunkBuilder:
    def __init__(self, cfg):
        p = cfg.get("preprocessing", {})
        d = cfg.get("dependency", {})
        self.sizes = p.get("window_sizes_sec", [300, 900])
        self.stride = int(p.get("window_stride_sec", 150))
        self.dep_hops = int(p.get("dependency_hops", 2))
        self.dep_th = float(p.get("dependency_threshold", 0.58))
        self.chunk_th = float(p.get("chunk_dependency_threshold", 0.68))
        self.max_chunk = int(p.get("max_chunk_size", 96))
        self.min_events = int(p.get("min_events_per_window", 8))
        self.max_events = int(p.get("max_events_per_window", 4000))
        # ---- closure semantics ------------------------------------------
        # "directed"   -> follow high-confidence out-edges
        # "symmetric"  -> undirected neighbourhood (legacy behaviour)
        self.closure_mode = str(p.get("closure_mode", "directed")).lower()
        # ---- dependency-aware chunking ----------------------------------
        # R_strong is derived from the dependency-type base weights instead of
        # being hard-coded, so the merge set is a principled parameter.
        explicit = p.get("strong_relations")
        if explicit:
            self.strong_rels = set(explicit)
        else:
            strong_th = float(p.get("strong_relation_weight", 0.85))
            base = d.get("relation_base_weights", {})
            self.strong_rels = {r for r, w in base.items() if float(w) >= strong_th}
        if not self.strong_rels:  # fall back for configs without base weights
            self.strong_rels = {
                "fd_lifecycle", "parent_process", "network_flow",
                "memory_permission", "attack_evidence_link",
            }
        # merge constraint: |t_p - t_q| <= delta_rho
        self.merge_max_dt = float(p.get("chunk_merge_max_dt_sec", 1e9))

    # ------------------------------------------------------------------ #
    # windowing
    # ------------------------------------------------------------------ #

    def windows(self, events):
        """Sliding windows via binary search (was O(W*N) boolean masking)."""
        events = events.sort_values("timestamp").reset_index(drop=True)
        if events.empty:
            return []
        ts = events["timestamp"].to_numpy(dtype=np.float64)
        eids = events["event_id"].astype(str).to_numpy()
        labels = events["label"].to_numpy()
        n = len(ts)
        cum_pos = np.concatenate([[0], np.cumsum(labels > 0)])
        t0, t1 = float(ts[0]), float(ts[-1])
        out = []; wid = 0
        discarded_low = discarded_high = 0
        for size in self.sizes:
            starts = np.arange(t0, t1 + 1e-9, float(self.stride))
            lo = np.searchsorted(ts, starts, side="left")
            hi = np.searchsorted(ts, starts + float(size), side="left")
            counts = hi - lo
            for k in range(len(starts)):
                c = int(counts[k])
                if c < self.min_events:
                    discarded_low += 1
                    continue
                if c > self.max_events:
                    discarded_high += 1
                    continue
                a, b = int(lo[k]), int(hi[k])
                out.append({
                    "window_id": f"w{wid}",
                    "start": float(starts[k]),
                    "end": float(starts[k]) + float(size),
                    "event_ids": eids[a:b].tolist(),
                    "label": int((cum_pos[b] - cum_pos[a]) > 0),
                })
                wid += 1
        print(f"  Window summary: kept={len(out)}, discarded_low={discarded_low}, "
              f"discarded_high={discarded_high}")
        return out

    def _adjacency(self, deps):
        """Build an adjacency map over high-confidence dependency edges.

        ``directed``  -> only out-edges.
        ``symmetric`` -> both directions (legacy).
        """
        g = defaultdict(list)
        symmetric = self.closure_mode != "directed"
        for r in deps.itertuples(index=False):
            if float(r.weight) >= self.dep_th:
                s, d = str(r.src), str(r.dst)
                g[s].append(d)
                if symmetric:
                    g[d].append(s)
        return g

    def closure(self, ids, deps):
        g = self._adjacency(deps)
        seen = set(ids); q = deque((x, 0) for x in ids)
        while q:
            x, h = q.popleft()
            if h >= self.dep_hops:
                continue
            for y in g.get(x, []):
                if y not in seen:
                    seen.add(y); q.append((y, h + 1))
        return list(seen)

    def closure_fast(self, ids, deps, src_idx, dst_idx,
                     time_range=None, event_timestamps=None):
        """Dict-indexed k-hop closure with an optional time-range guard.

        Directed mode follows out-edges only:
        ``Cl_k(W) = W u {e_v | exists e_u in W, d_GE(e_u, e_v) <= k, w >= theta}``.
        """
        all_ids = set(ids)
        frontier = set(ids)
        directed = self.closure_mode == "directed"
        for _ in range(self.dep_hops):
            rows = set()
            for eid in frontier:
                rows.update(src_idx.get(eid, ()))
                if not directed:
                    rows.update(dst_idx.get(eid, ()))
            if not rows:
                break
            sub = deps.iloc[list(rows)]
            new_frontier = set()
            for r in sub.itertuples(index=False):
                if float(r.weight) < self.dep_th:
                    continue
                s, d = str(r.src), str(r.dst)
                candidates = (d,) if directed else (s, d)
                for cand in candidates:
                    if cand in all_ids:
                        continue
                    if time_range is not None and event_timestamps is not None:
                        ts = event_timestamps.get(cand)
                        if ts is None or not (time_range[0] <= ts <= time_range[1]):
                            continue
                    all_ids.add(cand)
                    new_frontier.add(cand)
            frontier = new_frontier
            if not frontier:
                break
        return list(all_ids)

    def chunks(self, ev, deps, mode="dependency"):
        """Partition an extended window into dependency-preserving chunks.

        ``mode='dependency'``     -> union-find over strong, time-close edges
        ``mode='chronological'``  -> plain time-ordered packing (ablation)

        Returns ``(chunks, inter_chunk_edges)`` where ``inter_chunk_edges`` is a
        list of directed ``(src_chunk, dst_chunk, weight)`` tuples.  NOTE: the
        `inter_chunk_edges` value used to be discarded by an earlier version of
        this function, which silently disabled the inter-chunk GNN and the
        dependency-aware contrastive negatives downstream.
        """
        ids = ev.event_id.astype(str).tolist()
        ts = dict(zip(ids, ev.timestamp.astype(float).tolist()))
        order = {x: i for i, x in enumerate(ids)}

        if mode == "chronological":
            chunks = [ids[i:i + self.max_chunk]
                      for i in range(0, len(ids), self.max_chunk)]
        else:
            parent = {x: x for x in ids}
            size = {x: 1 for x in ids}

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a, b):
                ra, rb = find(a), find(b)
                if ra == rb:
                    return
                if size[ra] < size[rb]:
                    ra, rb = rb, ra
                parent[rb] = ra
                size[ra] += size[rb]

            for r in deps.itertuples(index=False):
                s, d = str(r.src), str(r.dst)
                if s not in parent or d not in parent:
                    continue
                if float(r.weight) < self.chunk_th or str(r.rel) not in self.strong_rels:
                    continue
                # merge constraint: strong relation AND close in time
                if abs(ts.get(s, 0.0) - ts.get(d, 0.0)) > self.merge_max_dt:
                    continue
                union(s, d)

            groups = defaultdict(list)
            for x in ids:
                groups[find(x)].append(x)
            chunks = []
            _group_order = {id(g): min(order[x] for x in g) for g in groups.values()}
            for g in sorted(groups.values(), key=lambda z: _group_order[id(z)]):
                g = sorted(g, key=lambda x: order[x])
                for i in range(0, len(g), self.max_chunk):
                    chunks.append(g[i:i + self.max_chunk])

        cmap = {e: i for i, c in enumerate(chunks) for e in c}
        edge_weight = defaultdict(float)
        for r in deps.itertuples(index=False):
            s, d = str(r.src), str(r.dst)
            if s in cmap and d in cmap and cmap[s] != cmap[d]:
                edge_weight[(cmap[s], cmap[d])] += float(r.weight)
        inter = [(a, b, w) for (a, b), w in edge_weight.items()]
        return chunks, inter

class TextEmbedder:
    """Sentence-Transformers wrapper (imported lazily so the package works
    without the 90 MB model stack installed, e.g. for synthetic runs/tests)."""

    def __init__(self, model_name, device="cuda", batch_size=128):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size

    def encode(self, texts):
        emb = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=False, show_progress_bar=False)
        if isinstance(emb, list):
            return torch.stack(emb).to(dtype=torch.float32)
        return emb.to(dtype=torch.float32)


class BertMeanEncoder:
    """Mean-pooled BERT sentence encoder.

    Replaces ``sentence-transformers`` with a direct ``transformers`` call:
    only ``torch`` + ``transformers`` are needed, and the weights are loaded
    from a local path so no network access is required.  Mean pooling matches
    the model's ``1_Pooling/config.json``.
    """

    def __init__(self, model_path, device="cpu", max_length=128):
        from transformers import AutoModel, AutoTokenizer
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(self.device).eval()
        self.max_length = int(max_length)

    @torch.no_grad()
    def encode(self, texts, batch_size=256):
        out = []
        step = max(1, int(batch_size))
        for i in range(0, len(texts), step):
            batch = list(texts[i:i + step])
            enc = self.tok(batch, padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            hidden = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).half().cpu())
        if not out:
            return torch.zeros(0, 384, dtype=torch.float16)
        return torch.cat(out, dim=0)


class EventTextEmbedder:
    """Encode **one vector per event**, then aggregate per chunk.

    Why this exists
    ---------------
    The previous pipeline joined up to 96 event strings with ``" [SEP] "`` and
    handed the result to MiniLM, whose 256-token limit silently discarded
    everything past roughly the tenth event of every chunk.  Encoding each
    event separately removes that truncation *and* lets the (expensive)
    embedding be computed once for the whole capture, so preprocessing scales
    to tens of millions of events.

    Backends:
      ``minilm``  -- sentence-transformers, per event (needs GPU to be fast)
      ``hashing`` -- deterministic signed hashing (no downloads, CPU friendly)
    """

    def __init__(self, model_name=None, device="cuda", batch_size=256,
                 dim=384, backend="auto", seed=0):
        self.dim = int(dim)
        self.batch_size = int(batch_size)
        self.backend = backend
        self.model = None
        self._hash = None
        if backend in ("auto", "minilm"):
            # prefer an in-repo copy of the encoder: avoids any network access
            local = Path("sentence-transformers/all-MiniLM-L6-v2")
            cand = model_name
            if local.exists() and (model_name in (None, "", "auto") or not Path(str(model_name)).exists()):
                cand = str(local)
            try:
                self.model = BertMeanEncoder(cand or "sentence-transformers/all-MiniLM-L6-v2",
                                             device=device)
                self.backend = "minilm"
            except Exception as exc:
                if backend == "minilm":
                    raise
                print(f"  [text] MiniLM unavailable ({type(exc).__name__}: {exc}); "
                      f"falling back to hashing")
                self.backend = "hashing"
        else:
            self.backend = "hashing"
        if self.backend == "hashing":
            # sklearn's HashingVectorizer is C-implemented: ~1e5-1e6 docs/s,
            # which is what makes a 13M-event capture tractable on CPU.
            from sklearn.feature_extraction.text import HashingVectorizer
            self._vec = HashingVectorizer(
                n_features=self.dim, alternate_sign=True, norm="l2",
                dtype=np.float32,
            )

    def encode(self, texts):
        """Return a float32 tensor [N, dim], L2-normalised per row."""
        if self.backend == "minilm":
            return self.model.encode(list(texts), batch_size=self.batch_size)
        # batched hashing to keep the dense intermediate small
        N = len(texts)
        out = torch.zeros(N, self.dim, dtype=torch.float32)
        step = max(1, self.batch_size * 64)
        for i in range(0, N, step):
            chunk = texts[i:i + step]
            X = self._vec.transform(chunk)
            out[i:i + len(chunk)] = torch.from_numpy(np.asarray(X.todense(), dtype=np.float32))
        return out


def aggregate_event_embeddings(mat):
    """[k, d] event embeddings -> one [d] chunk embedding (mean + max)."""
    if mat is None or mat.numel() == 0:
        return None
    n = mat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    unit = mat / n
    agg = unit.mean(dim=0) + unit.max(dim=0).values
    norm = agg.norm().clamp_min(1e-6)
    return agg / norm

class GraphBuilder:
    def __init__(self, rel_vocab=None, mod=None, mask_identifiers=False):
        self.rel_vocab = rel_vocab or {}
        self.mod = mod or 262144
        self.mask_identifiers = bool(mask_identifiers)
        self.node_type_vocab = {"event": 0, "process": 1, "file": 2, "socket": 3, "memory": 4, "pipe": 5, "srcsink": 6, "host": 7, "entity": 8}

    def stable_hash(self, x, mod=None):
        m = mod or self.mod
        return int(hashlib.blake2b(str(x).encode(), digest_size=8).hexdigest(), 16) % m

    def rel_id(self, rel):
        if rel not in self.rel_vocab:
            self.rel_vocab[rel] = len(self.rel_vocab)
        return self.rel_vocab[rel]

    def build(self, ev, deps):
        nodes = {}; x_token = []; ntype = []; edges = []; etype = []; event_nodes = []
        def add(key, typ):
            if key not in nodes:
                nodes[key] = len(nodes)
                x_token.append(self.stable_hash(key))
                ntype.append(self.node_type_vocab.get(typ, 8))
            return nodes[key]
        e_map = {}
        for r in ev.itertuples(index=False):
            if self.mask_identifiers:
                subject_type = str(getattr(r, "subject_type", "entity") or "entity")
                object_type = str(getattr(r, "object_type", "entity") or "entity")
                event_type = str(getattr(r, "event_type", "event") or "event")
                action = str(getattr(r, "action", "action") or "action")
                e = add(f"event:{event_type}:{action}", "event")
                s = add(f"subject:{subject_type}", "process")
                o = add(f"{object_type}:<OBJECT>", object_type)
                h = add("host:<HOST>", "host")
            else:
                e = add("event:" + str(r.event_id), "event")
                s = add("subject:" + str(r.subject), "process")
                o = add(str(r.object_type) + ":" + str(r.object), str(r.object_type))
                h = add("host:" + str(r.host), "host")
            e_map[str(r.event_id)] = e; event_nodes.append(e)
            for a, b, rel in [(e, s, "event_subject"), (e, o, "event_object"), (e, h, "event_host")]:
                edges.append((a, b)); etype.append(self.rel_id(rel))
                edges.append((b, a)); etype.append(self.rel_id(rel + "_rev"))
        for r in deps.itertuples(index=False):
            s, d = str(r.src), str(r.dst)
            if s in e_map and d in e_map:
                edges.append((e_map[s], e_map[d])); etype.append(self.rel_id("dep_" + str(r.rel)))
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
        edge_type = torch.tensor(etype, dtype=torch.long) if etype else torch.empty((0,), dtype=torch.long)
        return Data(
            x_token=torch.tensor(x_token, dtype=torch.long),
            node_type=torch.tensor(ntype, dtype=torch.long),
            edge_index=edge_index,
            edge_type=edge_type,
            event_nodes=torch.tensor(event_nodes, dtype=torch.long),
        )

def dep_negative_weights(num_chunks, inter_edges, gamma=None):
    """Dependency-aware negative weights for the contrastive objective.

    Cross-chunk dependency mass: a_ij = (sum of crossing dependency weights) / max
                           omega_ij = 1 - a_ij

    Pass ``gamma=<float>`` to recover the legacy exponential form
    ``omega = exp(-gamma * a)`` used by v3 of the code base.
    """
    w = torch.ones(num_chunks, num_chunks, dtype=torch.float32)
    dep = torch.zeros(num_chunks, num_chunks, dtype=torch.float32)
    if inter_edges:
        i_a, i_b, vals = zip(*inter_edges)
        i_a = torch.tensor(i_a, dtype=torch.long)
        i_b = torch.tensor(i_b, dtype=torch.long)
        vals = torch.tensor(vals, dtype=torch.float32)
        dep.index_put_((i_a, i_b), vals, accumulate=True)
        dep.index_put_((i_b, i_a), vals, accumulate=True)
    if dep.numel() and float(dep.max()) > 0:
        dep = dep / dep.max()
        if gamma is None:
            w = 1.0 - dep
        else:
            w = torch.exp(-float(gamma) * dep)
    w = w.clamp(0.0, 1.0)
    w.fill_diagonal_(0.0)
    return w

def chunk_edge_tensors(num_chunks, inter_edges):
    if not inter_edges:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0, 1), dtype=torch.float32)
    src = []; dst = []; weight = []
    for a, b, w in inter_edges:
        src.extend([int(a), int(b)])
        dst.extend([int(b), int(a)])
        weight.extend([float(w), float(w)])
    ew = torch.tensor(weight, dtype=torch.float32)
    if ew.numel() and float(ew.max()) > 0:
        ew = ew / ew.max()
    return torch.tensor([src, dst], dtype=torch.long), ew.unsqueeze(-1)
