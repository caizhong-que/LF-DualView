"""Module-level invariants for the LF-DualView pipeline.

Run with:  pytest -q
These tests do not require the DARPA datasets or a GPU.
"""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from lf_dualview.ablation import ABLATIONS, apply_ablation, model_ablation_names, preprocess_ablation_names
from lf_dualview.metrics import best_f1_threshold, binary_metrics, recall_at_fpr
from lf_dualview.preprocess_core import (
    DependencyBuilder,
    GraphBuilder,
    WindowChunkBuilder,
    chunk_edge_tensors,
    dep_negative_weights,
)
from lf_dualview.splits import (
    block_split,
    chronological_split,
    post_attack_holdout_split,
    split_samples,
)
from lf_dualview.synthetic import HashingTextEmbedder, SyntheticProvenanceGenerator, make_synthetic_config


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def cfg():
    import yaml
    with open("configs/synthetic.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def events(cfg):
    return SyntheticProvenanceGenerator(cfg, seed=7).generate()


@pytest.fixture(scope="module")
def deps(cfg, events):
    b = DependencyBuilder(cfg)
    return b.build(events, threshold=float(cfg["preprocessing"]["dependency_threshold"]))


# --------------------------------------------------------------------------- #
# M1 dependency construction
# --------------------------------------------------------------------------- #
def test_dependency_weights_are_bounded_and_decay(cfg):
    b = DependencyBuilder(cfg)
    w_same = [b.w("fd_lifecycle", dt) for dt in (0, 10, 100, 1000)]
    assert all(0.0 <= w <= 1.0 for w in w_same)
    assert w_same == sorted(w_same, reverse=True), "weight must decay with dt"
    # stronger relation types must dominate weaker ones at equal dt
    assert b.w("fd_lifecycle", 5) > b.w("same_exec", 5)


def test_dependency_builder_produces_temporal_edges(events, deps):
    assert len(deps) > 0
    assert set(deps.columns) == {"src", "dst", "rel", "weight"}
    ts = events.set_index("event_id")["timestamp"]
    # every edge points forward in time (directed causal dependency)
    src_ts = deps["src"].astype(str).map(ts).to_numpy(dtype=float)
    dst_ts = deps["dst"].astype(str).map(ts).to_numpy(dtype=float)
    assert (dst_ts >= src_ts).all()


# --------------------------------------------------------------------------- #
# M2 provenance closure
# --------------------------------------------------------------------------- #
def test_closure_directed_is_a_subset_of_symmetric(cfg):
    ids = [f"e{i}" for i in range(5)]
    # a -> b -> c   and   d -> a  (so symmetric closure from {a} also gains d)
    edges = pd.DataFrame({
        "src": ["a", "b", "d"], "dst": ["b", "c", "a"],
        "rel": ["same_subject"] * 3, "weight": [0.9, 0.9, 0.9],
    })
    base = {**cfg["preprocessing"], "dependency_hops": 2}
    directed = WindowChunkBuilder({**cfg, "preprocessing": {**base, "closure_mode": "directed"}})
    symmetric = WindowChunkBuilder({**cfg, "preprocessing": {**base, "closure_mode": "symmetric"}})
    d = set(directed.closure(["a"], edges))
    s = set(symmetric.closure(["a"], edges))
    assert d == {"a", "b", "c"}
    assert s == {"a", "b", "c", "d"}


def test_closure_respects_threshold(cfg):
    edges = pd.DataFrame({"src": ["a", "a"], "dst": ["b", "c"],
                          "rel": ["same_subject"] * 2, "weight": [0.99, 0.01]})
    wc = WindowChunkBuilder(cfg)
    got = set(wc.closure(["a"], edges))
    assert "b" in got and "c" not in got


def test_closure_hops_zero_is_identity(cfg):
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"], "rel": ["same_subject"], "weight": [0.9]})
    cfg0 = {**cfg, "preprocessing": {**cfg["preprocessing"], "dependency_hops": 0}}
    wc = WindowChunkBuilder(cfg0)
    assert wc.closure(["a"], edges) == ["a"]


# --------------------------------------------------------------------------- #
# M3 dependency-aware chunking
# --------------------------------------------------------------------------- #
def _toy_window(cfg):
    ev = pd.DataFrame({
        "event_id": ["e0", "e1", "e2", "e3", "e4", "e5"],
        "timestamp": [0.0, 1.0, 2.0, 3.0, 4.0, 5000.0],
        "label": [0, 1, 1, 0, 0, 0],
    })
    dep = pd.DataFrame({
        # e1 -> e2 is a strong, time-close dependency: must stay in one chunk
        "src": ["e1", "e3"], "dst": ["e2", "e4"],
        "rel": ["fd_lifecycle", "same_subject"],
        "weight": [0.95, 0.95],
    })
    return ev, dep


def test_chunking_keeps_strong_dependency_together(cfg):
    ev, dep = _toy_window(cfg)
    wc = WindowChunkBuilder(cfg)
    chunks, inter = wc.chunks(ev, dep, mode="dependency")
    placement = {e: i for i, c in enumerate(chunks) for e in c}
    assert placement["e1"] == placement["e2"], "strong dependency must not be cut"
    assert all(len(c) <= wc.max_chunk for c in chunks)


def test_chunking_returns_inter_chunk_edges(cfg):
    """Regression test: inter-chunk edges used to be silently discarded."""
    ev, dep = _toy_window(cfg)
    # force a cut by making the merge window tiny
    cfg2 = {**cfg, "preprocessing": {**cfg["preprocessing"], "chunk_merge_max_dt_sec": 0.5}}
    wc = WindowChunkBuilder(cfg2)
    chunks, inter = wc.chunks(ev, dep, mode="dependency")
    assert len(chunks) >= 2
    assert len(inter) >= 1, "cross-chunk dependencies must be reported"
    ei, ea = chunk_edge_tensors(len(chunks), inter)
    assert ei.shape[1] == 2 * len(inter)
    assert ea.shape[0] == 2 * len(inter)


def test_chronological_chunking_cuts_more_dependencies(cfg, events, deps):
    wc = WindowChunkBuilder(cfg)
    ids = events["event_id"].head(400).tolist()
    ev = events[events.event_id.isin(ids)].sort_values("timestamp").reset_index(drop=True)
    sub = deps[deps.src.isin(ids) & deps.dst.isin(ids)]
    _, inter_dep = wc.chunks(ev, sub, mode="dependency")
    _, inter_chrono = wc.chunks(ev, sub, mode="chronological")
    dep_cut = sum(w for *_, w in inter_dep)
    chrono_cut = sum(w for *_, w in inter_chrono)
    assert chrono_cut >= dep_cut, "chronological packing should cut at least as much"


# --------------------------------------------------------------------------- #
# M5 dependency-aware negatives
# --------------------------------------------------------------------------- #
def test_dep_negative_weights_follow_documented_formula():
    n = 4
    inter = [(0, 1, 5.0), (1, 2, 2.5)]
    w = dep_negative_weights(n, inter, gamma=None)
    assert w.shape == (n, n)
    assert torch.allclose(torch.diag(w), torch.zeros(n))
    # a_ij normalised by the max pair -> pair (0,1) is the strongest -> omega=0
    assert w[0, 1].item() == pytest.approx(0.0, abs=1e-6)
    assert w[1, 2].item() == pytest.approx(0.5, abs=1e-6)
    assert w[0, 3].item() == pytest.approx(1.0, abs=1e-6)  # unrelated -> hard negative
    assert float(w.min()) >= 0.0 and float(w.max()) <= 1.0


def test_dep_negative_weights_exponential_mode():
    w = dep_negative_weights(3, [(0, 1, 1.0)], gamma=1.8)
    assert w[0, 1].item() == pytest.approx(math.exp(-1.8), abs=1e-6)


def test_no_inter_edges_gives_uniform_negatives():
    w = dep_negative_weights(3, [])
    off = w[~torch.eye(3, dtype=torch.bool)]
    assert torch.allclose(off, torch.ones_like(off))


# --------------------------------------------------------------------------- #
# M4/M6/M7 model behaviour
# --------------------------------------------------------------------------- #
def test_graph_builder_returns_valid_pyg_data(cfg, events, deps):
    gb = GraphBuilder(mod=int(cfg["model"]["node_vocab_size"]))
    ids = events.event_id.head(200).tolist()
    ev = events[events.event_id.isin(ids)].reset_index(drop=True)
    sub = deps[deps.src.isin(ids) & deps.dst.isin(ids)]
    g = gb.build(ev, sub)
    assert g.edge_index.shape[0] == 2
    assert g.edge_type.numel() == g.edge_index.shape[1]
    assert g.event_nodes.numel() == len(ids)
    assert int(g.x_token.max()) < int(cfg["model"]["node_vocab_size"])


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingTextEmbedder(dim=64, seed=0)
    a = e.encode(["type=A [SEP] type=B", "type=C"])
    b = e.encode(["type=A [SEP] type=B", "type=C"])
    assert torch.allclose(a, b)
    assert torch.allclose(a.norm(dim=-1), torch.ones(2), atol=1e-5)


# --------------------------------------------------------------------------- #
# metrics / splits / ablation registry
# --------------------------------------------------------------------------- #
def test_recall_at_fpr_is_monotone():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.5])
    r1 = recall_at_fpr(y, s, 0.01)
    r10 = recall_at_fpr(y, s, 0.10)
    assert 0.0 <= r1 <= r10 <= 1.0


def test_binary_metrics_keys():
    y = [0, 1, 0, 1, 1]
    s = [0.1, 0.9, 0.2, 0.8, 0.4]
    m = binary_metrics(y, s, 0.5)
    for k in ["f1", "precision", "recall", "auc_roc", "auc_pr", "mcc",
              "balanced_accuracy", "recall_at_1_fpr", "recall_at_0_1_fpr"]:
        assert k in m


def test_chronological_split_has_no_temporal_leakage():
    samples = [{"start": float(i), "label": i % 3 == 0} for i in range(100)]
    tr, va, te = chronological_split(samples, test_size=0.2, valid_size=0.1)
    assert max(s["start"] for s in tr) < min(s["start"] for s in va)
    assert max(s["start"] for s in va) < min(s["start"] for s in te)


def test_block_split_can_leak_temporally():
    """Documents why the randomized split is not the chronological protocol."""
    rng = np.random.RandomState(0)
    samples = [{"start": float(i * 10), "label": bool(rng.rand() < 0.3)} for i in range(300)]
    tr, va, te = block_split(samples, random_state=0)
    assert min(s["start"] for s in te) < max(s["start"] for s in tr)


def test_split_dispatch_defaults_to_chronological(samples=None):
    cfg = {"preprocessing": {}, "seed": 0}
    samples = [{"start": float(i), "label": False} for i in range(20)]
    tr, va, te = split_samples(samples, cfg)
    assert max(s["start"] for s in tr) < min(s["start"] for s in te)


def test_post_attack_holdout_uses_only_benign_windows_for_fit():
    samples = [{"start": float(i), "label": i < 20} for i in range(120)]
    tr, va, te = post_attack_holdout_split(
        samples, {"attack_holdout_end": 20.0, "valid_size": 0.2})
    assert te and all(float(s["start"]) < 20.0 for s in te)
    assert tr and va
    assert all(float(s["start"]) >= 20.0 for s in tr + va)
    assert max(float(s["start"]) for s in tr) < min(
        float(s["start"]) for s in va)


def test_ablation_registry_is_consistent():
    assert set(model_ablation_names()).isdisjoint(preprocess_ablation_names())
    cfg = {"model": {"use_graph": True}, "preprocessing": {"dependency_hops": 1}}
    for name in ABLATIONS:
        out = apply_ablation(cfg, name)
        assert out is not cfg, "ablation must return a copy"
    assert apply_ablation(cfg, "no_graph")["model"]["use_graph"] is False
    assert apply_ablation(cfg, "no_dependency_closure")["preprocessing"]["dependency_hops"] == 0
    # original config must be untouched
    assert cfg["model"]["use_graph"] is True


# --------------------------------------------------------------------------- #
# label-leakage regression test (real DARPA readers)
# --------------------------------------------------------------------------- #
def test_causal_footprint_label_rule():
    """Object annotations only count for state-changing events."""
    from lf_dualview.ground_truth import GroundTruthIndex

    gt = GroundTruthIndex.__new__(GroundTruthIndex)
    gt.uuid_to_attack = {"F1": "atk", "S1": "atk"}
    gt.uuid_to_kind = {"F1": "file", "S1": "subject"}

    # a benign process merely opening a file the attack touched
    y, _, kind = gt.label_event_by_kinds("E", "benign", "F1", {"subject", "file"},
                                         event_type="EVENT_OPEN",
                                         object_state_change_only=True)
    assert y == 0, "benign OPEN on an annotated file must not be labelled"

    # the attack writing to that file
    y, _, kind = gt.label_event_by_kinds("E", "benign", "F1", {"subject", "file"},
                                         event_type="EVENT_WRITE",
                                         object_state_change_only=True)
    assert y == 1 and kind == "file"

    # a malicious subject is always positive
    y, _, kind = gt.label_event_by_kinds("E", "S1", "benign", {"subject", "file"},
                                         event_type="EVENT_READ",
                                         object_state_change_only=True)
    assert y == 1 and kind == "subject"

    # the filter can be turned off (legacy behaviour)
    y, _, _ = gt.label_event_by_kinds("E", "benign", "F1", {"subject", "file"},
                                      event_type="EVENT_OPEN",
                                      object_state_change_only=False)
    assert y == 1


def test_state_changing_classifier():
    from lf_dualview.ground_truth import GroundTruthIndex
    for et in ("EVENT_WRITE", "EVENT_EXECUTE", "EVENT_MMAP", "EVENT_CONNECT",
               "EVENT_RENAME", "EVENT_SENDTO"):
        assert GroundTruthIndex.is_state_changing(et), et
    for et in ("EVENT_OPEN", "EVENT_READ", "EVENT_CLOSE", "EVENT_READ_SOCKET_PARAMS"):
        assert not GroundTruthIndex.is_state_changing(et), et


def test_darpa_labels_leak_into_text_features():
    """The real readers copy the labelling evidence into ``metadata``.

    ``preprocess_core.risk_feature`` then turns any non-empty
    ``attack_evidence`` into the literal token ``risk=ioc``, which is written
    into the event text.  A blacklisted C2 IP is therefore simultaneously
    (a) the reason an event is labelled anomalous and (b) a token in the text
    the model reads -- i.e. the label is partly recoverable from the input.
    """
    from lf_dualview.theia import TheiaReader
    from lf_dualview.preprocess_core import risk_feature

    reader = TheiaReader.__new__(TheiaReader)  # no raw files needed
    ts = 1523371200.0  # 2018-04-10 14:00 UTC, inside a THEIA attack window
    label, attack_id, evidence, in_window = reader.label_event(
        ts, "THEIA", "EVENT_CONNECT", "firefox", "/usr/bin/firefox",
        "firefox http://x", "149.52.198.23", 80, {},
    )
    assert label == 1
    assert evidence, "labelling evidence must be non-empty for a positive event"

    row = {"object": "/tmp/x", "metadata": {"attack_evidence": evidence, "exec": "firefox"}}
    assert "ioc" in risk_feature(row), "the label evidence becomes a text token"
