"""Single registry for model-level and preprocessing-level controls.

The registry includes graph, text, attention, negative-sampling and
context-text ablations, together with controls that disable dependency closure
or dependency-aware chunking before preprocessing.
"""

from __future__ import annotations

from typing import Dict, List


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
# kind == "model"      -> applied to the config before building the network
# kind == "preprocess" -> applied before preprocessing (requires --rebuild)
ABLATIONS: Dict[str, dict] = {
    # ---- preprocessing-level controls ----------------------------------
    "no_dependency_closure": {
        "kind": "preprocess",
        "label": "w/o dependency closure",
        "desc": "Skip k-hop provenance closure.",
        "overrides": {"preprocessing": {"dependency_hops": 0}},
    },
    "no_dependency_aware_chunking": {
        "kind": "preprocess",
        "label": "w/o dependency-aware chunking",
        "desc": "Replace dependency-aware chunks by chronological packing.",
        "overrides": {"preprocessing": {"chunking_mode": "chronological"}},
    },
    # ---- graph stream ---------------------------------------------------
    "no_graph": {
        "kind": "model", "label": "w/o graph encoder",
        "desc": "Zero out the provenance-graph stream.",
        "overrides": {"model": {"use_graph": False}},
    },
    "no_event_attention": {
        "kind": "model", "label": "w/o event attention",
        "desc": "Mean-pool event nodes instead of attention readout.",
        "overrides": {"model": {"use_event_attention_readout": False}},
    },
    "no_chunk_gnn": {
        "kind": "model", "label": "w/o inter-chunk GNN",
        "desc": "Disable inter-chunk TransformerConv aggregation.",
        "overrides": {"model": {"use_chunk_gnn": False}},
    },
    # ---- text stream ----------------------------------------------------
    "no_text": {
        "kind": "model", "label": "w/o text encoder",
        "desc": "Zero out the structured-log text stream.",
        "overrides": {"model": {"use_text": False}},
    },
    "no_context_text": {
        "kind": "model", "label": "w/o contextual text",
        "desc": "Drop the chunk-level text Transformer (keep projection).",
        "overrides": {"model": {"use_context_text": False}},
    },
    # ---- alignment ------------------------------------------------------
    "no_alignment": {
        "kind": "model", "label": "w/o chunk-level alignment",
        "desc": "Remove the graph-text contrastive loss.",
        "overrides": {"model": {"use_alignment": False}},
    },
    "no_dep_weighted_nce": {
        "kind": "model", "label": "w/o dependency-aware negatives",
        "desc": "Set all negative weights to 1 (standard InfoNCE).",
        "overrides": {"model": {"use_dependency_weighted_nce": False}},
    },
    "simplified_no_attn_no_depnce": {
        "kind": "model",
        "label": "simplified model (no event attention, no dependency-weighted NCE)",
        "desc": "Retrain with mean readout and standard unweighted InfoNCE.",
        "overrides": {"model": {
            "use_event_attention_readout": False,
            "use_dependency_weighted_nce": False,
        }},
    },
    # ---- aggregation ----------------------------------------------------
    "no_mil": {
        "kind": "model", "label": "w/o MIL Top-K",
        "desc": "Remove the multiple-instance-learning Top-K loss.",
        "overrides": {"model": {"use_mil": False}},
    },
}


def model_ablation_names() -> List[str]:
    return [k for k, v in ABLATIONS.items() if v["kind"] == "model"]


def preprocess_ablation_names() -> List[str]:
    return [k for k, v in ABLATIONS.items() if v["kind"] == "preprocess"]


def all_ablation_names() -> List[str]:
    return list(ABLATIONS.keys())


def label_of(name: str) -> str:
    if name is None:
        return "Full model"
    return ABLATIONS.get(name, {}).get("label", name)


def apply_ablation(cfg: dict, name: str | None) -> dict:
    """Return a deep-updated copy of ``cfg`` with the ablation applied."""
    if not name:
        return cfg
    spec = ABLATIONS.get(name)
    if spec is None:
        raise KeyError(f"unknown ablation: {name!r}")
    out = _deep_copy(cfg)
    for section, values in spec["overrides"].items():
        out.setdefault(section, {})
        out[section].update(values)
    out["_ablation"] = name
    return out


def _deep_copy(obj):
    import copy
    return copy.deepcopy(obj)
