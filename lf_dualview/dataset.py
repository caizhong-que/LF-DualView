import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

class WindowDataset(Dataset):
    def __init__(self, path):
        self.samples = torch.load(path, map_location="cpu", weights_only=False)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_windows(samples):
    graphs = []
    text = []
    c2w = []
    labels = []
    meta = []
    chunk_edges = []
    chunk_edge_attr = []
    dep_blocks = []
    event_labels = []
    all_event_ids = []
    event_window_starts = []
    attack_info = []
    event_text = []
    has_event_text = False
    offset = 0

    for wi, s in enumerate(samples):
        labels.append(float(s["label"]))
        meta.append({"window_id": s["window_id"], "num_chunks": len(s["chunks"])})
        for c in s["chunks"]:
            graphs.append(c["graph"])
            text.append(c["text_emb"])
            c2w.append(wi)

        ei = s["chunk_edge_index"]
        ea = s["chunk_edge_attr"]
        if ei.numel():
            chunk_edges.append(ei + offset)
            chunk_edge_attr.append(ea)
        dep_blocks.append(s["dep_neg_weights"])
        # Track where this window starts in all_event_ids
        event_window_starts.append(len(all_event_ids))
        # Build event labels from stored per-chunk event_labels; fallback to attack_event_indices
        has_stored_labels = "event_labels" in s["chunks"][0] if s["chunks"] else False
        attack_set = set(s.get("attack_event_indices", [])) if not has_stored_labels else set()
        for ci, ch in enumerate(s["chunks"]):
            if has_stored_labels:
                event_labels.extend(ch["event_labels"])
            else:
                event_labels.extend([1.0 if eid in attack_set else 0.0 for eid in ch["event_ids"]])
            all_event_ids.extend(ch["event_ids"])
            emb = ch.get("event_text_emb")
            if emb is not None:
                has_event_text = True
                event_text.append(emb)
        attack_info.append({
            "window_id": s.get("window_id", ""),
            "attack_entity_ids": s.get("attack_entity_ids", []),
            "attack_path": s.get("attack_path", []),
        })
        offset += len(s["chunks"])

    n_chunks = offset
    if chunk_edges:
        chunk_edge_index = torch.cat(chunk_edges, dim=1)
        chunk_edge_attr = torch.cat(chunk_edge_attr, dim=0)
    else:
        chunk_edge_index = torch.empty((2, 0), dtype=torch.long)
        chunk_edge_attr = torch.empty((0, 1), dtype=torch.float32)

    dep = torch.ones(n_chunks, n_chunks, dtype=torch.float32)
    dep.fill_diagonal_(0.0)
    off = 0
    for block in dep_blocks:
        k = block.size(0)
        dep[off:off+k, off:off+k] = block
        off += k

    # Post-offset event_nodes (Batch.from_data_list does NOT increment custom attrs)
    _graphs_batch = Batch.from_data_list(graphs)
    if hasattr(_graphs_batch, 'event_nodes') and _graphs_batch.event_nodes.numel():
        _off = 0; _ev_idx = 0
        for _g in graphs:
            _n = _g.event_nodes.numel()
            if _n > 0:
                _graphs_batch.event_nodes[_ev_idx:_ev_idx + _n] += _off
                _ev_idx += _n
            _off += _g.num_nodes

    out = {
        "graphs": _graphs_batch,
        "text_emb": torch.stack(text, dim=0),
        "chunk_to_window": torch.tensor(c2w, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.float32),
        "chunk_edge_index": chunk_edge_index,
        "chunk_edge_attr": chunk_edge_attr,
        "dep_neg_weights": dep,
        "event_labels": torch.tensor(event_labels, dtype=torch.float32),
        "all_event_ids": all_event_ids,
        "event_window_starts": event_window_starts,
        "attack_info": attack_info,
        "meta": meta,
        "num_windows": len(samples),
        "num_chunks": n_chunks,
    }
    # NOTE: event_text holds one tensor per *chunk*; the total number of rows
    # must equal the flattened event list, not the number of chunks.
    n_event_rows = sum(int(e.size(0)) for e in event_text)
    if has_event_text and n_event_rows == len(all_event_ids):
        out["event_text_emb"] = torch.cat(event_text, dim=0)
    else:
        out["event_text_emb"] = None
    return out
