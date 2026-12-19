import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, TransformerConv

def scatter_mean(x, index, n):
    out = torch.zeros(n, x.size(-1), device=x.device, dtype=x.dtype)
    cnt = torch.zeros(n, 1, device=x.device, dtype=x.dtype)
    out.index_add_(0, index, x)
    cnt.index_add_(0, index, torch.ones(x.size(0), 1, device=x.device, dtype=x.dtype))
    return out / cnt.clamp_min(1)

def scatter_max(x, index, n):
    min_val = torch.finfo(x.dtype).min
    out = torch.full((n, x.size(-1)), min_val, device=x.device, dtype=x.dtype)
    return out.scatter_reduce(0, index.unsqueeze(-1).expand_as(x), x, "amax")

def scatter_mean_with_cnt(x, index, cnt, n):
    out = torch.zeros(n, x.size(-1), device=x.device, dtype=x.dtype)
    out.index_add_(0, index, x)
    return out / cnt

class EventAttentionReadout(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(), nn.Linear(hidden_dim // 2, 1))
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())

    def forward(self, x, batch, event_nodes, event_batch):
        n_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
        event_x = x[event_nodes]
        logits = self.score(event_x).squeeze(-1)

        min_val = torch.finfo(logits.dtype).min
        max_logits = torch.full((n_graphs,), min_val, device=logits.device, dtype=logits.dtype)
        max_logits = max_logits.scatter_reduce(0, event_batch, logits, "amax")
        logits_stable = logits - max_logits[event_batch]
        exp_logits = torch.exp(logits_stable)
        sum_exp = torch.zeros(n_graphs, device=logits.device, dtype=logits.dtype)
        sum_exp = sum_exp.scatter_reduce(0, event_batch, exp_logits.to(sum_exp.dtype), "sum")
        attention = exp_logits / sum_exp[event_batch]

        weighted = event_x * attention.unsqueeze(-1)
        pooled = torch.zeros(n_graphs, x.size(-1), device=x.device, dtype=x.dtype)
        pooled = pooled.scatter_reduce(0, event_batch.unsqueeze(-1).expand_as(weighted), weighted, "sum")

        entity_mean = scatter_mean(x, batch, n_graphs)
        gate = self.gate(torch.cat([pooled, entity_mean], dim=-1))
        return gate * pooled + (1.0 - gate) * entity_mean

class GraphEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]; h = m["hidden_dim"]
        self.use_event_attention = m.get("use_event_attention_readout", True)
        self.use_checkpoint = m.get("graph_checkpoint", False)
        # attribution runs need activations in eval mode; recompute instead of
        # storing them so a 13k-event window still fits in 8 GB
        self.force_checkpoint = False
        self.token = nn.Embedding(m.get("node_vocab_size", 262144), h)
        self.ntype = nn.Embedding(m.get("node_type_size", 16), h)
        self.convs = nn.ModuleList([RGCNConv(h, h, num_relations=m.get("rel_size", 64), num_bases=min(8, m.get("rel_size", 64))) for _ in range(m.get("graph_layers", 2))])
        self.dropout = nn.Dropout(m.get("dropout", 0.25))
        self.readout = EventAttentionReadout(h)

    def forward(self, batch):
        return self._forward_tuple(batch)

    def _gnn_block(self, x, edge_index, edge_type, layer_idx):
        if edge_index.numel():
            x = self.convs[layer_idx](x, edge_index, edge_type)
        return self.dropout(F.relu(x))

    def _forward_tuple(self, batch):
        x = self.token(batch.x_token) + self.ntype(batch.node_type.clamp(max=self.ntype.num_embeddings - 1))
        et = batch.edge_type.clamp(max=self.convs[0].num_relations - 1) if batch.edge_type.numel() else batch.edge_type
        for i in range(len(self.convs)):
            if self.use_checkpoint and (self.training or self.force_checkpoint):
                x = torch.utils.checkpoint.checkpoint(
                    self._gnn_block, x, batch.edge_index, et, i,
                    use_reentrant=False
                )
            else:
                x = self._gnn_block(x, batch.edge_index, et, i)
        self.last_node_importance = torch.norm(x, dim=-1)
        # kept for gradient-based attribution (gradient x input)
        self.last_node_embedding = x
        if self.use_event_attention:
            event_nodes = batch.event_nodes
            event_batch = batch.batch[event_nodes]
            return self.readout(x, batch.batch, event_nodes, event_batch)
        return scatter_mean(x, batch.batch, int(batch.batch.max().item()) + 1)

class ContextTextEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]; h = m["hidden_dim"]
        self.proj = nn.Sequential(nn.Linear(m.get("text_dim", 384), h), nn.LayerNorm(h), nn.GELU())
        layer = nn.TransformerEncoderLayer(
            d_model=h,
            nhead=m.get("text_context_heads", 4),
            dim_feedforward=h * 4,
            dropout=m.get("dropout", 0.25),
            activation="gelu",
            batch_first=True,
        )
        self.ctx = nn.TransformerEncoder(layer, num_layers=m.get("text_context_layers", 2))
        self.use_context = m.get("use_context_text", True)

    def forward(self, text_emb, c2w, nwin):
        h = self.proj(text_emb)
        if not self.use_context:
            return h
        out = h.clone()
        for wi in range(nwin):
            idx = (c2w == wi).nonzero(as_tuple=False).view(-1)
            if idx.numel() > 1:
                seq = h[idx].unsqueeze(0)
                out[idx] = self.ctx(seq).squeeze(0)
        return out

class ChunkGraphEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]; h = m["hidden_dim"]; heads = m.get("chunk_heads", 4)
        self.layers = nn.ModuleList([
            TransformerConv(h, h // heads, heads=heads, edge_dim=1, dropout=m.get("dropout", 0.25), beta=True)
            for _ in range(m.get("chunk_layers", 2))
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(h) for _ in self.layers])
        self.dropout = nn.Dropout(m.get("dropout", 0.25))

    def forward(self, h, edge_index, edge_attr):
        out = h
        for conv, norm in zip(self.layers, self.norms):
            if edge_index.numel():
                msg = conv(out, edge_index, edge_attr)
                out = norm(out + self.dropout(F.relu(msg)))
            else:
                out = norm(out)
        return out

def dependency_weighted_infonce(zg, zt, dep_weights, temp=0.12):
    zg = F.normalize(zg, dim=-1)
    zt = F.normalize(zt, dim=-1)
    logits = zg @ zt.t() / temp
    n = logits.size(0)
    eye = torch.eye(n, device=logits.device, dtype=torch.bool)

    w = dep_weights.to(logits.device).to(logits.dtype)
    if w.shape != logits.shape:
        w = torch.ones_like(logits)
        w.fill_diagonal_(0.0)
    w = w.clamp(0.0, 1.0)

    pos = torch.diag(logits)
    neg_g2t = torch.exp(logits).masked_fill(eye, 0.0) * w
    loss_g2t = -pos + torch.log(torch.exp(pos) + neg_g2t.sum(dim=1) + 1e-8)

    neg_t2g = torch.exp(logits).transpose(0, 1).masked_fill(eye, 0.0) * w.t()
    loss_t2g = -pos + torch.log(torch.exp(pos) + neg_t2g.sum(dim=1) + 1e-8)
    return 0.5 * (loss_g2t.mean() + loss_t2g.mean())


def symmetric_infonce(z1, z2, temp=0.12, max_n=512):
    """Symmetric InfoNCE on matched row pairs, with optional sub-sampling.

    Used for the **event-level** alignment objective.  A window can hold tens of
    thousands of events, so the similarity matrix is capped at ``max_n`` rows
    (standard practice for large-batch contrastive objectives).
    """
    n = z1.size(0)
    if n < 2:
        return torch.tensor(0.0, device=z1.device)
    if n > max_n:
        idx = torch.randperm(n, device=z1.device)[:max_n]
        z1, z2 = z1[idx], z2[idx]
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / temp
    lab = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))

class ProposedModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        m = cfg["model"]; h = m["hidden_dim"]
        self.use_graph = m.get("use_graph", True)
        self.use_text = m.get("use_text", True)
        self.use_align = m.get("use_alignment", True)
        self.use_dep_nce = m.get("use_dependency_weighted_nce", True)
        self.use_chunk_gnn = m.get("use_chunk_gnn", True)
        self.use_mil = m.get("use_mil", True)
        self.use_event_alignment = m.get("use_event_alignment", False)
        self.event_align_max = int(m.get("event_align_max", 512))
        self.graph = GraphEncoder(cfg)
        self.text = ContextTextEncoder(cfg)
        self.fuse = nn.Sequential(nn.Linear(h * 4, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(m.get("dropout", 0.25)))
        self.chunk_gnn = ChunkGraphEncoder(cfg)
        self.chunk_score = nn.Sequential(nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, 1))
        self.window_score = nn.Sequential(nn.Linear(h * 5 + 3, h), nn.GELU(), nn.Dropout(m.get("dropout", 0.25)), nn.Linear(h, 1))
        self.pg = nn.Linear(h, h)
        self.pt = nn.Linear(h, h)
        # Granularity-specific projection heads.  Sharing one pair between the
        # chunk-level and event-level objectives makes them compete: on CADETS
        # the chunk lift fell from 80.7x to 20.6x once the event objective was
        # added through the same heads.  Separate heads decouple them.
        self.separate_event_heads = bool(m.get("separate_event_heads", True))
        if self.use_event_alignment and self.separate_event_heads:
            self.pg_e = nn.Linear(h, h)
            self.pt_e = nn.Linear(h, h)
        else:
            self.pg_e = None
            self.pt_e = None

    def event_heads(self):
        """Event-level projection pair (falls back to the shared pair)."""
        if self.pg_e is not None and self.pt_e is not None:
            return self.pg_e, self.pt_e
        return self.pg, self.pt

    def forward(self, batch, return_explanation=False):
        return self._forward(batch, return_explanation=return_explanation)

    def _forward(self, batch, return_explanation=False):
        c2w = batch["chunk_to_window"]; nw = batch["num_windows"]
        hg = self.graph(batch["graphs"])
        ht = self.text(batch["text_emb"], c2w, nw)
        if not self.use_graph: hg = torch.zeros_like(hg)
        if not self.use_text: ht = torch.zeros_like(ht)
        hf = self.fuse(torch.cat([hg, ht, (hg - ht).abs(), hg * ht], dim=-1))
        hc = self.chunk_gnn(hf, batch["chunk_edge_index"], batch["chunk_edge_attr"]) if self.use_chunk_gnn else hf
        c_logits = self.chunk_score(hc).squeeze(-1)
        c_prob = torch.sigmoid(c_logits)

        # Precompute count once for all scatter_mean calls
        _cnt = torch.zeros(nw, 1, device=hc.device, dtype=hc.dtype)
        _cnt.index_add_(0, c2w, torch.ones(c2w.size(0), 1, device=hc.device, dtype=hc.dtype))
        _cnt = _cnt.clamp_min(1)
        h_mean = scatter_mean_with_cnt(hc, c2w, _cnt, nw)
        h_max = scatter_max(hc, c2w, nw)
        hg_mean = scatter_mean_with_cnt(hg, c2w, _cnt, nw)
        ht_mean = scatter_mean_with_cnt(ht, c2w, _cnt, nw)
        diff_mean = (hg_mean - ht_mean).abs()
        s_mean = scatter_mean_with_cnt(c_prob.unsqueeze(-1), c2w, _cnt, nw)
        s_max = scatter_max(c_prob.unsqueeze(-1), c2w, nw)
        topk = []
        topk_logits = []
        k = int(self.cfg["model"].get("top_k", 3))
        for wi in range(nw):
            mask = c2w == wi
            vals_prob = c_prob[mask]
            vals_logits = c_logits[mask]
            k_actual = min(k, vals_prob.numel())
            if k_actual > 0:
                indices = torch.topk(vals_prob, k_actual).indices
                tk_prob = vals_prob[indices].mean()
                tk_logits = vals_logits[indices].mean()
            else:
                tk_prob = torch.tensor(0.0, device=c_prob.device)
                tk_logits = torch.tensor(0.0, device=c_logits.device)
            topk.append(tk_prob)
            topk_logits.append(tk_logits)
        s_topk = torch.stack(topk).unsqueeze(-1)
        logits = self.window_score(torch.cat([h_mean, h_max, hg_mean, ht_mean, diff_mean, s_mean, s_max, s_topk], dim=-1)).squeeze(-1)

        if return_explanation:
            node_imp = self.graph.last_node_importance
            event_nodes = batch["graphs"].event_nodes
            event_imp = node_imp[event_nodes]
            # Reconstructed path: top-5 events by importance, sorted by chunk order
            k = min(5, event_imp.size(0))
            top_idx = torch.topk(event_imp, k).indices
            return {
                "logits": logits,
                "scores": torch.sigmoid(logits),
                "chunk_scores": c_prob,
                "event_importance": event_imp,
                "entity_importance": node_imp,
                "path_events": top_idx.cpu().tolist(),
            }
        align = torch.tensor(0.0, device=logits.device)
        if self.use_align and self.use_graph and self.use_text and hg.size(0) > 1:
            if self.use_dep_nce:
                align = dependency_weighted_infonce(self.pg(hg), self.pt(ht), batch["dep_neg_weights"], self.cfg["model"].get("temperature", 0.12))
            else:
                z1 = F.normalize(self.pg(hg), dim=-1); z2 = F.normalize(self.pt(ht), dim=-1)
                sim = z1 @ z2.t() / self.cfg["model"].get("temperature", 0.12)
                lab = torch.arange(sim.size(0), device=sim.device)
                align = 0.5 * (F.cross_entropy(sim, lab) + F.cross_entropy(sim.t(), lab))

        # ---- event-level alignment (multi-granularity objective) ----------
        # The chunk-level residual is diluted when a chunk holds only a couple of
        # malicious events, and per-event residuals were previously computed with
        # projection heads trained on *chunk* vectors (out of distribution).  This
        # objective puts the per-event projections in-distribution.
        event_align = torch.tensor(0.0, device=logits.device)
        if (self.use_event_alignment and self.use_align and self.use_graph
                and self.use_text and batch.get("event_text_emb") is not None):
            node_emb = self.graph.last_node_embedding
            enodes = batch["graphs"].event_nodes
            pg_e, pt_e = self.event_heads()
            zg_e = pg_e(node_emb[enodes])
            ht_e = self.text.proj(batch["event_text_emb"].float())
            zt_e = pt_e(ht_e)
            event_align = symmetric_infonce(
                zg_e, zt_e, self.cfg["model"].get("temperature", 0.12),
                max_n=self.event_align_max)

        mil = torch.tensor(0.0, device=logits.device)
        if self.use_mil:
            losses = []
            for wi, tk_logits in enumerate(topk_logits):
                losses.append(F.binary_cross_entropy_with_logits(tk_logits, batch["labels"][wi]))
            mil = torch.stack(losses).mean()

        return {"logits": logits, "scores": torch.sigmoid(logits), "align_loss": align,
                "event_align_loss": event_align, "mil_loss": mil, "chunk_scores": c_prob}

class TextOnly(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg["model"]["hidden_dim"]
        self.text = ContextTextEncoder(cfg)
        self.cls = nn.Sequential(nn.Linear(h * 2, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, batch):
        c2w = batch["chunk_to_window"]; nw = batch["num_windows"]
        ht = self.text(batch["text_emb"], c2w, nw)
        h = torch.cat([scatter_mean(ht, c2w, nw), scatter_max(ht, c2w, nw)], dim=-1)
        logits = self.cls(h).squeeze(-1)
        z = torch.tensor(0.0, device=logits.device)
        return {"logits": logits, "scores": torch.sigmoid(logits), "align_loss": z, "mil_loss": z}

class GraphOnly(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg["model"]["hidden_dim"]
        self.graph = GraphEncoder(cfg)
        self.cls = nn.Sequential(nn.Linear(h * 2, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, batch):
        c2w = batch["chunk_to_window"]; nw = batch["num_windows"]
        hg = self.graph(batch["graphs"])
        h = torch.cat([scatter_mean(hg, c2w, nw), scatter_max(hg, c2w, nw)], dim=-1)
        logits = self.cls(h).squeeze(-1)
        z = torch.tensor(0.0, device=logits.device)
        return {"logits": logits, "scores": torch.sigmoid(logits), "align_loss": z, "mil_loss": z}

class LateFusion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg["model"]["hidden_dim"]
        self.graph = GraphEncoder(cfg)
        self.text = ContextTextEncoder(cfg)
        self.graph_cls = nn.Sequential(nn.Linear(h * 2, h), nn.GELU(), nn.Linear(h, 1))
        self.text_cls = nn.Sequential(nn.Linear(h * 2, h), nn.GELU(), nn.Linear(h, 1))
        self.meta_cls = nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 1))

    def forward(self, batch):
        c2w = batch["chunk_to_window"]; nw = batch["num_windows"]
        hg = self.graph(batch["graphs"])
        ht = self.text(batch["text_emb"], c2w, nw)
        gw = torch.cat([scatter_mean(hg, c2w, nw), scatter_max(hg, c2w, nw)], dim=-1)
        tw = torch.cat([scatter_mean(ht, c2w, nw), scatter_max(ht, c2w, nw)], dim=-1)
        g_logit = self.graph_cls(gw).squeeze(-1)
        t_logit = self.text_cls(tw).squeeze(-1)
        logits = self.meta_cls(torch.stack([g_logit, t_logit], dim=-1)).squeeze(-1)
        z = torch.tensor(0.0, device=logits.device)
        return {"logits": logits, "scores": torch.sigmoid(logits), "align_loss": z, "mil_loss": z}
