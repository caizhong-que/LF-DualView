
"""Generate all 6 figure types for CAS-DC double-column format."""
import argparse, csv, json, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
warnings.filterwarnings("ignore")

# ---- Global matplotlib style (CAS-DC standard) ----
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.titlesize": 12,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "errorbar.capsize": 3,
})

SINGLE_COL = (3.4, 3.2)     # ROC, PR
MEDIUM_COL = (4.6, 3.2)     # ablation, cross-platform
WIDE_COL   = (7.0, 3.8)     # sensitivity (2x3), case study

PROJECT   = Path(__file__).resolve().parent.parent
CONFIG    = PROJECT / "configs" / "darpa_tc.yaml"
CKPT_DIR  = PROJECT / "outputs" / "checkpoints"
RES_DIR   = PROJECT / "outputs" / "results"
TBL_DIR   = PROJECT / "outputs" / "tables"
OUT_DIR   = PROJECT / "outputs" / "figures"

SEEDS     = [42, 123, 456, 789, 1010]
METHODS   = ["proposed", "graph_only", "text_only", "late_fusion"]
M_LABELS  = {"proposed":"Proposed","graph_only":"R-GCN","text_only":"Transformer","late_fusion":"Late Fusion"}
M_COLORS  = {"proposed":"#E74C3C","graph_only":"#2166AC","text_only":"#1B7837","late_fusion":"#F39C12"}
M_STYLES  = {"proposed":"-","graph_only":"--","text_only":":","late_fusion":"-."}
DATASETS  = ["cadets","theia","trace","optc"]
DS_LABELS = {"cadets":"CADETS","theia":"THEIA","trace":"TRACE","optc":"OPTC"}

ABLATION_ORDER = [
    ("proposed","Proposed"),("no_graph","w/o Graph"),("no_text","w/o Text"),
    ("no_alignment","w/o Align"),("no_mil","w/o MIL"),("no_chunk_gnn","w/o ChunkGNN"),
    ("no_event_attention","w/o EventAttn"),("no_context_text","w/o CtxText"),("no_dep_weighted_nce","w/o DepNCE"),
]
A_GROUP = {"w/o Graph":"Graph","w/o Text":"Text","w/o Align":"Align","w/o MIL":"Train",
           "w/o ChunkGNN":"Graph","w/o EventAttn":"Arch","w/o CtxText":"Text","w/o DepNCE":"Train"}
G_COLORS = {"Graph":"#2166AC","Text":"#1B7837","Align":"#E67E22","Train":"#9B59B6","Arch":"#E74C3C"}


# ---- Sensitivity data from Table 5 (ground truth) ----
# Each entry: (param_display, param_short, values, f1s, stds, default_idx)
SENSITIVITY_DATA = [
    ("$L$ (Chunk Size)", "L",      [32,64,96,128,192],
     [0.9738,0.9663,0.9643,0.9588,0.9604],
     [0.0118,0.0145,0.0000,0.0027,0.0000], 2),
    ("$k$ (Closure Hops)", "k",    [1,2,3,4],
     [0.9643,0.9665,0.9347,0.9241],
     [0.0000,0.0189,0.0257,0.0108], 0),
    ("$\\theta$ (Dep. Threshold)", "theta", [0.4,0.5,0.58,0.7,0.8],
     [0.9645,0.9586,0.9643,0.9643,0.9573],
     [0.0003,0.0085,0.0000,0.0000,0.0070], 2),
    ("$\\tau$ (Temperature)", "tau", [0.05,0.08,0.12,0.2,0.3],
     [0.9573,0.9603,0.9643,0.9542,0.9527],
     [0.0027,0.0080,0.0000,0.0054,0.0054], 2),
    ("$K$ (Top-K)", "K",            [1,3,5,7],
     [0.9590,0.9643,0.9511,0.9527],
     [0.0092,0.0000,0.0000,0.0027], 1),
    ("$\\lambda_{align}$", "lalign", [0.01,0.05,0.08,0.15,0.30],
     [0.9708,0.9557,0.9643,0.9589,0.9588],
     [0.0159,0.0046,0.0000,0.0028,0.0027], 2),
]


# ================ Helper functions ================
def build_model(name, cfg):
    from lf_dualview.models import GraphOnly, LateFusion, ProposedModel, TextOnly
    return {"proposed":ProposedModel,"text_only":TextOnly,
            "graph_only":GraphOnly,"late_fusion":LateFusion}[name](cfg)

def load_result(method, dataset, seed):
    f = RES_DIR / f"{method}_{dataset}_s{seed}.json"
    if not f.exists(): return None
    return json.loads(f.read_text()).get("final", {})

def aggregate_results(method, dataset):
    vals = [v for v in [load_result(method, dataset, s) for s in SEEDS] if v]
    if not vals: return {}
    out = {}
    for k in vals[0]:
        nums = [v[k] for v in vals if isinstance(v[k], (int, float))]
        if nums: out[k] = float(np.mean(nums)); out[k+"_std"] = float(np.std(nums))
    return out

def run_predict(model_name, dataset, device="cuda"):
    from lf_dualview.common import load_config
    from lf_dualview.dataset import WindowDataset, collate_windows
    cfg = load_config(CONFIG)
    base = Path(cfg["data"]["processed_dir"]) / dataset
    if not (base / "test.pt").exists(): return [], []
    test_ds = WindowDataset(base / "test.pt")
    bs = int(cfg["training"]["batch_size"])
    loader = DataLoader(test_ds, batch_size=bs, shuffle=False, collate_fn=collate_windows, num_workers=0)
    ckpt = CKPT_DIR / f"{model_name}_{dataset}_s42_best.pt"
    if not ckpt.exists():
        ckpt = CKPT_DIR / f"{model_name}_{dataset}_best.pt"
    if not ckpt.exists(): return [], []
    state = torch.load(ckpt, map_location="cpu")
    model = build_model(model_name, cfg).to(torch.device(device))
    model.load_state_dict(state["model"]); model.eval()
    y, s = [], []
    with torch.no_grad():
        for batch in loader:
            for k in ["graphs","text_emb","chunk_to_window","labels",
                       "chunk_edge_index","chunk_edge_attr","dep_neg_weights","event_labels"]:
                try: batch[k] = batch[k].to(torch.device(device))
                except: pass
            out = model(batch)
            s.extend(out["scores"].detach().cpu().numpy().tolist())
            y.extend(batch["labels"].detach().cpu().numpy().tolist())
    return y, s

def _style_ax(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(axis="both", which="both", length=3)


# ==================== 1: ROC ====================
def plot_roc(dataset="theia", device="cuda"):
    print("=== 1: ROC Curves ===")
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    for mn in METHODS:
        y, s = run_predict(mn, dataset, device)
        if not y: continue
        y, s = np.array(y), np.array(s)
        fpr, tpr, _ = roc_curve(y, s)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=M_COLORS[mn], ls=M_STYLES[mn], lw=1.5,
                label=f"{M_LABELS[mn]} ({roc_auc:.4f})")
    ax.set_xlim(0, 0.1); ax.set_ylim(0.5, 1.02)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9, edgecolor="gray")
    ax.grid(True, alpha=0.25); _style_ax(ax)
    fig.tight_layout(); OUT_DIR.mkdir(parents=True,exist_ok=True)
    for fmt in ["svg","pdf"]: fig.savefig(OUT_DIR/f"roc_{dataset}.{fmt}", dpi=600)
    plt.close(fig); print(f"  Saved roc_{dataset}")


# ==================== 2: PR ====================
def plot_pr(dataset="theia", device="cuda"):
    print("=== 2: PR Curves ===")
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    for mn in METHODS:
        y, s = run_predict(mn, dataset, device)
        if not y: continue
        y, s = np.array(y), np.array(s)
        prec, rec, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        ax.plot(rec, prec, color=M_COLORS[mn], ls=M_STYLES[mn], lw=1.5,
                label=f"{M_LABELS[mn]} ({ap:.4f})")
    ax.set_xlim(0.5, 1.02); ax.set_ylim(0.5, 1.02)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("PR Curves", fontweight="bold")
    ax.legend(loc="lower left", framealpha=0.9, edgecolor="gray")
    ax.grid(True, alpha=0.25); _style_ax(ax)
    fig.tight_layout(); OUT_DIR.mkdir(parents=True,exist_ok=True)
    for fmt in ["svg","pdf"]: fig.savefig(OUT_DIR/f"pr_{dataset}.{fmt}", dpi=600)
    plt.close(fig); print(f"  Saved pr_{dataset}")


# ==================== 3: Ablation ====================
def plot_ablation(dataset="theia"):
    print("=== 3: Ablation Bar Chart ===")
    labels, avals, astds, colors = [], [], [], []
    baseline = 0.0
    for abl_name, disp in ABLATION_ORDER:
        method = f"proposed_{abl_name}" if abl_name != "proposed" else "proposed"
        res = aggregate_results(method, dataset)
        if not res: continue
        if abl_name == "proposed": baseline = res.get("f1", 0)
        avals.append(res.get("f1",0)); astds.append(res.get("f1_std",0))
        labels.append(disp)
        colors.append(G_COLORS.get(A_GROUP.get(disp,"Other"), "#95A5A6"))
    # Convert to Delta F1
    df1 = [v - baseline for v in avals]

    fig, ax = plt.subplots(figsize=MEDIUM_COL)
    x = np.arange(len(labels))
    bar_c = ["#333333" if i == 0 else colors[i] for i in range(len(labels))]
    ax.bar(x, df1, yerr=astds, capsize=3, color=bar_c, edgecolor="white", width=0.55)
    ax.axhline(y=0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(r"Delta F1"); ax.set_title("Ablation Study", fontweight="bold")
    ax.set_ylim(min(df1) - 0.3, 0.1)
    ax.grid(axis="y", alpha=0.25)
    seen = set(); patches = []
    for disp, g in A_GROUP.items():
        if g not in seen: seen.add(g); patches.append(mpatches.Patch(color=G_COLORS[g], label=g))
    patches.insert(0, mpatches.Patch(color="#333333", label="Proposed"))
    # ax.legend(handles=patches, fontsize=7, loc="lower left", framealpha=0.85, edgecolor="gray")
    _style_ax(ax)
    fig.tight_layout(); OUT_DIR.mkdir(parents=True,exist_ok=True)
    for fmt in ["svg","pdf"]: fig.savefig(OUT_DIR/f"ablation_{dataset}.{fmt}", dpi=600)
    plt.close(fig); print(f"  Saved ablation_{dataset}")


# ==================== 4: Sensitivity (2x3) ====================
def plot_sensitivity():
    print("=== 4: Sensitivity Plots (2x3) ===")
    fig, axes = plt.subplots(2, 3, figsize=(WIDE_COL[0], 4.5))
    axes = axes.ravel()

    for idx, (label, pname, vals, f1s, stds, def_idx) in enumerate(SENSITIVITY_DATA):
        ax = axes[idx]
        ax.errorbar(vals, f1s, yerr=stds, fmt="-o", color="#2166AC", capsize=3, markersize=5)
        ax.axvline(x=vals[def_idx], color="gray", ls=":", alpha=0.6, lw=1)
        ax.set_xlabel(label, fontsize=9)
        ax.set_ylabel("F1", fontsize=9)
        ax.set_ylim(0.85, 1.02)
        ax.grid(True, alpha=0.25)
        _style_ax(ax)
        # Annotate default value
        ax.annotate("default", xy=(vals[def_idx], f1s[def_idx]),
                    xytext=(vals[def_idx] + (vals[-1]-vals[0])*0.08, f1s[def_idx] - 0.01),
                    fontsize=6, color="gray", ha="center",
                    arrowprops=dict(arrowstyle="->", color="gray", lw=0.5))

    fig.suptitle("Sensitivity Analysis", fontweight="bold")
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fmt in ["svg","pdf"]: fig.savefig(OUT_DIR/f"sensitivity.{fmt}", dpi=600)
    plt.close(fig); print("  Saved sensitivity")


# ==================== 5: Case Study ====================
def plot_casestudy(dataset="theia", device="cuda"):
    print("=== 5: Case Study ===")
    from lf_dualview.common import load_config
    from lf_dualview.dataset import WindowDataset, collate_windows
    cfg = load_config(CONFIG)
    base = Path(cfg["data"]["processed_dir"]) / dataset
    if not (base / "test.pt").exists(): print("  [skip] test.pt not found"); return
    test_ds = WindowDataset(base / "test.pt")
    pos_idx = next((i for i,s in enumerate(test_ds.samples) if s.get("label",0)==1), None)
    if pos_idx is None: print("  [skip] no positive sample"); return
    ckpt = CKPT_DIR / f"proposed_{dataset}_s42_best.pt"
    if not ckpt.exists(): print(f"  [skip] {ckpt} not found"); return
    state = torch.load(ckpt, map_location="cpu")
    model = build_model("proposed", cfg).to(torch.device(device))
    model.load_state_dict(state["model"]); model.eval()
    batch = collate_windows([test_ds.samples[pos_idx]])
    for k in ["graphs","text_emb","chunk_to_window","labels","chunk_edge_index","chunk_edge_attr","dep_neg_weights","event_labels"]:
        try: batch[k] = batch[k].to(torch.device(device))
        except: pass
    with torch.no_grad():
        out = model(batch, return_explanation=True)

    s = test_ds.samples[pos_idx]
    w_id = s.get("window_id", f"sample_{pos_idx}")
    gt_events = s.get("attack_event_indices", [])
    chunk_labels_np = np.array(s.get("chunk_labels", []))
    n_chunks = len(s.get("chunks", []))
    ev_labels_np = batch["event_labels"].cpu().numpy()
    ev_imp = out["event_importance"].cpu().numpy()
    ent_imp = out["entity_importance"].cpu().numpy()
    chunk_scores = out["chunk_scores"].cpu().numpy()

    fig, axes = plt.subplots(3, 1, figsize=WIDE_COL, gridspec_kw={"height_ratios":[1.2,0.8,1.0]})

    ax = axes[0]
    ax.bar(np.arange(n_chunks), chunk_scores, color="#2166AC", alpha=0.7, label="Chunk Score")
    ax.scatter(np.arange(n_chunks), chunk_labels_np - 0.02, marker="v", color="red", s=20, zorder=5, label="GT Attack")
    ax.axhline(y=0.5, color="gray", ls="--", alpha=0.4, lw=0.8)
    ax.set_xlabel("Chunk Index", fontsize=9); ax.set_ylabel("Score", fontsize=9)
    ax.set_title(f"(A) Chunk Scores -- {w_id}", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, framealpha=0.85); ax.grid(alpha=0.2); _style_ax(ax)

    ax = axes[1]
    n_ev = min(50, len(ev_imp))
    ax.bar(np.arange(n_ev), ev_imp[:n_ev],
           color=["#E74C3C" if ev_labels_np[i] > 0 else "#2166AC" for i in range(n_ev)], alpha=0.8)
    ax.set_xlabel("Event Index", fontsize=9); ax.set_ylabel("Importance", fontsize=9)
    ax.set_title("(B) Event Importance", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.2); _style_ax(ax)

    ax = axes[2]
    n_ent = min(20, len(ent_imp))
    ax.barh(np.arange(n_ent), ent_imp[:n_ent], color="#1B7837", alpha=0.8)
    ax.set_xlabel("Importance", fontsize=9); ax.set_ylabel("Entity Rank", fontsize=9)
    ax.set_title("(C) Top-20 Entity Importance", fontsize=10, fontweight="bold")
    ax.invert_yaxis(); ax.grid(alpha=0.2); _style_ax(ax)

    fig.suptitle(f"Case Study: {dataset.upper()} -- Attack Events: {len(gt_events)}", fontweight="bold")
    fig.tight_layout(); OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fmt in ["svg","pdf"]: fig.savefig(OUT_DIR/f"casestudy_{dataset}.{fmt}", dpi=600)
    plt.close(fig); print(f"  Saved casestudy_{dataset}")


# ==================== 6: Cross-platform ====================
def plot_cross_platform(dataset=None):
    print("=== 6: Cross-platform ===")
    f1v, aprv = {}, {}
    for ds in DATASETS:
        r = aggregate_results("proposed", ds)
        if r: f1v[ds]=(r.get("f1",0),r.get("f1_std",0)); aprv[ds]=(r.get("auc_pr",0),r.get("auc_pr_std",0))
    if not f1v: print("  [skip] no results"); return

    fig, ax = plt.subplots(figsize=MEDIUM_COL)
    x = np.arange(len(DATASETS)); w = 0.32
    ax.bar(x-w/2, [f1v[ds][0] for ds in DATASETS], w, yerr=[f1v[ds][1] for ds in DATASETS],
           capsize=3, color="#2166AC", edgecolor="white", label="F1")
    ax.bar(x+w/2, [aprv[ds][0] for ds in DATASETS], w, yerr=[aprv[ds][1] for ds in DATASETS],
           capsize=3, color="#E74C3C", edgecolor="white", label="AUC-PR")
    ax.set_xticks(x); ax.set_xticklabels([DS_LABELS[ds] for ds in DATASETS], fontsize=9)
    ax.set_ylabel("Score"); ax.set_title("Cross-Platform Performance (Proposed)", fontweight="bold")
    ax.set_ylim(0.5, 1.02); ax.legend(fontsize=8, framealpha=0.85, edgecolor="gray")
    ax.grid(axis="y", alpha=0.25); _style_ax(ax)
    fig.tight_layout(); OUT_DIR.mkdir(parents=True,exist_ok=True)
    for fmt in ["svg","pdf"]: fig.savefig(OUT_DIR/f"cross_platform.{fmt}", dpi=600)
    plt.close(fig); print("  Saved cross_platform")


# ==================== Main ====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", default="all", help="roc,pr,ablation,sensitivity,cross,casestudy")
    ap.add_argument("--dataset", default="theia")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    figs = set(args.figures.split(","))
    dispatch = {
        "roc": lambda: plot_roc(args.dataset, args.device),
        "pr": lambda: plot_pr(args.dataset, args.device),
        "ablation": lambda: plot_ablation(args.dataset),
        "sensitivity": plot_sensitivity,
        "casestudy": lambda: plot_casestudy(args.dataset, args.device),
        "cross": plot_cross_platform,
    }
    for name, fn in dispatch.items():
        if "all" in figs or name in figs:
            fn()
    print(f"Done! Figures saved to {OUT_DIR}")

if __name__ == "__main__":
    main()
