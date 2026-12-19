#!/usr/bin/env python3
"""Assemble the final cross-platform table after the suite finishes.

Produces ``outputs/summary/FINAL_REPORT.md`` with one row per dataset and the
three columns the study turns on:

  * **chunk purity** -- what fraction of a "positive" chunk is really malicious
    (a chunk-level AUC is uninterpretable without it);
  * **time confound** -- ``AUC(label, window start)``; a value far from 0.5 means
    a drifting score can rank windows without detecting anything;
  * **de-trended lift** -- the consistency lift after removing slow drift.

    python scripts/final_report.py --datasets cadets theia theia_subj trace
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent


def jload(p):
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def purity_of(ds, split="test"):
    p = Path("data/processed") / ds / f"{split}.pt"
    if not p.exists():
        return None
    S = torch.load(p, map_location="cpu", weights_only=False)
    chunks = [c for w in S for c in w["chunks"]]
    pur = np.array([float(np.mean(c["event_labels"])) if c["event_labels"] else 0.0
                    for c in chunks])
    starts = np.array([float(w["start"]) for w in S for _ in w["chunks"]])
    pos = pur > 0
    t = (starts - starts.min()) / (starts.max() - starts.min() + 1e-9)
    auc = float(roc_auc_score(pos.astype(int), t)) if 0 < pos.sum() < len(pos) else float("nan")
    return {"chunks": len(chunks), "pos": int(pos.sum()), "pos_rate": float(pos.mean()),
            "purity_mean": float(pur[pos].mean()) if pos.any() else float("nan"),
            "purity_median": float(np.median(pur[pos])) if pos.any() else float("nan"),
            "majority_malicious": int((pur[pos] > 0.5).sum()), "time_auc": auc}


def lift(res, key):
    m = (res or {}).get(key)
    if not m:
        return float("nan")
    return m["auc_pr"] / m["pos_rate"] if m.get("pos_rate") else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["cadets", "theia", "theia_subj", "trace"])
    ap.add_argument("--out", default="outputs/summary/FINAL_REPORT.md")
    args = ap.parse_args()

    # detailed tables first
    for cmd in ([sys.executable, "scripts/summarize_study.py", "--datasets", *args.datasets],
                [sys.executable, "scripts/check_purity.py", "--datasets", *args.datasets]):
        try:
            subprocess.run(cmd, cwd=str(ROOT), check=False)
        except Exception as exc:                        # noqa: BLE001
            print(f"  [warn] {' '.join(cmd)}: {exc}")
    for ds in args.datasets:
        for src in ("rq1", "event"):
            subprocess.run([sys.executable, "scripts/controlled_eval.py", "--dataset", ds,
                            "--source", src, "--out",
                            f"outputs/controlled_{ds}_{src}.json"],
                           cwd=str(ROOT), check=False)

    rows = []
    for ds in args.datasets:
        pur = purity_of(ds)
        rq1 = jload(f"outputs/rq1_{ds}.json")
        ec = jload(f"outputs/event_consistency_{ds}.json")
        ctl_c = jload(f"outputs/controlled_{ds}_rq1.json")
        ctl_e = jload(f"outputs/controlled_{ds}_event.json")

        def detrended(ctl):
            if not ctl:
                return float("nan")
            for v in ctl.get("variants", []):
                if v["name"].startswith("de-trended"):
                    return v["lift"]
            return float("nan")

        if pur is None and rq1 is None and ec is None:
            continue
        rows.append({
            "dataset": ds,
            "chunks": pur["chunks"] if pur else "-",
            "pos": pur["pos"] if pur else "-",
            "purity": pur["purity_mean"] if pur else float("nan"),
            "majority": pur["majority_malicious"] if pur else "-",
            "time_auc": pur["time_auc"] if pur else float("nan"),
            "chunk_lift": lift(rq1, "consistency"),
            "chunk_lift_dt": detrended(ctl_c),
            "event_lift": max(lift(ec, k) for k in ("event_max", "event_topk", "event_mean"))
            if ec else float("nan"),
            "event_lift_dt": detrended(ctl_e),
        })

    def f(v, nd=3):
        try:
            v = float(v)
        except Exception:
            return str(v)
        return "-" if not np.isfinite(v) else f"{v:.{nd}f}"

    lines = ["# 最终跨平台对照表", "",
             "标签规则统一为：`subject` 全部计入；`file` 仅当事件为状态改变型时计入；"
             "`netflow` 整体排除。", "",
             "| 数据集 | chunks | 正 chunk | **纯度** | 多数恶意 | **时间混杂 AUC** | "
             "chunk lift | **去趋势 chunk lift** | 事件 lift | **去趋势事件 lift** |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['chunks']} | {r['pos']} | **{f(r['purity'])}** | "
            f"{r['majority']} | **{f(r['time_auc'], 4)}** | {f(r['chunk_lift'], 1)}x | "
            f"**{f(r['chunk_lift_dt'], 1)}x** | {f(r['event_lift'], 1)}x | "
            f"**{f(r['event_lift_dt'], 1)}x** |")
    lines += ["",
              "- **纯度**：正 chunk 内恶意事件的占比。低于 ~0.3 时 chunk 级指标不可解释。",
              "- **时间混杂 AUC**：仅用窗口起始时间预测标签的 AUC。远离 0.5 说明存在漂移混杂。",
              "- **去趋势 lift**：扣除滑动中位数趋势后的提升倍数，是在时间混杂下唯一可信的列。",
              "",
              "配套明细表：`table1_coverage.md` … `table7_window_ablations.md`、"
              "`chunk_level_all.csv`、`STUDY_SUMMARY.md`。"]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
