#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Generate clean publication-grade Figure 5 (paper/fig5_gate1_5seed_l4.pdf) directly
from the verified clean-git (a9384eb) 5-seed NVIDIA L4 GPU GATE 1 JSON results.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
S1 = json.loads((ROOT / "benchmarks" / "results" / "v080_standard_state_tracking_5seed.json").read_text(encoding="utf-8"))
S2 = json.loads((ROOT / "benchmarks" / "results" / "v080_gate1_control_and_extrap.json").read_text(encoding="utf-8"))

assert S1["environment"]["git_commit"] == S2["environment"]["git_commit"]
assert S1["environment"]["git_dirty"] is False and S2["environment"]["git_dirty"] is False

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.edgecolor": "#4E5E69",
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.color": "#DCE2E6",
    "grid.linewidth": 0.5,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
})

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.35), dpi=300)
fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.22, wspace=0.27)

C_SPIN = "#1F4E9E"
C_PATH = "#E0701F"
C_NEGDN = "#2E8B57"
C_ALIBI = "#64748B"
C_ROPE = "#94A3B8"
C_STATIC = "#DC2626"

def _clip_err(means, halfs):
    lo = [min(h, m) for m, h in zip(means, halfs)]
    hi = [min(h, max(0.0, 100.0 - m)) for m, h in zip(means, halfs)]
    return np.array([lo, hi])


# ---------------------------------------------------------------------------
# Panel (a): Equal-Wall-Clock Compute (Reference PyTorch, 5 seeds)
# ---------------------------------------------------------------------------
ax = axes[0]
eq = S2["tasks"]["equal_compute_gate1"]
models = [
    ("spin4_exp", "Exp-Spin(4)", C_SPIN),
    ("path_attn", "PaTH", C_PATH),
    ("alibi_tx", "ALiBi", C_ALIBI),
    ("rope_tx", "RoPE", C_ROPE),
    ("deltanet_negeig", "NegEig-DN", C_NEGDN),
    ("gated_deltanet", "Gated-DN", "#6B7280"),
]
x = np.arange(len(models))
w = 0.36

a5_m = [eq["a5_1layer"][k]["ood_2x_4x_8x_ci"]["mean"] for k, _, _ in models]
a5_h = [eq["a5_1layer"][k]["ood_2x_4x_8x_ci"]["t_ci95_halfwidth"] for k, _, _ in models]
dy_m = [eq["dyck3_stack_top"][k]["OOD_pop_ci"]["mean"] for k, _, _ in models]
dy_h = [eq["dyck3_stack_top"][k]["OOD_pop_ci"]["t_ci95_halfwidth"] for k, _, _ in models]

ax.bar(x - w / 2, a5_m, width=w, yerr=_clip_err(a5_m, a5_h), capsize=2.2, color="#2F6DB0", edgecolor="#14212A", linewidth=0.5, label=r"$A_5$ (15s/sd)", error_kw={"lw": 0.9})
ax.bar(x + w / 2, dy_m, width=w, yerr=_clip_err(dy_m, dy_h), capsize=2.2, color="#2E8B57", edgecolor="#14212A", linewidth=0.5, label="Dyck-3 (10s/sd)", error_kw={"lw": 0.9})
ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl, _ in models], rotation=22, ha="right", fontsize=7.2)
ax.set_ylim(0, 108)
ax.set_ylabel("OOD Accuracy (%) [95% CI]")
ax.set_title("(a) Equal-Wall-Clock (Ref. PyTorch, 5 sd)", fontsize=8.4, fontweight="bold", color="#14212A", pad=6)
ax.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.9)

# ---------------------------------------------------------------------------
# Panel (b): Algebraic Complementarity (SO(4) Rotations vs. det=-1 Swaps)
# ---------------------------------------------------------------------------
ax = axes[1]
tasks_b = [
    ("A5\n(1L)", S1["tasks"]["a5_1layer_gens"]["variants"], "ood_aggregate", "final_mean_ood"),
    ("Mod-5\n(1L)", S1["tasks"]["mod5_1layer"]["variants"], "ood_aggregate", "final_mean_ood"),
    ("Dyck-3\nStack", S1["tasks"]["dyck3_stack_top"]["variants"], "ood_aggregate", "pop_restore_ood"),
    ("S5 Swaps\n(det=-1)", S1["tasks"]["s5_1layer_swaps"]["variants"], "ood_aggregate", "final_mean_ood"),
    ("D1 Swap\n(det=-1)", S2["tasks"]["delayed_override"]["variants"], "ood_ci", None),
]
xb = np.arange(len(tasks_b))
wb = 0.25

def _get(vd, k1, k2):
    node = vd[k1] if k2 is None else vd[k1][k2]
    return node["mean"], node["t_ci95_halfwidth"]

s4_vals, s4_err = [], []
pt_vals, pt_err = [], []
dn_vals, dn_err = [], []
for idx_t, (_, vdict, k1, k2) in enumerate(tasks_b):
    s4_key = "spin4_ms_obltr_zc" if idx_t == 4 else "spin4_exp"
    m, h = _get(vdict[s4_key], k1, k2)
    s4_vals.append(m); s4_err.append(h)
    m, h = _get(vdict["path_attn"], k1, k2)
    pt_vals.append(m); pt_err.append(h)
    m, h = _get(vdict["deltanet_negeig"], k1, k2)
    dn_vals.append(m); dn_err.append(h)

ax.bar(xb - wb, s4_vals, width=wb, yerr=_clip_err(s4_vals, s4_err), capsize=2.0, color=C_SPIN, edgecolor="#14212A", linewidth=0.5, label="Exp-Spin(4)", error_kw={"lw": 0.85})
ax.bar(xb, pt_vals, width=wb, yerr=_clip_err(pt_vals, pt_err), capsize=2.0, color=C_PATH, edgecolor="#14212A", linewidth=0.5, label="PaTH", error_kw={"lw": 0.85})
ax.bar(xb + wb, dn_vals, width=wb, yerr=_clip_err(dn_vals, dn_err), capsize=2.0, color=C_NEGDN, edgecolor="#14212A", linewidth=0.5, label="NegEig-DN", error_kw={"lw": 0.85})
ax.axvline(2.5, color="#991B1B", linestyle=":", linewidth=1.0)
ax.text(1.05, 111.5, "SO(4) Wins", fontsize=7.0, color=C_SPIN, ha="center", fontweight="bold")
ax.text(3.55, 111.5, "det=-1 Wins", fontsize=7.0, color="#991B1B", ha="center", fontweight="bold")
ax.set_xticks(xb)
ax.set_xticklabels([t[0] for t in tasks_b], fontsize=7.0)
ax.set_ylim(0, 122)
ax.set_title("(b) SO(4) Rotations vs. Odd Swaps", fontsize=8.8, fontweight="bold", color="#14212A", pad=6)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=6.8, frameon=True, facecolor="white", framealpha=0.95)

# ---------------------------------------------------------------------------
# Panel (c): Closed-Loop Control Rescue on MQAR (+67.4 pp from +64 params)
# ---------------------------------------------------------------------------
ax = axes[2]
mq = S2["tasks"]["mqar_extrap"]["variants"]
mq_items = [
    ("spin4_exp_zc", "Static Spin4", C_STATIC),
    ("spin4_ms_obltr_zc", "+MS OBLTR", C_SPIN),
    ("path_attn", "PaTH", C_PATH),
    ("alibi_tx", "ALiBi", C_ALIBI),
    ("deltanet_negeig", "NegEig-DN", C_NEGDN),
    ("rope_tx", "RoPE", C_ROPE),
    ("yarn_rope_tx", "YaRN", "#CBD5E1"),
]
xc = np.arange(len(mq_items))
mq_m = [mq[k]["ood_ci"]["mean"] for k, _, _ in mq_items]
mq_h = [mq[k]["ood_ci"]["t_ci95_halfwidth"] for k, _, _ in mq_items]
mq_c = [c for _, _, c in mq_items]

ax.bar(xc, mq_m, width=0.60, yerr=_clip_err(mq_m, mq_h), capsize=2.3, color=mq_c, edgecolor="#14212A", linewidth=0.5, error_kw={"lw": 0.9})
ax.annotate(
    "+67.4 pp\n(+64 p)",
    xy=(0.68, 97.0),
    xytext=(-0.22, 62.0),
    arrowprops={"arrowstyle": "->", "color": "#1F4E9E", "lw": 1.0},
    fontsize=6.7,
    fontweight="bold",
    color="#1F4E9E",
    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#2F6DB0", "alpha": 0.95},
)
ax.set_xticks(xc)
ax.set_xticklabels([lbl for _, lbl, _ in mq_items], rotation=24, ha="right", fontsize=7.0)
ax.set_ylim(0, 114)
ax.set_title("(c) MQAR OOD (F32-F128): +64p Component", fontsize=8.4, fontweight="bold", color="#14212A", pad=6)

out_pdf = ROOT / "paper" / "fig5_gate1_5seed_l4.pdf"
fig.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_pdf} ({out_pdf.stat().st_size/1024:.1f} KiB)")
