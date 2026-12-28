#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Generate publication-grade Part 2 figure (paper/fig5_part2_fair_baselines_l4.pdf) directly
from the verified clean-git (317459aa7c) 5-seed NVIDIA L4 GPU Part 2 JSON results.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
D = json.loads((ROOT / "benchmarks" / "results" / "v081_part2_fair_baselines_5seed.json").read_text(encoding="utf-8"))
assert D["environment"]["git_commit"].startswith("317459aa7c") and D["environment"]["git_dirty"] is False

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.edgecolor": "#4E5E69",
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.color": "#DCE2E6",
    "grid.linewidth": 0.5,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
})

fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.45), dpi=300)
fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.28, wspace=0.27)

C_SPIN = "#1F4E9E"
C_EMA = "#2E8B57"
C_PATH = "#E0701F"
C_DP = "#64748B"
C_DN = "#94A3B8"
C_STATIC = "#DC2626"

def _err_from_ci(ci_list):
    lo = [max(0.0, c["mean"] - c["t_ci95_low"]) for c in ci_list]
    hi = [max(0.0, c["t_ci95_high"] - c["mean"]) for c in ci_list]
    return np.array([lo, hi])

# ---------------------------------------------------------------------------
# Panel (a): 2-Layer Dyck-3 Stack-Top — FLOP-Matched Equal Compute (5 seeds)
# ---------------------------------------------------------------------------
ax = axes[0]
dy = D["tasks"]["dyck3_stack_top_fair"]["equal_flop"]
items_a = [
    ("spin4_exp", "Exp-Spin4", C_SPIN),
    ("path_attn_noconv", "PaTH (no conv)", C_PATH),
    ("path_attn_conv", "PaTH (conv)", "#F59E0B"),
    ("yarn_rope_tx", "YaRN (L=16)", "#94A3B8"),
    ("alibi_tx", "ALiBi", "#94A3B8"),
    ("rope_tx", "RoPE", "#CBD5E1"),
    ("gated_deltanet_paper", "GatedDN", C_DP),
    ("deltaproduct_h2", "DeltaProd-2", C_DP),
    ("deltaproduct_h3", "DeltaProd-3", C_DP),
    ("deltanet_negeig_conv", "NegEigDN", C_DN),
]
xa = np.arange(len(items_a))
cis_a = [dy[k]["OOD_pop_ci"] for k, _, _ in items_a]
ax.bar(xa, [c["mean"] for c in cis_a], width=0.66, yerr=_err_from_ci(cis_a), capsize=2.0,
       color=[col for _, _, col in items_a], edgecolor="#14212A", linewidth=0.5, error_kw={"lw": 0.85})
ax.set_xticks(xa)
ax.set_xticklabels([lbl for _, lbl, _ in items_a], rotation=40, ha="right", fontsize=6.6)
ax.set_ylim(0, 108)
ax.set_ylabel("OOD Accuracy (%) [95% CI]")
ax.set_title("(a) 2L Dyck-3 Stack-Top (Equal FLOPs)", fontsize=8.4, fontweight="bold", color="#14212A", pad=6)

# ---------------------------------------------------------------------------
# Panel (b): 2-Layer A_5 — FLOP-Matched Equal Compute (5 seeds)
# ---------------------------------------------------------------------------
ax = axes[1]
a5 = D["tasks"]["a5_fair"]["layer_2"]["equal_flop"]
items_b = [
    ("spin4_exp", "Exp-Spin4", C_SPIN),
    ("path_attn_conv", "PaTH (conv)", C_PATH),
    ("rope_tx", "RoPE", "#CBD5E1"),
    ("gated_deltanet_paper", "GatedDN", C_DP),
    ("deltaproduct_h2", "DeltaProd-2", C_DP),
    ("alibi_tx", "ALiBi", "#94A3B8"),
    ("deltanet_negeig_conv", "NegEigDN", C_DN),
    ("deltaproduct_h3", "DeltaProd-3", C_DP),
]
xb = np.arange(len(items_b))
cis_b = [a5[k]["OOD_final_ci"] for k, _, _ in items_b]
ax.bar(xb, [c["mean"] for c in cis_b], width=0.62, yerr=_err_from_ci(cis_b), capsize=2.2,
       color=[col for _, _, col in items_b], edgecolor="#14212A", linewidth=0.5, error_kw={"lw": 0.85})
ax.axhline(20.0, color="#991B1B", linestyle=":", linewidth=0.9, label="Chance (20%)")
ax.set_xticks(xb)
ax.set_xticklabels([lbl for _, lbl, _ in items_b], rotation=38, ha="right", fontsize=6.7)
ax.set_ylim(0, 108)
ax.set_title("(b) 2L A5 (Baselines Failed ID Fit — Invalid)", fontsize=8.0, fontweight="bold", color="#991B1B", pad=6)
ax.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white")

# ---------------------------------------------------------------------------
# Panel (c): MQAR Matched-Parameter Controller Ablation (+64p EMA vs LQR)
# ---------------------------------------------------------------------------
ax = axes[2]
mq = D["tasks"]["mqar_controller_ablation"]["variants"]
items_c = [
    ("spin4_exp_decay_zc", "1-Pole EMA\n(Non-Ctrl)", C_EMA),
    ("spin4_lqr_obltr_zc", "1-Scale\nLQR-OBLTR", C_SPIN),
    ("spin4_pid_zc", "PID\n(+40p)", "#2F6DB0"),
    ("spin4_ms_obltr_zc", "MS-OBLTR\n(lr=8e-3)", "#60A5FA"),
    ("spin4_exp_zc", "Static\nSpin4", C_STATIC),
    ("path_attn_conv", "PaTH\n(conv)", C_PATH),
    ("deltaproduct_h2", "DeltaProd\n(n_h=2)", C_DP),
]
xc = np.arange(len(items_c))
cis_c = [mq[k]["OOD_ci"] for k, _, _ in items_c]
ax.bar(xc, [c["mean"] for c in cis_c], width=0.62, yerr=_err_from_ci(cis_c), capsize=2.2,
       color=[col for _, _, col in items_c], edgecolor="#14212A", linewidth=0.5, error_kw={"lw": 0.85})
ax.set_xticks(xc)
ax.set_xticklabels([lbl for _, lbl, _ in items_c], rotation=30, ha="right", fontsize=6.7)
ax.set_ylim(0, 108)
ax.set_title("(c) MQAR (+64p EMA Matches/Beats LQR)", fontsize=8.4, fontweight="bold", color="#14212A", pad=6)

out_pdf = ROOT / "paper" / "fig5_part2_fair_baselines_l4.pdf"
fig.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_pdf} ({out_pdf.stat().st_size/1024:.1f} KiB)")
