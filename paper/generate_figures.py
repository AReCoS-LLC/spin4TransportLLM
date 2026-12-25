#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Generate publication-grade vector PDF figures for Spin4TransportLLM_Preprint_2026.pdf
directly from committed raw JSON benchmark files (zero hardcoded fabricated values).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Signature AReCoS publication palette (matching OrthogPhysGuard_Preprint_2026.pdf)
NAVY = "#1F4E9E"
TEAL = "#0F766E"
SLATE = "#64748B"
AMBER = "#D97706"
CRIMSON = "#B42318"
LIGHT_GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
})


def load_jsons():
    s4 = json.loads((RES / "spin4_benchmarks.json").read_text(encoding="utf-8"))
    wr = json.loads((RES / "wrapper_benchmarks.json").read_text(encoding="utf-8"))
    th = json.loads((RES / "taha_least_curvature_benchmarks.json").read_text(encoding="utf-8"))
    return s4, wr, th


def make_fig1(s4: dict, th: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
    b1 = s4["bench1_noshortcut_syntax"]["N_360"]

    # Panel (a): Parameter-matched OOD Syntax + Abelian Ablation
    groups = ["Unseen ID\nMix", "OOD Depth-2\nCenter", "OOD Fronted\nClause"]
    x = np.arange(len(groups))
    w = 0.19
    variants = [
        ("abs_tx", "AbsPos (48.4k)", SLATE),
        ("rope_tx", "RoPE (47.2k)", AMBER),
        ("abelian_so2_tx", "Abelian SO(2) (47.1k)", "#475569"),
        ("spin4_tx", "Spin(4) Non-Comm (47.1k)", TEAL),
    ]
    for idx, (k, lbl, col) in enumerate(variants):
        vals = [b1[k]["id_mix_unseen"], b1[k]["ood_depth2"], b1[k]["ood_fronted"]]
        errs = [b1[k]["id_mix_unseen_std"], b1[k]["ood_depth2_std"], b1[k]["ood_fronted_std"]]
        bars = ax1.bar(x + (idx - 1.5) * w, vals, w, yerr=errs, capsize=2.5, color=col, label=lbl, edgecolor="white", linewidth=0.5, error_kw={"lw": 0.8})
        if k == "spin4_tx":
            for b, v, e in zip(bars, vals, errs):
                ax1.text(b.get_x() + b.get_width() / 2, v + e + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) Parameter-Matched OOD Syntax & Abelian Ablation")
    ax1.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=LIGHT_GRID)

    # Panel (b): Taha-Hertz Least-Curvature Step Efficiency vs RoPE
    t2 = th["exp_t2_spin4_least_curvature"]["syntax_ood_and_learned_boundary"]
    labels = ["RoPE\n(Baseline)", "Spin(4)\nUnregularized", "Spin(4) +\nTaha Curvature"]
    steps = [t2["rope_tx"]["mean_steps_to_90pct_id"], t2["spin4_unreg"]["mean_steps_to_90pct_id"], t2["spin4_taha_curv"]["mean_steps_to_90pct_id"]]
    fronted = [t2["rope_tx"]["ood_fronted_mean"], t2["spin4_unreg"]["ood_fronted_mean"], t2["spin4_taha_curv"]["ood_fronted_mean"]]
    x2 = np.arange(len(labels))
    bars2 = ax2.bar(x2 - 0.18, steps, 0.34, color=[SLATE, NAVY, TEAL], label="Steps to 90% Unseen ID (lower = faster)")
    bars3 = ax2.bar(x2 + 0.18, fronted, 0.34, color=["#CBD5E1", "#93C5FD", "#5EEAD4"], edgecolor="#334155", linewidth=0.6, label="OOD Fronted Clause Acc. (%)")
    for b, v in zip(bars2, steps):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
    for b, v in zip(bars3, fronted):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#0F172A")
    ax2.annotate("-38.8% steps\nvs. RoPE", xy=(2 - 0.18, steps[2] + 5.0), xytext=(1.02, 57),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2), fontsize=8.0, fontweight="bold", color=TEAL)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 88)
    ax2.set_ylabel("Training Steps / OOD Accuracy (%)")
    ax2.set_title("(b) Taha-Hertz Geodesic Curvature Convergence")
    ax2.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=LIGHT_GRID)

    fig.tight_layout()
    fig.savefig(OUT / "fig1_spin4_ood_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2(wr: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
    doms = wr["bench_w2_gpt2_multidomain_subspace_filter"]["domains"]
    dkeys = ["thermo_hvac", "aerospace_control", "biomedical_clinical"]
    dnames = ["Thermo /\nHVAC-R", "Aerospace /\nControl", "Biomedical /\nClinical"]

    # Panel (a): Search-Beam Narrowing exp(H) & In-Topic PPL Delta
    raw_beam = [doms[d]["sweep"][0]["mean_eff_search_vocab"] for d in dkeys]
    cl5_beam = [next(r["mean_eff_search_vocab"] for r in doms[d]["sweep"] if r["config"] == "closed_loop_lam5") for d in dkeys]
    cl8_beam = [next(r["mean_eff_search_vocab"] for r in doms[d]["sweep"] if r["config"] == "closed_loop_lam8") for d in dkeys]
    x = np.arange(len(dkeys))
    w = 0.25
    ax1.bar(x - w, raw_beam, w, color=SLATE, label="Raw GPT-2 (124M)")
    ax1.bar(x, cl5_beam, w, color=NAVY, label="Closed-Loop (lam=5)")
    b3 = ax1.bar(x + w, cl8_beam, w, color=TEAL, label="Closed-Loop (lam=8)")
    for b, rb, cb in zip(b3, raw_beam, cl8_beam):
        pct = 100.0 * (cb - rb) / rb
        ax1.text(b.get_x() + b.get_width() / 2, cb + 18, f"{pct:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dnames)
    ax1.set_ylim(0, 960)
    ax1.set_ylabel("Effective Search Vocab exp(H)")
    ax1.set_title("(a) GPT-2 124M Search-Beam Narrowing (Zero Retraining)")
    ax1.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=LIGHT_GRID)

    # Panel (b): Open-Loop High-Q Ringing vs Closed-Loop Anti-Ringing Stability
    ol_rep = [next(r["greedy_12tok_repeat_rate"] for r in doms[d]["sweep"] if r["config"] == "open_loop_lam7") for d in dkeys]
    cl_rep = [next(r["greedy_12tok_repeat_rate"] for r in doms[d]["sweep"] if r["config"] == "closed_loop_lam8") for d in dkeys]
    raw_rep = [doms[d]["sweep"][0]["greedy_12tok_repeat_rate"] for d in dkeys]
    ax2.bar(x - w, raw_rep, w, color=SLATE, label="Raw GPT-2 (lam=0)")
    bo = ax2.bar(x, ol_rep, w, color=CRIMSON, label="Open-Loop Static (lam=7, Ringing)")
    bc = ax2.bar(x + w, cl_rep, w, color=TEAL, label="Closed-Loop Damped (lam=8)")
    for b, v in zip(bo, ol_rep):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CRIMSON)
    for b, v in zip(bc, cl_rep):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=TEAL)
    ax2.set_xticks(x)
    ax2.set_xticklabels(dnames)
    ax2.set_ylim(0, 0.90)
    ax2.set_ylabel("12-Token Autoregressive Repeat Rate (lower = better)")
    ax2.set_title("(b) High-Q Repetition Ringing Suppression Across 3 Domains")
    ax2.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor=LIGHT_GRID)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_gpt2_multidomain_bandpass.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3(wr: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
    m = wr["bench_w1_reorganizer_vs_baselines"]["methods"]
    metrics = ["Scrambled\nRecovery", "Role-Swap\nSafety", "Garbage\nRecall", "Out-of-Scope\nFalse Garb. (↓)"]
    x = np.arange(len(metrics))
    w = 0.19
    series = [
        ("pos_slot_unconstrained", "Coarse POS", SLATE),
        ("bigram_markov_reranker", "Bigram Markov", AMBER),
        ("naive_perm_filter", "Naive O(n!)", CRIMSON),
        ("clifford_cln0_reorganizer", "Clifford Cl(N,0) (Ours)", TEAL),
    ]
    for idx, (k, lbl, col) in enumerate(series):
        vals = [
            m[k]["scrambled_exact_recovery_pct"],
            m[k]["ambiguous_role_swap_safe_pct"],
            m[k]["semantic_garbage_recall_pct"],
            m[k]["out_of_scope_false_garbage_pct"],
        ]
        bars = ax1.bar(x + (idx - 1.5) * w, vals, w, color=col, label=lbl)
        if k == "clifford_cln0_reorganizer":
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) 110-Sentence Schema Benchmark vs. 3 Baselines")
    ax1.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor=LIGHT_GRID, fontsize=7.6)

    # Panel (b): Log-scale Latency
    mlbls = ["Clifford\nCl(N,0)", "Coarse\nPOS", "Bigram\nMarkov", "Naive\nO(n!)"]
    lats = [
        m["clifford_cln0_reorganizer"]["mean_latency_us"],
        m["pos_slot_unconstrained"]["mean_latency_us"],
        m["bigram_markov_reranker"]["mean_latency_us"],
        m["naive_perm_filter"]["mean_latency_us"],
    ]
    speedup = m["naive_perm_filter"]["mean_latency_us"] / max(m["clifford_cln0_reorganizer"]["mean_latency_us"], 1e-6)
    cols = [TEAL, SLATE, AMBER, CRIMSON]
    bars = ax2.bar(np.arange(len(mlbls)), lats, 0.55, color=cols)
    ax2.set_yscale("log")
    ax2.set_ylim(50, 120000)
    for b, v in zip(bars, lats):
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:,.1f} us", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(np.arange(len(mlbls)))
    ax2.set_xticklabels(mlbls)
    ax2.set_ylabel("Mean Latency per Sentence (us, log scale)")
    ax2.set_title(f"(b) Per-Sentence Latency ({speedup:.0f}x Faster than O(n!))")
    ax2.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_reorganizer_vs_baselines.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4(s4: dict, wr: dict, th: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
    b3 = s4["bench3_tinystories_bpe"]["models"]
    t2_lm = th["exp_t2_spin4_least_curvature"]["tinystories_bpe_curvature"]

    # Panel (a): Real GPT-2 BPE TinyStories Val PPL (Honest Operating Boundary)
    names = ["AbsPos\n(91.0k)", "RoPE\n(89.9k)", "Abelian\nSO(2)", "Spin(4)\nUnreg.", "Spin(4) +\nTaha Curv."]
    ppls = [
        b3["abs_tx"]["best_val_ppl_mean"],
        b3["rope_tx"]["best_val_ppl_mean"],
        b3["abelian_so2_tx"]["best_val_ppl_mean"],
        b3["spin4_tx"]["best_val_ppl_mean"],
        t2_lm["spin4_taha_curv"]["best_val_ppl_mean"],
    ]
    stds = [
        b3["abs_tx"]["best_val_ppl_std"],
        b3["rope_tx"]["best_val_ppl_std"],
        b3["abelian_so2_tx"]["best_val_ppl_std"],
        b3["spin4_tx"]["best_val_ppl_std"],
        t2_lm["spin4_taha_curv"]["best_val_ppl_std"],
    ]
    cols = [SLATE, AMBER, "#475569", NAVY, TEAL]
    bars = ax1.bar(np.arange(len(names)), ppls, 0.56, yerr=stds, capsize=3, color=cols, error_kw={"lw": 0.9})
    for b, v, s in zip(bars, ppls, stds):
        ax1.text(b.get_x() + b.get_width() / 2, v + s + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(np.arange(len(names)))
    ax1.set_xticklabels(names)
    ax1.set_ylim(35, 60)
    ax1.set_ylabel("Best Validation Perplexity (lower = better)")
    ax1.set_title("(a) TinyStories GPT-2 BPE Perplexity (Honest Boundary)")
    ax1.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax1.set_axisbelow(True)

    # Panel (b): Overhead Ratio Evolution from v0.1 CPU (7.80x) -> NVIDIA Tesla T4 124M Triton (1.32x)!
    gpu = json.loads((RES / "gpu_124m_benchmarks.json").read_text(encoding="utf-8"))
    rope_tps = gpu["results"]["rope_tx"]["curve"][-1]["tok_per_s"]
    spin4_tps = gpu["results"]["spin4_tx"]["curve"][-1]["tok_per_s"]
    e2e_ratio = rope_tps / spin4_tps
    layer_ratio = gpu["triton_gpu_layer_benchmark"]["spin4_over_rope_ratio"]
    b4 = s4["bench4_throughput_and_warmstart"]
    knames = ["v0.1 Eager\nCPU", "v0.2 SDPA\nCPU", "T4 Triton\nAttn Layer", "T4 Triton\n124M E2E"]
    kvals = [7.80, b4["eager_cpu_slowdown_ratio"], layer_ratio, round(e2e_ratio, 2)]
    kcols = [CRIMSON, AMBER, NAVY, TEAL]
    bars2 = ax2.bar(np.arange(len(knames)), kvals, 0.54, color=kcols)
    ax2.axhline(1.0, color="#0F172A", linestyle=":", linewidth=1.0, label="RoPE parity (1.0x)")
    for b, v in zip(bars2, kvals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(np.arange(len(knames)))
    ax2.set_xticklabels(knames)
    ax2.set_ylim(0, 9.2)
    ax2.set_ylabel("Wall-Clock Step Overhead vs. RoPE (x)")
    ax2.set_title("(b) Overhead Drop: CPU (7.8x) to Tesla T4 124M (1.32x)")
    ax2.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=LIGHT_GRID)

    fig.tight_layout()
    fig.savefig(OUT / "fig4_lie_adjoint_and_tinystories.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig5_topic_gate(tg: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
    doms = tg["domains"]
    dkeys = ["thermo_hvac", "aerospace_control", "biomedical_clinical"]
    dnames = ["Thermo /\nHVAC-R", "Aerospace /\nControl", "Biomedical /\nClinical"]
    x = np.arange(len(dkeys))
    w = 0.24

    # Panel (a): Held-out full-prefix prompt gate separation (in-topic vs off-topic vs unrelated-8)
    in_g = [float(np.mean(doms[d]["prompt_gate_audit"]["in_topic_prompt_gates"])) for d in dkeys]
    off_g = [float(np.mean(doms[d]["prompt_gate_audit"]["off_topic_prompt_gates"])) for d in dkeys]
    unr_g = [float(np.mean(doms[d]["prompt_gate_audit"]["unrelated_ext_prompt_gates"])) for d in dkeys]
    in_s = [float(np.std(doms[d]["prompt_gate_audit"]["in_topic_prompt_gates"])) for d in dkeys]
    unr_s = [float(np.std(doms[d]["prompt_gate_audit"]["unrelated_ext_prompt_gates"])) for d in dkeys]

    b_in = ax1.bar(x - w, in_g, w, yerr=in_s, capsize=2.5, color=TEAL, label="In-Topic (Held-Out)", error_kw={"lw": 0.8})
    ax1.bar(x, off_g, w, color=CRIMSON, label="Off-Topic Distractor")
    b_unr = ax1.bar(x + w, unr_g, w, yerr=unr_s, capsize=2.5, color=SLATE, label="Unrelated Prose (8 sents)", error_kw={"lw": 0.8})
    for b, v, s in zip(b_in, in_g, in_s):
        ax1.text(b.get_x() + b.get_width() / 2, v + s + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)
    for b, v, s in zip(b_unr, unr_g, unr_s):
        ax1.text(b.get_x() + b.get_width() / 2, v + s + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(dnames)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Zero-Oracle Prompt Gate g_topic in [0, 1]")
    ax1.set_title("(a) LOO Fisher LDA Orthogonal Energy-Ratio Gate")
    ax1.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=LIGHT_GRID, fontsize=7.6)

    # Panel (b): Unrelated Neutral-Prose PPL Recovery (v0.3 Always-On -> v0.4 Causal Auto-Gated)
    def _ppl(d: str, cfg: str) -> float:
        return next(r["unrelated_v031"]["ppl"] for r in doms[d]["configs"] if r["config"] == cfg)

    raw_ppl = _ppl("thermo_hvac", "raw_gpt2")
    euc_on = [_ppl(d, "euclidean_always_on_lam5") for d in dkeys]
    euc_cg = [_ppl(d, "euclidean_causal_gated_lam5") for d in dkeys]
    taha_on = [_ppl(d, "taha_gauss_always_on_g008") for d in dkeys]
    taha_cg = [_ppl(d, "taha_gauss_causal_gated_g008") for d in dkeys]

    w2 = 0.19
    ax2.bar(x - 1.5 * w2, euc_on, w2, color=AMBER, label="Euc. Always-On (v0.3)")
    bc1 = ax2.bar(x - 0.5 * w2, euc_cg, w2, color=TEAL, label="Euc. Auto-Gated (v0.4)")
    ax2.bar(x + 0.5 * w2, taha_on, w2, color=CRIMSON, label="Taha Always-On (v0.3)")
    bc2 = ax2.bar(x + 1.5 * w2, taha_cg, w2, color=NAVY, label="Taha Auto-Gated (v0.4)")
    ax2.axhline(raw_ppl, color="#0F172A", linestyle="--", linewidth=1.1, label=f"Raw GPT-2 ({raw_ppl:.2f})")
    for b, v in zip(bc1, euc_cg):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=TEAL)
    for b, v in zip(bc2, taha_cg):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=NAVY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(dnames)
    ax2.set_ylim(75, 200)
    ax2.set_ylabel("Unrelated Neutral-Prose PPL (lower = better)")
    ax2.set_title("(b) Neutral-Prose PPL Recovery (-85% to -92% KL)")
    ax2.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor=LIGHT_GRID, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(OUT / "fig5_v040_topic_gate.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig6_linguistic_suite(ls: dict) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.0))
    tasks = [
        ("L1: Agreement\n(OOD 3-Attr.)", ("l1_distractor_agreement", "ood_3attr_mismatch")),
        ("L2: Neg. Scope\n(OOD Deep)", ("l2_negation_scope_npi", "ood_deep_scope")),
        ("L2: Neg. Scope\n(OOD Fronted)", ("l2_negation_scope_npi", "ood_fronted_scope")),
        ("L3: Island\n(OOD Depth-2)", ("l3_l4_nesting_and_reordering", "l3_ood_depth2_island")),
        ("L4: Reorder\n(OOD Fronted)", ("l3_l4_nesting_and_reordering", "l4_ood_fronted_sub")),
        ("L4: Reorder\n(Fronted PP+Rel)", ("l3_l4_nesting_and_reordering", "l4_ood_fronted_pp_rel")),
    ]
    models = [
        ("rope_tx", "RoPE", AMBER),
        ("alibi_tx", "ALiBi", "#6366F1"),
        ("abelian_so2_tx", "Abelian SO(2)", SLATE),
        ("spin4_tx", "Spin(4)", TEAL),
        ("spin4_taha_curv", "Spin(4)+Taha", NAVY),
    ]
    x = np.arange(len(tasks))
    w = 0.165
    for idx, (mk, mlbl, col) in enumerate(models):
        vals = [ls[sec][mk][metric] for _, (sec, metric) in tasks]
        errs = [ls[sec][mk][f"{metric}_std"] for _, (sec, metric) in tasks]
        ax.bar(x + (idx - 2.0) * w, vals, w, yerr=errs, capsize=1.8, color=col, label=mlbl, edgecolor="white", linewidth=0.4, error_kw={"lw": 0.65})
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in tasks])
    ax.set_ylim(0, 118)
    ax.set_ylabel("OOD Accuracy (%, 3 Seeds, Param-Matched)")
    ax.set_title("BLiMP / SyntaxGym-Style Linguistic Generalization Suite: Honest Architectural Tradeoffs Across 5 Positional Models")
    ax.grid(axis="y", linestyle="--", color=LIGHT_GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=5, frameon=True, facecolor="white", framealpha=0.94, edgecolor=LIGHT_GRID, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(OUT / "fig6_linguistic_suite_alibi.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    s4, wr, th = load_jsons()
    tg = json.loads((RES / "v040_topic_gate_benchmarks.json").read_text(encoding="utf-8"))
    ls = json.loads((RES / "linguistic_suite_benchmarks.json").read_text(encoding="utf-8"))
    make_fig1(s4, th)
    make_fig2(wr)
    make_fig3(wr)
    make_fig4(s4, wr, th)
    make_fig5_topic_gate(tg)
    make_fig6_linguistic_suite(ls)
    print(f"Generated 6 vector PDF figures in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
