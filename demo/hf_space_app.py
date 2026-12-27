#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
# Patent Pending: U.S. Provisional Application No. 64/235,057 (Filed Dec. 26, 2026)
"""Interactive Gradio App (HuggingFace Spaces Ready) for Spin4TransportLLM v0.7.0.

Runs cleanly on CPU (zero GPU required) with three live interactive engineering tabs:
  1. Non-Solvable A_5 in SO(4): Double-Cover Hemisphere Obstruction vs. Surjective Exp-Spin(4)
  2. Zero-Forgetting Isolated Plant Bank (Spin4SubdomainTree) vs. LoRA & Convex Matrix Blending
  3. Multi-Timescale Delay (d <= 128) & Discrete Smith Predictor Bode Stability Lab

Launch locally:
    pip install -r demo/requirements.txt
    python demo/hf_space_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from spin4_transport import (
    cayley_unit_quaternion,
    exp_unit_quaternion,
    multiscale_realistic_delay_audit,
    smith_predictor_delay_audit,
    spin4_to_so4_matrix,
    verify_obltr_margins,
)

# Okabe-Ito palette
INK = "#14212A"
OI_BLUE = "#0072B2"
OI_GREEN = "#009E73"
OI_ORANGE = "#D55E00"
OI_PURPLE = "#993D70"
FAULT_RED = "#DC2626"
CTRL_DEEP = "#1F4E9E"


def _load_json_if_present(name: str):
    p = ROOT / "benchmarks" / "results" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_a5_demo(theta_l: float, theta_r: float) -> Tuple[plt.Figure, str]:
    """Compare Single-Hemisphere Cayley vs. Surjective SU(2) Exponential Map + live A_5 curve."""
    w_l = torch.tensor([theta_l, 0.0, 0.0], dtype=torch.float64)
    w_r = torch.tensor([0.0, theta_r, 0.0], dtype=torch.float64)
    qL_exp, qR_exp = exp_unit_quaternion(w_l), exp_unit_quaternion(w_r)
    qL_cay, qR_cay = cayley_unit_quaternion(w_l), cayley_unit_quaternion(w_r)

    R_exp = spin4_to_so4_matrix(qL_exp, qR_exp)
    orth_err = float(torch.linalg.norm(R_exp.T @ R_exp - torch.eye(4, dtype=torch.float64)).item())
    det_val = float(torch.linalg.det(R_exp).item())
    sign_prod = float(qL_exp[0].item() * qR_exp[0].item())

    a5 = _load_json_if_present("v070_phase2_a5_exp_spin4_benchmarks.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    # Left: Real 3-seed A_5 frontier separation
    if a5 is not None:
        ev = a5["results"]
        Ls = [12, 24, 48, 96]
        x = np.arange(len(Ls))
        for lbl, k, col, ls, mk in (
            ("RoPE (11.1k p)", "rope_tx", "#64748B", ":", "x"),
            ("Diag-SSM, Mamba-style (10.8k p)", "diag_ssm_mamba_analog", OI_PURPLE, ":", "v"),
            ("Abelian SO(2) (10.4k p)", "abelian_so2_exp", OI_BLUE, "-.", "^"),
            ("Blocked Cayley Spin(4)", "spin4_cayley_hemisphere", OI_ORANGE, "--", "D"),
            ("Surjective Exp-Spin(4) (10.4k p)", "spin4_exp_surjective", OI_GREEN, "-", "s"),
        ):
            ys = [ev[k][f"L{L}_final_mean"] for L in Ls]
            ax1.plot(x, ys, color=col, ls=ls, marker=mk, lw=2.3 if k == "spin4_exp_surjective" else 1.4, label=lbl)
        ax1.axhline(20.0, color="#94A3B8", ls=":", lw=1.0)
        ax1.set_xticks(x)
        ax1.set_xticklabels(["L=12 (ID)", "L=24 (2x)", "L=48 (4x)", "L=96 (8x)"])
        ax1.set_ylim(0, 118)
        ax1.set_ylabel("Final-State A5 Accuracy (%)")
        ax1.set_title("3-Seed Online Non-Solvable A5 in SO(4)")
        ax1.grid(True, ls=":", alpha=0.6)
        ax1.legend(fontsize=7.5, loc="upper right")

    # Right: Scalar hemisphere sign q_{L,0} * q_{R,0} across angle sweep
    ang = np.linspace(0.0, np.pi, 180)
    ax2.plot(ang, np.cos(ang), color=OI_GREEN, lw=2.2, label="Surjective Exp q_0 = cos(theta) [hits -1..+1]")
    ax2.plot(ang, 1.0 / np.sqrt(1.0 + ang**2), color=OI_ORANGE, ls="--", lw=2.0, label="Cayley q_0 = 1/sqrt(1+u^2) [stuck > 0!]")
    ax2.axhline(0.0, color=FAULT_RED, ls=":", lw=1.3, label="Equator q_0 = 0 (180° Involutions)")
    ax2.scatter([theta_l], [float(qL_exp[0])], color=CTRL_DEEP, s=70, zorder=5, label=f"Selected theta_L={theta_l:.2f}")
    ax2.set_xlabel("Lie-Algebra Rotation Angle (rad)")
    ax2.set_ylabel("Scalar Component q_0")
    ax2.set_title("Why Single-Hemisphere Cayley Misses Half of SO(4)")
    ax2.set_ylim(-1.15, 1.15)
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(fontsize=7.2, loc="lower left")
    plt.tight_layout()

    regime = (
        "**OPPOSITE HEMISPHERE / EQUATOR (`q_L0 * q_R0 <= 0`) — UNREACHABLE by single-hemisphere Cayley!**"
        if sign_prod <= 0.0
        else "Positive-hemisphere sector (`q_L0 * q_R0 > 0`)"
    )
    summary = (
        f"### Live FP64 Spin(4) Check\n"
        f"- **Surjective `Exp-Spin(4)`:** `q_L0 = {qL_exp[0]:+.4f}`, `q_R0 = {qR_exp[0]:+.4f}`, `q_L0 * q_R0 = {sign_prod:+.4f}`\n"
        f"- **Exact `SO(4)` Isometry:** `||R^T R - I||_F = {orth_err:.2e}`, `det(R) = {det_val:+.12f}`\n"
        f"- **Blocked Cayley (`q_0 > 0` always):** `q_L0 = {qL_cay[0]:+.4f}`, `q_R0 = {qR_cay[0]:+.4f}`\n"
        f"- **Topological Status:** {regime}"
    )
    return fig, summary


def run_forgetting_demo(alpha_blend: float) -> Tuple[plt.Figure, str]:
    """Show Hurwitz non-convexity under matrix blending + live NVIDIA L4 Qwen2.5-0.5B Part 4B Tree."""
    A1 = np.array([[-1.0, 10.0], [0.0, -1.0]])
    A2 = np.array([[-1.0, 0.0], [10.0, -1.0]])
    A_bar = alpha_blend * A1 + (1.0 - alpha_blend) * A2
    eig_bar = np.linalg.eigvals(A_bar)
    max_re = float(np.max(eig_bar.real))

    alphas = np.linspace(0.0, 1.0, 101)
    max_res = [float(np.max(np.linalg.eigvals(a * A1 + (1.0 - a) * A2).real)) for a in alphas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    ax1.plot(alphas, max_res, color=FAULT_RED, lw=2.2, label="Max Re(lambda) of alpha*A1 + (1-alpha)*A2")
    ax1.axhline(0.0, color=INK, ls="--", lw=1.2, label="Hurwitz Stability Boundary (Re = 0)")
    ax1.scatter([alpha_blend], [max_re], color=CTRL_DEEP, s=85, zorder=5)
    ax1.fill_between(alphas, 0.0, np.maximum(max_res, 0.0), color=FAULT_RED, alpha=0.14, label="UNSTABLE Blending Zone!")
    ax1.set_xlabel("Convex Blend Weight alpha")
    ax1.set_ylabel("Max Real Eigenvalue Re(lambda)")
    ax1.set_title("Why Blending Two Stable Plants Destroys Stability")
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(fontsize=7.3, loc="lower center")

    p4b_json = _load_json_if_present("gpu_v070_phase2_qwen_tree_and_longctx.json")
    if p4b_json is not None:
        p4b = p4b_json["part4b_qwen25_multidomain_tree"]
        cats = ["Zero-Shot", "Seq. LoRA", "Naive Blend", "Pooled LoRA", "Isolated Tree"]
        means = [
            p4b["zero_shot_qwen25"]["mean_acc"],
            p4b["sequential_qv_lora_r6"]["final_mean_acc"],
            p4b["naive_blend_spin4_leaves"]["final_mean_acc"],
            p4b["pooled_qv_lora_r18"]["final_mean_acc"],
            p4b["isolated_spin4_tree_zero_oracle"]["routed_mean_acc"],
        ]
        pub = [
            p4b["zero_shot_qwen25"]["per_domain"]["biomed/pubmedqa"],
            p4b["sequential_qv_lora_r6"]["final_per_domain"]["biomed/pubmedqa"],
            p4b["naive_blend_spin4_leaves"]["final_per_domain"]["biomed/pubmedqa"],
            p4b["pooled_qv_lora_r18"]["final_per_domain"]["biomed/pubmedqa"],
            p4b["isolated_spin4_tree_zero_oracle"]["routed_per_domain"]["biomed/pubmedqa"],
        ]
        x = np.arange(len(cats))
        w = 0.36
        ax2.bar(x - w / 2, means, width=w, color=CTRL_DEEP, label="3-Domain Mean (%)")
        ax2.bar(x + w / 2, pub, width=w, color=OI_GREEN, label="PubMedQA (%)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(cats, fontsize=8.0)
        ax2.set_ylim(0, 78)
        ax2.set_ylabel("Held-Out Accuracy (%)")
        ax2.set_title("NVIDIA L4 Qwen2.5-0.5B: 0.00% Forgetting Tree")
        ax2.grid(True, axis="y", ls=":", alpha=0.6)
        ax2.legend(fontsize=7.8)
    plt.tight_layout()

    status = "**EXPONENTIALLY UNSTABLE!**" if max_re >= 0.0 else "Strictly Hurwitz Stable (`Re < 0`)"
    summary = (
        f"### Hurwitz Non-Convexity Proof & Qwen2.5-0.5B Plant Isolation\n"
        f"- **Plant 1 (`A_1`, e.g., Fighter) eigenvalues:** `[-1.0, -1.0]` (Hurwitz stable)\n"
        f"- **Plant 2 (`A_2`, e.g., Airliner) eigenvalues:** `[-1.0, -1.0]` (Hurwitz stable)\n"
        f"- **Convex Blend `alpha={alpha_blend:.2f}` max Re(lambda):** **`{max_re:+.3f}`** — {status}\n"
        f"- **NVIDIA L4 `Qwen2.5-0.5B` Part 4B:** `Spin4SubdomainTree` achieves **`100%` router domain & neutral WT2 fallback**, a **`51.7%` three-domain mean** (Pooled LoRA `55.0%` is best, Seq. LoRA `45.0%`; one seed), **no forgetting by construction**, and **stock `20.09` WT2 PPL** (vs. Seq. LoRA `23.31`)."
    )
    return fig, summary


def run_delay_lab(q_ltr: float, max_scale: float) -> Tuple[plt.Figure, str]:
    """Compute exact 2x2 CARE/FARE margins + multi-scale discrete delay Schur stability (d=0..128)."""
    m = verify_obltr_margins(q1=0.16, q2=0.20, r_cost=1.0, zeta=0.60, w1=0.10, w2=0.10, v_noise=2.0, q_ltr=q_ltr)
    scales = (1.0, max(2.0, max_scale ** 0.33), max(4.0, max_scale ** 0.67), max_scale)
    ms = multiscale_realistic_delay_audit(delay_scales=scales, delay_steps=(0, 1, 2, 4, 8, 16, 32, 64, 128))
    sm = smith_predictor_delay_audit(nominal_delays=(0, 4, 8, 16, 32), mismatch_deltas=(-1, 0, 1))

    d_grid = [0, 1, 2, 4, 8, 16, 32, 64, 128]
    x = np.arange(len(d_grid))
    h0 = [r["discrete_schur_radius"] for r in ms["heads"][0]["per_delay"]]
    h3 = [r["discrete_schur_radius"] for r in ms["heads"][-1]["per_delay"]]
    sm_map = {r["nominal_delay_tokens"]: r["smith_nominal_schur_radius"] for r in sm["per_delay"]}
    sm_x = [i for i, d in enumerate(d_grid) if d in sm_map]

    fig, ax = plt.subplots(1, 1, figsize=(8.2, 3.9), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    ax.plot(x, h0, color=OI_ORANGE, ls="-.", marker="o", lw=1.8, label="Single-Scale S=1 (destabilizes for large d)")
    ax.plot(x, h3, color=OI_GREEN, ls="-", marker="s", lw=2.3, label=f"Multi-Scale Slow Head S={max_scale:.0f} (invariant PM)")
    ax.plot(sm_x, [sm_map[d_grid[i]] for i in sm_x], color=OI_BLUE, ls=":", marker="D", lw=2.0, label="Discrete Smith Predictor (finite-spectrum)")
    ax.axhline(1.0, color=FAULT_RED, ls="--", lw=1.3, label="Discrete Schur Boundary (rho = 1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in d_grid])
    ax.set_ylim(0.35, 1.22)
    ax.set_xlabel("Physical Token Loop Delay d")
    ax.set_ylabel("Closed-Loop Spectral Radius rho(A_aug)")
    ax.set_title("Exact Discrete z^(-d) Delay Stability Across d = 0..128 Tokens")
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(fontsize=8.0, loc="lower right")
    plt.tight_layout()

    summary = (
        f"### Exact $2\\times 2$ CARE/FARE & Multi-Scale Delay Audit\n"
        f"- **CARE / FARE Residuals:** `{m['care_rel_residual']:.2e}` / `{m['fare_rel_residual']:.2e}`\n"
        f"- **Full-State LQR PM:** `{m['lqr_phase_margin_deg']:.2f}°` · **OBLTR PM:** `{m['obltr_phase_margin_deg']:.2f}°` · **Baseline DM_0:** `{m['obltr_delay_margin_tokens']:.2f}` tok\n"
        f"- **Slowest Head (`S={max_scale:.0f}`) Delay Margin:** **`{ms['heads'][-1]['continuous_delay_margin_tokens']:.1f}` tokens** · `rho(128) = {h3[-1]:.5f}`\n"
        f"- **Discrete Smith Predictor Nominal Radius (`d_nom = 0..32`):** **`{sm['expected_finite_spectrum_radius']:.4f} < 1.0`**"
    )
    return fig, summary


def build_demo():
    import gradio as gr

    with gr.Blocks(title="Spin(4) Transport LLM v0.7.0 — Control-Theoretic Geometric Attention") as demo:
        gr.Markdown(
            "# Spin(4) Transport LLM (`v0.7.0`) — Interactive Physics & Control Lab\n"
            "**Ahmed Hussein · AReCoS LLC** · *Patent Pending: U.S. Provisional Application No. 64/235,057 (Filed Dec. 26, 2026)*  \n"
            "Explore exact paired unit-quaternion `Spin(4) -> SO(4)` geometry, zero-forgetting `Spin4SubdomainTree` isolation, and multi-scale `LQR–OBLTR` delay stability live on CPU."
        )
        with gr.Tabs():
            with gr.Tab("1. Non-Solvable A5 & Surjective Exp-Spin(4)"):
                with gr.Row():
                    sl_l = gr.Slider(0.0, float(np.pi), value=2.45, step=0.05, label="Left SU(2) Angle theta_L (rad)")
                    sl_r = gr.Slider(0.0, float(np.pi), value=0.65, step=0.05, label="Right SU(2) Angle theta_R (rad)")
                p1 = gr.Plot()
                m1 = gr.Markdown()
                for s in (sl_l, sl_r):
                    s.change(run_a5_demo, [sl_l, sl_r], [p1, m1])
                demo.load(run_a5_demo, [sl_l, sl_r], [p1, m1])

            with gr.Tab("2. Zero-Forgetting Isolated Plant Bank vs. Blending"):
                sl_a = gr.Slider(0.0, 1.0, value=0.5, step=0.02, label="Convex Matrix Blend Weight alpha (0.5 = 50/50 Fighter + Airliner)")
                p2 = gr.Plot()
                m2 = gr.Markdown()
                sl_a.change(run_forgetting_demo, [sl_a], [p2, m2])
                demo.load(run_forgetting_demo, [sl_a], [p2, m2])

            with gr.Tab("3. Multi-Scale Delay (d <= 128) & Smith Predictor"):
                with gr.Row():
                    sl_q = gr.Slider(0.25, 100.0, value=1.5, step=0.25, label="Doyle-Stein Loop Recovery q_LTR")
                    sl_s = gr.Slider(1.0, 60.0, value=40.0, step=1.0, label="Slowest Head Delay Scale S_max")
                p3 = gr.Plot()
                m3 = gr.Markdown()
                for s in (sl_q, sl_s):
                    s.change(run_delay_lab, [sl_q, sl_s], [p3, m3])
                demo.load(run_delay_lab, [sl_q, sl_s], [p3, m3])
    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()
