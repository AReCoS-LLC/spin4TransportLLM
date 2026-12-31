# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for v0.9.1 All-6 Zero-Carrier Surjective Exp-Spin(4) harness & math invariants."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_v091_all6_zerocarrier_exp_spin4 import (
    All6ZeroCarrierConfig,
    All6ZeroCarrierLM,
    _pytorch_fp64_exp_ref,
    build_v091_optimizer,
    evaluate_v091_decision,
    run_v091_smoke_test,
)
from spin4_transport import (
    fused_spin4_transport_gqa_recompute,
    fused_spin4_transport_qk_recompute,
)


def test_v091_exact_parameter_parity():
    cfg = All6ZeroCarrierConfig()
    mdl = All6ZeroCarrierLM(cfg)
    p = mdl.param_count()
    assert p == 29_936_904
    rope_p = 29_937_024
    path_p = 29_940_504
    assert abs(p - rope_p) / rope_p * 100.0 < 0.02
    assert p <= path_p


def test_v091_zero_carrier_step0_equals_exact_nope_fp64():
    """At step 0 (W_up = 0) with zero_carrier_structural=True and 6/6 Spin(4) heads,
    All6ZeroCarrierLM must match a pure NoPE Transformer identically in FP64 (< 1e-12)."""
    torch.manual_seed(7)
    cfg = All6ZeroCarrierConfig(vocab_size=128, d_model=48, n_layers=2, n_heads=6, d_ff=72, n_spin4_heads=6, bivector_rank=8)
    mdl = All6ZeroCarrierLM(cfg).double().eval()
    ids = torch.randint(0, 128, (2, 24))
    with torch.no_grad():
        y_s4 = mdl(ids)
        # Manual exact NoPE forward using identical weights
        x = mdl.tok_emb(ids)
        for blk in mdl.blocks:
            h = blk.ln1(x)
            B, T, D = h.shape
            qkv = blk.attn.qkv(h).reshape(B, T, 3, cfg.n_heads, D // cfg.n_heads).permute(2, 0, 3, 1, 4)
            out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
            x = x + blk.attn.out_proj(out.transpose(1, 2).reshape(B, T, D))
            x = x + blk.ff(blk.ln2(x))
        y_nope = F.linear(mdl.ln_f(x), mdl.tok_emb.weight)
    err = float((y_s4 - y_nope).abs().max().item())
    assert err < 1e-12, f"Expected exact FP64 step-0 NoPE parity, got {err}"


def test_exp_recompute_mha_and_gqa_exact_fp64_parity():
    """Verify Spin4RecomputeTransportFunction & Spin4GQARecomputeTransportFunction (map_type='exp')
    match explicit FP64 autograd forward & backward to machine precision (< 1e-12)."""
    torch.manual_seed(11)
    B, hs, n_blk, T = 2, 2, 3, 16
    gen = torch.randn(B, hs, n_blk, T, 6, dtype=torch.float64) * 1.2
    gen[:, :, 0, :3, :] *= 1e-5
    gen[:, :, 1, :3, 0] = math.pi / 2.0
    k4 = torch.randn(B, hs, n_blk, T, 4, dtype=torch.float64)

    # MHA
    q4 = torch.randn(B, hs, n_blk, T, 4, dtype=torch.float64)
    dq, dk = torch.randn_like(q4), torch.randn_like(k4)
    g1, q1, k1 = gen.clone().requires_grad_(True), q4.clone().requires_grad_(True), k4.clone().requires_grad_(True)
    g2, q2, k2 = gen.clone().requires_grad_(True), q4.clone().requires_grad_(True), k4.clone().requires_grad_(True)
    qr1, kr1 = _pytorch_fp64_exp_ref(g1, q1, k1, gqa=False)
    ((qr1 * dq).sum() + (kr1 * dk).sum()).backward()
    qr2, kr2 = fused_spin4_transport_qk_recompute(g2, q2, k2, map_type="exp")
    ((qr2 * dq).sum() + (kr2 * dk).sum()).backward()
    assert float((qr1 - qr2).detach().abs().max()) < 1e-12
    assert float((kr1 - kr2).detach().abs().max()) < 1e-12
    assert float((g1.grad - g2.grad).abs().max()) < 1e-12
    assert float((q1.grad - q2.grad).abs().max()) < 1e-12
    assert float((k1.grad - k2.grad).abs().max()) < 1e-12

    # GQA (G=3)
    q4_g = torch.randn(B, hs, 3, n_blk, T, 4, dtype=torch.float64)
    dq_g = torch.randn_like(q4_g)
    g3, q3, k3 = gen.clone().requires_grad_(True), q4_g.clone().requires_grad_(True), k4.clone().requires_grad_(True)
    g4, q4t, k4t = gen.clone().requires_grad_(True), q4_g.clone().requires_grad_(True), k4.clone().requires_grad_(True)
    qr3, kr3 = _pytorch_fp64_exp_ref(g3, q3, k3, gqa=True)
    ((qr3 * dq_g).sum() + (kr3 * dk).sum()).backward()
    qr4, kr4 = fused_spin4_transport_gqa_recompute(g4, q4t, k4t, map_type="exp")
    ((qr4 * dq_g).sum() + (kr4 * dk).sum()).backward()
    assert float((qr3 - qr4).detach().abs().max()) < 1e-12
    assert float((kr3 - kr4).detach().abs().max()) < 1e-12
    assert float((g3.grad - g4.grad).abs().max()) < 1e-12
    assert float((q3.grad - q4t.grad).abs().max()) < 1e-12
    assert float((k3.grad - k4t.grad).abs().max()) < 1e-12


def test_v091_biv_lr_scale_preserved_under_schedule():
    cfg = All6ZeroCarrierConfig(vocab_size=64, d_model=48, n_layers=2, n_heads=6, d_ff=72, n_spin4_heads=6, bivector_rank=8)
    mdl = All6ZeroCarrierLM(cfg)
    opt = build_v091_optimizer(mdl, lr_backbone=2.5e-3, biv_lr_scale=0.25, weight_decay=0.1)
    scales = sorted({round(pg["lr_scale"], 6) for pg in opt.param_groups})
    assert scales == [0.25, 1.0]
    # Simulate cosine update
    for base_lr in (1e-4, 2.5e-3, 2.5e-4):
        for pg in opt.param_groups:
            pg["lr"] = base_lr * pg["lr_scale"]
        lrs = sorted({round(pg["lr"], 9) for pg in opt.param_groups})
        assert lrs == [round(base_lr * 0.25, 9), round(base_lr, 9)]


def test_v091_decision_table_all_four_outcomes():
    rope_ce = [1.475] * 8
    path_ce = [1.476] * 8
    rope_4x = [15.0 + 0.2 * i for i in range(8)]
    hyb_4x = [33.5 + 0.2 * i for i in range(8)]
    path_4x = [66.0 + 0.1 * i for i in range(8)]

    # 1. BEAT_PATH
    r_beat = evaluate_v091_decision(
        all6_ce_seeds=[1.476] * 8,
        rope_ce_seeds=rope_ce,
        path_ce_seeds=path_ce,
        all6_struct4x_seeds=[71.0 + 0.1 * i for i in range(8)],
        rope_struct4x_seeds=rope_4x,
        hybrid_struct4x_seeds=hyb_4x,
        path_struct4x_seeds=path_4x,
    )
    assert r_beat["decision"] == "BEAT_PATH"

    # 2. TIE_PATH
    r_tie = evaluate_v091_decision(
        all6_ce_seeds=[1.477] * 8,
        rope_ce_seeds=rope_ce,
        path_ce_seeds=path_ce,
        all6_struct4x_seeds=[65.2 + 0.1 * i for i in range(8)],
        rope_struct4x_seeds=rope_4x,
        hybrid_struct4x_seeds=hyb_4x,
        path_struct4x_seeds=path_4x,
    )
    assert r_tie["decision"] == "TIE_PATH"

    # 3. CLOSED_GAP_SUB_PATH
    r_sub = evaluate_v091_decision(
        all6_ce_seeds=[1.477] * 8,
        rope_ce_seeds=rope_ce,
        path_ce_seeds=path_ce,
        all6_struct4x_seeds=[55.0 + 0.2 * i for i in range(8)],
        rope_struct4x_seeds=rope_4x,
        hybrid_struct4x_seeds=hyb_4x,
        path_struct4x_seeds=path_4x,
    )
    assert r_sub["decision"] == "CLOSED_GAP_SUB_PATH"

    # 4. STOP
    r_stop = evaluate_v091_decision(
        all6_ce_seeds=[1.520] * 8,
        rope_ce_seeds=rope_ce,
        path_ce_seeds=path_ce,
        all6_struct4x_seeds=[32.0 + 0.2 * i for i in range(8)],
        rope_struct4x_seeds=rope_4x,
        hybrid_struct4x_seeds=hyb_4x,
        path_struct4x_seeds=path_4x,
    )
    assert r_stop["decision"] == "STOP"


def test_v091_smoke_end_to_end():
    out = run_v091_smoke_test(steps=6, t_train=64)
    assert out["full_scale_params"] == 29_936_904
    assert out["loss_decreased"] is True
    assert out["probe_4x_delim_d3_n"] >= 10
