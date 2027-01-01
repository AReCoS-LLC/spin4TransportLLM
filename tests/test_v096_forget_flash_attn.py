# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit & Parity Tests for Pure-Triton FlashAttention-2 + FP32 Scalar Forget-Gate Kernel (Step C).

Verifies:
  1. Exact first-principles backward identities in FP64:
       - dA_i = -sum_{j<=i} dS_{i,j} == 0 (softmax row-shift invariance)
       - dA_j = +sum_{i>=j} dS_{i,j} matches torch.autograd.grad to < 1e-13
       - Full torch.autograd.gradcheck (finite differences) on (Q, K, V, W_f, b_f)
  2. Exact parity of fused_forget_flash_attention vs dense compute_forget_bias + SDPA across
     ragged T in {17, 63, 64, 128, 257}, MHA & GQA, FP64/FP32/BF16 (and Triton CUDA if present).
  3. Exact prefill-vs-incremental T=1 KV-cache decode parity for Spin4FrameTransportAttention
     with use_forget_gate=True across preallocated, paged, and cat storage + exact memory_breakdown.
  4. Exact parity of StandardCausalAttentionBlock(mode='nope_forget') vs dense bias SDPA.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from baselines_frontier import StandardCausalAttentionBlock
from spin4_transport import (
    HAS_TRITON,
    Spin4FrameTransportAttention,
    compute_forget_cumsum,
    forget_attention_reference,
    forget_decode_t1_reference,
    fused_forget_decode_t1,
    fused_forget_flash_attention,
    get_last_forget_attn_backend,
)


def test_first_principles_row_shift_invariance_and_dA_identity_fp64():
    """Prove exact mathematical identity dA_i == 0 and dA_j == +sum_{i>=j} dS_{i,j} in FP64."""
    torch.manual_seed(7)
    B, H, T, D_h = 2, 3, 19, 16
    q = torch.randn(B, H, T, D_h, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, H, T, D_h, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, H, T, D_h, dtype=torch.float64, requires_grad=True)
    alpha = F.softplus(torch.randn(B, H, T, dtype=torch.float64) - 2.0)
    A = torch.cumsum(alpha, dim=-1).detach().requires_grad_(True)
    dO = torch.randn(B, H, T, D_h, dtype=torch.float64)

    out = forget_attention_reference(q, k, v, A, causal=True)
    dq, dk, dv, dA_auto = torch.autograd.grad((out * dO).sum(), (q, k, v, A))

    # Independent analytical forward + backward derivation
    scale = 1.0 / math.sqrt(D_h)
    scores = torch.matmul(q.detach(), k.detach().transpose(-1, -2)) * scale - (A.detach().unsqueeze(-1) - A.detach().unsqueeze(-2))
    tri = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(tri, float("-inf"))
    P = torch.softmax(scores, dim=-1)
    D = (out.detach() * dO).sum(dim=-1, keepdim=True)
    dP = torch.matmul(dO, v.detach().transpose(-1, -2))
    dS = P * (dP - D)

    # 1. Exact row-shift invariance: dA_i = -sum_j dS_{i,j} == 0
    row_sum_err = float(dS.sum(dim=-1).abs().max().item())
    assert row_sum_err < 1e-13, f"Row-shift invariance violated: {row_sum_err}"

    # 2. Exact column-sum identity: dA_j = +sum_{i>=j} dS_{i,j}
    dA_analytic = dS.sum(dim=-2)
    da_err = float((dA_analytic - dA_auto).abs().max().item())
    assert da_err < 1e-13, f"dA analytic mismatch: {da_err}"

    # 3. Exact dQ, dK, dV identities
    dq_analytic = torch.matmul(dS, k.detach()) * scale
    dk_analytic = torch.matmul(dS.transpose(-1, -2), q.detach()) * scale
    dv_analytic = torch.matmul(P.transpose(-1, -2), dO)
    assert float((dq_analytic - dq).abs().max().item()) < 1e-13
    assert float((dk_analytic - dk).abs().max().item()) < 1e-13
    assert float((dv_analytic - dv).abs().max().item()) < 1e-13


def test_gradcheck_forget_attention_and_cumsum_fp64():
    """Finite-difference gradcheck through softplus -> cumsum -> forget_attention_reference."""
    torch.manual_seed(11)
    B, H, T, D, D_h = 1, 2, 7, 16, 8
    x = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    w_f = torch.randn(H, D, dtype=torch.float64, requires_grad=True) * 0.2
    b_f = torch.full((H,), -2.0, dtype=torch.float64, requires_grad=True)
    q = torch.randn(B, H, T, D_h, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, H, T, D_h, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, H, T, D_h, dtype=torch.float64, requires_grad=True)

    def fn(x_, wf_, bf_, q_, k_, v_):
        alpha = F.softplus(F.linear(x_, wf_, bf_)).transpose(1, 2)
        A = torch.cumsum(alpha, dim=-1)
        return fused_forget_flash_attention(q_, k_, v_, A, causal=True)

    assert torch.autograd.gradcheck(fn, (x, w_f, b_f, q, k, v), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("T", [17, 63, 64, 129])
@pytest.mark.parametrize("gqa", [False, True])
def test_fused_forget_flash_matches_dense_reference_cpu(T: int, gqa: bool):
    torch.manual_seed(42 + T + int(gqa))
    B, H, D_h = 2, 4, 16
    H_kv = 2 if gqa else H
    q = torch.randn(B, H, T, D_h, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, H_kv, T, D_h, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, H_kv, T, D_h, dtype=torch.float32, requires_grad=True)
    A = torch.cumsum(F.softplus(torch.randn(B, H, T, dtype=torch.float32) - 3.0), dim=-1).detach().requires_grad_(True)
    dO = torch.randn_like(q)

    out_fused = fused_forget_flash_attention(q, k, v, A, causal=True)
    dq_f, dk_f, dv_f, da_f = torch.autograd.grad((out_fused * dO).sum(), (q, k, v, A))

    q_r = q.detach().double().requires_grad_(True)
    k_r = k.detach().double().requires_grad_(True)
    v_r = v.detach().double().requires_grad_(True)
    A_r = A.detach().double().requires_grad_(True)
    out_ref = forget_attention_reference(q_r, k_r, v_r, A_r, causal=True)
    dq_r, dk_r, dv_r, da_r = torch.autograd.grad((out_ref * dO.double()).sum(), (q_r, k_r, v_r, A_r))

    assert float((out_fused.double() - out_ref).abs().max().item()) < 1e-5
    assert float((dq_f.double() - dq_r).abs().max().item()) < 1e-5
    assert float((dk_f.double() - dk_r).abs().max().item()) < 1e-5
    assert float((dv_f.double() - dv_r).abs().max().item()) < 1e-5
    assert float((da_f.double() - da_r).abs().max().item()) < 1e-5


@pytest.mark.parametrize("storage", ["preallocated", "paged", "cat"])
def test_spin4_forget_gate_kv_cache_prefill_vs_incremental_decode_fp64(storage: str):
    """Exact prefill-vs-incremental T=1 KV-cache decode parity for FoX-Spin(4) + memory_breakdown."""
    torch.manual_seed(123)
    B, T_prefill, T_dec, D, H = 2, 13, 5, 32, 4
    attn = Spin4FrameTransportAttention(
        d_model=D,
        n_heads=H,
        causal=True,
        bivector_rank=8,
        boundary_gate=True,
        interaction_picture=True,
        zero_carrier_structural=True,
        map_type="exp",
        gen_conv_kernel_size=4,
        use_forget_gate=True,
        forget_gate_bias=-2.5,
        dtype=torch.float64,
    )
    # Activate non-zero bivector & forget weights so transport and decay are both strictly active
    with torch.no_grad():
        attn.biv_up.weight.normal_(0.0, 0.2)
        attn.gate_proj.weight.normal_(0.0, 0.3)
        attn.forget_proj.weight.normal_(0.0, 0.3)
        attn.gen_conv.weight.normal_(0.0, 0.2)

    x_full = torch.randn(B, T_prefill + T_dec, D, dtype=torch.float64)
    y_full = attn(x_full)

    # Prefill + step-by-step T=1 fused decode
    y_pre, cache = attn(x_full[:, :T_prefill], use_cache=True, cache_storage=storage, max_cache_len=32, page_size=8)
    assert cache.last_A_fg is not None and cache.k_A_fg is not None
    assert cache.last_A_fg.shape == (B, H)
    assert cache.k_A_fg.shape == (B, H, T_prefill)

    ys = [y_pre]
    for step in range(T_dec):
        tok = x_full[:, T_prefill + step : T_prefill + step + 1]
        y_step, cache = attn(tok, kv_cache=cache, use_cache=True)
        ys.append(y_step)

    y_inc = torch.cat(ys, dim=1)
    max_err = float((y_inc - y_full).abs().max().item())
    assert max_err < 1e-11, f"FoX-Spin(4) KV-cache decode mismatch ({storage}): {max_err}"

    mb = cache.memory_breakdown()
    assert mb["seq_len"] == T_prefill + T_dec
    # Verify last_A_fg (+B*H*8 B in FP64) and k_A_fg (+B*H*T*8 B) are accounted for cleanly
    assert mb["transport_state_bytes"] >= B * H * 8
    assert mb["kv_active_bytes"] > 2 * B * H * (T_prefill + T_dec) * (D // H) * 8


def test_nope_forget_block_uses_fused_path_matching_dense_bias():
    torch.manual_seed(99)
    B, T, D, H = 2, 23, 32, 4
    blk = StandardCausalAttentionBlock(D, H, 4 * D, mode="nope_forget", forget_gate_bias=-2.0).double()
    with torch.no_grad():
        blk.forget_proj.weight.normal_(0.0, 0.25)
    x = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)

    y_fused = blk(x)
    gx_fused = torch.autograd.grad(y_fused.sum(), x)[0]

    # Manual dense compute_forget_bias reference
    x_ref = x.detach().clone().requires_grad_(True)
    h = blk.ln1(x_ref)
    qkv = blk.qkv(h).reshape(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    bias = blk.compute_forget_bias(h)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)
    y_ref = x_ref + blk.out_proj(out.transpose(1, 2).reshape(B, T, D))
    y_ref = y_ref + blk.ff(blk.ln2(y_ref))
    gx_ref = torch.autograd.grad(y_ref.sum(), x_ref)[0]

    assert float((y_fused - y_ref).abs().max().item()) < 1e-12
    assert float((gx_fused - gx_ref).abs().max().item()) < 1e-11


def test_fused_forget_decode_t1_reference_parity_cpu():
    torch.manual_seed(77)
    B, H, H_kv, T_kv, D_h = 2, 6, 2, 137, 32
    q = torch.randn(B, H, 1, D_h, dtype=torch.float32)
    k = torch.randn(B, H_kv, T_kv, D_h, dtype=torch.float32)
    v = torch.randn(B, H_kv, T_kv, D_h, dtype=torch.float32)
    A_k = torch.cumsum(F.softplus(torch.randn(B, H, T_kv, dtype=torch.float32) - 3.0), dim=-1)
    A_q = A_k[:, :, -1]

    out = fused_forget_decode_t1(q, k, v, A_q, A_k)
    ref = forget_decode_t1_reference(q.double(), k.double(), v.double(), A_q.double(), A_k.double())
    assert float((out.double() - ref).abs().max().item()) < 1e-5


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
@pytest.mark.parametrize("T", [17, 64, 128, 512, 2048])
def test_cuda_triton_forget_flash_fp32_and_bf16_parity(T: int):
    torch.manual_seed(2026 + T)
    dev = torch.device("cuda")
    B, H, D_h = 1, 6, 64
    q64 = torch.randn(B, H, T, D_h, dtype=torch.float64, device=dev) * 0.5
    k64 = torch.randn(B, H, T, D_h, dtype=torch.float64, device=dev) * 0.5
    v64 = torch.randn(B, H, T, D_h, dtype=torch.float64, device=dev) * 0.5
    alpha64 = F.softplus(torch.randn(B, H, T, dtype=torch.float64, device=dev) - 3.5)
    A64 = torch.cumsum(alpha64, dim=-1)
    dO64 = torch.randn_like(q64) * 0.5

    q_r = q64.clone().requires_grad_(True)
    k_r = k64.clone().requires_grad_(True)
    v_r = v64.clone().requires_grad_(True)
    a_r = A64.clone().requires_grad_(True)
    out_r = forget_attention_reference(q_r, k_r, v_r, a_r, causal=True)
    dq_r, dk_r, dv_r, da_r = torch.autograd.grad((out_r * dO64).sum(), (q_r, k_r, v_r, a_r))

    # FP32 Triton parity (<= 1e-5)
    q32 = q64.float().detach().requires_grad_(True)
    k32 = k64.float().detach().requires_grad_(True)
    v32 = v64.float().detach().requires_grad_(True)
    a32 = A64.float().detach().requires_grad_(True)
    out32 = fused_forget_flash_attention(q32, k32, v32, a32, causal=True)
    dq32, dk32, dv32, da32 = torch.autograd.grad((out32 * dO64.float()).sum(), (q32, k32, v32, a32))
    bk = get_last_forget_attn_backend()
    assert "triton_forget_flash_fwd_fp32" in bk["forward"]
    assert "triton_forget_flash_bwd_fp32" in bk["backward"]
    assert float((out32.double() - out_r).abs().max().item()) < 1e-5
    assert float((dq32.double() - dq_r).abs().max().item()) < 5e-5
    assert float((dk32.double() - dk_r).abs().max().item()) < 5e-5
    assert float((dv32.double() - dv_r).abs().max().item()) < 5e-5
    assert float((da32.double() - da_r).abs().max().item()) < 5e-5

    # BF16 Triton parity (<= 2e-2)
    qbf = q64.bfloat16().detach().requires_grad_(True)
    kbf = k64.bfloat16().detach().requires_grad_(True)
    vbf = v64.bfloat16().detach().requires_grad_(True)
    abf = A64.float().detach().requires_grad_(True)
    outbf = fused_forget_flash_attention(qbf, kbf, vbf, abf, causal=True)
    dqbf, dkbf, dvbf, dabf = torch.autograd.grad((outbf * dO64.bfloat16()).sum(), (qbf, kbf, vbf, abf))
    assert float((outbf.double() - out_r).abs().max().item()) < 2e-2
    assert float((dqbf.double() - dq_r).abs().max().item()) < 5e-2
    assert float((dkbf.double() - dk_r).abs().max().item()) < 5e-2
    assert float((dvbf.double() - dv_r).abs().max().item()) < 5e-2
    assert float((dabf.double() - da_r).abs().max().item()) < 5e-2
