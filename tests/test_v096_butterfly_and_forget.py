# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for v0.9.6 Butterfly-64 SO(4) cross-block mixing and FP32 scalar forget gate."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_v093_item1_baselines import Item1BaselineLM, item1_locked_configs
from bench_v094_so4_pin4_and_s5 import V094Spin4LM, v094_locked_configs
from spin4_transport import Spin4FrameTransportAttention, build_zero_wd_param_groups
from spin4_transport.attention import _butterfly_cross_block_permute
from spin4_transport.triton_kernel import fused_spin4_transport_qk


def test_butterfly64_exact_isometry_identity_and_non_block_diagonal_coupling_fp64() -> None:
    """Verify M_t = U_t^{(2)} P U_t^{(1)} in SO(64):
      1. Exact isometry ||M_t q_t||_2 == ||q_t||_2 (< 1e-12 FP64).
      2. Exact s = t identity (M_t q_t)^T (M_t k_t) == q_t^T k_t (< 1e-12 FP64).
      3. Strict non-block-diagonal 64x64 relative matrix M_t^T M_s (off-4x4-block norm > 0.1).
      4. Clean finite gradients with zero NaNs through both butterfly stages.
    """
    torch.manual_seed(2096)
    d_model, n_heads = 64, 1  # single head with head_dim = 64 -> 16 blocks of 4D
    T = 8
    attn = Spin4FrameTransportAttention(
        d_model=d_model,
        n_heads=n_heads,
        bivector_rank=16,
        max_bivector_delta=math.pi,
        gen_conv_kernel_size=4,
        boundary_gate=True,
        boundary_gate_bias=0.0,
        map_type="exp",
        interaction_picture=True,
        zero_carrier_structural=True,
        recompute_backward=False,
        butterfly_stages=2,
        dtype=torch.float64,
    )
    # Give non-zero Stage 1 & Stage 2 generators so coupling is strictly nontrivial
    with torch.no_grad():
        torch.nn.init.normal_(attn.biv_up.weight, mean=0.0, std=0.4)
        assert attn.biv_up_s2 is not None
        torch.nn.init.normal_(attn.biv_up_s2.weight, mean=0.0, std=0.4)

    x = torch.randn(1, T, d_model, dtype=torch.float64, requires_grad=True)
    gen1 = attn._compute_generators(x)
    gen2 = attn._compute_stage2_generators(x)

    # Probe exact 64x64 orthogonal matrix M_t by applying Butterfly-64 to I_64 columns (batch B=64)
    eye64 = torch.eye(64, dtype=torch.float64).reshape(64, 1, 16, 1, 4).expand(64, 1, 16, T, 4).contiguous()
    g1_b = gen1.expand(64, 1, 16, T, 6).contiguous()
    g2_b = gen2.expand(64, 1, 16, T, 6).contiguous()
    v1, _, _, _ = fused_spin4_transport_qk(g1_b, eye64, eye64, map_type="exp")
    v1_p = _butterfly_cross_block_permute(v1)
    v2, _, _, _ = fused_spin4_transport_qk(g2_b, v1_p, v1_p, map_type="exp")
    # M[t] has columns M_t e_j -> shape (T, 64, 64)
    M_cols = v2.permute(3, 0, 1, 2, 4).reshape(T, 64, 64).transpose(1, 2)  # (T, 64, 64)

    # 1. Exact isometry M_t^T M_t == I_64 and ||M_t q_t|| == ||q_t||
    I64 = torch.eye(64, dtype=torch.float64)
    for t in range(T):
        orth_err = float((M_cols[t].T @ M_cols[t] - I64).abs().max().item())
        assert orth_err < 1e-12, f"Butterfly-64 orthogonality error {orth_err}"
        det_val = float(torch.linalg.det(M_cols[t]).item())
        assert abs(det_val - 1.0) < 1e-11, f"Expected det=+1 in SO(64), got {det_val}"

    # 2. Exact s = t inner-product identity (M_t q_t)^T (M_t k_t) == q_t^T k_t
    q_vec = torch.randn(T, 64, dtype=torch.float64)
    k_vec = torch.randn(T, 64, dtype=torch.float64)
    for t in range(T):
        mq = (M_cols[t] @ q_vec[t]).detach()
        mk = (M_cols[t] @ k_vec[t]).detach()
        assert abs(float((torch.linalg.vector_norm(mq) - torch.linalg.vector_norm(q_vec[t])).item())) < 1e-12
        assert abs(float((torch.dot(mq, mk) - torch.dot(q_vec[t], k_vec[t])).item())) < 1e-12

    # 3. Strict non-block-diagonal 64x64 relative coupling M_t^T M_s
    rel = M_cols[T - 1].T @ M_cols[1]  # (64, 64)
    block_mask = torch.zeros((64, 64), dtype=torch.bool)
    for b in range(16):
        block_mask[4 * b : 4 * (b + 1), 4 * b : 4 * (b + 1)] = True
    off_block_norm = float(torch.linalg.norm(rel[~block_mask]).item())
    assert off_block_norm > 0.5, f"Expected strong non-block-diagonal 64x64 mixing, got off_block_norm={off_block_norm}"

    # 4. Forward + backward pass through full Spin4FrameTransportAttention: zero NaNs, nonzero Stage-2 grads
    y = attn(x)
    assert torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert attn.biv_up_s2.weight.grad is not None
    assert torch.isfinite(attn.biv_up_s2.weight.grad).all()
    assert float(attn.biv_up_s2.weight.grad.abs().max().item()) > 0.0


def test_forget_gate_causality_signs_and_fp32_precision_at_2048() -> None:
    """Verify scalar forget gate:
      1. Exact causality (perturbing x[:, t+1:] causes 0.0 change in y[:, :t+1] and bias[:, :, :t+1, :t+1]).
      2. Exact b_{t,t} == 0.0 and b_{t,s} <= 0.0 for s <= t, -inf for s > t.
      3. Exact FP32 no-quantization precision at T = 2048 under BF16 input (avoiding BF16 cumsum drift).
    """
    torch.manual_seed(2097)
    d_model, n_heads = 32, 2
    attn = Spin4FrameTransportAttention(
        d_model=d_model,
        n_heads=n_heads,
        bivector_rank=8,
        max_bivector_delta=math.pi,
        gen_conv_kernel_size=4,
        boundary_gate=True,
        map_type="exp",
        interaction_picture=True,
        zero_carrier_structural=True,
        use_forget_gate=True,
        forget_gate_bias=-4.0,
    )
    with torch.no_grad():
        torch.nn.init.normal_(attn.biv_up.weight, mean=0.0, std=0.2)
        assert attn.forget_proj is not None
        torch.nn.init.normal_(attn.forget_proj.weight, mean=0.0, std=0.1)

    # 1 & 2: Exact causality + b_{t,t} == 0.0 + b_{t,s} <= 0.0
    T = 16
    x1 = torch.randn(1, T, d_model, dtype=torch.float32)
    x2 = x1.clone()
    x2[:, 9:, :] = torch.randn_like(x2[:, 9:, :])

    b1 = attn.compute_forget_bias(x1)
    b2 = attn.compute_forget_bias(x2)
    assert float((b1[:, :, :9, :9] - b2[:, :, :9, :9]).nan_to_num(0.0).abs().max().item()) == 0.0
    diag = torch.diagonal(b1, dim1=-2, dim2=-1)
    assert float(diag.abs().max().item()) == 0.0
    tril_mask = torch.tril(torch.ones((T, T), dtype=torch.bool))
    triu_mask = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
    assert bool((b1[:, :, tril_mask] <= 0.0).all().item())
    assert bool(torch.isinf(b1[:, :, triu_mask]).all().item() and (b1[:, :, triu_mask] < 0).all().item())

    y1 = attn(x1)
    y2 = attn(x2)
    assert float((y1[:, :9, :] - y2[:, :9, :]).abs().max().item()) < 1e-6

    # 3: Exact FP32 precision at T = 2048 even when x is BF16!
    x_long_bf16 = torch.randn(1, 2048, d_model, dtype=torch.bfloat16)
    bias_fp32 = attn.compute_forget_bias(x_long_bf16)
    assert bias_fp32.dtype == torch.float32
    # Exact FP64 reference on exact same BF16 input values
    with torch.no_grad():
        w64 = attn.forget_proj.weight.double()
        b64 = attn.forget_proj.bias.double()
        alpha64 = torch.nn.functional.softplus(torch.nn.functional.linear(x_long_bf16.double(), w64, b64))
        A64 = torch.cumsum(alpha64.transpose(1, 2), dim=-1)
        ref64 = -(A64.unsqueeze(-1) - A64.unsqueeze(-2))
        ref64 = ref64.masked_fill(torch.triu(torch.ones((2048, 2048), dtype=torch.bool), diagonal=1), float("-inf"))
    tril_2048 = torch.tril(torch.ones((2048, 2048), dtype=torch.bool))
    max_fp32_err = float((bias_fp32[:, :, tril_2048].double() - ref64[:, :, tril_2048]).abs().max().item())
    assert max_fp32_err < 1e-4, f"FP32 forget bias drifted at T=2048: {max_fp32_err}"


def test_v096_configs_param_parity_and_step() -> None:
    """Verify v096_butterfly64_so4 and v096_so4_forget_gate match RoPE 29,937,024 within 0.01%."""
    cfgs = v094_locked_configs()
    rope_ref = 29_937_024
    for name in ("v096_butterfly64_so4", "v096_so4_forget_gate"):
        assert name in cfgs
        m = V094Spin4LM(cfgs[name])
        pc = m.param_count()
        rel = abs(pc - rope_ref) / float(rope_ref)
        assert rel < 0.0001, f"{name} param_count={pc} differs from RoPE {rope_ref} by {rel*100:.4f}%"
        ids = torch.randint(0, 100, (1, 16))
        logits = m(ids)
        assert logits.shape == (1, 16, cfgs[name].vocab_size)
        assert torch.isfinite(logits).all()


def test_v096_nope_forget_fox_control_param_parity_causality_and_zero_wd() -> None:
    """Verify pure-FoX control (`nope_forget`, ZERO Spin(4)):
      1. Exact parameter parity within 0.001% of RoPE 29,937,024 (`29,937,042`).
      2. Preserves step-0 forget_proj init (weight == 0, bias == -4.0) after _init_gpt2_weights.
      3. Receives exact weight_decay == 0.0 in build_zero_wd_param_groups.
      4. Exact causality, FP32 precision at T=2048 under BF16 input, and bit-exact equivalence
         with Spin4FrameTransportAttention.compute_forget_bias!
    """
    cfgs = item1_locked_configs()
    assert "nope_forget" in cfgs
    m = Item1BaselineLM(cfgs["nope_forget"])
    pc = m.param_count()
    rope_ref = 29_937_024
    assert abs(pc - rope_ref) / float(rope_ref) < 1e-5, f"nope_forget param_count={pc} vs RoPE {rope_ref}"

    # 2. Step-0 init preserved
    blk0 = m.blocks[0]
    assert blk0.forget_proj is not None
    assert float(blk0.forget_proj.weight.abs().max().item()) == 0.0
    assert float((blk0.forget_proj.bias - (-4.0)).abs().max().item()) < 1e-7

    # 3. Zero weight decay on forget_proj weight & bias
    pgs = build_zero_wd_param_groups(m, lr=1e-3, weight_decay=0.1)
    fp_ids = {id(blk0.forget_proj.weight), id(blk0.forget_proj.bias)}
    for pg in pgs:
        for p in pg["params"]:
            if id(p) in fp_ids:
                assert pg["weight_decay"] == 0.0, "forget_proj must have weight_decay=0.0!"

    # 4. Exact numerical equivalence with Spin4FrameTransportAttention.compute_forget_bias + causality + T=2048 FP32
    torch.manual_seed(2098)
    with torch.no_grad():
        torch.nn.init.normal_(blk0.forget_proj.weight, mean=0.0, std=0.1)
    s4_attn = Spin4FrameTransportAttention(
        d_model=cfgs["nope_forget"].d_model,
        n_heads=cfgs["nope_forget"].n_heads,
        use_forget_gate=True,
        forget_gate_bias=-4.0,
    )
    with torch.no_grad():
        assert s4_attn.forget_proj is not None
        s4_attn.forget_proj.weight.copy_(blk0.forget_proj.weight)
        s4_attn.forget_proj.bias.copy_(blk0.forget_proj.bias)

    h_bf16 = torch.randn(1, 2048, cfgs["nope_forget"].d_model, dtype=torch.bfloat16)
    b_fox = blk0.compute_forget_bias(h_bf16)
    b_s4 = s4_attn.compute_forget_bias(h_bf16)
    assert b_fox.dtype == torch.float32
    tril = torch.tril(torch.ones((2048, 2048), dtype=torch.bool))
    assert float((b_fox[:, :, tril] - b_s4[:, :, tril]).abs().max().item()) == 0.0

    # Causality check on full LM
    ids1 = torch.randint(0, 100, (1, 16))
    ids2 = ids1.clone()
    ids2[:, 9:] = (ids2[:, 9:] + 7) % 100
    m.eval()
    with torch.no_grad():
        y1 = m(ids1)
        y2 = m(ids2)
    assert float((y1[:, :9, :] - y2[:, :9, :]).abs().max().item()) < 1e-5
