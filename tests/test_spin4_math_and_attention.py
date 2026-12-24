# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests verifying Spin(4) Clifford algebra invariants, RoPE inclusion, and gradients."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport import (
    Spin4FrameTransportAttention,
    Spin4TransformerBlock,
    apply_rope_so2,
    cayley_unit_quaternion,
    quat_mul,
    quat_parallel_prefix,
    spin4_apply,
    spin4_compose,
    spin4_to_so4_matrix,
)


class TestSpin4MathAndAttention(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_exact_so4_isometry_and_determinant(self) -> None:
        u_l = torch.randn(16, 3, dtype=torch.float64)
        u_r = torch.randn(16, 3, dtype=torch.float64)
        q_l = cayley_unit_quaternion(u_l)
        q_r = cayley_unit_quaternion(u_r)
        R = spin4_to_so4_matrix(q_l, q_r)
        eye = torch.eye(4, dtype=torch.float64).expand_as(R)
        self.assertLess((R.transpose(-1, -2) @ R - eye).abs().max().item(), 1e-13)
        self.assertLess((torch.linalg.det(R) - 1.0).abs().max().item(), 1e-13)

        v1 = torch.randn(16, 4, dtype=torch.float64)
        v2 = torch.randn(16, 4, dtype=torch.float64)
        rv1 = spin4_apply(q_l, q_r, v1)
        rv2 = spin4_apply(q_l, q_r, v2)
        self.assertLess((rv1.norm(dim=-1) - v1.norm(dim=-1)).abs().max().item(), 1e-13)
        self.assertLess(((rv1 * rv2).sum(dim=-1) - (v1 * v2).sum(dim=-1)).abs().max().item(), 1e-13)

    def test_exact_clause_open_close_cancellation(self) -> None:
        u_l = torch.randn(8, 3, dtype=torch.float64)
        u_r = torch.randn(8, 3, dtype=torch.float64)
        v = torch.randn(8, 4, dtype=torch.float64)
        q_l_open = cayley_unit_quaternion(u_l)
        q_r_open = cayley_unit_quaternion(u_r)
        q_l_close = cayley_unit_quaternion(-u_l)
        q_r_close = cayley_unit_quaternion(-u_r)
        cl_l, cl_r = spin4_compose(q_l_open, q_r_open, q_l_close, q_r_close)
        v_back = spin4_apply(cl_l, cl_r, v)
        self.assertLess((v_back - v).abs().max().item(), 1e-13)

    def test_strict_non_commutativity(self) -> None:
        q_l1 = cayley_unit_quaternion(torch.tensor([[0.6, 0.4, -0.2]], dtype=torch.float64))
        q_r1 = cayley_unit_quaternion(torch.tensor([[0.1, -0.5, 0.3]], dtype=torch.float64))
        q_l2 = cayley_unit_quaternion(torch.tensor([[-0.3, 0.7, 0.5]], dtype=torch.float64))
        q_r2 = cayley_unit_quaternion(torch.tensor([[0.4, 0.2, -0.6]], dtype=torch.float64))
        R12 = spin4_to_so4_matrix(*spin4_compose(q_l1, q_r1, q_l2, q_r2))
        R21 = spin4_to_so4_matrix(*spin4_compose(q_l2, q_r2, q_l1, q_r1))
        self.assertGreater((R12 - R21).norm().item(), 0.5)

    def test_parallel_prefix_matches_sequential(self) -> None:
        q = cayley_unit_quaternion(torch.randn(3, 2, 13, 3, dtype=torch.float64))
        U_par = quat_parallel_prefix(q, dim=-2)
        cur = q[..., 0, :]
        seq = [cur]
        for t in range(1, 13):
            cur = quat_mul(cur, q[..., t, :])
            seq.append(cur)
        U_seq = torch.stack(seq, dim=-2)
        self.assertLess((U_par - U_seq).abs().max().item(), 1e-12)

    def test_step0_exact_rope_equivalence(self) -> None:
        attn = Spin4FrameTransportAttention(d_model=48, n_heads=3, causal=True, dtype=torch.float64)
        x = torch.randn(2, 16, 48, dtype=torch.float64)
        qkv = attn.qkv(x).reshape(2, 16, 3, 3, 16).permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]
        q_rope, k_rope = apply_rope_so2(q, k)
        scores_rope = torch.matmul(q_rope, k_rope.transpose(-1, -2))

        _, _, U_l, U_r = attn.compute_transport_frames(x)
        q4 = q.reshape(2, 3, 16, 4, 4).permute(0, 1, 3, 2, 4)
        k4 = k.reshape(2, 3, 16, 4, 4).permute(0, 1, 3, 2, 4)
        q_s4 = spin4_apply(U_l, U_r, q4).permute(0, 1, 3, 2, 4).reshape(2, 3, 16, 16)
        k_s4 = spin4_apply(U_l, U_r, k4).permute(0, 1, 3, 2, 4).reshape(2, 3, 16, 16)
        scores_s4 = torch.matmul(q_s4, k_s4.transpose(-1, -2))

        self.assertLess((scores_s4 - scores_rope).abs().max().item(), 1e-11)

    def test_causality_and_gradient_flow(self) -> None:
        blk = Spin4TransformerBlock(d_model=32, n_heads=2, d_ff=64, causal=True)
        x = torch.randn(2, 10, 32, requires_grad=True)
        y1 = blk(x)
        # Perturbing the last token must not affect earlier causal positions
        x2 = x.detach().clone()
        x2[:, -1, :] += 5.0
        y2 = blk(x2)
        self.assertLess((y1[:, :-1, :] - y2[:, :-1, :]).abs().max().item(), 1e-6)

        # First-step gradient into biv_up MUST be non-zero (no zero-gradient saddle stall on biv_up!)
        loss = y1.pow(2).mean()
        loss.backward()
        self.assertGreater(blk.attn.biv_up.weight.grad.abs().max().item(), 1e-6)
        for name, p in blk.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing gradient for {name}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}")

    def test_abelian_ablation_is_strictly_commutative_and_param_matched(self) -> None:
        m_ab = Spin4FrameTransportAttention(d_model=32, n_heads=2, causal=True, bivector_rank=8, abelian_only=True)
        m_s4 = Spin4FrameTransportAttention(d_model=32, n_heads=2, causal=True, bivector_rank=8, abelian_only=False)
        self.assertEqual(
            sum(p.numel() for p in m_ab.parameters()),
            sum(p.numel() for p in m_s4.parameters()),
        )
        # Perturb biv_up to non-zero random weights: Abelian must stay strictly commutative (0.0), Spin(4) non-zero!
        with torch.no_grad():
            m_ab.biv_up.weight.normal_(0.0, 0.5)
            m_s4.biv_up.weight.copy_(m_ab.biv_up.weight)
            m_s4.biv_down.weight.copy_(m_ab.biv_down.weight)
        x = torch.randn(2, 10, 32)
        _, d_ab = m_ab(x, return_diagnostics=True)
        _, d_s4 = m_s4(x, return_diagnostics=True)
        self.assertLess(d_ab["mean_adjacent_noncommutativity"].item(), 1e-6)
        self.assertGreater(d_s4["mean_adjacent_noncommutativity"].item(), 0.05)

    def test_rope_warm_start_exact_equivalence(self) -> None:
        d_model, n_heads, T = 48, 3, 12
        qkv_w = torch.randn(3 * d_model, d_model, dtype=torch.float64) * 0.1
        out_w = torch.randn(d_model, d_model, dtype=torch.float64) * 0.1
        x = torch.randn(2, T, d_model, dtype=torch.float64)

        # Reference RoPE forward
        qkv = (x @ qkv_w.T).reshape(2, T, 3, n_heads, d_model // n_heads).permute(2, 0, 3, 1, 4)
        qr, kr = apply_rope_so2(qkv[0], qkv[1])
        ref_out = torch.nn.functional.scaled_dot_product_attention(qr, kr, qkv[2], is_causal=True)
        ref_y = ref_out.transpose(1, 2).reshape(2, T, d_model) @ out_w.T

        # Warm-started Spin(4) forward at step 0
        s4_attn = Spin4FrameTransportAttention.from_rope_weights(qkv_w, out_w, n_heads=n_heads, causal=True)
        s4_y = s4_attn(x)
        self.assertLess((s4_y - ref_y).abs().max().item(), 1e-11)


if __name__ == "__main__":
    unittest.main()
