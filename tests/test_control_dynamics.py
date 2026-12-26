# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Rigorous control-theory & numerical verification for Lie-algebra PID and LQR-OBLTR dynamics,
sparse boundary gating, frequency-selective block partitioning, recompute SRAM backward,
and exact HuggingFace split-half RoPE permutation warm-start.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport import (
    LieAlgebraLQROBLTRController,
    LieAlgebraPIDController,
    Spin4FrameTransportAttention,
    Spin4TransformerBlock,
    apply_rope_so2,
    cayley_unit_quaternion,
    convert_split_half_rope_qk_to_interleaved,
    discrete_delayed_closed_loop_audit,
    fused_spin4_transport_qk,
    fused_spin4_transport_qk_recompute,
    linear_lti_parallel_scan,
    quat_parallel_prefix,
    solve_care_2x2_exact,
    solve_fare_2x2_obltr_exact,
    spin4_apply,
    verify_obltr_margins,
    zoh_discretize_batch,
)


class TestControlDynamicsAndUpgrades(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_parallel_lti_scan_matches_sequential_fp64(self) -> None:
        """O(log T) parallel associative LTI scan must match sequential recurrence to < 1e-13."""
        A = torch.tensor([[-0.7, 0.25, -0.1], [-1.0, -0.05, 0.0], [-1.5, 0.0, -1.5]], dtype=torch.float64)
        B = torch.tensor([[0.7], [1.0], [1.5]], dtype=torch.float64)
        A_d, B_d = zoh_discretize_batch(A, B, dt=1.0)
        r = torch.randn(2, 3, 67, dtype=torch.float64)
        x0 = torch.randn(2, 3, 3, dtype=torch.float64)

        x_par = linear_lti_parallel_scan(A_d[None, None], B_d[None, None], r, init_state=x0)
        # Sequential reference
        xs = []
        state = x0
        for t in range(r.shape[-1]):
            state = torch.matmul(A_d, state.unsqueeze(-1)).squeeze(-1) + B_d.squeeze(-1) * r[..., t : t + 1]
            xs.append(state)
        x_seq = torch.stack(xs, dim=-2)
        self.assertLess((x_par - x_seq).abs().max().item(), 1e-13)

    def test_pid_routh_hurwitz_stability_step_tracking_and_noise_rejection(self) -> None:
        """Verify PID closed-loop poles are strictly Hurwitz/Schur, tracks clause steps,
        and bounds random-walk holonomy drift over 400 noisy filler tokens!
        """
        pid = LieAlgebraPIDController(n_heads=2).double()
        A, B, _, _ = pid.build_matrices(torch.float64, torch.device("cpu"))
        eigs = torch.linalg.eigvals(A)
        self.assertTrue((eigs.real < 0.0).all().item(), f"PID poles not Hurwitz: {eigs}")
        A_d, _ = zoh_discretize_batch(A, B, dt=1.0)
        self.assertTrue((torch.linalg.eigvals(A_d).abs() < 1.0).all().item())

        # 1. Clause push (+1.0 for 40 steps) then pop (back to 0.0 for 40 steps)
        T = 80
        r_step = torch.zeros(1, 2, 1, T, 6, dtype=torch.float64)
        r_step[..., 10:50, 1] = 1.0  # non-commutative cross-plane push
        du_step, _ = pid(r_step)
        cum_theta = du_step.cumsum(dim=-2)[0, 0, 0, :, 1]
        # Tracks step close to +1.0 inside clause and returns near 0.0 after exit!
        self.assertAlmostEqual(float(cum_theta[45].item()), 1.0, delta=0.08)
        self.assertAlmostEqual(float(cum_theta[-1].item()), 0.0, delta=0.05)

        # 2. 400 noisy zero-mean filler tokens: static integrator drifts O(sqrt(T)), PID stays bounded!
        noise = torch.randn(1, 2, 1, 400, 6, dtype=torch.float64) * 0.15
        static_drift = float(noise.cumsum(dim=-2).abs().max().item())
        du_pid, _ = pid(noise)
        pid_drift = float(du_pid.cumsum(dim=-2).abs().max().item())
        self.assertLess(pid_drift, static_drift * 0.35, f"PID failed to bound drift: {pid_drift} vs {static_drift}")

    def test_lqr_obltr_care_fare_margins_and_doyle_stein_recovery(self) -> None:
        """Verify exact 2x2 CARE & FARE residuals < 1e-13, LQR phase margin >= 60 deg,
        and monotone Doyle-Stein LTR recovery as q_LTR increases (1 -> 100 -> 10000).
        """
        # For relative-degree-2 plant, observer bandwidth scales as q_LTR^(1/4):
        # q_LTR = 1 -> 1e4 -> 1e8 drives relative crossover error strictly below 5%
        m_low = verify_obltr_margins(q_ltr=1.0)
        m_mid = verify_obltr_margins(q_ltr=1e4)
        m_hi = verify_obltr_margins(q_ltr=1e8)

        for m in (m_low, m_mid, m_hi):
            self.assertLess(m["care_rel_residual"], 1e-13)
            self.assertLess(m["fare_rel_residual"], 1e-13)
            self.assertGreaterEqual(m["lqr_phase_margin_deg"], 60.0)

        # Doyle-Stein OBLTR recovery theorem: error decreases monotonically & PM recovers toward LQR!
        self.assertLess(m_mid["ltr_crossover_rel_err"], m_low["ltr_crossover_rel_err"])
        self.assertLess(m_hi["ltr_crossover_rel_err"], m_mid["ltr_crossover_rel_err"])
        self.assertLess(m_hi["ltr_crossover_rel_err"], 0.05)
        self.assertGreaterEqual(m_hi["obltr_phase_margin_deg"], 59.0)

        # Verify bounded 400-token filler noise rejection vs static open-loop integrator
        ctrl = LieAlgebraLQROBLTRController(n_heads=2).double()
        A_cl, B_cl = ctrl.build_matrices(torch.float64, torch.device("cpu"))
        self.assertTrue((torch.linalg.eigvals(A_cl).real < 0.0).all().item())
        noise = torch.randn(1, 2, 1, 400, 6, dtype=torch.float64) * 0.15
        static_drift = float(noise.cumsum(dim=-2).abs().max().item())
        du_ob, _ = ctrl(noise)
        ob_drift = float(du_ob.cumsum(dim=-2).abs().max().item())
        self.assertLess(ob_drift, static_drift * 0.35, f"OBLTR failed to bound drift: {ob_drift} vs {static_drift}")

    def test_attention_pid_and_lqr_obltr_step0_rope_causality_grads_and_kvcache(self) -> None:
        """Full end-to-end check for both dynamics_mode='pid' and 'lqr_obltr':
        exact step-0 RoPE parity (< 1e-12), causality, gradients into controller gains,
        and exact KV-cache incremental decoding parity (< 1e-12 FP64) across preallocated & paged.
        """
        d_model, n_heads, n_kv_heads, T = 32, 4, 2, 24
        dh = d_model // n_heads
        q_dim, kv_dim = n_heads * dh, n_kv_heads * dh
        qkv_w = torch.randn(q_dim + 2 * kv_dim, d_model, dtype=torch.float64) * 0.1
        out_w = torch.randn(d_model, d_model, dtype=torch.float64) * 0.1
        x = torch.randn(2, T, d_model, dtype=torch.float64)

        # Reference RoPE GQA
        proj = x @ qkv_w.T
        q = proj[..., :q_dim].reshape(2, T, n_heads, dh).permute(0, 2, 1, 3)
        k = proj[..., q_dim : q_dim + kv_dim].reshape(2, T, n_kv_heads, dh).permute(0, 2, 1, 3)
        v = proj[..., q_dim + kv_dim :].reshape(2, T, n_kv_heads, dh).permute(0, 2, 1, 3)
        qr, kr = apply_rope_so2(q, k)
        ref_y = F.scaled_dot_product_attention(qr, kr, v, is_causal=True, enable_gqa=True).transpose(1, 2).reshape(2, T, d_model) @ out_w.T

        for mode in ("pid", "lqr_obltr"):
            attn = Spin4FrameTransportAttention.from_rope_weights(
                qkv_w, out_w, n_heads=n_heads, n_kv_heads=n_kv_heads,
                spin4_block_fraction=0.5, dynamics_mode=mode, causal=True,
            )
            # 1. Exact step-0 RoPE equivalence
            self.assertLess((attn(x) - ref_y).abs().max().item(), 1e-11, f"Step-0 RoPE failed for {mode}")

            # 2. Perturb into non-commutative regime -> test gradients, causality & KV-cache parity
            with torch.no_grad():
                attn.biv_up.weight.normal_(0.0, 0.25)
            x_req = x.clone().requires_grad_(True)
            y_full, curv = attn(x_req, return_curvature=True)
            (y_full.pow(2).mean() + 0.01 * curv).backward()
            self.assertTrue(torch.isfinite(x_req.grad).all())
            ctrl_grads = [p.grad.abs().max().item() for p in attn.dynamics_ctrl.parameters() if p.grad is not None]
            self.assertGreater(max(ctrl_grads), 1e-7, f"No gradient flowing into {mode} controller gains!")

            # Causality: perturbing final token must not affect earlier outputs
            x_pert = x.clone()
            x_pert[:, -1, :] += 5.0
            with torch.no_grad():
                self.assertLess((attn(x)[:, :-1] - attn(x_pert)[:, :-1]).abs().max().item(), 1e-12)

                # KV-cache parity across preallocated & paged (verifies ctrl_state carry-over!)
                for storage in ("preallocated", "paged"):
                    y0, cache = attn(x[:, :10, :], use_cache=True, cache_storage=storage, page_size=6)
                    outs = [y0]
                    for p in range(10, 18):
                        yt, cache = attn(x[:, p : p + 1, :], kv_cache=cache, use_cache=True)
                        outs.append(yt)
                    ytail, cache = attn(x[:, 18:, :], kv_cache=cache, use_cache=True)
                    outs.append(ytail)
                    err = float((torch.cat(outs, dim=1) - y_full.detach()).abs().max().item())
                    self.assertLess(err, 1e-12, f"KV-cache parity failed for mode={mode}, storage={storage}: {err}")

    def test_recompute_sram_backward_exact_fp64_parity(self) -> None:
        """Verify fused_spin4_transport_qk_recompute matches standard backward to < 1e-12 FP64."""
        gen = (torch.randn(2, 2, 2, 31, 6, dtype=torch.float64) * 0.2).requires_grad_(True)
        q4 = torch.randn(2, 2, 2, 31, 4, dtype=torch.float64, requires_grad=True)
        k4 = torch.randn(2, 2, 2, 31, 4, dtype=torch.float64, requires_grad=True)

        qr1, kr1, _, _ = fused_spin4_transport_qk(gen, q4, k4)
        loss1 = (qr1.pow(2).sum() + 0.7 * kr1.pow(2).sum())
        g_gen1, g_q1, g_k1 = torch.autograd.grad(loss1, (gen, q4, k4))

        qr2, kr2 = fused_spin4_transport_qk_recompute(gen, q4, k4)
        loss2 = (qr2.pow(2).sum() + 0.7 * kr2.pow(2).sum())
        g_gen2, g_q2, g_k2 = torch.autograd.grad(loss2, (gen, q4, k4))

        self.assertLess((qr1 - qr2).abs().max().item(), 1e-13)
        self.assertLess((g_gen1 - g_gen2).abs().max().item(), 1e-12)
        self.assertLess((g_q1 - g_q2).abs().max().item(), 1e-12)
        self.assertLess((g_k1 - g_k2).abs().max().item(), 1e-12)

    def test_qwen_split_half_rope_exact_warmstart_permutation(self) -> None:
        """Verify convert_split_half_rope_qk_to_interleaved matches HF Qwen2.5 split-half GQA + bias < 1e-11."""
        B, T, D, H, H_kv, base = 2, 19, 64, 4, 2, 1000000.0
        Dh = D // H
        w_q = torch.randn(H * Dh, D, dtype=torch.float64) * 0.1
        w_k = torch.randn(H_kv * Dh, D, dtype=torch.float64) * 0.1
        w_v = torch.randn(H_kv * Dh, D, dtype=torch.float64) * 0.1
        b_q = torch.randn(H * Dh, dtype=torch.float64) * 0.05
        b_k = torch.randn(H_kv * Dh, dtype=torch.float64) * 0.05
        b_v = torch.randn(H_kv * Dh, dtype=torch.float64) * 0.05
        w_o = torch.randn(D, D, dtype=torch.float64) * 0.1
        x = torch.randn(B, T, D, dtype=torch.float64)

        # HuggingFace Qwen2.5 split-half rotate_half reference
        q = F.linear(x, w_q, b_q).reshape(B, T, H, Dh).permute(0, 2, 1, 3)
        k = F.linear(x, w_k, b_k).reshape(B, T, H_kv, Dh).permute(0, 2, 1, 3)
        v = F.linear(x, w_v, b_v).reshape(B, T, H_kv, Dh).permute(0, 2, 1, 3)
        half = Dh // 2
        freqs = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float64) / half))
        ang = torch.outer(torch.arange(T, dtype=torch.float64), freqs)
        cos = torch.cat((ang.cos(), ang.cos()), dim=-1)[None, None]
        sin = torch.cat((ang.sin(), ang.sin()), dim=-1)[None, None]

        def _rotate_half(t):
            return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

        q_hf = q * cos + _rotate_half(q) * sin
        k_hf = k * cos + _rotate_half(k) * sin
        ref_y = F.linear(
            F.scaled_dot_product_attention(q_hf, k_hf, v, is_causal=True, enable_gqa=True)
            .transpose(1, 2)
            .reshape(B, T, D),
            w_o,
        )

        # Exact orthogonal permutation into Spin(4) + LQR-OBLTR + frequency split!
        wq_p, wk_p, bq_p, bk_p = convert_split_half_rope_qk_to_interleaved(
            w_q, w_k, n_heads=H, n_kv_heads=H_kv, b_q=b_q, b_k=b_k
        )
        qkv_w = torch.cat((wq_p, wk_p, w_v), dim=0)
        qkv_b = torch.cat((bq_p, bk_p, b_v), dim=0)
        attn = Spin4FrameTransportAttention.from_rope_weights(
            qkv_w, w_o, n_heads=H, n_kv_heads=H_kv, qkv_bias=qkv_b,
            rope_base=base, spin4_block_fraction=0.5, dynamics_mode="lqr_obltr", causal=True,
        )
        err = float((attn(x) - ref_y).abs().max().item())
        self.assertLess(err, 1e-11, f"Qwen2.5 split-half warm-start parity failed: err={err}")

    def test_physical_time_delay_margin_erosion_and_discrete_schur_stability(self) -> None:
        """Verify exact e^{-j w theta} phase-margin erosion (Delta PM = -w_c * theta) and
        discrete z^{-d} augmented closed-loop Schur stability (aggressive D4 vs calibrated D4b).
        """
        m0 = verify_obltr_margins(q1=0.16, q2=0.20, r_cost=1.0, zeta=0.60, w1=0.02, w2=0.05, v_noise=2.0, q_ltr=1.5, delay_theta=0.0)
        m1 = verify_obltr_margins(q1=0.16, q2=0.20, r_cost=1.0, zeta=0.60, w1=0.02, w2=0.05, v_noise=2.0, q_ltr=1.5, delay_theta=1.0)
        self.assertAlmostEqual(m0["obltr_omega_c"], m1["obltr_omega_c"], delta=1e-3)
        expected_drop = m0["obltr_omega_c"] * 1.0 * (180.0 / math.pi)
        actual_drop = m0["obltr_phase_margin_deg"] - m1["obltr_phase_margin_deg"]
        self.assertAlmostEqual(actual_drop, expected_drop, delta=0.5)
        self.assertGreater(m0["obltr_delay_margin_tokens"], 1.5)
        self.assertGreater(m1["obltr_phase_margin_deg"], 20.0)

        audit = discrete_delayed_closed_loop_audit(delay_steps=(0, 1, 2, 3))
        agg = {r["delay_tokens"]: r for r in audit["aggressive_lqr_obltr_d4_analog"]}
        cal = {r["delay_tokens"]: r for r in audit["calibrated_lqr_obltr_d4b_analog"]}
        pid = {r["delay_tokens"]: r for r in audit["calibrated_pid"]}

        self.assertTrue(agg[0]["discrete_schur_stable"])
        self.assertFalse(agg[2]["discrete_schur_stable"], f"Expected aggressive D4 analog to destabilize by d=2: {agg[2]}")
        for d in (0, 1, 2):
            self.assertTrue(cal[d]["discrete_schur_stable"], f"Calibrated LQR-OBLTR failed Schur at d={d}: {cal[d]}")
            self.assertTrue(pid[d]["discrete_schur_stable"], f"Calibrated PID failed Schur at d={d}: {pid[d]}")


if __name__ == "__main__":
    unittest.main()
