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
    geometric_delay_scales,
    linear_lti_parallel_scan,
    multiscale_realistic_delay_audit,
    quat_parallel_prefix,
    smith_predictor_delay_audit,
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

    def test_multiscale_realistic_delay_bank_invariance_and_128tok_stability(self) -> None:
        """Verify dimensional scale-invariant Riccati head bank across realistic delays d=0..128 tokens:
        1. Exact loop invariance: identical PM=66.95 deg, GM=15.88 dB, exact DM_S = S * DM_0.
        2. Exact discrete Schur stability rho(d) < 1 up to d=128 tokens on the scale=40 head.
        3. Exact FP64 equivalence (< 1e-13) between dt_h = dt / S on O(1) Riccati matrices
           and dt = 1.0 on alpha-scaled Riccati gains (zero FP32 floor-swamping!).
        4. Exact forward/backward/KV-cache parity (< 1e-12 FP64) with multiscale_delay=True.
        """
        scales = (1.0, 4.0, 16.0, 40.0)
        delays = (0, 1, 4, 8, 16, 32, 64, 128)
        audit = multiscale_realistic_delay_audit(delay_scales=scales, delay_steps=delays)
        pm0 = audit["baseline_invariant_pm_deg"]
        dm0 = audit["baseline_dm_tokens"]
        self.assertGreater(pm0, 65.0)
        self.assertGreater(dm0, 3.0)

        heads = audit["heads"]
        self.assertEqual(len(heads), 4)
        for h in heads:
            S = h["delay_scale"]
            self.assertAlmostEqual(h["delay_free_phase_margin_deg"], pm0, delta=1e-3)
            self.assertAlmostEqual(h["continuous_delay_margin_tokens"], S * dm0, delta=0.05)

        # Head 3 (scale=40, DM=144.2 tok) must remain strictly Schur-stable across ALL d=0..128!
        h_slow = heads[-1]
        self.assertEqual(h_slow["max_audited_stable_delay_tokens"], 128)
        for row in h_slow["per_delay"]:
            self.assertTrue(row["discrete_schur_stable"], f"Slow head unstable at d={row['delay_tokens']}: {row}")

        # Exact mathematical identity: dt_h = dt/S on O(1) matrices == dt=1 on alpha-scaled Riccati matrices
        ctrl = LieAlgebraLQROBLTRController(n_heads=4, delay_scales=scales).double()
        r = torch.randn(1, 4, 1, 64, 6, dtype=torch.float64)
        du_dth, _, theta_dth = ctrl(r, return_theta=True)

        A0, B0 = ctrl.build_matrices(torch.float64, torch.device("cpu"))
        # Build explicitly alpha-scaled continuous matrices at dt=1.0 via exact similarity T=diag(1, alpha, 1, alpha)
        A_scaled_list, B_scaled_list = [], []
        for h_idx, S in enumerate(scales):
            alpha = 1.0 / S
            T_mat = torch.diag(torch.tensor([1.0, alpha, 1.0, alpha], dtype=torch.float64))
            T_inv = torch.diag(torch.tensor([1.0, S, 1.0, S], dtype=torch.float64))
            A_scaled_list.append(alpha * (T_mat @ A0[h_idx] @ T_inv))
            B_scaled_list.append(alpha * (T_mat @ B0[h_idx]))
        A_sc = torch.stack(A_scaled_list, dim=0)
        B_sc = torch.stack(B_scaled_list, dim=0)
        Ad_sc, Bd_sc = zoh_discretize_batch(A_sc, B_sc, dt=1.0)
        z_sc = linear_lti_parallel_scan(
            Ad_sc[None, :, None, None], Bd_sc[None, :, None, None], r.permute(0, 1, 2, 4, 3)
        )
        theta_sc = z_sc[..., 0].permute(0, 1, 2, 4, 3)
        self.assertLess((theta_dth - theta_sc).abs().max().item(), 1e-13)

        # End-to-end attention KV-cache & backward parity with multiscale_delay=True (both PID & LQR-OBLTR)
        d_model, n_heads, n_kv_heads, T = 32, 4, 4, 24
        x = torch.randn(2, T, d_model, dtype=torch.float64)
        for mode in ("pid", "lqr_obltr"):
            attn = Spin4FrameTransportAttention(
                d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads,
                spin4_block_fraction=0.5, dynamics_mode=mode,
                multiscale_delay=True, max_delay_scale=40.0, causal=True,
            ).double()
            with torch.no_grad():
                attn.biv_up.weight.normal_(0.0, 0.25)
            x_req = x.clone().requires_grad_(True)
            y_full = attn(x_req)
            y_full.pow(2).mean().backward()
            self.assertTrue(torch.isfinite(x_req.grad).all())
            with torch.no_grad():
                y0, cache = attn(x[:, :10, :], use_cache=True, cache_storage="preallocated")
                y1, cache = attn(x[:, 10:17, :], kv_cache=cache, use_cache=True)
                y2, cache = attn(x[:, 17:, :], kv_cache=cache, use_cache=True)
                err = float((torch.cat((y0, y1, y2), dim=1) - y_full.detach()).abs().max().item())
                self.assertLess(err, 1e-12, f"Multiscale KV-cache parity failed for {mode}: {err}")

        gs = geometric_delay_scales(4, min_scale=1.0, max_scale=40.0)
        self.assertAlmostEqual(gs[0], 1.0, delta=1e-5)
        self.assertAlmostEqual(gs[-1], 40.0, delta=1e-5)

    def test_smith_predictor_finite_spectrum_delay_compensation(self) -> None:
        """Verify exact discrete Smith predictor collapses all d-step delay poles to z=0
        (finite-spectrum assignment across d=0, 4, 8, 16, 32 tokens) on an aggressive plant
        whose uncompensated loop explodes for d >= 4, and reports mismatch sensitivity honestly.
        """
        audit = smith_predictor_delay_audit(
            nominal_delays=(0, 4, 8, 16, 32), mismatch_deltas=(-2, -1, 0, 1, 2)
        )
        expected_rho = audit["expected_finite_spectrum_radius"]
        self.assertLess(expected_rho, 0.80)

        rows = {r["nominal_delay_tokens"]: r for r in audit["per_delay"]}
        self.assertTrue(rows[0]["uncompensated_stable"])
        self.assertTrue(rows[0]["smith_nominal_stable"])

        for d in (4, 8, 16, 32):
            r = rows[d]
            self.assertFalse(r["uncompensated_stable"], f"Uncompensated high-BW loop should explode at d={d}: {r}")
            self.assertGreater(r["uncompensated_schur_radius"], 1.0)
            self.assertTrue(r["smith_nominal_stable"], f"Smith predictor failed finite-spectrum at d={d}: {r}")
            err_tol = 1e-10 if d <= 16 else 1e-3  # 36x36 nilpotent Jordan-0 block conditioning at d=32
            self.assertLess(r["finite_spectrum_err"], err_tol)
            self.assertAlmostEqual(r["smith_nominal_schur_radius"], expected_rho, delta=1e-3)
            # Check mismatch sensitivity dict populated for all deltas: +-1 stable, +-2 honestly destabilizes
            self.assertEqual(set(r["mismatch_sensitivity"].keys()), {"-2", "-1", "0", "1", "2"})
            self.assertTrue(r["mismatch_sensitivity"]["0"]["stable"])
            self.assertTrue(r["mismatch_sensitivity"]["-1"]["stable"])
            self.assertTrue(r["mismatch_sensitivity"]["1"]["stable"])
            self.assertFalse(r["mismatch_sensitivity"]["-2"]["stable"])
            self.assertFalse(r["mismatch_sensitivity"]["2"]["stable"])

    def test_exp_unit_quaternion_surjective_so4_a5_and_gradcheck(self) -> None:
        """Verify surjective SU(2) exponential map covers 100% of SO(4) including all
        non-solvable A_5 4-simplex elements (opposite-hemisphere CYC5 and q_0=0 involutions),
        passes FP64 gradcheck at w=0, pi/2, and pi, matches reverse-cumsum adjoint backward
        across fused/recompute/GQA kernels, and maintains exact step-0 RoPE & KV-cache parity.
        """
        from spin4_transport.spin4 import (
            exp_unit_quaternion,
            exp_unit_quaternion_vjp,
            quat_parallel_prefix,
            spin4_apply,
            spin4_to_so4_matrix,
        )
        from spin4_transport.triton_kernel import (
            fused_spin4_transport_gqa_recompute,
            fused_spin4_transport_qk,
            fused_spin4_transport_qk_recompute,
        )

        # 1. Exact 4-simplex orthonormal basis in R^5 perpendicular to (1,1,1,1,1) -> SO(4) irrep of A_5
        E = torch.zeros((4, 5), dtype=torch.float64)
        for k in range(4):
            E[k, : k + 1] = 1.0
            E[k, k + 1] = -(k + 1.0)
            E[k] /= torch.linalg.vector_norm(E[k])

        # Known exact Spin(4) factorizations for A_5 generators via Van Elfrinkhof 4x4 eigenvector formula
        def _so4_to_spin4(R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Map R in SO(4) to (q_L, q_R) via SVD of K(R) = sum_{a,b} R_{ab} (L_a R_b^T)
            # Basis of left/right unit quaternion multiplication matrices on R^4
            I4 = torch.eye(4, dtype=torch.float64)
            # Left multiplication matrices by (1, i, j, k)
            L_basis = torch.stack([
                torch.tensor([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=torch.float64),
                torch.tensor([[0,-1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,1,0]], dtype=torch.float64),
                torch.tensor([[0,0,-1,0],[0,0,0,1],[1,0,0,0],[0,-1,0,0]], dtype=torch.float64),
                torch.tensor([[0,0,0,-1],[0,0,-1,0],[0,1,0,0],[1,0,0,0]], dtype=torch.float64),
            ])
            # Right multiplication by conj(1,i,j,k) = (1,-i,-j,-k)
            R_basis = torch.stack([
                torch.tensor([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=torch.float64),
                torch.tensor([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]], dtype=torch.float64),
                torch.tensor([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]], dtype=torch.float64),
                torch.tensor([[0,0,0,1],[0,0,-1,0],[0,1,0,0],[-1,0,0,0]], dtype=torch.float64),
            ])
            M = torch.zeros((4, 4), dtype=torch.float64)
            for a in range(4):
                for b in range(4):
                    M[a, b] = 0.25 * torch.sum(R * (L_basis[a] @ R_basis[b]))
            U, S, Vh = torch.linalg.svd(M)
            q_l = U[:, 0]
            q_r = Vh[0, :]
            # Fix relative sign so spin4_to_so4_matrix(q_l, q_r) == +R
            if torch.sum(spin4_to_so4_matrix(q_l, q_r) * R) < 0:
                q_r = -q_r
            return q_l, q_r

        def _log_su2(q: torch.Tensor) -> torch.Tensor:
            q0 = torch.clamp(q[0], -1.0, 1.0)
            qv = q[1:]
            vn = torch.linalg.vector_norm(qv)
            if vn < 1e-12:
                return torch.zeros(3, dtype=torch.float64) if q0 >= 0 else torch.tensor([math.pi, 0.0, 0.0], dtype=torch.float64)
            theta = torch.atan2(vn, q0)
            return (theta / vn) * qv

        a5_gens = {
            "ID": (0, 1, 2, 3, 4),
            "CYC5": (1, 2, 3, 4, 0),
            "INV_CYC5": (4, 0, 1, 2, 3),
            "CYC3": (2, 0, 1, 3, 4),
            "DT_01_23": (1, 0, 3, 2, 4),
            "DT_12_34": (0, 2, 1, 4, 3),
        }
        for name, perm in a5_gens.items():
            P = torch.zeros((5, 5), dtype=torch.float64)
            for src, dst in enumerate(perm):
                P[dst, src] = 1.0
            R_so4 = E @ P @ E.T
            ql, qr = _so4_to_spin4(R_so4)
            wl, wr = _log_su2(ql), _log_su2(qr)
            ql_exp = exp_unit_quaternion(wl)
            qr_exp = exp_unit_quaternion(wr)
            self.assertAlmostEqual(float(torch.linalg.vector_norm(ql_exp)), 1.0, delta=1e-14)
            self.assertAlmostEqual(float(torch.linalg.vector_norm(qr_exp)), 1.0, delta=1e-14)
            R_rec = spin4_to_so4_matrix(ql_exp, qr_exp)
            err = float((R_rec - R_so4).abs().max())
            self.assertLess(err, 1e-13, f"Surjective exp failed to reconstruct A_5 generator {name}: err={err}")
            if name == "CYC5":
                # Confirm opposite hemisphere signs (topologically impossible for single-hemisphere Cayley!)
                self.assertLess(float(ql[0] * qr[0]), -0.2)
            if name.startswith("DT_"):
                # Confirm equator q0 = 0 (at infinity in Cayley!)
                self.assertLess(abs(float(ql[0])), 1e-12)
                self.assertLess(abs(float(qr[0])), 1e-12)

        # 2. FP64 gradcheck & exact VJP verification at w=0, ||w||=pi/2, ||w||=pi, and generic w
        w_test = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1e-6, -2e-6, 1.5e-6],
                [math.pi / 2.0, 0.0, 0.0],
                [0.0, math.pi, 0.0],
                [0.7, -1.2, 0.9],
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        self.assertTrue(torch.autograd.gradcheck(exp_unit_quaternion, (w_test,), eps=1e-6, atol=1e-5))
        dq_rand = torch.randn((5, 4), dtype=torch.float64)
        q_out = exp_unit_quaternion(w_test)
        (g_auto,) = torch.autograd.grad((q_out * dq_rand).sum(), (w_test,))
        g_vjp = exp_unit_quaternion_vjp(w_test.detach(), dq_rand)
        self.assertLess(float((g_auto - g_vjp).abs().max()), 1e-13)

        # 3. Reverse-cumsum adjoint backward parity for fused, recompute, and GQA recompute with map_type="exp"
        torch.manual_seed(42)
        gen = torch.randn((2, 2, 2, 10, 6), dtype=torch.float64, requires_grad=True)
        q4 = torch.randn((2, 2, 2, 10, 4), dtype=torch.float64, requires_grad=True)
        k4 = torch.randn((2, 2, 2, 10, 4), dtype=torch.float64, requires_grad=True)
        # Reference naive autograd
        u_b = torch.stack((gen[..., :3], gen[..., 3:]), dim=0)
        q_b = exp_unit_quaternion(u_b)
        U_b = quat_parallel_prefix(q_b, dim=-2)
        qr_ref = spin4_apply(U_b[0], U_b[1], q4)
        kr_ref = spin4_apply(U_b[0], U_b[1], k4)
        wq = torch.randn_like(qr_ref)
        wk = torch.randn_like(kr_ref)
        g_ref = torch.autograd.grad((qr_ref * wq + kr_ref * wk).sum(), (gen, q4, k4))

        for label, fn in (
            ("fused", lambda g, q, k: fused_spin4_transport_qk(g, q, k, map_type="exp")[:2]),
            ("recompute", lambda g, q, k: fused_spin4_transport_qk_recompute(g, q, k, map_type="exp")),
        ):
            gen_c = gen.detach().clone().requires_grad_(True)
            q4_c = q4.detach().clone().requires_grad_(True)
            k4_c = k4.detach().clone().requires_grad_(True)
            qr, kr = fn(gen_c, q4_c, k4_c)
            self.assertLess(float((qr - qr_ref).detach().abs().max()), 1e-13, f"{label} fwd q parity")
            self.assertLess(float((kr - kr_ref).detach().abs().max()), 1e-13, f"{label} fwd k parity")
            g_cur = torch.autograd.grad((qr * wq).sum() + (kr * wk).sum(), (gen_c, q4_c, k4_c))
            for idx, name in enumerate(("gen", "q4", "k4")):
                self.assertLess(float((g_cur[idx] - g_ref[idx]).abs().max()), 1e-12, f"{label} bwd {name} parity")

        # GQA recompute parity (G=3 query heads per KV head)
        q4_g = torch.randn((2, 2, 3, 2, 10, 4), dtype=torch.float64, requires_grad=True)
        gen_g = gen.detach().clone().requires_grad_(True)
        k4_g = k4.detach().clone().requires_grad_(True)
        u_bg = torch.stack((gen_g[..., :3], gen_g[..., 3:]), dim=0)
        U_bg = quat_parallel_prefix(exp_unit_quaternion(u_bg), dim=-2)
        qrg_ref = spin4_apply(U_bg[0].unsqueeze(2), U_bg[1].unsqueeze(2), q4_g)
        krg_ref = spin4_apply(U_bg[0], U_bg[1], k4_g)
        wqg = torch.randn_like(qrg_ref)
        wkg = torch.randn_like(krg_ref)
        gg_ref = torch.autograd.grad((qrg_ref * wqg).sum() + (krg_ref * wkg).sum(), (gen_g, q4_g, k4_g))

        gen_g2 = gen.detach().clone().requires_grad_(True)
        q4_g2 = q4_g.detach().clone().requires_grad_(True)
        k4_g2 = k4.detach().clone().requires_grad_(True)
        qrg, krg = fused_spin4_transport_gqa_recompute(gen_g2, q4_g2, k4_g2, map_type="exp")
        self.assertLess(float((qrg - qrg_ref).detach().abs().max()), 1e-13)
        self.assertLess(float((krg - krg_ref).detach().abs().max()), 1e-13)
        gg_cur = torch.autograd.grad((qrg * wqg).sum() + (krg * wkg).sum(), (gen_g2, q4_g2, k4_g2))
        for idx, name in enumerate(("gen", "q4_g", "k4")):
            self.assertLess(float((gg_cur[idx] - gg_ref[idx]).abs().max()), 1e-12, f"gqa bwd {name} parity")

        # 4. Exact step-0 RoPE equivalence & KV-cache parity for Spin4FrameTransportAttention(..., map_type="exp")
        for ip in (False, True):
            attn_exp = Spin4FrameTransportAttention(
                d_model=32, n_heads=4, causal=True, bivector_rank=8,
                interaction_picture=ip, map_type="exp", dtype=torch.float64,
            )
            attn_cay = Spin4FrameTransportAttention(
                d_model=32, n_heads=4, causal=True, bivector_rank=8,
                interaction_picture=ip, map_type="cayley", dtype=torch.float64,
            )
            with torch.no_grad():
                attn_cay.qkv.weight.copy_(attn_exp.qkv.weight)
                attn_cay.out_proj.weight.copy_(attn_exp.out_proj.weight)
            x = torch.randn((2, 12, 32), dtype=torch.float64)
            y_exp = attn_exp(x)
            y_cay = attn_cay(x)
            self.assertLess(float((y_exp - y_cay).detach().abs().max()), 1e-12, f"step-0 RoPE parity (ip={ip})")

            # Activate non-zero bivectors and verify KV-cache preallocated & paged parity
            with torch.no_grad():
                attn_exp.biv_up.weight.normal_(std=0.25)
            y_full = attn_exp(x)
            for storage in ("preallocated", "paged"):
                y_pref, cache = attn_exp(x[:, :7], use_cache=True, cache_storage=storage, page_size=4)
                ys = [y_pref]
                for t in range(7, 12):
                    yt, cache = attn_exp(x[:, t : t + 1], kv_cache=cache, use_cache=True)
                    ys.append(yt)
                y_inc = torch.cat(ys, dim=1)
                self.assertLess(float((y_inc - y_full).detach().abs().max()), 1e-11, f"KV cache ({storage}, ip={ip})")

        # 5. Block-decoupled zero-carrier structural mode (exact length-invariant KV-cache parity)
        attn_zc = Spin4FrameTransportAttention(
            d_model=32, n_heads=2, causal=True, bivector_rank=8,
            spin4_block_fraction=0.5, interaction_picture=True, zero_carrier_structural=True,
            map_type="exp", dtype=torch.float64,
        )
        with torch.no_grad():
            attn_zc.biv_up.weight.normal_(std=0.25)
        x_zc = torch.randn((2, 10, 32), dtype=torch.float64)
        y_zc_full = attn_zc(x_zc)
        y_zc_pref, c_zc = attn_zc(x_zc[:, :6], use_cache=True, cache_storage="paged", page_size=4)
        ys_zc = [y_zc_pref]
        for t in range(6, 10):
            yt, c_zc = attn_zc(x_zc[:, t : t + 1], kv_cache=c_zc, use_cache=True)
            ys_zc.append(yt)
        self.assertLess(float((torch.cat(ys_zc, dim=1) - y_zc_full).detach().abs().max()), 1e-11)


if __name__ == "__main__":
    unittest.main()
