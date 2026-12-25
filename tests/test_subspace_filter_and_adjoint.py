# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for:
  1. Exact SU(2) Lie-algebra adjoint reverse-cumsum backward pass (FP64 gradcheck < 1e-11)
  2. Control-Theory Orthogonal Band-Pass & Notch Subspace Filter (Gram-Schmidt decoupling
     < 1e-13 + closed-loop entropy-margin & oscillation damping)
  3. Enterprise JSON domain rule packs & Markdown/JSON corpus curation reports
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from spin4_transport.attention import Spin4FrameTransportAttention, alibi_slopes, build_alibi_bias
from spin4_transport.reorganizer import CliffordSentenceReorganizer
from spin4_transport.spin4 import cayley_unit_quaternion, quat_parallel_prefix, spin4_apply
from spin4_transport.subspace_filter import OrthogonalSubspaceFilter, TahaGaussLeastCurvatureFilter
from spin4_transport.triton_kernel import fused_spin4_transport_qk


class TestLieAlgebraAdjointBackward(unittest.TestCase):
    def test_exact_fp64_gradient_match_vs_eager_autograd(self) -> None:
        torch.manual_seed(42)
        gen = torch.randn(2, 3, 2, 11, 6, dtype=torch.float64, requires_grad=True)
        q4 = torch.randn(2, 3, 2, 11, 4, dtype=torch.float64, requires_grad=True)
        k4 = torch.randn(2, 3, 2, 11, 4, dtype=torch.float64, requires_grad=True)
        w_q = torch.randn_like(q4)
        w_k = torch.randn_like(k4)

        # Reference eager autograd through Hillis-Steele tree
        gen_ref = gen.detach().clone().requires_grad_(True)
        q4_ref = q4.detach().clone().requires_grad_(True)
        k4_ref = k4.detach().clone().requires_grad_(True)
        u_both = torch.stack((gen_ref[..., :3], gen_ref[..., 3:]), dim=0)
        q_both = cayley_unit_quaternion(u_both)
        U_both = quat_parallel_prefix(q_both, dim=-2)
        q_rot_ref = spin4_apply(U_both[0], U_both[1], q4_ref)
        k_rot_ref = spin4_apply(U_both[0], U_both[1], k4_ref)
        loss_ref = (q_rot_ref * w_q).sum() + (k_rot_ref * w_k).sum()
        loss_ref.backward()

        # Analytical SU(2) Lie-algebra reverse-cumsum backward
        q_rot, k_rot, U_l, U_r = fused_spin4_transport_qk(gen, q4, k4)
        loss = (q_rot * w_q).sum() + (k_rot * w_k).sum()
        loss.backward()

        self.assertLess((q_rot - q_rot_ref).abs().max().item(), 1e-13)
        self.assertLess((k_rot - k_rot_ref).abs().max().item(), 1e-13)
        self.assertLess((gen.grad - gen_ref.grad).abs().max().item(), 1e-12)
        self.assertLess((q4.grad - q4_ref.grad).abs().max().item(), 1e-12)
        self.assertLess((k4.grad - k4_ref.grad).abs().max().item(), 1e-12)

    def test_finite_difference_gradcheck_fp64(self) -> None:
        torch.manual_seed(7)
        gen = torch.randn(1, 1, 1, 5, 6, dtype=torch.float64, requires_grad=True)
        q4 = torch.randn(1, 1, 1, 5, 4, dtype=torch.float64, requires_grad=True)
        k4 = torch.randn(1, 1, 1, 5, 4, dtype=torch.float64, requires_grad=True)

        def fn(g, q, k):
            qr, kr, _, _ = fused_spin4_transport_qk(g, q, k)
            return qr.sum() + (kr * kr).sum()

        self.assertTrue(torch.autograd.gradcheck(fn, (gen, q4, k4), eps=1e-6, atol=1e-9, rtol=1e-7))

    def test_mixed_precision_fp32_gen_fp16_qk_parity(self) -> None:
        torch.manual_seed(11)
        gen = torch.randn(1, 2, 2, 8, 6, dtype=torch.float32, requires_grad=True)
        q4 = torch.randn(1, 2, 2, 8, 4, dtype=torch.float16, requires_grad=True)
        k4 = torch.randn(1, 2, 2, 8, 4, dtype=torch.float16, requires_grad=True)
        qr, kr, ul, ur = fused_spin4_transport_qk(gen, q4, k4)
        self.assertEqual(qr.dtype, torch.float16)
        self.assertEqual(kr.dtype, torch.float16)
        self.assertEqual(ul.dtype, torch.float32)
        (qr.float().pow(2).mean() + kr.float().pow(2).mean()).backward()
        self.assertEqual(gen.grad.dtype, torch.float32)
        self.assertTrue(torch.isfinite(gen.grad).all())
        self.assertTrue(torch.isfinite(q4.grad).all())
        self.assertTrue(torch.isfinite(k4.grad).all())


class TestOrthogonalSubspaceFilter(unittest.TestCase):
    def test_gram_schmidt_exact_decoupling_and_closed_loop_damping(self) -> None:
        rng = np.random.default_rng(123)
        V = 256
        syn_z = [rng.normal(size=V) for _ in range(4)]
        top_z = [rng.normal(size=V) for _ in range(5)]
        not_z = [rng.normal(size=V) for _ in range(4)]

        flt = OrthogonalSubspaceFilter.fit_from_logit_profiles(
            syn_z, top_z, not_z, lam_pass=6.0, lam_notch=3.0, closed_loop=True, h_ref=2.0
        )
        audit = flt.verify_decoupling(tol=1e-12)
        self.assertEqual(audit.status, "VERIFIED")
        self.assertLess(audit.u_syn_vs_u_top_fro, 1e-13)
        self.assertLess(audit.u_top_vs_u_not_fro, 1e-13)
        self.assertLess(audit.u_syn_vs_u_not_fro, 1e-13)

        # Low-entropy confident distribution -> eta_H == 0 -> filter leaves logits untouched!
        confident_z = np.full(V, -10.0)
        confident_z[3] = 10.0
        lam_p_low, lam_n_low, eta_low, _ = flt.effective_gains(confident_z)
        self.assertAlmostEqual(eta_low, 0.0, places=9)
        self.assertAlmostEqual(lam_p_low, 0.0, places=9)
        self.assertAlmostEqual(lam_n_low, 0.0, places=9)

        # High-entropy uncertain distribution with heavy repetition -> oscillation damping shrinks lam_p_eff
        uncertain_z = np.zeros(V)
        lam_p_fresh, _, _, e_fresh = flt.effective_gains(uncertain_z, recent_token_ids=[1, 2, 3, 4, 5, 6])
        lam_p_ring, _, _, e_ring = flt.effective_gains(uncertain_z, recent_token_ids=[7, 7, 7, 7, 7, 7])
        self.assertAlmostEqual(e_fresh, 0.0, places=9)
        self.assertGreater(e_ring, 0.8)
        self.assertLess(lam_p_ring, lam_p_fresh * 0.15)

        # Torch LogitsProcessor wrapper
        proc = flt.as_torch_logits_processor()
        scores = torch.zeros(2, V)
        ids = torch.tensor([[1, 2, 3, 4], [7, 7, 7, 7]])
        out = proc(ids, scores)
        self.assertEqual(out.shape, (2, V))

    def test_taha_gauss_fisher_appellian_self_gating_and_curvature_zero(self) -> None:
        rng = np.random.default_rng(77)
        V = 256
        syn_z = [rng.normal(size=V) for _ in range(4)]
        top_z = [rng.normal(size=V) for _ in range(5)]
        not_z = [rng.normal(size=V) for _ in range(4)]

        base = OrthogonalSubspaceFilter.fit_from_logit_profiles(syn_z, top_z, not_z)
        taha = TahaGaussLeastCurvatureFilter.from_base_filter(
            base, lam_pass_max=5.0, lam_notch_max=4.0, gamma=0.008
        )
        # 1. Confident sharp distribution -> Fisher variance G_t -> 0 -> lam* -> 0 (zero distortion!)
        z_sharp = np.full(V, -15.0)
        z_sharp[5] = 15.0
        _, s_sharp, lam_sharp = taha.solve_appellian_step(z_sharp)
        self.assertLess(float(lam_sharp[0]), 1e-4)
        self.assertLess(s_sharp, 1e-6)

        # 2. Uncertain in-topic distribution -> large Fisher variance G_t -> strong positive passband gain!
        z_unc = np.zeros(V)
        dz_unc, s_unc, lam_unc = taha.solve_appellian_step(z_unc)
        self.assertGreater(float(lam_unc[0]), 1.0)
        self.assertGreater(s_unc, 0.0)
        self.assertEqual(dz_unc.shape, (V,))

        # 3. Verify Taha-Hertz geodesic curvature energy is identically 0 at step-0 RoPE initialization
        attn = Spin4FrameTransportAttention(d_model=32, n_heads=2, causal=True)
        x = torch.randn(2, 10, 32)
        self.assertAlmostEqual(float(attn.geodesic_curvature_energy(x).item()), 0.0, places=10)

    def test_zero_oracle_loo_topic_gate_and_causal_invariance(self) -> None:
        rng = np.random.default_rng(2026)
        V = 256
        # Construct two genuinely orthogonal synthetic subspaces (syntax vs topic)
        u_syn_true = rng.normal(size=(V, 2))
        u_top_true = rng.normal(size=(V, 2))
        u_top_true -= u_syn_true @ np.linalg.lstsq(u_syn_true, u_top_true, rcond=None)[0]
        syn_z = [u_syn_true @ rng.normal(size=2) + 0.08 * rng.normal(size=V) for _ in range(6)]
        top_z = [0.6 * (u_syn_true @ rng.normal(size=2)) + 1.5 * (u_top_true @ rng.normal(size=2)) + 0.08 * rng.normal(size=V) for _ in range(6)]
        not_z = [rng.normal(size=V) for _ in range(4)]

        flt = OrthogonalSubspaceFilter.fit_from_logit_profiles(
            syn_z, top_z, not_z, syntax_rank=2, topic_rank=2, lam_pass=5.0, lam_notch=3.0, enable_topic_gate=True
        )
        self.assertIsNotNone(flt.topic_gate)
        self.assertGreater(flt.topic_gate.separation_d_prime, 1.5)
        self.assertEqual(flt.verify_decoupling(tol=1e-12).status, "VERIFIED")

        # Unseen neutral/syntax vector vs genuinely in-topic vector (fixed coefficients, zero tail flakiness)
        z_neutral = u_syn_true @ np.array([1.0, -0.7]) + 0.08 * rng.normal(size=V)
        z_in_topic = 0.6 * (u_syn_true @ np.array([0.8, -0.5])) + 1.5 * (u_top_true @ np.array([1.0, 0.8])) + 0.08 * rng.normal(size=V)
        g_neu = flt.topic_gate_score(z_neutral)
        g_top = flt.topic_gate_score(z_in_topic)
        self.assertLess(g_neu, 0.05)
        self.assertGreater(g_top, 0.95)

        # Causal zero-lookahead check: altering future step t=3 must NOT alter gates at t=0,1,2
        seq_a = np.stack([z_neutral, z_neutral, z_in_topic, z_neutral], axis=0)
        seq_b = np.stack([z_neutral, z_neutral, z_in_topic, z_in_topic * 5.0], axis=0)
        ga = flt.compute_causal_topic_gates(seq_a)
        gb = flt.compute_causal_topic_gates(seq_b)
        np.testing.assert_allclose(ga[:3], gb[:3], atol=1e-14)

        # Taha-Gauss inherits gate calibration cleanly and scales perturbation to ~0 on neutral
        taha = TahaGaussLeastCurvatureFilter.from_base_filter(flt, lam_pass_max=5.0, gamma=0.008)
        dz_neu_gated = taha.filter_logits(z_neutral) - z_neutral
        dz_neu_open = taha.filter_logits(z_neutral, topic_gate_override=1.0) - z_neutral
        self.assertLess(float(np.linalg.norm(dz_neu_gated)), 0.15 * float(np.linalg.norm(dz_neu_open)))

        # Streaming LogitsProcessor tracks causal running mean and resets on new shorter prompt
        proc = flt.as_torch_logits_processor(use_topic_gate=True)
        out1 = proc(torch.tensor([[1, 2, 3]]), torch.from_numpy(z_neutral[None, :].astype(np.float32)))
        out2 = proc(torch.tensor([[1, 2]]), torch.from_numpy(z_neutral[None, :].astype(np.float32)))
        self.assertEqual(out1.shape, (1, V))
        self.assertEqual(out2.shape, (1, V))

        # vLLM LogitsProcessor supports both v0 (token_ids, logits) and v1 (prompt_ids, output_ids, logits)
        vproc = flt.as_vllm_logits_processor(use_topic_gate=True)
        vo0 = vproc([1, 2, 3], torch.from_numpy(z_neutral.astype(np.float32)))
        vo1 = vproc([1, 2], [3], torch.from_numpy(z_in_topic.astype(np.float32)))
        self.assertEqual(vo0.shape, (V,))
        self.assertEqual(vo1.shape, (V,))

        # Exact first-principles convex Newton gain calibration lowers cross-entropy on anchor targets
        top_idx = int(np.argmax(flt.topic_pass_gain))
        z_seq = np.stack([z_neutral, z_neutral, z_neutral], axis=0)
        toks = [0, top_idx, top_idx, top_idx]
        lam_star = flt.calibrate_optimal_gain_newton([(z_seq, toks)])
        self.assertGreater(lam_star, 0.0)
        p0 = np.exp(z_neutral - z_neutral.max())
        p0 /= p0.sum()
        z_opt = z_neutral + lam_star * flt.topic_pass_gain
        p_opt = np.exp(z_opt - z_opt.max())
        p_opt /= p_opt.sum()
        self.assertLess(-np.log(p_opt[top_idx]), -np.log(p0[top_idx]))

    def test_alibi_slopes_and_bias_geometry(self) -> None:
        s8 = alibi_slopes(8)
        self.assertEqual(len(s8), 8)
        self.assertAlmostEqual(s8[0], 0.5, places=12)
        self.assertAlmostEqual(s8[-1], 2.0 ** -8, places=12)

        s3 = alibi_slopes(3)
        self.assertEqual(len(s3), 3)
        self.assertAlmostEqual(s3[0], 2.0 ** -4, places=12)
        self.assertAlmostEqual(s3[1], 2.0 ** -8, places=12)
        self.assertAlmostEqual(s3[2], 2.0 ** -2, places=12)

        b_caus = build_alibi_bias(5, 3, causal=True)
        self.assertEqual(b_caus.shape, (1, 3, 5, 5))
        self.assertTrue(torch.isinf(b_caus[0, 0, 0, 1]) and b_caus[0, 0, 0, 1] < 0)
        self.assertAlmostEqual(float(b_caus[0, 0, 3, 1].item()), -2.0 * s3[0], places=6)

        b_bidir = build_alibi_bias(5, 3, causal=False)
        self.assertAlmostEqual(float(b_bidir[0, 0, 1, 3].item()), float(b_bidir[0, 0, 3, 1].item()), places=6)


class TestEnterpriseRulesAndReports(unittest.TestCase):
    def test_json_rule_pack_roundtrip_and_hvac_example(self) -> None:
        example_path = Path(__file__).resolve().parents[1] / "examples" / "hvac_domain_rules.json"
        reorg = CliffordSentenceReorganizer.from_rules_file(example_path)
        res = reorg.reorganize("The chiller cools subcooled glycol".split())
        self.assertEqual(res.status, "VALID_AS_IS")

        scrambled = reorg.reorganize("The cools chiller glycol subcooled".split())
        self.assertEqual(scrambled.status, "REORGANIZED_UNIQUE")
        self.assertEqual(" ".join(scrambled.canonical_tokens), "The chiller cools subcooled glycol")

        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "rules.json"
            reorg.save_rules(jpath, domain="hvac_test")
            reloaded = CliffordSentenceReorganizer.from_rules_file(jpath)
            self.assertEqual(reloaded.reorganize("The cools chiller glycol subcooled".split()).status, "REORGANIZED_UNIQUE")

            rep = reloaded.curate_and_export(
                [
                    "The chiller cools subcooled glycol".split(),
                    "The cools chiller glycol subcooled".split(),
                    "The chiller cools brick".split(),
                ],
                json_path=Path(tmp) / "report.json",
                md_path=Path(tmp) / "report.md",
            )
            self.assertEqual(rep["counts"]["VALID_AS_IS"], 1)
            self.assertEqual(rep["counts"]["REORGANIZED_UNIQUE"], 1)
            self.assertEqual(rep["counts"]["GARBAGE_REJECTED"], 1)
            self.assertTrue((Path(tmp) / "report.json").exists())
            md_txt = (Path(tmp) / "report.md").read_text(encoding="utf-8")
            self.assertIn("Clifford Cl(N,0) Corpus Curation Report", md_txt)
            self.assertIn("The chiller cools brick", md_txt)


if __name__ == "__main__":
    unittest.main()
