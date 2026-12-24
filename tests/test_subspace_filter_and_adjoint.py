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

from spin4_transport.attention import Spin4FrameTransportAttention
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
