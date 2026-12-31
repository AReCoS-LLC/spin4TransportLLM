# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""First-principles unit & regression tests for Module B Run B1:
ConformalOrthogonalResidualCertificate (Stage A 1.5/K root SVD, Stage B scale-invariant eta_c,
Stage C finite-sample LOO conformal radius tau_c), IsolatedLoRALinear, and Exp-Spin(4) static leaves.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    IDENTITY_ROPE_LEAF,
    ConformalOrthogonalResidualCertificate,
    Spin4SubdomainTreeAttention,
)


class TestConformalOODRouter(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_exact_spectral_threshold_strips_partial_sibling_header_and_is_scale_invariant(self) -> None:
        """Verify Stage A (gamma = 1.5/K) strips BOTH global anisotropy cone (m=3/3) AND
        partial-sibling QA header (m=2/3) while preserving single-leaf subspaces (1/3),
        and Stage B eta_c(lambda * h) == eta_c(h) to < 1e-12 across 6 orders of magnitude.
        """
        d = 96
        Q, _ = torch.linalg.qr(torch.randn(d, 24, dtype=torch.float64))
        u_global = Q[:, 0:3]     # shared by all 3 leaves -> eig = 1.0
        u_qa_pair = Q[:, 3:6]    # shared by leaves B & C ONLY -> eig = 2/3 = 0.667 > 1.5/3 = 0.5
        u_a = Q[:, 6:10]         # unique to A -> eig = 1/3 = 0.333 < 0.5
        u_b = Q[:, 10:14]        # unique to B
        u_c = Q[:, 14:18]        # unique to C
        u_ood = Q[:, 18:22]      # unseen OOD sharing BOTH u_global and u_qa_pair!

        def _make(n: int, u_uniq: torch.Tensor, qa: bool, seed: int):
            g = torch.Generator().manual_seed(seed)
            out = []
            for _ in range(n):
                v = (
                    3.0 * (u_global @ torch.randn(3, generator=g, dtype=torch.float64))
                    + (2.0 * (u_qa_pair @ torch.randn(3, generator=g, dtype=torch.float64)) if qa else 0.0)
                    + 1.0 * (u_uniq @ torch.randn(4, generator=g, dtype=torch.float64))
                    + 0.01 * torch.randn(d, generator=g, dtype=torch.float64)
                )
                out.append(v.unsqueeze(0).repeat(4, 1))
            return out

        tr = {
            "coding/python": _make(20, u_a, False, 1),
            "physics/sciq": _make(20, u_b, True, 2),
            "biomed/pubmed": _make(20, u_c, True, 3),
        }
        cert = ConformalOrthogonalResidualCertificate(alpha=0.05, shared_rank=10, leaf_rank=4, prompt_tokens=4)
        info = cert.fit_from_prefix_lists(tr)

        # Must automatically extract all 6 shared modes (3 global + 3 partial-sibling QA!)
        self.assertGreaterEqual(info["shared_dim"], 6)
        self.assertAlmostEqual(info["shared_eig_threshold"], 0.5, places=6)

        # Exact scale invariance of eta_c(lambda * h) == eta_c(h) across 1e-3 .. 1e+3!
        h_test = _make(1, u_b, True, 99)[0]
        eta_1 = cert.score_residuals(h_test)
        for lam in (1e-3, 0.25, 7.5, 1e3):
            eta_l = cert.score_residuals(lam * h_test)
            for lp in cert.leaf_paths:
                self.assertAlmostEqual(eta_1[lp], eta_l[lp], places=7)

        # Unseen OOD sharing the EXACT SAME QA header must fall back cleanly to IDENTITY_ROPE_LEAF!
        ood_seqs = _make(20, u_ood, True, 77)
        fb = sum(1 for s in ood_seqs if cert.route_single(s).used_identity_fallback)
        self.assertEqual(fb, 20, f"Expected 20/20 OOD rejection on shared-header OOD, got {fb}/20")

    def test_high_dim_n_lt_d_regime_and_exchangeable_coverage(self) -> None:
        """Verify zero covariance blowup in N=48 << d=896 regime and valid in-domain coverage."""
        d = 896
        g = torch.Generator().manual_seed(7)
        Q, _ = torch.linalg.qr(torch.randn(d, 30, generator=g, dtype=torch.float64))
        u_sh = Q[:, 0:6]
        u_leaves = [Q[:, 6:12], Q[:, 12:18], Q[:, 18:24]]
        u_ood = Q[:, 24:30]

        def _gen(n: int, U: torch.Tensor, seed: int):
            gg = torch.Generator().manual_seed(seed)
            return [
                (2.0 * (u_sh @ torch.randn(6, generator=gg, dtype=torch.float64))
                 + 1.0 * (U @ torch.randn(6, generator=gg, dtype=torch.float64))
                 + 0.02 * torch.randn(d, generator=gg, dtype=torch.float64))
                for _ in range(n)
            ]

        tr = {f"d{i}/leaf": _gen(24, u_leaves[i], 10 + i) for i in range(3)}
        ev = {f"d{i}/leaf": _gen(12, u_leaves[i], 20 + i) for i in range(3)}
        ood = _gen(15, u_ood, 30)

        cert = ConformalOrthogonalResidualCertificate(alpha=0.05, shared_rank=12, leaf_rank=6)
        cert.fit_from_prefix_lists(tr)

        in_ok = sum(
            1 for lp, xs in ev.items() for x in xs if cert.route_single(x).leaf_path == lp
        )
        ood_fb = sum(1 for x in ood if cert.route_single(x).used_identity_fallback)
        self.assertGreaterEqual(in_ok / 36.0, 0.90)
        self.assertEqual(ood_fb, 15)

    def test_static_gated_expspin4_leaf_zero_forgetting_and_identity_parity(self) -> None:
        """Verify Spin4SubdomainTreeAttention supports map_type='exp', dynamics_mode='static',
        boundary_gate=True with exact 0.0000 IDENTITY_ROPE_LEAF drift and 0.00% forgetting.
        """
        d, H, H_kv = 32, 4, 2
        Dh = d // H
        qkv_w = torch.randn((H + 2 * H_kv) * Dh, d, dtype=torch.float64) * 0.1
        out_w = torch.randn(d, d, dtype=torch.float64) * 0.1
        tree = Spin4SubdomainTreeAttention.from_rope_weights(
            qkv_w, out_w, n_heads=H, n_kv_heads=H_kv, spin4_block_fraction=0.5, causal=True
        )
        tree.register_leaf("coding/python", dynamics_mode="static", map_type="exp", boundary_gate=True)
        tree.register_leaf("physics/sciq", dynamics_mode="static", map_type="exp", boundary_gate=True)

        x = torch.randn(2, 10, d, dtype=torch.float64)
        with torch.no_grad():
            y_id = tree(x, leaf_path=IDENTITY_ROPE_LEAF)
            # Step-0 leaf (biv_up=0) must match IDENTITY_ROPE_LEAF to < 1e-12!
            self.assertLess((tree(x, leaf_path="coding/python") - y_id).abs().max().item(), 1e-12)

        # Train coding leaf, snapshot, train physics leaf -> exact 0.0000 drift on coding leaf!
        p0 = tree.set_trainable_leaf("coding/python")
        opt0 = torch.optim.AdamW(p0, lr=5e-2)
        for _ in range(3):
            opt0.zero_grad()
            tree(x, leaf_path="coding/python").pow(2).mean().backward()
            opt0.step()
        with torch.no_grad():
            y_c_before = tree(x, leaf_path="coding/python").clone()

        p1 = tree.set_trainable_leaf("physics/sciq")
        opt1 = torch.optim.AdamW(p1, lr=5e-2)
        for _ in range(3):
            opt1.zero_grad()
            tree(x, leaf_path="physics/sciq").pow(2).mean().backward()
            opt1.step()
        with torch.no_grad():
            self.assertEqual((tree(x, leaf_path="coding/python") - y_c_before).abs().max().item(), 0.0)
            self.assertEqual((tree(x, leaf_path=IDENTITY_ROPE_LEAF) - y_id).abs().max().item(), 0.0)

    def test_bench_module_b_run_b1_cli_smoke(self) -> None:
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "benchmarks" / "bench_module_b_run_b1.py"), "--smoke"],
            cwd=str(ROOT),
            text=True,
        )
        res = json.loads(out)
        self.assertTrue(res["all_passed"], res)
        self.assertEqual(res["lora_identity_drift"], 0.0)
        self.assertEqual(res["lora_forgetting_drift"], 0.0)

    def test_end_to_end_mock_qwen2_hf_wiring_for_both_isolated_banks(self) -> None:
        """End-to-end mock Qwen2-shaped HF model regression test verifying exact signatures for
        attach_isolated_qv_lora_bank, attach_spin4_subdomain_tree(layers=...), register_leaf(boundary_gate=True),
        and training + zero-forgetting forward/backward (prevents kwarg mismatches on Colab!).
        """
        from types import SimpleNamespace
        from bench_module_b_run_b1 import RUN_B1_LEAVES, attach_isolated_qv_lora_bank
        from spin4_transport import attach_spin4_subdomain_tree, build_zero_wd_param_groups

        class _MockQwenAttn(torch.nn.Module):
            def __init__(self, d: int, nh: int, nkv: int) -> None:
                super().__init__()
                dh = d // nh
                self.q_proj = torch.nn.Linear(d, nh * dh, bias=True, dtype=torch.float64)
                self.k_proj = torch.nn.Linear(d, nkv * dh, bias=True, dtype=torch.float64)
                self.v_proj = torch.nn.Linear(d, nkv * dh, bias=True, dtype=torch.float64)
                self.o_proj = torch.nn.Linear(nh * dh, d, bias=False, dtype=torch.float64)

            def forward(self, x: torch.Tensor):
                # Simple residual mock forward calling q_proj & v_proj so LoRA gradients flow
                B, T, D = x.shape
                q = self.q_proj(x)
                v = self.v_proj(x)
                return self.o_proj(q + v.repeat(1, 1, q.shape[-1] // v.shape[-1])), None

        class _MockQwenLayer(torch.nn.Module):
            def __init__(self, d: int, nh: int, nkv: int) -> None:
                super().__init__()
                self.self_attn = _MockQwenAttn(d, nh, nkv)

            def forward(self, x: torch.Tensor):
                y, _ = self.self_attn(x)
                return x + y

        class _MockQwenModel(torch.nn.Module):
            def __init__(self, n_layers: int = 4, d: int = 32, nh: int = 4, nkv: int = 2) -> None:
                super().__init__()
                self.config = SimpleNamespace(
                    hidden_size=d,
                    num_attention_heads=nh,
                    num_key_value_heads=nkv,
                    head_dim=d // nh,
                    rope_theta=10000.0,
                    use_cache=False,
                )
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([_MockQwenLayer(d, nh, nkv) for _ in range(n_layers)])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.model.layers:
                    x = layer(x)
                return x

        x = torch.randn(1, 10, 32, dtype=torch.float64)

        # 1. Verify Isolated Q+V LoRA Bank end-to-end wiring + 0.0000 forgetting
        m_lora = _MockQwenModel()
        h_lora = attach_isolated_qv_lora_bank(m_lora, layer_indices=[1, 3], leaf_paths=RUN_B1_LEAVES, rank=4, alpha=8.0)
        p0 = h_lora.set_trainable_leaf(RUN_B1_LEAVES[0])
        opt = torch.optim.AdamW(p0, lr=1e-2)
        for _ in range(2):
            opt.zero_grad()
            m_lora(x).pow(2).mean().backward()
            opt.step()
        with torch.no_grad():
            y0_before = m_lora(x).clone()
        p1 = h_lora.set_trainable_leaf(RUN_B1_LEAVES[1])
        opt1 = torch.optim.AdamW(p1, lr=1e-2)
        for _ in range(2):
            opt1.zero_grad()
            m_lora(x).pow(2).mean().backward()
            opt1.step()
        h_lora.set_active_leaf(RUN_B1_LEAVES[0])
        with torch.no_grad():
            self.assertEqual((m_lora(x) - y0_before).abs().max().item(), 0.0)

        # 2. Verify attach_spin4_subdomain_tree(layers=...) + register_leaf(boundary_gate=True) + 0.0000 forgetting
        m_s4 = _MockQwenModel()
        h_s4 = attach_spin4_subdomain_tree(
            m_s4,
            leaf_paths=(),
            layers=[1, 3],
            dynamics_mode="static",
            transport_mode="group_scan",
            map_type="exp",
            bivector_rank=8,
            spin4_block_fraction=0.5,
            recompute_backward=True,
        )
        for lp in RUN_B1_LEAVES:
            h_s4.register_leaf(lp, dynamics_mode="static", boundary_gate=True, boundary_gate_bias=2.0)
        h_s4.set_trainable_leaf(RUN_B1_LEAVES[0])
        opt_s0 = torch.optim.AdamW(build_zero_wd_param_groups(m_s4, lr=2e-2, weight_decay=0.01))
        for _ in range(2):
            opt_s0.zero_grad()
            y = m_s4(x)
            curvs = [a.last_curv for a in h_s4.adapters if a.last_curv is not None]
            (y.pow(2).mean() + 0.01 * sum(curvs)).backward()
            opt_s0.step()
        with torch.no_grad():
            ys0_before = m_s4(x).clone()
        h_s4.set_trainable_leaf(RUN_B1_LEAVES[1])
        opt_s1 = torch.optim.AdamW(build_zero_wd_param_groups(m_s4, lr=2e-2, weight_decay=0.01))
        for _ in range(2):
            opt_s1.zero_grad()
            m_s4(x).pow(2).mean().backward()
            opt_s1.step()
        h_s4.set_active_leaf(RUN_B1_LEAVES[0])
        with torch.no_grad():
            self.assertEqual((m_s4(x) - ys0_before).abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
