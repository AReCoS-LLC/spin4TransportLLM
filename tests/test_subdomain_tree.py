# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for isolated hierarchical Spin4SubdomainTree, interaction-picture factorization,
GQA SRAM-recompute backward, and zero-weight-decay parameter grouping.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport import (
    IDENTITY_ROPE_LEAF,
    OrthogonalTreeRouter,
    Spin4FrameTransportAttention,
    Spin4SubdomainTreeAttention,
    apply_rope_so2,
    build_zero_wd_param_groups,
    fused_spin4_transport_gqa_recompute,
    fused_spin4_transport_qk,
    obltr_waterbed_pareto,
    spin4_apply,
)


class TestSubdomainTreeAndInteractionPicture(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_gqa_recompute_sram_backward_exact_fp64_parity(self) -> None:
        """Verify fused_spin4_transport_gqa_recompute matches eager FP64 at Qwen2.5 G=7 to < 1e-12."""
        B, hs, G, nb, T = 2, 2, 7, 2, 23
        gen = (torch.randn(B, hs, nb, T, 6, dtype=torch.float64) * 0.2).requires_grad_(True)
        q4_g = torch.randn(B, hs, G, nb, T, 4, dtype=torch.float64, requires_grad=True)
        k4 = torch.randn(B, hs, nb, T, 4, dtype=torch.float64, requires_grad=True)

        # Reference eager via standard fused_spin4_transport_qk
        _, kr1, Ul, Ur = fused_spin4_transport_qk(gen, k4, k4)
        qr1 = spin4_apply(Ul.unsqueeze(2), Ur.unsqueeze(2), q4_g)
        loss1 = qr1.pow(2).sum() + 0.6 * kr1.pow(2).sum()
        g_gen1, g_q1, g_k1 = torch.autograd.grad(loss1, (gen, q4_g, k4))

        # GQA recompute-in-SRAM (zero saved U_L/U_R, scans k4 once!)
        qr2, kr2 = fused_spin4_transport_gqa_recompute(gen, q4_g, k4)
        loss2 = qr2.pow(2).sum() + 0.6 * kr2.pow(2).sum()
        g_gen2, g_q2, g_k2 = torch.autograd.grad(loss2, (gen, q4_g, k4))

        self.assertLess((qr1 - qr2).abs().max().item(), 1e-13)
        self.assertLess((kr1 - kr2).abs().max().item(), 1e-13)
        self.assertLess((g_gen1 - g_gen2).abs().max().item(), 1e-12)
        self.assertLess((g_q1 - g_q2).abs().max().item(), 1e-12)
        self.assertLess((g_k1 - g_k2).abs().max().item(), 1e-12)

    def test_interaction_picture_step0_rope_kvcache_and_zero_wd_protection(self) -> None:
        """Verify U_t = V_t * R_RoPE(t) for BOTH group_scan & direct_rotor:
        exact RoPE parity, non-trainable rope_bias, zero-WD param groups, and < 1e-12 KV-cache parity.
        """
        B, T, D, H, H_kv = 2, 22, 32, 4, 2
        Dh = D // H
        q_dim, kv_dim = H * Dh, H_kv * Dh
        qkv_w = torch.randn(q_dim + 2 * kv_dim, D, dtype=torch.float64) * 0.1
        out_w = torch.randn(D, D, dtype=torch.float64) * 0.1
        x = torch.randn(B, T, D, dtype=torch.float64)

        proj = x @ qkv_w.T
        q = proj[..., :q_dim].reshape(B, T, H, Dh).permute(0, 2, 1, 3)
        k = proj[..., q_dim : q_dim + kv_dim].reshape(B, T, H_kv, Dh).permute(0, 2, 1, 3)
        v = proj[..., q_dim + kv_dim :].reshape(B, T, H_kv, Dh).permute(0, 2, 1, 3)
        qr, kr = apply_rope_so2(q, k)
        ref_y = (
            F.scaled_dot_product_attention(qr, kr, v, is_causal=True, enable_gqa=True)
            .transpose(1, 2)
            .reshape(B, T, D)
            @ out_w.T
        )

        for dmode, smap in (("pid", "group_scan"), ("lqr_obltr", "group_scan"), ("lqr_obltr", "direct_rotor")):
            attn = Spin4FrameTransportAttention.from_rope_weights(
                qkv_w, out_w, n_heads=H, n_kv_heads=H_kv,
                spin4_block_fraction=0.5, dynamics_mode=dmode,
                interaction_picture=True, structural_map=smap, causal=True,
            )
            # Non-trainable rope_bias buffer (cannot be decayed by AdamW!)
            self.assertNotIn("rope_bias", dict(attn.named_parameters()))
            # Exact step-0 RoPE equivalence
            self.assertLess((attn(x) - ref_y).abs().max().item(), 1e-12)

            # Verify zero-WD parameter grouping protects all controller gains & 1D params
            groups = build_zero_wd_param_groups(attn, lr=1e-3, weight_decay=0.01)
            ctrl_param_ids = {id(p) for p in attn.dynamics_ctrl.parameters()}
            for g in groups:
                for p in g["params"]:
                    if id(p) in ctrl_param_ids or p.ndim <= 1:
                        self.assertEqual(g["weight_decay"], 0.0)

            # Perturb into non-commutative regime -> verify exact KV-cache parity
            with torch.no_grad():
                attn.biv_up.weight.normal_(0.0, 0.25)
                y_full = attn(x)
                for storage in ("preallocated", "paged"):
                    y0, cache = attn(x[:, :9, :], use_cache=True, cache_storage=storage, page_size=5)
                    outs = [y0]
                    for p in range(9, 16):
                        yt, cache = attn(x[:, p : p + 1, :], kv_cache=cache, use_cache=True)
                        outs.append(yt)
                    ytail, cache = attn(x[:, 16:, :], kv_cache=cache, use_cache=True)
                    outs.append(ytail)
                    err = float((torch.cat(outs, dim=1) - y_full).abs().max().item())
                    self.assertLess(err, 1e-12, f"Interaction-picture KV parity failed ({dmode}/{smap}/{storage}): {err}")

    def test_obltr_waterbed_pareto_monotone_tradeoff(self) -> None:
        """Verify obltr_waterbed_pareto captures exact phase-margin vs white-noise tradeoff."""
        rows = obltr_waterbed_pareto(q_ltr_values=(0.25, 1.5, 100.0, 1e6))
        self.assertEqual(len(rows), 4)
        self.assertLess(rows[-1]["ltr_crossover_rel_err"], rows[0]["ltr_crossover_rel_err"])
        self.assertGreater(rows[-1]["obltr_phase_margin_deg"], 62.0)
        self.assertLess(rows[0]["du_white_noise_rms"], rows[-1]["du_white_noise_rms"])

    def test_subdomain_tree_routing_causality_kvcache_and_zero_forgetting(self) -> None:
        """Verify ALL core guarantees of Spin4SubdomainTreeAttention:
        1. Coarse-to-fine orthogonal tree separates fighter_f16 vs airliner_b737 & HVAC siblings
           using O(d(Kr)^2) thin-SVD intersection and routes neutral anisotropic prose to IDENTITY_ROPE_LEAF.
        2. Strict causality: unguarded causal call raises ValueError; prompt_tokens prevents future leak.
        3. Exact < 1e-12 FP64 KV-cache parity with locked leaf_path.
        4. Adding & training Leaf K+1 produces EXACT 0.00% drift (bit-exact logits) on Leaves 1..K.
        5. All-heads stability audit verifies Hurwitz/Schur stability & >= 60 deg LQR PM across all heads.
        """
        d = 32
        # Construct realistic hierarchical subspaces with shared parent subspaces + anisotropic neutral cone!
        # Neutral cone centered around e_0 + small noise on dims 0..3
        bg_mu = torch.zeros(d, dtype=torch.float64)
        bg_mu[0] = 3.0

        def _gen_samples(n_seq: int, T_seq: int, parent_dims, unique_dims, seed: int):
            g = torch.Generator().manual_seed(seed)
            out = bg_mu.view(1, 1, d) + 0.05 * torch.randn(n_seq, T_seq, d, generator=g, dtype=torch.float64)
            for idx in parent_dims:
                out[..., idx] += 1.2 + 0.35 * torch.randn(n_seq, T_seq, generator=g, dtype=torch.float64)
            for idx in unique_dims:
                out[..., idx] += 1.5 + 0.35 * torch.randn(n_seq, T_seq, generator=g, dtype=torch.float64)
            return out

        neutral_tr = bg_mu.view(1, 1, d) + 0.15 * torch.randn(20, 10, d, dtype=torch.float64)
        neutral_te = bg_mu.view(1, 1, d) + 0.15 * torch.randn(12, 10, d, dtype=torch.float64)

        leaves_spec = {
            "aerospace/fixed_wing/fighter_f16": ([4, 5, 6], [8, 9]),
            "aerospace/fixed_wing/airliner_b737": ([4, 5, 6], [10, 11]),
            "hvac/vapor_compression/heat_pump_3ton": ([14, 15, 16], [18, 19]),
            "hvac/vapor_compression/co2_booster_rack": ([14, 15, 16], [20, 21]),
        }
        train_samples = {lp: _gen_samples(24, 10, pd, ud, 100 + i) for i, (lp, (pd, ud)) in enumerate(leaves_spec.items())}
        test_samples = {lp: _gen_samples(10, 12, pd, ud, 200 + i) for i, (lp, (pd, ud)) in enumerate(leaves_spec.items())}

        router = OrthogonalTreeRouter(root_energy_threshold=0.20, child_energy_threshold=0.05, max_rank=4, prompt_tokens=6)
        router.fit_from_leaf_samples(train_samples, neutral_samples=neutral_tr)

        # 1a. Verify held-out routing accuracy == 100% across all 4 sub-subdomains!
        for true_lp, batch in test_samples.items():
            decs = router.route_batch(batch)
            for dec in decs:
                self.assertEqual(dec.leaf_path, true_lp, f"Misrouted {true_lp} -> {dec}")

        # 1b. Verify held-out anisotropic neutral prose cleanly falls back to IDENTITY_ROPE_LEAF!
        for dec in router.route_batch(neutral_te):
            self.assertEqual(dec.leaf_path, IDENTITY_ROPE_LEAF, f"False activation on neutral prose: {dec}")
            self.assertTrue(dec.used_identity_fallback)

        # 2. Build Spin4SubdomainTreeAttention with 3 initial leaves (GQA H=4, H_kv=2)
        H, H_kv = 4, 2
        Dh = d // H
        qkv_w = torch.randn((H + 2 * H_kv) * Dh, d, dtype=torch.float64) * 0.1
        out_w = torch.randn(d, d, dtype=torch.float64) * 0.1
        tree = Spin4SubdomainTreeAttention.from_rope_weights(
            qkv_w, out_w, n_heads=H, n_kv_heads=H_kv, spin4_block_fraction=0.5, causal=True
        )
        tree.router = router

        initial_leaves = [
            "aerospace/fixed_wing/fighter_f16",
            "aerospace/fixed_wing/airliner_b737",
            "hvac/vapor_compression/heat_pump_3ton",
        ]
        for lp in initial_leaves:
            tree.register_leaf(lp, dynamics_mode="lqr_obltr")
            with torch.no_grad():
                tree.get_leaf(lp).biv_up.weight.normal_(0.0, 0.25)

        # Strict causality guard: unguarded causal call (no prompt_tokens, no x_route, no leaf_path, no use_cache) MUST raise!
        tree_unguarded = Spin4SubdomainTreeAttention.from_rope_weights(qkv_w, out_w, n_heads=H, n_kv_heads=H_kv, causal=True)
        tree_unguarded.router = OrthogonalTreeRouter(prompt_tokens=None)
        tree_unguarded.router.fit_from_leaf_samples(train_samples, neutral_samples=neutral_tr)
        with self.assertRaises(ValueError):
            tree_unguarded(test_samples[initial_leaves[0]][:1])

        # With prompt_tokens=6, perturbing token T-1 (index 11 >= 6) must NOT affect outputs at indices 0..10!
        x_f16 = test_samples["aerospace/fixed_wing/fighter_f16"][:1].clone()
        x_f16_pert = x_f16.clone()
        x_f16_pert[:, -1, :] += 8.0
        with torch.no_grad():
            y_base = tree(x_f16, prompt_tokens=6)
            y_pert = tree(x_f16_pert, prompt_tokens=6)
            self.assertLess((y_base[:, :-1] - y_pert[:, :-1]).abs().max().item(), 1e-12)

            # 3. Exact KV-cache parity (< 1e-12 FP64) with locked leaf_path across preallocated & paged!
            for storage in ("preallocated", "paged"):
                y0, cache = tree(x_f16[:, :6, :], use_cache=True, cache_storage=storage, page_size=4)
                self.assertEqual(cache.leaf_path, "aerospace/fixed_wing/fighter_f16")
                outs = [y0]
                for p in range(6, 12):
                    yt, cache = tree(x_f16[:, p : p + 1, :], kv_cache=cache, use_cache=True)
                    outs.append(yt)
                err = float((torch.cat(outs, dim=1) - y_base).abs().max().item())
                self.assertLess(err, 1e-12, f"SubdomainTree KV-cache parity failed ({storage}): {err}")

        # 4. Snapshot outputs of Leaves 1..3 BEFORE registering & training Leaf 4 -> prove 0.00% forgetting!
        with torch.no_grad():
            before_outs = {lp: tree(test_samples[lp][:2], leaf_path=lp).clone() for lp in initial_leaves}

        new_leaf = "hvac/vapor_compression/co2_booster_rack"
        tree.register_leaf(new_leaf, dynamics_mode="lqr_obltr")
        trainable = tree.set_trainable_leaf(new_leaf, freeze_base=True)
        opt = torch.optim.AdamW(trainable, lr=5e-2, weight_decay=0.0)
        x_new = train_samples[new_leaf][:4]
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            y_n, curv_n = tree(x_new, leaf_path=new_leaf, return_curvature=True)
            (y_n.pow(2).mean() + 0.01 * curv_n).backward()
            opt.step()

        with torch.no_grad():
            for lp in initial_leaves:
                after_out = tree(test_samples[lp][:2], leaf_path=lp)
                max_drift = float((after_out - before_outs[lp]).abs().max().item())
                self.assertEqual(max_drift, 0.0, f"Catastrophic forgetting detected on {lp}: drift={max_drift}")

        # 5. All-heads stability & Riccati margin certificate across every leaf!
        audit = tree.audit_all_leaves()
        self.assertEqual(len(audit), 4)
        for lp, cert in audit.items():
            self.assertTrue(cert["hurwitz_stable"], f"Leaf {lp} not Hurwitz: {cert}")
            self.assertTrue(cert["schur_stable"], f"Leaf {lp} not Schur: {cert}")
            self.assertGreaterEqual(cert["min_lqr_phase_margin_deg"], 60.0)
            self.assertLess(cert["max_care_rel_residual"], 1e-13)
            self.assertLess(cert["max_fare_rel_residual"], 1e-13)


if __name__ == "__main__":
    unittest.main()
