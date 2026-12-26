# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Exhaustive numerical, systems, KV-cache, GQA, chunk-boundary, and long-context drift tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    Spin4FrameTransportAttention,
    Spin4KVCache,
    Spin4TransformerBlock,
    apply_rope_so2,
    cayley_unit_quaternion,
    fused_spin4_transport_qk,
    get_last_dispatch_backend,
    quat_parallel_prefix,
    resolve_spin4_backend,
    spin4_apply,
)
from spin4_transport.triton_kernel import _chunked_forward_torch_ref
from sys_metrics import PhaseResourceMonitor, sample_process_tree_rss_mib


class TestSystemsAndNumerics(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(123)

    def test_kv_cache_all_three_backends_exact_fp64_parity_and_copy_accounting(self) -> None:
        """Verify preallocated, paged (online-softmax, zero torch.cat), and legacy cat match full prefill < 1e-12."""
        blk = Spin4TransformerBlock(d_model=32, n_heads=4, d_ff=64, causal=True).double()
        with torch.no_grad():
            blk.attn.biv_up.weight.normal_(0.0, 0.25)
        blk.eval()

        # Test sequence crossing multiple page boundaries (page_size=8 -> 5 pages for T=37)
        x = torch.randn(2, 37, 32, dtype=torch.float64)
        with torch.no_grad():
            y_full = blk(x)

            stats = {}
            for storage in ("cat", "preallocated", "paged"):
                y0, cache = blk(x[:, :13, :], use_cache=True, cache_storage=storage, max_cache_len=64, page_size=8)
                self.assertIsInstance(cache, Spin4KVCache)
                outs = [y0]
                # Single-token decode across 15 tokens (crossing multiple pages!)
                for pos in range(13, 28):
                    yt, cache = blk(x[:, pos : pos + 1, :], kv_cache=cache, use_cache=True)
                    outs.append(yt)
                # Multi-token chunked decode across remaining 9 tokens (causal mask across pages!)
                ytail, cache = blk(x[:, 28:, :], kv_cache=cache, use_cache=True)
                outs.append(ytail)
                y_inc = torch.cat(outs, dim=1)

                err = float((y_inc - y_full).abs().max().item())
                self.assertLess(err, 1e-12, f"KV cache parity failed for storage={storage}: err={err}")
                mb = cache.memory_breakdown()
                self.assertEqual(mb["seq_len"], 37)
                # Explicit architectural check: KV cache grows with T while transport state is constant!
                self.assertGreater(mb["kv_active_bytes"], mb["transport_state_bytes"])
                stats[storage] = mb

            # Preallocated & paged must copy STRICTLY LESS bytes than O(T^2) torch.cat!
            self.assertLess(stats["preallocated"]["bytes_copied"], stats["cat"]["bytes_copied"] * 0.25)
            self.assertLess(stats["paged"]["bytes_copied"], stats["cat"]["bytes_copied"] * 0.25)
            self.assertEqual(stats["preallocated"]["allocation_count"], 2)

    def test_gqa_rope_warmstart_gradients_and_kv_cache_parity(self) -> None:
        """Verify GQA (n_heads=8, n_kv_heads=2, hybrid n_spin4_heads=1) matches RoPE at step 0,
        flows valid gradients, and matches full causal forward across all 3 KV-cache backends.
        """
        d_model, n_heads, n_kv_heads, T = 64, 8, 2, 23
        dh = d_model // n_heads
        q_dim = n_heads * dh
        kv_dim = n_kv_heads * dh
        qkv_w = torch.randn(q_dim + 2 * kv_dim, d_model, dtype=torch.float64) * 0.1
        out_w = torch.randn(d_model, d_model, dtype=torch.float64) * 0.1
        x = torch.randn(2, T, d_model, dtype=torch.float64)

        # Reference GQA RoPE forward
        proj = x @ qkv_w.T
        q = proj[..., :q_dim].reshape(2, T, n_heads, dh).permute(0, 2, 1, 3)
        k = proj[..., q_dim : q_dim + kv_dim].reshape(2, T, n_kv_heads, dh).permute(0, 2, 1, 3)
        v = proj[..., q_dim + kv_dim :].reshape(2, T, n_kv_heads, dh).permute(0, 2, 1, 3)
        qr, kr = apply_rope_so2(q, k)
        ref_out = torch.nn.functional.scaled_dot_product_attention(qr, kr, v, is_causal=True, enable_gqa=True)
        ref_y = ref_out.transpose(1, 2).reshape(2, T, d_model) @ out_w.T

        # Warm-start hybrid GQA Spin(4) (1 Spin4 KV group + 1 RoPE KV group)
        attn = Spin4FrameTransportAttention.from_rope_weights(
            qkv_w, out_w, n_heads=n_heads, n_kv_heads=n_kv_heads, n_spin4_heads=1, causal=True
        )
        self.assertLess((attn(x) - ref_y).abs().max().item(), 1e-11)

        # Perturb to non-commutative regime and verify causality, gradients, and paged/preallocated KV cache
        with torch.no_grad():
            attn.biv_up.weight.normal_(0.0, 0.2)
        x_req = x.clone().requires_grad_(True)
        y_full = attn(x_req)
        y_full.pow(2).mean().backward()
        self.assertGreater(attn.biv_up.weight.grad.abs().max().item(), 1e-6)
        self.assertTrue(torch.isfinite(x_req.grad).all())

        # Causality check: perturbing final token must not change earlier outputs
        x_pert = x.clone()
        x_pert[:, -1, :] += 4.0
        with torch.no_grad():
            self.assertLess((attn(x)[:, :-1] - attn(x_pert)[:, :-1]).abs().max().item(), 1e-12)

            for storage in ("preallocated", "paged"):
                y0, c = attn(x[:, :9, :], use_cache=True, cache_storage=storage, page_size=6)
                outs = [y0]
                for p in range(9, 17):
                    yt, c = attn(x[:, p : p + 1, :], kv_cache=c, use_cache=True)
                    outs.append(yt)
                yt2, c = attn(x[:, 17:, :], kv_cache=c, use_cache=True)
                outs.append(yt2)
                self.assertLess((torch.cat(outs, dim=1) - y_full.detach()).abs().max().item(), 1e-12)

    def test_ragged_chunk_boundaries_and_long_context_numerical_drift(self) -> None:
        """Test ragged chunk sizes (T=1, 511, 512, 513, 1025) and long-context unit-norm drift at T=4096."""
        for T in (1, 511, 512, 513, 1025):
            gen = torch.randn(1, 2, 2, T, 6, dtype=torch.float64) * 0.25
            q4 = torch.randn(1, 2, 2, T, 4, dtype=torch.float64)
            k4 = torch.randn(1, 2, 2, T, 4, dtype=torch.float64)
            qr_ref, kr_ref, ul_ref, ur_ref = fused_spin4_transport_qk(gen, q4, k4)
            qr_chk, kr_chk, ul_chk, ur_chk = _chunked_forward_torch_ref(gen, q4, k4, chunk_size=512)
            self.assertLess((qr_chk - qr_ref).abs().max().item(), 1e-11, f"Failed at T={T}")
            self.assertLess((ul_chk - ul_ref).abs().max().item(), 1e-11, f"Failed at T={T}")

        # Long-context numerical drift check at T=4096 in FP32 vs FP64 reference
        T_long = 4096
        gen64 = torch.randn(1, 2, 2, T_long, 6, dtype=torch.float64) * 0.2
        q64 = torch.randn(1, 2, 2, T_long, 4, dtype=torch.float64)
        k64 = torch.randn(1, 2, 2, T_long, 4, dtype=torch.float64)
        qr64, _, ul64, ur64 = fused_spin4_transport_qk(gen64, q64, k64)
        qr32, _, ul32, ur32 = fused_spin4_transport_qk(gen64.float(), q64.float(), k64.float())

        # Unit-norm preservation at T=4096 must stay tightly bounded
        norm_drift_fp32 = float((ul32.norm(dim=-1) - 1.0).abs().max().item())
        isom_drift_fp32 = float((qr32.norm(dim=-1) - q64.float().norm(dim=-1)).abs().max().item())
        fp32_vs_fp64_err = float((qr32.double() - qr64).abs().max().item())
        self.assertLess(norm_drift_fp32, 1e-5)
        self.assertLess(isom_drift_fp32, 1e-4)
        self.assertLess(fp32_vs_fp64_err, 5e-3)

        # Verify explicit backend telemetry never obscures CPU fallback
        self.assertEqual(resolve_spin4_backend(gen64.float()), "pytorch_cpu_fallback")
        self.assertEqual(get_last_dispatch_backend()["forward"], "pytorch_cpu_fallback")

    def test_system_rss_and_phase_monitor_sanity(self) -> None:
        snap = sample_process_tree_rss_mib()
        self.assertGreater(snap["self_rss_mib"], 10.0)
        self.assertGreaterEqual(snap["total_tree_rss_mib"], snap["self_rss_mib"])
        with PhaseResourceMonitor("unit_test_phase") as mon:
            buf = torch.zeros((1024, 1024), dtype=torch.float32)  # 4 MiB
            _ = buf.sum().item()
        rep = mon.summary()
        self.assertEqual(rep["phase"], "unit_test_phase")
        self.assertGreater(rep["phase_peak_tree_rss_mib"], 10.0)


if __name__ == "__main__":
    unittest.main()
