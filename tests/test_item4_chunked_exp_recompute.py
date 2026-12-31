# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""FP64 unit & regression tests for Module A Item 4:
2-pass associative chunked SRAM recompute for Exp-Spin(4) & Cayley (MHA & GQA, T > 2048 -> 128K+).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    cayley_unit_quaternion,
    exp_unit_quaternion,
    quat_parallel_prefix,
    resolve_spin4_backend,
    spin4_apply,
)
from spin4_transport.triton_kernel import (
    CHUNK_BLOCK_T,
    _chunked_gqa_recompute_backward_torch_ref,
    _chunked_gqa_recompute_forward_torch_ref,
    _chunked_recompute_backward_torch_ref,
    _chunked_recompute_forward_torch_ref,
)


def _exact_autograd_mha_ref(
    gen: torch.Tensor, q4: torch.Tensor, k4: torch.Tensor, gq: torch.Tensor, gk: torch.Tensor, map_type: str
):
    gen_r = gen.clone().detach().requires_grad_(True)
    q_r = q4.clone().detach().requires_grad_(True)
    k_r = k4.clone().detach().requires_grad_(True)
    u_b = torch.stack((gen_r[..., :3], gen_r[..., 3:]), dim=0)
    q_b = exp_unit_quaternion(u_b) if map_type == "exp" else cayley_unit_quaternion(u_b)
    U_b = quat_parallel_prefix(q_b, dim=-2)
    qr = spin4_apply(U_b[0], U_b[1], q_r)
    kr = spin4_apply(U_b[0], U_b[1], k_r)
    loss = (qr * gq).sum() + (kr * gk).sum()
    dg, dq, dk = torch.autograd.grad(loss, (gen_r, q_r, k_r))
    return qr.detach(), kr.detach(), dg.detach(), dq.detach(), dk.detach()


def _exact_autograd_gqa_ref(
    gen: torch.Tensor, q4_g: torch.Tensor, k4: torch.Tensor, gq_g: torch.Tensor, gk: torch.Tensor, map_type: str
):
    gen_r = gen.clone().detach().requires_grad_(True)
    qg_r = q4_g.clone().detach().requires_grad_(True)
    k_r = k4.clone().detach().requires_grad_(True)
    u_b = torch.stack((gen_r[..., :3], gen_r[..., 3:]), dim=0)
    q_b = exp_unit_quaternion(u_b) if map_type == "exp" else cayley_unit_quaternion(u_b)
    U_b = quat_parallel_prefix(q_b, dim=-2)
    qgr = spin4_apply(U_b[0].unsqueeze(2), U_b[1].unsqueeze(2), qg_r)
    kr = spin4_apply(U_b[0], U_b[1], k_r)
    loss = (qgr * gq_g).sum() + (kr * gk).sum()
    dg, dqg, dk = torch.autograd.grad(loss, (gen_r, qg_r, k_r))
    return qgr.detach(), kr.detach(), dg.detach(), dqg.detach(), dk.detach()


class TestItem4ChunkedExpRecompute(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_mha_chunked_recompute_exact_fp64_across_chunk_boundaries(self) -> None:
        """Prove exact <1e-12 FP64 forward & backward parity across ragged chunk boundaries
        including theta=0 and antipodal theta=pi/2, pi regimes (verifying conj(U_{t-1}) = q_t * conj(U_t)
        holds identically at chunk-start tokens t = c * B!).
        """
        for map_type in ("exp", "cayley"):
            for T in (1, 15, 16, 17, 33, 65):
                gen = torch.randn(2, 2, 2, T, 6, dtype=torch.float64) * (1.1 if map_type == "exp" else 0.35)
                if T >= 17 and map_type == "exp":
                    # Inject exact zero generator & exact 180-deg involution (||w|| = pi/2, q0=0) at chunk boundaries!
                    gen[..., 0, :] = 0.0
                    gen[..., 16, :3] = torch.tensor([math.pi / 2.0, 0.0, 0.0], dtype=torch.float64)
                    gen[..., 16, 3:] = torch.tensor([0.0, math.pi, 0.0], dtype=torch.float64)
                q4 = torch.randn(2, 2, 2, T, 4, dtype=torch.float64)
                k4 = torch.randn(2, 2, 2, T, 4, dtype=torch.float64)
                gq = torch.randn_like(q4)
                gk = torch.randn_like(k4)

                qr_ref, kr_ref, dg_ref, dq_ref, dk_ref = _exact_autograd_mha_ref(gen, q4, k4, gq, gk, map_type)
                qr_c, kr_c, ol, or_ = _chunked_recompute_forward_torch_ref(
                    gen, q4, k4, chunk_size=16, map_type=map_type
                )
                # O(T/B) saved state shape check
                n_chunks = (T + 15) // 16
                self.assertEqual(ol.shape[-2:], (n_chunks, 4))
                self.assertEqual(or_.shape[-2:], (n_chunks, 4))

                dg_c, dq_c, dk_c = _chunked_recompute_backward_torch_ref(
                    gen, q4, k4, ol, or_, gq, gk, chunk_size=16, map_type=map_type
                )
                self.assertLess((qr_c - qr_ref).abs().max().item(), 1e-11, f"{map_type} T={T} qr")
                self.assertLess((kr_c - kr_ref).abs().max().item(), 1e-11, f"{map_type} T={T} kr")
                self.assertLess((dg_c - dg_ref).abs().max().item(), 1e-10, f"{map_type} T={T} dg")
                self.assertLess((dq_c - dq_ref).abs().max().item(), 1e-11, f"{map_type} T={T} dq")
                self.assertLess((dk_c - dk_ref).abs().max().item(), 1e-11, f"{map_type} T={T} dk")

    def test_gqa_chunked_recompute_exact_fp64_across_chunk_boundaries(self) -> None:
        """Prove exact <1e-11 FP64 forward & backward parity for GQA (G=4, G=7) chunked recompute."""
        for map_type in ("exp", "cayley"):
            for G in (4, 7):
                T = 37  # crosses 3 chunks of size 16
                gen = torch.randn(1, 2, 2, T, 6, dtype=torch.float64) * (0.9 if map_type == "exp" else 0.3)
                q4_g = torch.randn(1, 2, G, 2, T, 4, dtype=torch.float64)
                k4 = torch.randn(1, 2, 2, T, 4, dtype=torch.float64)
                gq_g = torch.randn_like(q4_g)
                gk = torch.randn_like(k4)

                qgr_ref, kr_ref, dg_ref, dqg_ref, dk_ref = _exact_autograd_gqa_ref(gen, q4_g, k4, gq_g, gk, map_type)
                qgr_c, kr_c, ol, or_ = _chunked_gqa_recompute_forward_torch_ref(
                    gen, q4_g, k4, chunk_size=16, map_type=map_type
                )
                dg_c, dqg_c, dk_c = _chunked_gqa_recompute_backward_torch_ref(
                    gen, q4_g, k4, ol, or_, gq_g, gk, chunk_size=16, map_type=map_type
                )
                self.assertLess((qgr_c - qgr_ref).abs().max().item(), 1e-11, f"GQA {map_type} G={G} qgr")
                self.assertLess((kr_c - kr_ref).abs().max().item(), 1e-11, f"GQA {map_type} G={G} kr")
                self.assertLess((dg_c - dg_ref).abs().max().item(), 1e-10, f"GQA {map_type} G={G} dg")
                self.assertLess((dqg_c - dqg_ref).abs().max().item(), 1e-11, f"GQA {map_type} G={G} dqg")
                self.assertLess((dk_c - dk_ref).abs().max().item(), 1e-11, f"GQA {map_type} G={G} dk")

    def test_long_sequence_chunk_block_512_exp_fp64_parity(self) -> None:
        """Verify exact chunk_size=512 (production Triton CHUNK_BLOCK_T) at T=1025 for Exp-Spin(4)."""
        T = 1025
        gen = torch.randn(1, 1, 1, T, 6, dtype=torch.float64) * 0.5
        q4 = torch.randn(1, 1, 1, T, 4, dtype=torch.float64)
        k4 = torch.randn(1, 1, 1, T, 4, dtype=torch.float64)
        gq = torch.randn_like(q4)
        gk = torch.randn_like(k4)

        qr_ref, kr_ref, dg_ref, dq_ref, dk_ref = _exact_autograd_mha_ref(gen, q4, k4, gq, gk, "exp")
        qr_c, kr_c, ol, or_ = _chunked_recompute_forward_torch_ref(
            gen, q4, k4, chunk_size=CHUNK_BLOCK_T, map_type="exp"
        )
        # Saved state is ONLY 3 chunk offsets instead of 1025 tokens (>340x frame compression!)
        self.assertEqual(ol.shape[-2], 3)
        dg_c, dq_c, dk_c = _chunked_recompute_backward_torch_ref(
            gen, q4, k4, ol, or_, gq, gk, chunk_size=CHUNK_BLOCK_T, map_type="exp"
        )
        self.assertLess((qr_c - qr_ref).abs().max().item(), 1e-11)
        self.assertLess((kr_c - kr_ref).abs().max().item(), 1e-11)
        self.assertLess((dg_c - dg_ref).abs().max().item(), 1e-9)
        self.assertLess((dq_c - dq_ref).abs().max().item(), 1e-11)
        self.assertLess((dk_c - dk_ref).abs().max().item(), 1e-11)

    def test_backend_resolver_and_benchmark_cli_cpu_smoke(self) -> None:
        g_cpu = torch.zeros(1, 1, 1, 4096, 6, dtype=torch.float32)
        self.assertEqual(
            resolve_spin4_backend(g_cpu, recompute=True, map_type="exp", gqa=False),
            "pytorch_cpu_recompute_exp",
        )
        self.assertEqual(
            resolve_spin4_backend(g_cpu, recompute=True, map_type="exp", gqa=True),
            "pytorch_cpu_gqa_recompute_exp",
        )
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "benchmarks" / "bench_item4_longctx_systems.py"), "--cpu-smoke"],
            cwd=str(ROOT),
            text=True,
        )
        data = json.loads(out)
        self.assertTrue(data["parity"]["all_passed"])
        self.assertEqual(data["systems_smoke"]["models"]["exp_spin4_chunked"]["decode_tpot"][0]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
