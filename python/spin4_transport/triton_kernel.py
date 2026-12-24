# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Fused GPU Triton kernel for Clifford Spin(4) Cayley + Parallel Prefix Scan + Rotation.

Eliminates intermediate HBM allocations from eager PyTorch quaternion prefix scans by
keeping all 4-component unit quaternions (q_L, q_R) in GPU SRAM/registers via
Triton's associative `tl.associative_scan` over the non-commutative Hamilton product.

When CUDA or Triton is not installed (e.g., CPU CI or macOS), transparently falls
back to the exact PyTorch reference implementation in `spin4_transport.spin4`.
"""

from __future__ import annotations

from typing import Tuple

import torch

from .spin4 import cayley_unit_quaternion, quat_parallel_prefix, spin4_apply

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _quat_mul_combine(
        a0, a1, a2, a3,
        b0, b1, b2, b3,
    ):
        """Associative non-commutative Hamilton product combine op for tl.associative_scan."""
        c0 = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3
        c1 = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2
        c2 = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1
        c3 = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0
        inv = tl.rsqrt(tl.maximum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3, 1e-12))
        return c0 * inv, c1 * inv, c2 * inv, c3 * inv

    @triton.jit
    def _spin4_fused_fwd_kernel(
        U_ptr,         # (N_rows, T, 6)  [uL0, uL1, uL2, uR0, uR1, uR2]
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        Q_out_ptr,     # (N_rows, T, 4)
        K_out_ptr,     # (N_rows, T, 4)
        UL_out_ptr,    # (N_rows, T, 4) saved for backward
        UR_out_ptr,    # (N_rows, T, 4) saved for backward
        T_len,
        BLOCK_T: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_t = tl.arange(0, BLOCK_T)
        mask = offs_t < T_len

        base_u = row * T_len * 6 + offs_t * 6
        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        # Exact rational Cayley unit quaternions in registers (zero matrix inverse)
        invL = tl.rsqrt(1.0 + uL1 * uL1 + uL2 * uL2 + uL3 * uL3)
        qL0, qL1, qL2, qL3 = invL, uL1 * invL, uL2 * invL, uL3 * invL

        invR = tl.rsqrt(1.0 + uR1 * uR1 + uR2 * uR2 + uR3 * uR3)
        qR0, qR1, qR2, qR3 = invR, uR1 * invR, uR2 * invR, uR3 * invR

        # Single-pass O(log T) associative scan in SRAM
        UL0, UL1, UL2, UL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        UR0, UR1, UR2, UR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        base4 = row * T_len * 4 + offs_t * 4
        tl.store(UL_out_ptr + base4 + 0, UL0, mask=mask)
        tl.store(UL_out_ptr + base4 + 1, UL1, mask=mask)
        tl.store(UL_out_ptr + base4 + 2, UL2, mask=mask)
        tl.store(UL_out_ptr + base4 + 3, UL3, mask=mask)
        tl.store(UR_out_ptr + base4 + 0, UR0, mask=mask)
        tl.store(UR_out_ptr + base4 + 1, UR1, mask=mask)
        tl.store(UR_out_ptr + base4 + 2, UR2, mask=mask)
        tl.store(UR_out_ptr + base4 + 3, UR3, mask=mask)

        # Fuse R(v) = U_L * v * conj(U_R) directly on Q and K in registers
        for src_ptr, dst_ptr in ((Q_ptr, Q_out_ptr), (K_ptr, K_out_ptr)):
            v0 = tl.load(src_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
            v1 = tl.load(src_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
            v2 = tl.load(src_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
            v3 = tl.load(src_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

            # t = U_L * v
            t0 = UL0 * v0 - UL1 * v1 - UL2 * v2 - UL3 * v3
            t1 = UL0 * v1 + UL1 * v0 + UL2 * v3 - UL3 * v2
            t2 = UL0 * v2 - UL1 * v3 + UL2 * v0 + UL3 * v1
            t3 = UL0 * v3 + UL1 * v2 - UL2 * v1 + UL3 * v0

            # r = t * conj(U_R), where conj(U_R) = (UR0, -UR1, -UR2, -UR3)
            r0 = t0 * UR0 + t1 * UR1 + t2 * UR2 + t3 * UR3
            r1 = -t0 * UR1 + t1 * UR0 - t2 * UR3 + t3 * UR2
            r2 = -t0 * UR2 + t1 * UR3 + t2 * UR0 - t3 * UR1
            r3 = -t0 * UR3 - t1 * UR2 + t2 * UR1 + t3 * UR0

            tl.store(dst_ptr + base4 + 0, r0, mask=mask)
            tl.store(dst_ptr + base4 + 1, r1, mask=mask)
            tl.store(dst_ptr + base4 + 2, r2, mask=mask)
            tl.store(dst_ptr + base4 + 3, r3, mask=mask)


def fused_spin4_transport_qk(
    gen: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply Spin(4) Cayley + parallel prefix scan + Q/K rotation.

    Uses the fused Triton SRAM kernel when running inference on CUDA with Triton
    installed (and sequence length <= 2048); falls back cleanly to exact differentiable
    PyTorch autograd otherwise.

    Args:
        gen: ``(B, H, NB, T, 6)`` generator coordinates ``(u_L, u_R)``.
        q4:  ``(B, H, NB, T, 4)`` queries grouped in 4D Spin(4) blocks.
        k4:  ``(B, H, NB, T, 4)`` keys grouped in 4D Spin(4) blocks.
    Returns:
        ``(q_rot, k_rot, U_l, U_r)`` matching input shapes.
    """
    use_triton_fwd = (
        HAS_TRITON
        and gen.is_cuda
        and not torch.is_grad_enabled()
        and gen.shape[-2] <= 2048
    )
    if use_triton_fwd:
        orig_shape = q4.shape
        T = orig_shape[-2]
        n_rows = q4.numel() // (T * 4)
        gen_c = gen.contiguous().reshape(n_rows, T, 6)
        q_c = q4.contiguous().reshape(n_rows, T, 4)
        k_c = k4.contiguous().reshape(n_rows, T, 4)
        q_out = torch.empty_like(q_c)
        k_out = torch.empty_like(k_c)
        ul_out = torch.empty_like(q_c)
        ur_out = torch.empty_like(q_c)
        block_t = triton.next_power_of_2(T)
        _spin4_fused_fwd_kernel[(n_rows,)](
            gen_c, q_c, k_c, q_out, k_out, ul_out, ur_out,
            T_len=T, BLOCK_T=block_t,
        )
        return (
            q_out.reshape(orig_shape),
            k_out.reshape(orig_shape),
            ul_out.reshape(orig_shape),
            ur_out.reshape(orig_shape),
        )

    # Exact differentiable PyTorch path: batch q_L and q_R in a single stacked prefix scan!
    u_both = torch.stack((gen[..., :3], gen[..., 3:]), dim=0)  # (2, B, H, NB, T, 3)
    q_both = cayley_unit_quaternion(u_both)                    # (2, B, H, NB, T, 4)
    U_both = quat_parallel_prefix(q_both, dim=-2)              # single batched scan!
    U_l, U_r = U_both[0], U_both[1]
    q_rot = spin4_apply(U_l, U_r, q4)
    k_rot = spin4_apply(U_l, U_r, k4)
    return q_rot, k_rot, U_l, U_r
