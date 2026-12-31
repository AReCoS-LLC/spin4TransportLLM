# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Fused GPU Triton kernels + Exact Lie-Algebra Adjoint Autograd for Clifford Spin(4).

Forward Pass:
    Computes exact rational Cayley unit quaternions (q_L, q_R), O(log T) associative
    parallel prefix scan U_t = q_0 * ... * q_t, and Q/K Spin(4) frame rotations
    R(v) = U_L * v * conj(U_R) in a single fused SRAM Triton kernel on CUDA (or
    batched PyTorch scan on CPU/non-Triton devices).

Backward Pass (Exact SU(2) Lie-Algebra Adjoint Theorem):
    Instead of differentiating through O(log T) intermediate Hillis-Steele tree
    buffers, we apply the exact Lie-group adjoint identity on S^3 ~= SU(2):
        A_t = Im(U_bar_loc_t * conj(U_t))  in su(2) ~= R^3
        S_t = sum_{s=t}^{T-1} A_s          (pure additive reverse cumsum!)
        q_bar_t = conj(U_{t-1}) * (0, S_t) * U_t
        u_bar_t = q_{t,0} * (q_bar_{t,v} - <q_bar_t, q_t> * q_{t,v})
    This requires ZERO saved prefix-tree intermediates, supports a single-pass
    Triton SRAM backward kernel (`tl.cumsum(..., reverse=True)`), and accelerates
    training backward passes on both CPU and GPU while matching PyTorch FP64
    autograd to < 1e-12.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from .spin4 import (
    cayley_unit_quaternion,
    exp_unit_quaternion,
    exp_unit_quaternion_vjp,
    isotropic_ball_squash,
    pin4_apply,
    pin4_compose,
    pin4_parallel_prefix,
    quat_conj,
    quat_mul,
    quat_parallel_prefix,
    spin4_apply,
)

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
    def _spin4_rot_store(src_ptr, dst_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3):
        """Apply R(v) = U_L * v * conj(U_R) in FP32 registers and store."""
        v0 = tl.load(src_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(src_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(src_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(src_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        t0 = UL0 * v0 - UL1 * v1 - UL2 * v2 - UL3 * v3
        t1 = UL0 * v1 + UL1 * v0 + UL2 * v3 - UL3 * v2
        t2 = UL0 * v2 - UL1 * v3 + UL2 * v0 + UL3 * v1
        t3 = UL0 * v3 + UL1 * v2 - UL2 * v1 + UL3 * v0

        r0 = t0 * UR0 + t1 * UR1 + t2 * UR2 + t3 * UR3
        r1 = -t0 * UR1 + t1 * UR0 - t2 * UR3 + t3 * UR2
        r2 = -t0 * UR2 + t1 * UR3 + t2 * UR0 - t3 * UR1
        r3 = -t0 * UR3 - t1 * UR2 + t2 * UR1 + t3 * UR0

        tl.store(dst_ptr + base4 + 0, r0, mask=mask)
        tl.store(dst_ptr + base4 + 1, r1, mask=mask)
        tl.store(dst_ptr + base4 + 2, r2, mask=mask)
        tl.store(dst_ptr + base4 + 3, r3, mask=mask)

    @triton.jit
    def _su2_lift_triton(u1, u2, u3, USE_EXP: tl.constexpr):
        """Lift su(2) generator (u1, u2, u3) to unit quaternion (q0, q1, q2, q3) in FP32 registers."""
        if USE_EXP:
            t2 = u1 * u1 + u2 * u2 + u3 * u3
            small = t2 < 1e-8
            safe_t2 = tl.where(small, 1.0, t2)
            theta = tl.sqrt(safe_t2)
            sinc = tl.where(small, 1.0 - t2 / 6.0 + (t2 * t2) / 120.0, tl.sin(theta) / theta)
            q0 = tl.where(small, 1.0 - 0.5 * t2 + (t2 * t2) / 24.0, tl.cos(theta))
            return q0, sinc * u1, sinc * u2, sinc * u3
        else:
            inv = tl.rsqrt(1.0 + u1 * u1 + u2 * u2 + u3 * u3)
            return inv, u1 * inv, u2 * inv, u3 * inv

    @triton.jit
    def _spin4_fused_fwd_kernel(
        U_ptr,         # (N_rows, T, 6)  [uL0, uL1, uL2, uR0, uR1, uR2]
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        Q_out_ptr,     # (N_rows, T, 4)
        K_out_ptr,     # (N_rows, T, 4)
        UL_out_ptr,    # (N_rows, T, 4) saved for adjoint backward
        UR_out_ptr,    # (N_rows, T, 4) saved for adjoint backward
        T_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr = False,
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

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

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

        # Unrolled Q and K frame rotations (no pointer-tuple loops in Triton JIT)
        _spin4_rot_store(Q_ptr, Q_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)
        _spin4_rot_store(K_ptr, K_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)

    @triton.jit
    def _spin4_local_bwd(v_ptr, dr_ptr, dv_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3):
        """Compute local adjoints dv, gUL_part, gUR_part for one rotated tensor (Q or K)."""
        v0 = tl.load(v_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(v_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(v_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(v_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        r0 = tl.load(dr_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(dr_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(dr_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(dr_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        # dv = conj(UL) * dr * UR
        a0 = UL0 * r0 + UL1 * r1 + UL2 * r2 + UL3 * r3
        a1 = UL0 * r1 - UL1 * r0 - UL2 * r3 + UL3 * r2
        a2 = UL0 * r2 + UL1 * r3 - UL2 * r0 - UL3 * r1
        a3 = UL0 * r3 - UL1 * r2 + UL2 * r1 - UL3 * r0
        dv0 = a0 * UR0 - a1 * UR1 - a2 * UR2 - a3 * UR3
        dv1 = a0 * UR1 + a1 * UR0 + a2 * UR3 - a3 * UR2
        dv2 = a0 * UR2 - a1 * UR3 + a2 * UR0 + a3 * UR1
        dv3 = a0 * UR3 + a1 * UR2 - a2 * UR1 + a3 * UR0
        tl.store(dv_ptr + base4 + 0, dv0, mask=mask)
        tl.store(dv_ptr + base4 + 1, dv1, mask=mask)
        tl.store(dv_ptr + base4 + 2, dv2, mask=mask)
        tl.store(dv_ptr + base4 + 3, dv3, mask=mask)

        # gUL = dr * UR * conj(v)
        b0 = r0 * UR0 - r1 * UR1 - r2 * UR2 - r3 * UR3
        b1 = r0 * UR1 + r1 * UR0 + r2 * UR3 - r3 * UR2
        b2 = r0 * UR2 - r1 * UR3 + r2 * UR0 + r3 * UR1
        b3 = r0 * UR3 + r1 * UR2 - r2 * UR1 + r3 * UR0
        gUL0 = b0 * v0 + b1 * v1 + b2 * v2 + b3 * v3
        gUL1 = -b0 * v1 + b1 * v0 - b2 * v3 + b3 * v2
        gUL2 = -b0 * v2 + b1 * v3 + b2 * v0 - b3 * v1
        gUL3 = -b0 * v3 - b1 * v2 + b2 * v1 + b3 * v0

        # gUR = conj(dr) * UL * v
        c0 = r0 * UL0 + r1 * UL1 + r2 * UL2 + r3 * UL3
        c1 = r0 * UL1 - r1 * UL0 - r2 * UL3 + r3 * UL2
        c2 = r0 * UL2 + r1 * UL3 - r2 * UL0 - r3 * UL1
        c3 = r0 * UL3 - r1 * UL2 + r2 * UL1 - r3 * UL0
        gUR0 = c0 * v0 - c1 * v1 - c2 * v2 - c3 * v3
        gUR1 = c0 * v1 + c1 * v0 + c2 * v3 - c3 * v2
        gUR2 = c0 * v2 - c1 * v3 + c2 * v0 + c3 * v1
        gUR3 = c0 * v3 + c1 * v2 - c2 * v1 + c3 * v0
        return gUL0, gUL1, gUL2, gUL3, gUR0, gUR1, gUR2, gUR3

    @triton.jit
    def _su2_adjoint_side_store(
        U_ptr, dU_out_ptr, U_src_ptr,
        base_u, prev_base4, mask, prev_mask,
        U0, U1, U2, U3, gU0, gU1, gU2, gU3,
        SIDE_OFFSET: tl.constexpr,
        USE_EXP: tl.constexpr = False,
    ):
        """SU(2) Lie-algebra reverse cumsum + Cayley or surjective Exp backward for L or R side."""
        A1 = tl.where(mask, -gU0 * U1 + gU1 * U0 - gU2 * U3 + gU3 * U2, 0.0)
        A2 = tl.where(mask, -gU0 * U2 + gU1 * U3 + gU2 * U0 - gU3 * U1, 0.0)
        A3 = tl.where(mask, -gU0 * U3 - gU1 * U2 + gU2 * U1 + gU3 * U0, 0.0)

        S1 = tl.cumsum(A1, axis=0, reverse=True)
        S2 = tl.cumsum(A2, axis=0, reverse=True)
        S3 = tl.cumsum(A3, axis=0, reverse=True)

        # G = (0, S) * U
        G0 = -S1 * U1 - S2 * U2 - S3 * U3
        G1 = S1 * U0 + S2 * U3 - S3 * U2
        G2 = -S1 * U3 + S2 * U0 + S3 * U1
        G3 = S1 * U2 - S2 * U1 + S3 * U0

        # U_{t-1} (identity at t=0)
        P0 = tl.where(prev_mask, tl.load(U_src_ptr + prev_base4 + 0, mask=prev_mask, other=1.0).to(tl.float32), 1.0)
        P1 = tl.where(prev_mask, tl.load(U_src_ptr + prev_base4 + 1, mask=prev_mask, other=0.0).to(tl.float32), 0.0)
        P2 = tl.where(prev_mask, tl.load(U_src_ptr + prev_base4 + 2, mask=prev_mask, other=0.0).to(tl.float32), 0.0)
        P3 = tl.where(prev_mask, tl.load(U_src_ptr + prev_base4 + 3, mask=prev_mask, other=0.0).to(tl.float32), 0.0)

        # dq = conj(U_{t-1}) * G
        dq0 = P0 * G0 + P1 * G1 + P2 * G2 + P3 * G3
        dq1 = P0 * G1 - P1 * G0 - P2 * G3 + P3 * G2
        dq2 = P0 * G2 + P1 * G3 - P2 * G0 - P3 * G1
        dq3 = P0 * G3 - P1 * G2 + P2 * G1 - P3 * G0

        u1 = tl.load(U_ptr + base_u + SIDE_OFFSET + 0, mask=mask, other=0.0).to(tl.float32)
        u2 = tl.load(U_ptr + base_u + SIDE_OFFSET + 1, mask=mask, other=0.0).to(tl.float32)
        u3 = tl.load(U_ptr + base_u + SIDE_OFFSET + 2, mask=mask, other=0.0).to(tl.float32)
        if USE_EXP:
            t2 = u1 * u1 + u2 * u2 + u3 * u3
            small = t2 < 1e-8
            safe_t2 = tl.where(small, 1.0, t2)
            theta = tl.sqrt(safe_t2)
            sinc = tl.where(small, 1.0 - t2 / 6.0 + (t2 * t2) / 120.0, tl.sin(theta) / theta)
            cos_t = tl.where(small, 1.0 - 0.5 * t2 + (t2 * t2) / 24.0, tl.cos(theta))
            gamma = tl.where(small, -1.0 / 3.0 + t2 / 30.0 - (t2 * t2) / 840.0, (cos_t - sinc) / safe_t2)
            dot_wv = dq1 * u1 + dq2 * u2 + dq3 * u3
            coeff = gamma * dot_wv - sinc * dq0
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 0, sinc * dq1 + coeff * u1, mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 1, sinc * dq2 + coeff * u2, mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 2, sinc * dq3 + coeff * u3, mask=mask)
        else:
            q0 = tl.rsqrt(1.0 + u1 * u1 + u2 * u2 + u3 * u3)
            q1, q2, q3 = q0 * u1, q0 * u2, q0 * u3
            dot = dq0 * q0 + dq1 * q1 + dq2 * q2 + dq3 * q3

            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 0, q0 * (dq1 - dot * q1), mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 1, q0 * (dq2 - dot * q2), mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 2, q0 * (dq3 - dot * q3), mask=mask)

    @triton.jit
    def _spin4_fused_bwd_kernel(
        U_ptr,         # (N_rows, T, 6)
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        UL_ptr,        # (N_rows, T, 4)
        UR_ptr,        # (N_rows, T, 4)
        dQ_rot_ptr,    # (N_rows, T, 4)
        dK_rot_ptr,    # (N_rows, T, 4)
        dU_out_ptr,    # (N_rows, T, 6)
        dQ_out_ptr,    # (N_rows, T, 4)
        dK_out_ptr,    # (N_rows, T, 4)
        T_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr = False,
    ):
        """Single-pass SRAM adjoint backward kernel via SU(2) Lie-algebra reverse cumsum."""
        row = tl.program_id(0)
        offs_t = tl.arange(0, BLOCK_T)
        mask = offs_t < T_len
        base4 = row * T_len * 4 + offs_t * 4
        base_u = row * T_len * 6 + offs_t * 6

        UL0 = tl.load(UL_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        UL1 = tl.load(UL_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        UL2 = tl.load(UL_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        UL3 = tl.load(UL_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        UR0 = tl.load(UR_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        UR1 = tl.load(UR_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        UR2 = tl.load(UR_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        UR3 = tl.load(UR_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        qUL0, qUL1, qUL2, qUL3, qUR0, qUR1, qUR2, qUR3 = _spin4_local_bwd(
            Q_ptr, dQ_rot_ptr, dQ_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        kUL0, kUL1, kUL2, kUL3, kUR0, kUR1, kUR2, kUR3 = _spin4_local_bwd(
            K_ptr, dK_rot_ptr, dK_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )

        gUL0, gUL1, gUL2, gUL3 = qUL0 + kUL0, qUL1 + kUL1, qUL2 + kUL2, qUL3 + kUL3
        gUR0, gUR1, gUR2, gUR3 = qUR0 + kUR0, qUR1 + kUR1, qUR2 + kUR2, qUR3 + kUR3

        prev_t = tl.maximum(offs_t - 1, 0)
        prev_mask = (offs_t > 0) & mask
        prev_base4 = row * T_len * 4 + prev_t * 4

        _su2_adjoint_side_store(
            U_ptr, dU_out_ptr, UL_ptr, base_u, prev_base4, mask, prev_mask,
            UL0, UL1, UL2, UL3, gUL0, gUL1, gUL2, gUL3, SIDE_OFFSET=0, USE_EXP=USE_EXP,
        )
        _su2_adjoint_side_store(
            U_ptr, dU_out_ptr, UR_ptr, base_u, prev_base4, mask, prev_mask,
            UR0, UR1, UR2, UR3, gUR0, gUR1, gUR2, gUR3, SIDE_OFFSET=3, USE_EXP=USE_EXP,
        )

    @triton.jit
    def _spin4_fused_fwd_recompute_kernel(
        U_ptr,         # (N_rows, T, 6)
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        Q_out_ptr,     # (N_rows, T, 4)
        K_out_ptr,     # (N_rows, T, 4)
        T_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Memory-lean SRAM forward kernel (Cayley or surjective Exp): skips saving U_L/U_R to HBM (-57% VRAM)."""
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

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        UL0, UL1, UL2, UL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        UR0, UR1, UR2, UR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        base4 = row * T_len * 4 + offs_t * 4
        _spin4_rot_store(Q_ptr, Q_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)
        _spin4_rot_store(K_ptr, K_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)

    @triton.jit
    def _su2_adjoint_side_recompute_store(
        dU_out_ptr, base_u, mask,
        u1, u2, u3,
        q0, q1, q2, q3,
        U0, U1, U2, U3, gU0, gU1, gU2, gU3,
        SIDE_OFFSET: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Zero-HBM-frame SU(2) adjoint using exact Lie identity conj(U_{t-1}) = q_t * conj(U_t)."""
        A1 = tl.where(mask, -gU0 * U1 + gU1 * U0 - gU2 * U3 + gU3 * U2, 0.0)
        A2 = tl.where(mask, -gU0 * U2 + gU1 * U3 + gU2 * U0 - gU3 * U1, 0.0)
        A3 = tl.where(mask, -gU0 * U3 - gU1 * U2 + gU2 * U1 + gU3 * U0, 0.0)

        S1 = tl.cumsum(A1, axis=0, reverse=True)
        S2 = tl.cumsum(A2, axis=0, reverse=True)
        S3 = tl.cumsum(A3, axis=0, reverse=True)

        # G = (0, S) * U
        G0 = -S1 * U1 - S2 * U2 - S3 * U3
        G1 = S1 * U0 + S2 * U3 - S3 * U2
        G2 = -S1 * U3 + S2 * U0 + S3 * U1
        G3 = S1 * U2 - S2 * U1 + S3 * U0

        # H = conj(U) * G
        H0 = U0 * G0 + U1 * G1 + U2 * G2 + U3 * G3
        H1 = U0 * G1 - U1 * G0 - U2 * G3 + U3 * G2
        H2 = U0 * G2 + U1 * G3 - U2 * G0 - U3 * G1
        H3 = U0 * G3 - U1 * G2 + U2 * G1 - U3 * G0

        # Exact Lie identity: dq = conj(U_{t-1}) * G = q_t * (conj(U_t) * G) = q_t * H
        dq0 = q0 * H0 - q1 * H1 - q2 * H2 - q3 * H3
        dq1 = q0 * H1 + q1 * H0 + q2 * H3 - q3 * H2
        dq2 = q0 * H2 - q1 * H3 + q2 * H0 + q3 * H1
        dq3 = q0 * H3 + q1 * H2 - q2 * H1 + q3 * H0

        if USE_EXP:
            t2 = u1 * u1 + u2 * u2 + u3 * u3
            small = t2 < 1e-8
            safe_t2 = tl.where(small, 1.0, t2)
            theta = tl.sqrt(safe_t2)
            sinc = tl.where(small, 1.0 - t2 / 6.0 + (t2 * t2) / 120.0, tl.sin(theta) / theta)
            cos_t = tl.where(small, 1.0 - 0.5 * t2 + (t2 * t2) / 24.0, tl.cos(theta))
            gamma = tl.where(small, -1.0 / 3.0 + t2 / 30.0 - (t2 * t2) / 840.0, (cos_t - sinc) / safe_t2)
            dot_wv = dq1 * u1 + dq2 * u2 + dq3 * u3
            coeff = gamma * dot_wv - sinc * dq0
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 0, sinc * dq1 + coeff * u1, mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 1, sinc * dq2 + coeff * u2, mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 2, sinc * dq3 + coeff * u3, mask=mask)
        else:
            dot = dq0 * q0 + dq1 * q1 + dq2 * q2 + dq3 * q3
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 0, q0 * (dq1 - dot * q1), mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 1, q0 * (dq2 - dot * q2), mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 2, q0 * (dq3 - dot * q3), mask=mask)

    @triton.jit
    def _spin4_fused_bwd_recompute_kernel(
        U_ptr,         # (N_rows, T, 6)
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        dQ_rot_ptr,    # (N_rows, T, 4)
        dK_rot_ptr,    # (N_rows, T, 4)
        dU_out_ptr,    # (N_rows, T, 6)
        dQ_out_ptr,    # (N_rows, T, 4)
        dK_out_ptr,    # (N_rows, T, 4)
        T_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Recompute-in-SRAM adjoint backward: zero saved U_L/U_R HBM loads, exact SU(2) gradients."""
        row = tl.program_id(0)
        offs_t = tl.arange(0, BLOCK_T)
        mask = offs_t < T_len
        base4 = row * T_len * 4 + offs_t * 4
        base_u = row * T_len * 6 + offs_t * 6

        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        UL0, UL1, UL2, UL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        UR0, UR1, UR2, UR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        qUL0, qUL1, qUL2, qUL3, qUR0, qUR1, qUR2, qUR3 = _spin4_local_bwd(
            Q_ptr, dQ_rot_ptr, dQ_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        kUL0, kUL1, kUL2, kUL3, kUR0, kUR1, kUR2, kUR3 = _spin4_local_bwd(
            K_ptr, dK_rot_ptr, dK_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        gUL0, gUL1, gUL2, gUL3 = qUL0 + kUL0, qUL1 + kUL1, qUL2 + kUL2, qUL3 + kUL3
        gUR0, gUR1, gUR2, gUR3 = qUR0 + kUR0, qUR1 + kUR1, qUR2 + kUR2, qUR3 + kUR3

        _su2_adjoint_side_recompute_store(
            dU_out_ptr, base_u, mask, uL1, uL2, uL3, qL0, qL1, qL2, qL3, UL0, UL1, UL2, UL3, gUL0, gUL1, gUL2, gUL3,
            SIDE_OFFSET=0, USE_EXP=USE_EXP,
        )
        _su2_adjoint_side_recompute_store(
            dU_out_ptr, base_u, mask, uR1, uR2, uR3, qR0, qR1, qR2, qR3, UR0, UR1, UR2, UR3, gUR0, gUR1, gUR2, gUR3,
            SIDE_OFFSET=3, USE_EXP=USE_EXP,
        )

    @triton.jit
    def _spin4_gqa_fwd_recompute_kernel(
        U_ptr,         # (N_rows, T, 6)  where N_rows = B * hs * n_blk
        Q_ptr,         # (N_rows, G, T, 4)
        K_ptr,         # (N_rows, T, 4)
        Q_out_ptr,     # (N_rows, G, T, 4)
        K_out_ptr,     # (N_rows, T, 4)
        T_len,
        G_GROUPS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """True fused Triton SRAM GQA recompute forward: scans (U_L, U_R) ONCE in SRAM registers,
        rotates k4 once and all G grouped query heads in-register with ZERO HBM (U_L, U_R) writes!
        """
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

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        UL0, UL1, UL2, UL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        UR0, UR1, UR2, UR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        base_k = row * T_len * 4 + offs_t * 4
        _spin4_rot_store(K_ptr, K_out_ptr, base_k, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)
        for g in tl.static_range(G_GROUPS):
            base_qg = (row * G_GROUPS + g) * T_len * 4 + offs_t * 4
            _spin4_rot_store(Q_ptr, Q_out_ptr, base_qg, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)

    @triton.jit
    def _spin4_gqa_bwd_recompute_kernel(
        U_ptr,         # (N_rows, T, 6)
        Q_ptr,         # (N_rows, G, T, 4)
        K_ptr,         # (N_rows, T, 4)
        dQ_rot_ptr,    # (N_rows, G, T, 4)
        dK_rot_ptr,    # (N_rows, T, 4)
        dU_out_ptr,    # (N_rows, T, 6)
        dQ_out_ptr,    # (N_rows, G, T, 4)
        dK_out_ptr,    # (N_rows, T, 4)
        T_len,
        G_GROUPS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """True fused Triton SRAM GQA recompute backward: recomputes (U_L, U_R) in registers,
        accumulates Lie-algebra sensitivities across k4 + all G query heads, and applies
        conj(U_{t-1}) = q_t * conj(U_t) ONCE with zero saved HBM frames!
        """
        row = tl.program_id(0)
        offs_t = tl.arange(0, BLOCK_T)
        mask = offs_t < T_len
        base_u = row * T_len * 6 + offs_t * 6
        base_k = row * T_len * 4 + offs_t * 4

        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        UL0, UL1, UL2, UL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        UR0, UR1, UR2, UR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        gUL0, gUL1, gUL2, gUL3, gUR0, gUR1, gUR2, gUR3 = _spin4_local_bwd(
            K_ptr, dK_rot_ptr, dK_out_ptr, base_k, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        for g in tl.static_range(G_GROUPS):
            base_qg = (row * G_GROUPS + g) * T_len * 4 + offs_t * 4
            qUL0, qUL1, qUL2, qUL3, qUR0, qUR1, qUR2, qUR3 = _spin4_local_bwd(
                Q_ptr, dQ_rot_ptr, dQ_out_ptr, base_qg, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
            )
            gUL0 = gUL0 + qUL0
            gUL1 = gUL1 + qUL1
            gUL2 = gUL2 + qUL2
            gUL3 = gUL3 + qUL3
            gUR0 = gUR0 + qUR0
            gUR1 = gUR1 + qUR1
            gUR2 = gUR2 + qUR2
            gUR3 = gUR3 + qUR3

        _su2_adjoint_side_recompute_store(
            dU_out_ptr, base_u, mask, uL1, uL2, uL3, qL0, qL1, qL2, qL3, UL0, UL1, UL2, UL3, gUL0, gUL1, gUL2, gUL3,
            SIDE_OFFSET=0, USE_EXP=USE_EXP,
        )
        _su2_adjoint_side_recompute_store(
            dU_out_ptr, base_u, mask, uR1, uR2, uR3, qR0, qR1, qR2, qR3, UR0, UR1, UR2, UR3, gUR0, gUR1, gUR2, gUR3,
            SIDE_OFFSET=3, USE_EXP=USE_EXP,
        )

    @triton.jit
    def _spin4_local_gU_only(v_ptr, dr_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3):
        """Compute local Lie-group sensitivities (gUL, gUR) in FP32 registers without rewriting dv."""
        v0 = tl.load(v_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(v_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(v_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(v_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        r0 = tl.load(dr_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(dr_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(dr_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(dr_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        # gUL = dr * UR * conj(v)
        b0 = r0 * UR0 - r1 * UR1 - r2 * UR2 - r3 * UR3
        b1 = r0 * UR1 + r1 * UR0 + r2 * UR3 - r3 * UR2
        b2 = r0 * UR2 - r1 * UR3 + r2 * UR0 + r3 * UR1
        b3 = r0 * UR3 + r1 * UR2 - r2 * UR1 + r3 * UR0
        gUL0 = b0 * v0 + b1 * v1 + b2 * v2 + b3 * v3
        gUL1 = -b0 * v1 + b1 * v0 - b2 * v3 + b3 * v2
        gUL2 = -b0 * v2 + b1 * v3 + b2 * v0 - b3 * v1
        gUL3 = -b0 * v3 - b1 * v2 + b2 * v1 + b3 * v0

        # gUR = conj(dr) * UL * v
        c0 = r0 * UL0 + r1 * UL1 + r2 * UL2 + r3 * UL3
        c1 = r0 * UL1 - r1 * UL0 - r2 * UL3 + r3 * UL2
        c2 = r0 * UL2 + r1 * UL3 - r2 * UL0 - r3 * UL1
        c3 = r0 * UL3 - r1 * UL2 + r2 * UL1 - r3 * UL0
        gUR0 = c0 * v0 - c1 * v1 - c2 * v2 - c3 * v3
        gUR1 = c0 * v1 + c1 * v0 + c2 * v3 - c3 * v2
        gUR2 = c0 * v2 - c1 * v3 + c2 * v0 + c3 * v1
        gUR3 = c0 * v3 + c1 * v2 - c2 * v1 + c3 * v0
        return gUL0, gUL1, gUL2, gUL3, gUR0, gUR1, gUR2, gUR3

    @triton.jit
    def _su2_pullback_from_S_store(
        dU_out_ptr, base_u, mask,
        u1, u2, u3,
        q0, q1, q2, q3,
        U0, U1, U2, U3, S1, S2, S3,
        SIDE_OFFSET: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Exact Lie-group pullback from global suffix sum S to generator gradient dU using
        conj(U_{t-1}) = q_t * conj(U_t) (exact at EVERY token including chunk boundaries!).
        """
        # G = (0, S) * U
        G0 = -S1 * U1 - S2 * U2 - S3 * U3
        G1 = S1 * U0 + S2 * U3 - S3 * U2
        G2 = -S1 * U3 + S2 * U0 + S3 * U1
        G3 = S1 * U2 - S2 * U1 + S3 * U0

        # H = conj(U) * G
        H0 = U0 * G0 + U1 * G1 + U2 * G2 + U3 * G3
        H1 = U0 * G1 - U1 * G0 - U2 * G3 + U3 * G2
        H2 = U0 * G2 + U1 * G3 - U2 * G0 - U3 * G1
        H3 = U0 * G3 - U1 * G2 + U2 * G1 - U3 * G0

        # Exact Lie identity: dq = conj(U_{t-1}) * G = q_t * (conj(U_t) * G) = q_t * H
        dq0 = q0 * H0 - q1 * H1 - q2 * H2 - q3 * H3
        dq1 = q0 * H1 + q1 * H0 + q2 * H3 - q3 * H2
        dq2 = q0 * H2 - q1 * H3 + q2 * H0 + q3 * H1
        dq3 = q0 * H3 + q1 * H2 - q2 * H1 + q3 * H0

        if USE_EXP:
            t2 = u1 * u1 + u2 * u2 + u3 * u3
            small = t2 < 1e-8
            safe_t2 = tl.where(small, 1.0, t2)
            theta = tl.sqrt(safe_t2)
            sinc = tl.where(small, 1.0 - t2 / 6.0 + (t2 * t2) / 120.0, tl.sin(theta) / theta)
            cos_t = tl.where(small, 1.0 - 0.5 * t2 + (t2 * t2) / 24.0, tl.cos(theta))
            gamma = tl.where(small, -1.0 / 3.0 + t2 / 30.0 - (t2 * t2) / 840.0, (cos_t - sinc) / safe_t2)
            dot_wv = dq1 * u1 + dq2 * u2 + dq3 * u3
            coeff = gamma * dot_wv - sinc * dq0
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 0, sinc * dq1 + coeff * u1, mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 1, sinc * dq2 + coeff * u2, mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 2, sinc * dq3 + coeff * u3, mask=mask)
        else:
            dot = dq0 * q0 + dq1 * q1 + dq2 * q2 + dq3 * q3
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 0, q0 * (dq1 - dot * q1), mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 1, q0 * (dq2 - dot * q2), mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 2, q0 * (dq3 - dot * q3), mask=mask)

    # ------------------------------------------------------------------
    # Arbitrary-Length Multi-Block Chunked Triton Kernels (T > 2048 -> 128K+)
    # Exact SU(2) associativity (fwd) + pure additive reverse block-cumsum (bwd)
    # Supports BOTH Cayley & surjective Exp, BOTH full-frame & 2-pass SRAM recompute
    # ------------------------------------------------------------------

    @triton.jit
    def _spin4_chunk_recompute_summary_fwd_kernel(
        U_ptr,         # (N_rows, T, 6)
        PL_ptr,        # (N_rows, C, 4) FP32 chunk endpoint summary ONLY
        PR_ptr,        # (N_rows, C, 4) FP32 chunk endpoint summary ONLY
        T_len,
        C_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Pass 1 of 2-pass chunked SRAM recompute forward: writes ONLY 1 endpoint quaternion
        pair per chunk (O(T/BLOCK_T) HBM — zero full-sequence (U_L, U_R) HBM writes!).
        """
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        local_t = tl.arange(0, BLOCK_T)
        offs_t = chunk * BLOCK_T + local_t
        mask = offs_t < T_len

        base_u = row * T_len * 6 + offs_t * 6
        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        UL0, UL1, UL2, UL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        UR0, UR1, UR2, UR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        is_last = local_t == (BLOCK_T - 1)
        base_c = row * C_len * 4 + chunk * 4 + local_t * 0
        tl.store(PL_ptr + base_c + 0, UL0, mask=is_last)
        tl.store(PL_ptr + base_c + 1, UL1, mask=is_last)
        tl.store(PL_ptr + base_c + 2, UL2, mask=is_last)
        tl.store(PL_ptr + base_c + 3, UL3, mask=is_last)
        tl.store(PR_ptr + base_c + 0, UR0, mask=is_last)
        tl.store(PR_ptr + base_c + 1, UR1, mask=is_last)
        tl.store(PR_ptr + base_c + 2, UR2, mask=is_last)
        tl.store(PR_ptr + base_c + 3, UR3, mask=is_last)

    @triton.jit
    def _spin4_chunk_recompute_apply_fwd_kernel(
        U_ptr,         # (N_rows, T, 6)
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        OL_ptr,        # (N_rows, C, 4) FP32 exclusive chunk offset O_c = prod_{k<c} P_k
        OR_ptr,        # (N_rows, C, 4) FP32 exclusive chunk offset
        Q_out_ptr,     # (N_rows, T, 4)
        K_out_ptr,     # (N_rows, T, 4)
        T_len,
        C_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Pass 2 of 2-pass chunked SRAM recompute forward (MHA): recomputes chunk scan in SRAM,
        left-multiplies exclusive chunk offset (OL, OR), rotates Q and K in registers.
        """
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        offs_t = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs_t < T_len

        base_c = row * C_len * 4 + chunk * 4
        oL0 = tl.load(OL_ptr + base_c + 0).to(tl.float32)
        oL1 = tl.load(OL_ptr + base_c + 1).to(tl.float32)
        oL2 = tl.load(OL_ptr + base_c + 2).to(tl.float32)
        oL3 = tl.load(OL_ptr + base_c + 3).to(tl.float32)
        oR0 = tl.load(OR_ptr + base_c + 0).to(tl.float32)
        oR1 = tl.load(OR_ptr + base_c + 1).to(tl.float32)
        oR2 = tl.load(OR_ptr + base_c + 2).to(tl.float32)
        oR3 = tl.load(OR_ptr + base_c + 3).to(tl.float32)

        base_u = row * T_len * 6 + offs_t * 6
        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        lL0, lL1, lL2, lL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        lR0, lR1, lR2, lR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        UL0, UL1, UL2, UL3 = _quat_mul_combine(oL0, oL1, oL2, oL3, lL0, lL1, lL2, lL3)
        UR0, UR1, UR2, UR3 = _quat_mul_combine(oR0, oR1, oR2, oR3, lR0, lR1, lR2, lR3)

        base4 = row * T_len * 4 + offs_t * 4
        _spin4_rot_store(Q_ptr, Q_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)
        _spin4_rot_store(K_ptr, K_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)

    @triton.jit
    def _spin4_gqa_chunk_recompute_apply_fwd_kernel(
        U_ptr,         # (N_rows, T, 6)
        Q_ptr,         # (N_rows, G, T, 4)
        K_ptr,         # (N_rows, T, 4)
        OL_ptr,        # (N_rows, C, 4)
        OR_ptr,        # (N_rows, C, 4)
        Q_out_ptr,     # (N_rows, G, T, 4)
        K_out_ptr,     # (N_rows, T, 4)
        T_len,
        C_len,
        G_GROUPS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Pass 2 of 2-pass chunked SRAM recompute forward (GQA): rotates K once and all G query heads."""
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        offs_t = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs_t < T_len

        base_c = row * C_len * 4 + chunk * 4
        oL0 = tl.load(OL_ptr + base_c + 0).to(tl.float32)
        oL1 = tl.load(OL_ptr + base_c + 1).to(tl.float32)
        oL2 = tl.load(OL_ptr + base_c + 2).to(tl.float32)
        oL3 = tl.load(OL_ptr + base_c + 3).to(tl.float32)
        oR0 = tl.load(OR_ptr + base_c + 0).to(tl.float32)
        oR1 = tl.load(OR_ptr + base_c + 1).to(tl.float32)
        oR2 = tl.load(OR_ptr + base_c + 2).to(tl.float32)
        oR3 = tl.load(OR_ptr + base_c + 3).to(tl.float32)

        base_u = row * T_len * 6 + offs_t * 6
        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        lL0, lL1, lL2, lL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        lR0, lR1, lR2, lR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        UL0, UL1, UL2, UL3 = _quat_mul_combine(oL0, oL1, oL2, oL3, lL0, lL1, lL2, lL3)
        UR0, UR1, UR2, UR3 = _quat_mul_combine(oR0, oR1, oR2, oR3, lR0, lR1, lR2, lR3)

        base_k = row * T_len * 4 + offs_t * 4
        _spin4_rot_store(K_ptr, K_out_ptr, base_k, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)
        for g in tl.static_range(G_GROUPS):
            base_qg = (row * G_GROUPS + g) * T_len * 4 + offs_t * 4
            _spin4_rot_store(Q_ptr, Q_out_ptr, base_qg, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)

    @triton.jit
    def _spin4_chunk_recompute_bwd_pass1_kernel(
        U_ptr,         # (N_rows, T, 6)
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        OL_ptr,        # (N_rows, C, 4)
        OR_ptr,        # (N_rows, C, 4)
        dQ_rot_ptr,    # (N_rows, T, 4)
        dK_rot_ptr,    # (N_rows, T, 4)
        dQ_out_ptr,    # (N_rows, T, 4)
        dK_out_ptr,    # (N_rows, T, 4)
        M_chunk_ptr,   # (N_rows, C, 6) FP32 chunk Lie-algebra sum ONLY (O(T/BLOCK_T) HBM!)
        T_len,
        C_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Pass 1 of 2-pass chunked SRAM recompute backward (MHA): writes dQ_out, dK_out and ONLY
        M_chunk[row, chunk, 6] — ZERO full-sequence S_loc or (U_L, U_R) HBM storage!
        """
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        local_t = tl.arange(0, BLOCK_T)
        offs_t = chunk * BLOCK_T + local_t
        mask = offs_t < T_len

        base_c = row * C_len * 4 + chunk * 4
        oL0 = tl.load(OL_ptr + base_c + 0).to(tl.float32)
        oL1 = tl.load(OL_ptr + base_c + 1).to(tl.float32)
        oL2 = tl.load(OL_ptr + base_c + 2).to(tl.float32)
        oL3 = tl.load(OL_ptr + base_c + 3).to(tl.float32)
        oR0 = tl.load(OR_ptr + base_c + 0).to(tl.float32)
        oR1 = tl.load(OR_ptr + base_c + 1).to(tl.float32)
        oR2 = tl.load(OR_ptr + base_c + 2).to(tl.float32)
        oR3 = tl.load(OR_ptr + base_c + 3).to(tl.float32)

        base_u = row * T_len * 6 + offs_t * 6
        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        lL0, lL1, lL2, lL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        lR0, lR1, lR2, lR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        UL0, UL1, UL2, UL3 = _quat_mul_combine(oL0, oL1, oL2, oL3, lL0, lL1, lL2, lL3)
        UR0, UR1, UR2, UR3 = _quat_mul_combine(oR0, oR1, oR2, oR3, lR0, lR1, lR2, lR3)

        base4 = row * T_len * 4 + offs_t * 4
        qUL0, qUL1, qUL2, qUL3, qUR0, qUR1, qUR2, qUR3 = _spin4_local_bwd(
            Q_ptr, dQ_rot_ptr, dQ_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        kUL0, kUL1, kUL2, kUL3, kUR0, kUR1, kUR2, kUR3 = _spin4_local_bwd(
            K_ptr, dK_rot_ptr, dK_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        gUL0, gUL1, gUL2, gUL3 = qUL0 + kUL0, qUL1 + kUL1, qUL2 + kUL2, qUL3 + kUL3
        gUR0, gUR1, gUR2, gUR3 = qUR0 + kUR0, qUR1 + kUR1, qUR2 + kUR2, qUR3 + kUR3

        AL1 = tl.where(mask, -gUL0 * UL1 + gUL1 * UL0 - gUL2 * UL3 + gUL3 * UL2, 0.0)
        AL2 = tl.where(mask, -gUL0 * UL2 + gUL1 * UL3 + gUL2 * UL0 - gUL3 * UL1, 0.0)
        AL3 = tl.where(mask, -gUL0 * UL3 - gUL1 * UL2 + gUL2 * UL1 + gUL3 * UL0, 0.0)
        AR1 = tl.where(mask, -gUR0 * UR1 + gUR1 * UR0 - gUR2 * UR3 + gUR3 * UR2, 0.0)
        AR2 = tl.where(mask, -gUR0 * UR2 + gUR1 * UR3 + gUR2 * UR0 - gUR3 * UR1, 0.0)
        AR3 = tl.where(mask, -gUR0 * UR3 - gUR1 * UR2 + gUR2 * UR1 + gUR3 * UR0, 0.0)

        SL1 = tl.cumsum(AL1, axis=0, reverse=True)
        SL2 = tl.cumsum(AL2, axis=0, reverse=True)
        SL3 = tl.cumsum(AL3, axis=0, reverse=True)
        SR1 = tl.cumsum(AR1, axis=0, reverse=True)
        SR2 = tl.cumsum(AR2, axis=0, reverse=True)
        SR3 = tl.cumsum(AR3, axis=0, reverse=True)

        is_first = local_t == 0
        base_c6 = row * C_len * 6 + chunk * 6 + local_t * 0
        tl.store(M_chunk_ptr + base_c6 + 0, SL1, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 1, SL2, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 2, SL3, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 3, SR1, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 4, SR2, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 5, SR3, mask=is_first)

    @triton.jit
    def _spin4_chunk_recompute_bwd_pass2_kernel(
        U_ptr,         # (N_rows, T, 6)
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        OL_ptr,        # (N_rows, C, 4)
        OR_ptr,        # (N_rows, C, 4)
        dQ_rot_ptr,    # (N_rows, T, 4)
        dK_rot_ptr,    # (N_rows, T, 4)
        E_chunk_ptr,   # (N_rows, C, 6) exclusive suffix sum E_c = sum_{k>c} M_k
        dU_out_ptr,    # (N_rows, T, 6)
        T_len,
        C_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Pass 2 of 2-pass chunked SRAM recompute backward (MHA): recomputes chunk (U_L, U_R)
        and local suffix sum in SRAM, adds E_chunk, and pulls back to dU_out via exact Lie identity
        conj(U_{t-1}) = q_t * conj(U_t).
        """
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        offs_t = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs_t < T_len

        base_c = row * C_len * 4 + chunk * 4
        oL0 = tl.load(OL_ptr + base_c + 0).to(tl.float32)
        oL1 = tl.load(OL_ptr + base_c + 1).to(tl.float32)
        oL2 = tl.load(OL_ptr + base_c + 2).to(tl.float32)
        oL3 = tl.load(OL_ptr + base_c + 3).to(tl.float32)
        oR0 = tl.load(OR_ptr + base_c + 0).to(tl.float32)
        oR1 = tl.load(OR_ptr + base_c + 1).to(tl.float32)
        oR2 = tl.load(OR_ptr + base_c + 2).to(tl.float32)
        oR3 = tl.load(OR_ptr + base_c + 3).to(tl.float32)

        base_c6 = row * C_len * 6 + chunk * 6
        eL1 = tl.load(E_chunk_ptr + base_c6 + 0).to(tl.float32)
        eL2 = tl.load(E_chunk_ptr + base_c6 + 1).to(tl.float32)
        eL3 = tl.load(E_chunk_ptr + base_c6 + 2).to(tl.float32)
        eR1 = tl.load(E_chunk_ptr + base_c6 + 3).to(tl.float32)
        eR2 = tl.load(E_chunk_ptr + base_c6 + 4).to(tl.float32)
        eR3 = tl.load(E_chunk_ptr + base_c6 + 5).to(tl.float32)

        base_u = row * T_len * 6 + offs_t * 6
        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        lL0, lL1, lL2, lL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        lR0, lR1, lR2, lR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        UL0, UL1, UL2, UL3 = _quat_mul_combine(oL0, oL1, oL2, oL3, lL0, lL1, lL2, lL3)
        UR0, UR1, UR2, UR3 = _quat_mul_combine(oR0, oR1, oR2, oR3, lR0, lR1, lR2, lR3)

        base4 = row * T_len * 4 + offs_t * 4
        qUL0, qUL1, qUL2, qUL3, qUR0, qUR1, qUR2, qUR3 = _spin4_local_gU_only(
            Q_ptr, dQ_rot_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        kUL0, kUL1, kUL2, kUL3, kUR0, kUR1, kUR2, kUR3 = _spin4_local_gU_only(
            K_ptr, dK_rot_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        gUL0, gUL1, gUL2, gUL3 = qUL0 + kUL0, qUL1 + kUL1, qUL2 + kUL2, qUL3 + kUL3
        gUR0, gUR1, gUR2, gUR3 = qUR0 + kUR0, qUR1 + kUR1, qUR2 + kUR2, qUR3 + kUR3

        AL1 = tl.where(mask, -gUL0 * UL1 + gUL1 * UL0 - gUL2 * UL3 + gUL3 * UL2, 0.0)
        AL2 = tl.where(mask, -gUL0 * UL2 + gUL1 * UL3 + gUL2 * UL0 - gUL3 * UL1, 0.0)
        AL3 = tl.where(mask, -gUL0 * UL3 - gUL1 * UL2 + gUL2 * UL1 + gUL3 * UL0, 0.0)
        AR1 = tl.where(mask, -gUR0 * UR1 + gUR1 * UR0 - gUR2 * UR3 + gUR3 * UR2, 0.0)
        AR2 = tl.where(mask, -gUR0 * UR2 + gUR1 * UR3 + gUR2 * UR0 - gUR3 * UR1, 0.0)
        AR3 = tl.where(mask, -gUR0 * UR3 - gUR1 * UR2 + gUR2 * UR1 + gUR3 * UR0, 0.0)

        SL1 = tl.cumsum(AL1, axis=0, reverse=True) + eL1
        SL2 = tl.cumsum(AL2, axis=0, reverse=True) + eL2
        SL3 = tl.cumsum(AL3, axis=0, reverse=True) + eL3
        SR1 = tl.cumsum(AR1, axis=0, reverse=True) + eR1
        SR2 = tl.cumsum(AR2, axis=0, reverse=True) + eR2
        SR3 = tl.cumsum(AR3, axis=0, reverse=True) + eR3

        _su2_pullback_from_S_store(
            dU_out_ptr, base_u, mask, uL1, uL2, uL3, qL0, qL1, qL2, qL3,
            UL0, UL1, UL2, UL3, SL1, SL2, SL3, SIDE_OFFSET=0, USE_EXP=USE_EXP,
        )
        _su2_pullback_from_S_store(
            dU_out_ptr, base_u, mask, uR1, uR2, uR3, qR0, qR1, qR2, qR3,
            UR0, UR1, UR2, UR3, SR1, SR2, SR3, SIDE_OFFSET=3, USE_EXP=USE_EXP,
        )

    @triton.jit
    def _spin4_gqa_chunk_recompute_bwd_pass1_kernel(
        U_ptr,         # (N_rows, T, 6)
        Q_ptr,         # (N_rows, G, T, 4)
        K_ptr,         # (N_rows, T, 4)
        OL_ptr,        # (N_rows, C, 4)
        OR_ptr,        # (N_rows, C, 4)
        dQ_rot_ptr,    # (N_rows, G, T, 4)
        dK_rot_ptr,    # (N_rows, T, 4)
        dQ_out_ptr,    # (N_rows, G, T, 4)
        dK_out_ptr,    # (N_rows, T, 4)
        M_chunk_ptr,   # (N_rows, C, 6)
        T_len,
        C_len,
        G_GROUPS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Pass 1 of 2-pass chunked SRAM recompute backward (GQA)."""
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        local_t = tl.arange(0, BLOCK_T)
        offs_t = chunk * BLOCK_T + local_t
        mask = offs_t < T_len

        base_c = row * C_len * 4 + chunk * 4
        oL0 = tl.load(OL_ptr + base_c + 0).to(tl.float32)
        oL1 = tl.load(OL_ptr + base_c + 1).to(tl.float32)
        oL2 = tl.load(OL_ptr + base_c + 2).to(tl.float32)
        oL3 = tl.load(OL_ptr + base_c + 3).to(tl.float32)
        oR0 = tl.load(OR_ptr + base_c + 0).to(tl.float32)
        oR1 = tl.load(OR_ptr + base_c + 1).to(tl.float32)
        oR2 = tl.load(OR_ptr + base_c + 2).to(tl.float32)
        oR3 = tl.load(OR_ptr + base_c + 3).to(tl.float32)

        base_u = row * T_len * 6 + offs_t * 6
        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        lL0, lL1, lL2, lL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        lR0, lR1, lR2, lR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        UL0, UL1, UL2, UL3 = _quat_mul_combine(oL0, oL1, oL2, oL3, lL0, lL1, lL2, lL3)
        UR0, UR1, UR2, UR3 = _quat_mul_combine(oR0, oR1, oR2, oR3, lR0, lR1, lR2, lR3)

        base_k = row * T_len * 4 + offs_t * 4
        gUL0, gUL1, gUL2, gUL3, gUR0, gUR1, gUR2, gUR3 = _spin4_local_bwd(
            K_ptr, dK_rot_ptr, dK_out_ptr, base_k, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        for g in tl.static_range(G_GROUPS):
            base_qg = (row * G_GROUPS + g) * T_len * 4 + offs_t * 4
            qUL0, qUL1, qUL2, qUL3, qUR0, qUR1, qUR2, qUR3 = _spin4_local_bwd(
                Q_ptr, dQ_rot_ptr, dQ_out_ptr, base_qg, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
            )
            gUL0 = gUL0 + qUL0
            gUL1 = gUL1 + qUL1
            gUL2 = gUL2 + qUL2
            gUL3 = gUL3 + qUL3
            gUR0 = gUR0 + qUR0
            gUR1 = gUR1 + qUR1
            gUR2 = gUR2 + qUR2
            gUR3 = gUR3 + qUR3

        AL1 = tl.where(mask, -gUL0 * UL1 + gUL1 * UL0 - gUL2 * UL3 + gUL3 * UL2, 0.0)
        AL2 = tl.where(mask, -gUL0 * UL2 + gUL1 * UL3 + gUL2 * UL0 - gUL3 * UL1, 0.0)
        AL3 = tl.where(mask, -gUL0 * UL3 - gUL1 * UL2 + gUL2 * UL1 + gUL3 * UL0, 0.0)
        AR1 = tl.where(mask, -gUR0 * UR1 + gUR1 * UR0 - gUR2 * UR3 + gUR3 * UR2, 0.0)
        AR2 = tl.where(mask, -gUR0 * UR2 + gUR1 * UR3 + gUR2 * UR0 - gUR3 * UR1, 0.0)
        AR3 = tl.where(mask, -gUR0 * UR3 - gUR1 * UR2 + gUR2 * UR1 + gUR3 * UR0, 0.0)

        SL1 = tl.cumsum(AL1, axis=0, reverse=True)
        SL2 = tl.cumsum(AL2, axis=0, reverse=True)
        SL3 = tl.cumsum(AL3, axis=0, reverse=True)
        SR1 = tl.cumsum(AR1, axis=0, reverse=True)
        SR2 = tl.cumsum(AR2, axis=0, reverse=True)
        SR3 = tl.cumsum(AR3, axis=0, reverse=True)

        is_first = local_t == 0
        base_c6 = row * C_len * 6 + chunk * 6 + local_t * 0
        tl.store(M_chunk_ptr + base_c6 + 0, SL1, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 1, SL2, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 2, SL3, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 3, SR1, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 4, SR2, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 5, SR3, mask=is_first)

    @triton.jit
    def _spin4_gqa_chunk_recompute_bwd_pass2_kernel(
        U_ptr,         # (N_rows, T, 6)
        Q_ptr,         # (N_rows, G, T, 4)
        K_ptr,         # (N_rows, T, 4)
        OL_ptr,        # (N_rows, C, 4)
        OR_ptr,        # (N_rows, C, 4)
        dQ_rot_ptr,    # (N_rows, G, T, 4)
        dK_rot_ptr,    # (N_rows, T, 4)
        E_chunk_ptr,   # (N_rows, C, 6)
        dU_out_ptr,    # (N_rows, T, 6)
        T_len,
        C_len,
        G_GROUPS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Pass 2 of 2-pass chunked SRAM recompute backward (GQA)."""
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        offs_t = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs_t < T_len

        base_c = row * C_len * 4 + chunk * 4
        oL0 = tl.load(OL_ptr + base_c + 0).to(tl.float32)
        oL1 = tl.load(OL_ptr + base_c + 1).to(tl.float32)
        oL2 = tl.load(OL_ptr + base_c + 2).to(tl.float32)
        oL3 = tl.load(OL_ptr + base_c + 3).to(tl.float32)
        oR0 = tl.load(OR_ptr + base_c + 0).to(tl.float32)
        oR1 = tl.load(OR_ptr + base_c + 1).to(tl.float32)
        oR2 = tl.load(OR_ptr + base_c + 2).to(tl.float32)
        oR3 = tl.load(OR_ptr + base_c + 3).to(tl.float32)

        base_c6 = row * C_len * 6 + chunk * 6
        eL1 = tl.load(E_chunk_ptr + base_c6 + 0).to(tl.float32)
        eL2 = tl.load(E_chunk_ptr + base_c6 + 1).to(tl.float32)
        eL3 = tl.load(E_chunk_ptr + base_c6 + 2).to(tl.float32)
        eR1 = tl.load(E_chunk_ptr + base_c6 + 3).to(tl.float32)
        eR2 = tl.load(E_chunk_ptr + base_c6 + 4).to(tl.float32)
        eR3 = tl.load(E_chunk_ptr + base_c6 + 5).to(tl.float32)

        base_u = row * T_len * 6 + offs_t * 6
        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        lL0, lL1, lL2, lL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        lR0, lR1, lR2, lR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        UL0, UL1, UL2, UL3 = _quat_mul_combine(oL0, oL1, oL2, oL3, lL0, lL1, lL2, lL3)
        UR0, UR1, UR2, UR3 = _quat_mul_combine(oR0, oR1, oR2, oR3, lR0, lR1, lR2, lR3)

        base_k = row * T_len * 4 + offs_t * 4
        gUL0, gUL1, gUL2, gUL3, gUR0, gUR1, gUR2, gUR3 = _spin4_local_gU_only(
            K_ptr, dK_rot_ptr, base_k, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        for g in tl.static_range(G_GROUPS):
            base_qg = (row * G_GROUPS + g) * T_len * 4 + offs_t * 4
            qUL0, qUL1, qUL2, qUL3, qUR0, qUR1, qUR2, qUR3 = _spin4_local_gU_only(
                Q_ptr, dQ_rot_ptr, base_qg, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
            )
            gUL0 = gUL0 + qUL0
            gUL1 = gUL1 + qUL1
            gUL2 = gUL2 + qUL2
            gUL3 = gUL3 + qUL3
            gUR0 = gUR0 + qUR0
            gUR1 = gUR1 + qUR1
            gUR2 = gUR2 + qUR2
            gUR3 = gUR3 + qUR3

        AL1 = tl.where(mask, -gUL0 * UL1 + gUL1 * UL0 - gUL2 * UL3 + gUL3 * UL2, 0.0)
        AL2 = tl.where(mask, -gUL0 * UL2 + gUL1 * UL3 + gUL2 * UL0 - gUL3 * UL1, 0.0)
        AL3 = tl.where(mask, -gUL0 * UL3 - gUL1 * UL2 + gUL2 * UL1 + gUL3 * UL0, 0.0)
        AR1 = tl.where(mask, -gUR0 * UR1 + gUR1 * UR0 - gUR2 * UR3 + gUR3 * UR2, 0.0)
        AR2 = tl.where(mask, -gUR0 * UR2 + gUR1 * UR3 + gUR2 * UR0 - gUR3 * UR1, 0.0)
        AR3 = tl.where(mask, -gUR0 * UR3 - gUR1 * UR2 + gUR2 * UR1 + gUR3 * UR0, 0.0)

        SL1 = tl.cumsum(AL1, axis=0, reverse=True) + eL1
        SL2 = tl.cumsum(AL2, axis=0, reverse=True) + eL2
        SL3 = tl.cumsum(AL3, axis=0, reverse=True) + eL3
        SR1 = tl.cumsum(AR1, axis=0, reverse=True) + eR1
        SR2 = tl.cumsum(AR2, axis=0, reverse=True) + eR2
        SR3 = tl.cumsum(AR3, axis=0, reverse=True) + eR3

        _su2_pullback_from_S_store(
            dU_out_ptr, base_u, mask, uL1, uL2, uL3, qL0, qL1, qL2, qL3,
            UL0, UL1, UL2, UL3, SL1, SL2, SL3, SIDE_OFFSET=0, USE_EXP=USE_EXP,
        )
        _su2_pullback_from_S_store(
            dU_out_ptr, base_u, mask, uR1, uR2, uR3, qR0, qR1, qR2, qR3,
            UR0, UR1, UR2, UR3, SR1, SR2, SR3, SIDE_OFFSET=3, USE_EXP=USE_EXP,
        )

    @triton.jit
    def _spin4_chunk_scan_fwd_kernel(
        U_ptr,         # (N_rows, T, 6)
        UL_loc_ptr,    # (N_rows, T, 4) FP32 local inclusive chunk prefix
        UR_loc_ptr,    # (N_rows, T, 4) FP32 local inclusive chunk prefix
        PL_ptr,        # (N_rows, C, 4) FP32 chunk endpoint summary
        PR_ptr,        # (N_rows, C, 4) FP32 chunk endpoint summary
        T_len,
        C_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr = False,
    ):
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        local_t = tl.arange(0, BLOCK_T)
        offs_t = chunk * BLOCK_T + local_t
        mask = offs_t < T_len

        base_u = row * T_len * 6 + offs_t * 6
        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        # Out-of-bounds lanes have u=0 -> q=(1,0,0,0) identity, so endpoint lane BLOCK_T-1
        # automatically holds the exact product of all valid tokens in this chunk.
        UL0, UL1, UL2, UL3 = tl.associative_scan((qL0, qL1, qL2, qL3), axis=0, combine_fn=_quat_mul_combine)
        UR0, UR1, UR2, UR3 = tl.associative_scan((qR0, qR1, qR2, qR3), axis=0, combine_fn=_quat_mul_combine)

        base4 = row * T_len * 4 + offs_t * 4
        tl.store(UL_loc_ptr + base4 + 0, UL0, mask=mask)
        tl.store(UL_loc_ptr + base4 + 1, UL1, mask=mask)
        tl.store(UL_loc_ptr + base4 + 2, UL2, mask=mask)
        tl.store(UL_loc_ptr + base4 + 3, UL3, mask=mask)
        tl.store(UR_loc_ptr + base4 + 0, UR0, mask=mask)
        tl.store(UR_loc_ptr + base4 + 1, UR1, mask=mask)
        tl.store(UR_loc_ptr + base4 + 2, UR2, mask=mask)
        tl.store(UR_loc_ptr + base4 + 3, UR3, mask=mask)

        is_last = local_t == (BLOCK_T - 1)
        base_c = row * C_len * 4 + chunk * 4 + local_t * 0
        tl.store(PL_ptr + base_c + 0, UL0, mask=is_last)
        tl.store(PL_ptr + base_c + 1, UL1, mask=is_last)
        tl.store(PL_ptr + base_c + 2, UL2, mask=is_last)
        tl.store(PL_ptr + base_c + 3, UL3, mask=is_last)
        tl.store(PR_ptr + base_c + 0, UR0, mask=is_last)
        tl.store(PR_ptr + base_c + 1, UR1, mask=is_last)
        tl.store(PR_ptr + base_c + 2, UR2, mask=is_last)
        tl.store(PR_ptr + base_c + 3, UR3, mask=is_last)

    @triton.jit
    def _spin4_chunk_apply_fwd_kernel(
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        UL_ptr,        # (N_rows, T, 4) FP32 in-place local -> global
        UR_ptr,        # (N_rows, T, 4) FP32 in-place local -> global
        OL_ptr,        # (N_rows, C, 4) FP32 exclusive chunk offset O_c = prod_{k<c} P_k
        OR_ptr,        # (N_rows, C, 4) FP32 exclusive chunk offset
        Q_out_ptr,     # (N_rows, T, 4)
        K_out_ptr,     # (N_rows, T, 4)
        T_len,
        C_len,
        BLOCK_T: tl.constexpr,
    ):
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        offs_t = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs_t < T_len

        base_c = row * C_len * 4 + chunk * 4
        oL0 = tl.load(OL_ptr + base_c + 0).to(tl.float32)
        oL1 = tl.load(OL_ptr + base_c + 1).to(tl.float32)
        oL2 = tl.load(OL_ptr + base_c + 2).to(tl.float32)
        oL3 = tl.load(OL_ptr + base_c + 3).to(tl.float32)
        oR0 = tl.load(OR_ptr + base_c + 0).to(tl.float32)
        oR1 = tl.load(OR_ptr + base_c + 1).to(tl.float32)
        oR2 = tl.load(OR_ptr + base_c + 2).to(tl.float32)
        oR3 = tl.load(OR_ptr + base_c + 3).to(tl.float32)

        base4 = row * T_len * 4 + offs_t * 4
        lL0 = tl.load(UL_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        lL1 = tl.load(UL_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        lL2 = tl.load(UL_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        lL3 = tl.load(UL_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)
        lR0 = tl.load(UR_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        lR1 = tl.load(UR_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        lR2 = tl.load(UR_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        lR3 = tl.load(UR_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        # Left-multiply exclusive prefix offset: U_{cB+j} = O_c * U^loc_{c,j}
        UL0, UL1, UL2, UL3 = _quat_mul_combine(oL0, oL1, oL2, oL3, lL0, lL1, lL2, lL3)
        UR0, UR1, UR2, UR3 = _quat_mul_combine(oR0, oR1, oR2, oR3, lR0, lR1, lR2, lR3)

        tl.store(UL_ptr + base4 + 0, UL0, mask=mask)
        tl.store(UL_ptr + base4 + 1, UL1, mask=mask)
        tl.store(UL_ptr + base4 + 2, UL2, mask=mask)
        tl.store(UL_ptr + base4 + 3, UL3, mask=mask)
        tl.store(UR_ptr + base4 + 0, UR0, mask=mask)
        tl.store(UR_ptr + base4 + 1, UR1, mask=mask)
        tl.store(UR_ptr + base4 + 2, UR2, mask=mask)
        tl.store(UR_ptr + base4 + 3, UR3, mask=mask)

        _spin4_rot_store(Q_ptr, Q_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)
        _spin4_rot_store(K_ptr, K_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3)

    @triton.jit
    def _spin4_chunk_bwd_local_kernel(
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        UL_ptr,        # (N_rows, T, 4)
        UR_ptr,        # (N_rows, T, 4)
        dQ_rot_ptr,    # (N_rows, T, 4)
        dK_rot_ptr,    # (N_rows, T, 4)
        dQ_out_ptr,    # (N_rows, T, 4)
        dK_out_ptr,    # (N_rows, T, 4)
        S_loc_ptr,     # (N_rows, T, 6) FP32 local reverse cumsum [SL1..3, SR1..3]
        M_chunk_ptr,   # (N_rows, C, 6) FP32 chunk total Lie-algebra sum
        T_len,
        C_len,
        BLOCK_T: tl.constexpr,
    ):
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        local_t = tl.arange(0, BLOCK_T)
        offs_t = chunk * BLOCK_T + local_t
        mask = offs_t < T_len
        base4 = row * T_len * 4 + offs_t * 4

        UL0 = tl.load(UL_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        UL1 = tl.load(UL_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        UL2 = tl.load(UL_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        UL3 = tl.load(UL_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)
        UR0 = tl.load(UR_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        UR1 = tl.load(UR_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        UR2 = tl.load(UR_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        UR3 = tl.load(UR_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        qUL0, qUL1, qUL2, qUL3, qUR0, qUR1, qUR2, qUR3 = _spin4_local_bwd(
            Q_ptr, dQ_rot_ptr, dQ_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )
        kUL0, kUL1, kUL2, kUL3, kUR0, kUR1, kUR2, kUR3 = _spin4_local_bwd(
            K_ptr, dK_rot_ptr, dK_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3
        )

        gUL0, gUL1, gUL2, gUL3 = qUL0 + kUL0, qUL1 + kUL1, qUL2 + kUL2, qUL3 + kUL3
        gUR0, gUR1, gUR2, gUR3 = qUR0 + kUR0, qUR1 + kUR1, qUR2 + kUR2, qUR3 + kUR3

        AL1 = tl.where(mask, -gUL0 * UL1 + gUL1 * UL0 - gUL2 * UL3 + gUL3 * UL2, 0.0)
        AL2 = tl.where(mask, -gUL0 * UL2 + gUL1 * UL3 + gUL2 * UL0 - gUL3 * UL1, 0.0)
        AL3 = tl.where(mask, -gUL0 * UL3 - gUL1 * UL2 + gUL2 * UL1 + gUL3 * UL0, 0.0)
        AR1 = tl.where(mask, -gUR0 * UR1 + gUR1 * UR0 - gUR2 * UR3 + gUR3 * UR2, 0.0)
        AR2 = tl.where(mask, -gUR0 * UR2 + gUR1 * UR3 + gUR2 * UR0 - gUR3 * UR1, 0.0)
        AR3 = tl.where(mask, -gUR0 * UR3 - gUR1 * UR2 + gUR2 * UR1 + gUR3 * UR0, 0.0)

        SL1 = tl.cumsum(AL1, axis=0, reverse=True)
        SL2 = tl.cumsum(AL2, axis=0, reverse=True)
        SL3 = tl.cumsum(AL3, axis=0, reverse=True)
        SR1 = tl.cumsum(AR1, axis=0, reverse=True)
        SR2 = tl.cumsum(AR2, axis=0, reverse=True)
        SR3 = tl.cumsum(AR3, axis=0, reverse=True)

        base6 = row * T_len * 6 + offs_t * 6
        tl.store(S_loc_ptr + base6 + 0, SL1, mask=mask)
        tl.store(S_loc_ptr + base6 + 1, SL2, mask=mask)
        tl.store(S_loc_ptr + base6 + 2, SL3, mask=mask)
        tl.store(S_loc_ptr + base6 + 3, SR1, mask=mask)
        tl.store(S_loc_ptr + base6 + 4, SR2, mask=mask)
        tl.store(S_loc_ptr + base6 + 5, SR3, mask=mask)

        is_first = local_t == 0
        base_c6 = row * C_len * 6 + chunk * 6 + local_t * 0
        tl.store(M_chunk_ptr + base_c6 + 0, SL1, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 1, SL2, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 2, SL3, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 3, SR1, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 4, SR2, mask=is_first)
        tl.store(M_chunk_ptr + base_c6 + 5, SR3, mask=is_first)

    @triton.jit
    def _su2_chunk_pullback_store(
        U_ptr, dU_out_ptr, U_src_ptr,
        base_u, prev_base4, mask, prev_mask,
        U0, U1, U2, U3, S1, S2, S3,
        SIDE_OFFSET: tl.constexpr,
        USE_EXP: tl.constexpr = False,
    ):
        G0 = -S1 * U1 - S2 * U2 - S3 * U3
        G1 = S1 * U0 + S2 * U3 - S3 * U2
        G2 = -S1 * U3 + S2 * U0 + S3 * U1
        G3 = S1 * U2 - S2 * U1 + S3 * U0

        P0 = tl.where(prev_mask, tl.load(U_src_ptr + prev_base4 + 0, mask=prev_mask, other=1.0).to(tl.float32), 1.0)
        P1 = tl.where(prev_mask, tl.load(U_src_ptr + prev_base4 + 1, mask=prev_mask, other=0.0).to(tl.float32), 0.0)
        P2 = tl.where(prev_mask, tl.load(U_src_ptr + prev_base4 + 2, mask=prev_mask, other=0.0).to(tl.float32), 0.0)
        P3 = tl.where(prev_mask, tl.load(U_src_ptr + prev_base4 + 3, mask=prev_mask, other=0.0).to(tl.float32), 0.0)

        dq0 = P0 * G0 + P1 * G1 + P2 * G2 + P3 * G3
        dq1 = P0 * G1 - P1 * G0 - P2 * G3 + P3 * G2
        dq2 = P0 * G2 + P1 * G3 - P2 * G0 - P3 * G1
        dq3 = P0 * G3 - P1 * G2 + P2 * G1 - P3 * G0

        u1 = tl.load(U_ptr + base_u + SIDE_OFFSET + 0, mask=mask, other=0.0).to(tl.float32)
        u2 = tl.load(U_ptr + base_u + SIDE_OFFSET + 1, mask=mask, other=0.0).to(tl.float32)
        u3 = tl.load(U_ptr + base_u + SIDE_OFFSET + 2, mask=mask, other=0.0).to(tl.float32)
        if USE_EXP:
            t2 = u1 * u1 + u2 * u2 + u3 * u3
            small = t2 < 1e-8
            safe_t2 = tl.where(small, 1.0, t2)
            theta = tl.sqrt(safe_t2)
            sinc = tl.where(small, 1.0 - t2 / 6.0 + (t2 * t2) / 120.0, tl.sin(theta) / theta)
            cos_t = tl.where(small, 1.0 - 0.5 * t2 + (t2 * t2) / 24.0, tl.cos(theta))
            gamma = tl.where(small, -1.0 / 3.0 + t2 / 30.0 - (t2 * t2) / 840.0, (cos_t - sinc) / safe_t2)
            dot_wv = dq1 * u1 + dq2 * u2 + dq3 * u3
            coeff = gamma * dot_wv - sinc * dq0
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 0, sinc * dq1 + coeff * u1, mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 1, sinc * dq2 + coeff * u2, mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 2, sinc * dq3 + coeff * u3, mask=mask)
        else:
            q0 = tl.rsqrt(1.0 + u1 * u1 + u2 * u2 + u3 * u3)
            q1, q2, q3 = q0 * u1, q0 * u2, q0 * u3
            dot = dq0 * q0 + dq1 * q1 + dq2 * q2 + dq3 * q3

            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 0, q0 * (dq1 - dot * q1), mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 1, q0 * (dq2 - dot * q2), mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 2, q0 * (dq3 - dot * q3), mask=mask)

    @triton.jit
    def _spin4_chunk_bwd_finish_kernel(
        U_ptr,         # (N_rows, T, 6)
        UL_ptr,        # (N_rows, T, 4)
        UR_ptr,        # (N_rows, T, 4)
        S_loc_ptr,     # (N_rows, T, 6)
        E_chunk_ptr,   # (N_rows, C, 6) exclusive suffix sum E_c = sum_{k>c} M_k
        dU_out_ptr,    # (N_rows, T, 6)
        T_len,
        C_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr = False,
    ):
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        offs_t = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs_t < T_len
        base4 = row * T_len * 4 + offs_t * 4
        base6 = row * T_len * 6 + offs_t * 6
        base_c6 = row * C_len * 6 + chunk * 6

        eL1 = tl.load(E_chunk_ptr + base_c6 + 0).to(tl.float32)
        eL2 = tl.load(E_chunk_ptr + base_c6 + 1).to(tl.float32)
        eL3 = tl.load(E_chunk_ptr + base_c6 + 2).to(tl.float32)
        eR1 = tl.load(E_chunk_ptr + base_c6 + 3).to(tl.float32)
        eR2 = tl.load(E_chunk_ptr + base_c6 + 4).to(tl.float32)
        eR3 = tl.load(E_chunk_ptr + base_c6 + 5).to(tl.float32)

        SL1 = tl.load(S_loc_ptr + base6 + 0, mask=mask, other=0.0).to(tl.float32) + eL1
        SL2 = tl.load(S_loc_ptr + base6 + 1, mask=mask, other=0.0).to(tl.float32) + eL2
        SL3 = tl.load(S_loc_ptr + base6 + 2, mask=mask, other=0.0).to(tl.float32) + eL3
        SR1 = tl.load(S_loc_ptr + base6 + 3, mask=mask, other=0.0).to(tl.float32) + eR1
        SR2 = tl.load(S_loc_ptr + base6 + 4, mask=mask, other=0.0).to(tl.float32) + eR2
        SR3 = tl.load(S_loc_ptr + base6 + 5, mask=mask, other=0.0).to(tl.float32) + eR3

        UL0 = tl.load(UL_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        UL1 = tl.load(UL_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        UL2 = tl.load(UL_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        UL3 = tl.load(UL_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)
        UR0 = tl.load(UR_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        UR1 = tl.load(UR_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        UR2 = tl.load(UR_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        UR3 = tl.load(UR_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        prev_t = tl.maximum(offs_t - 1, 0)
        prev_mask = (offs_t > 0) & mask
        prev_base4 = row * T_len * 4 + prev_t * 4

        _su2_chunk_pullback_store(
            U_ptr, dU_out_ptr, UL_ptr, base6, prev_base4, mask, prev_mask,
            UL0, UL1, UL2, UL3, SL1, SL2, SL3, SIDE_OFFSET=0, USE_EXP=USE_EXP,
        )
        _su2_chunk_pullback_store(
            U_ptr, dU_out_ptr, UR_ptr, base6, prev_base4, mask, prev_mask,
            UR0, UR1, UR2, UR3, SR1, SR2, SR3, SIDE_OFFSET=3, USE_EXP=USE_EXP,
        )

    @triton.jit
    def _tanh_safe(x):
        """Overflow-free FP32 tanh portable across all Triton versions."""
        e2 = tl.exp(-2.0 * tl.abs(x))
        return tl.where(x >= 0.0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2))

    @triton.jit
    def _pin4_mul_combine(
        aL0, aL1, aL2, aL3, aR0, aR1, aR2, aR3, aP,
        bL0, bL1, bL2, bL3, bR0, bR1, bR2, bR3, bP,
    ):
        """Exact strictly associative Pin(4) semidirect product combine op for tl.associative_scan."""
        pos = aP >= 0.0
        eL0 = tl.where(pos, bL0, bR0)
        eL1 = tl.where(pos, bL1, bR1)
        eL2 = tl.where(pos, bL2, bR2)
        eL3 = tl.where(pos, bL3, bR3)
        eR0 = tl.where(pos, bR0, bL0)
        eR1 = tl.where(pos, bR1, bL1)
        eR2 = tl.where(pos, bR2, bL2)
        eR3 = tl.where(pos, bR3, bL3)
        cL0, cL1, cL2, cL3 = _quat_mul_combine(aL0, aL1, aL2, aL3, eL0, eL1, eL2, eL3)
        cR0, cR1, cR2, cR3 = _quat_mul_combine(aR0, aR1, aR2, aR3, eR0, eR1, eR2, eR3)
        return cL0, cL1, cL2, cL3, cR0, cR1, cR2, cR3, aP * bP

    @triton.jit
    def _pin4_rot_store(src_ptr, dst_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3, UP):
        """Apply R_{(UL, UR, UP)}(v) = UL * (v0, UP*v1, UP*v2, UP*v3) * conj(UR) and store."""
        v0 = tl.load(src_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(src_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32) * UP
        v2 = tl.load(src_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32) * UP
        v3 = tl.load(src_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32) * UP

        t0 = UL0 * v0 - UL1 * v1 - UL2 * v2 - UL3 * v3
        t1 = UL0 * v1 + UL1 * v0 + UL2 * v3 - UL3 * v2
        t2 = UL0 * v2 - UL1 * v3 + UL2 * v0 + UL3 * v1
        t3 = UL0 * v3 + UL1 * v2 - UL2 * v1 + UL3 * v0

        r0 = t0 * UR0 + t1 * UR1 + t2 * UR2 + t3 * UR3
        r1 = -t0 * UR1 + t1 * UR0 - t2 * UR3 + t3 * UR2
        r2 = -t0 * UR2 + t1 * UR3 + t2 * UR0 - t3 * UR1
        r3 = -t0 * UR3 - t1 * UR2 + t2 * UR1 + t3 * UR0

        tl.store(dst_ptr + base4 + 0, r0, mask=mask)
        tl.store(dst_ptr + base4 + 1, r1, mask=mask)
        tl.store(dst_ptr + base4 + 2, r2, mask=mask)
        tl.store(dst_ptr + base4 + 3, r3, mask=mask)

    @triton.jit
    def _pin4_local_bwd(v_ptr, dr_ptr, dv_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3, UP):
        """Compute local Pin(4) adjoints dv, gUL, gUR, and gP_apply for one rotated tensor."""
        v0 = tl.load(v_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(v_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(v_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(v_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        r0 = tl.load(dr_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(dr_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(dr_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(dr_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        # d_vtilde = conj(UL) * dr * UR
        a0 = UL0 * r0 + UL1 * r1 + UL2 * r2 + UL3 * r3
        a1 = UL0 * r1 - UL1 * r0 - UL2 * r3 + UL3 * r2
        a2 = UL0 * r2 + UL1 * r3 - UL2 * r0 - UL3 * r1
        a3 = UL0 * r3 - UL1 * r2 + UL2 * r1 - UL3 * r0
        dt0 = a0 * UR0 - a1 * UR1 - a2 * UR2 - a3 * UR3
        dt1 = a0 * UR1 + a1 * UR0 + a2 * UR3 - a3 * UR2
        dt2 = a0 * UR2 - a1 * UR3 + a2 * UR0 + a3 * UR1
        dt3 = a0 * UR3 + a1 * UR2 - a2 * UR1 + a3 * UR0

        tl.store(dv_ptr + base4 + 0, dt0, mask=mask)
        tl.store(dv_ptr + base4 + 1, dt1 * UP, mask=mask)
        tl.store(dv_ptr + base4 + 2, dt2 * UP, mask=mask)
        tl.store(dv_ptr + base4 + 3, dt3 * UP, mask=mask)

        gP_apply = dt1 * v1 + dt2 * v2 + dt3 * v3

        vt1, vt2, vt3 = v1 * UP, v2 * UP, v3 * UP
        # gUL = dr * UR * conj(v_tilde)
        b0 = r0 * UR0 - r1 * UR1 - r2 * UR2 - r3 * UR3
        b1 = r0 * UR1 + r1 * UR0 + r2 * UR3 - r3 * UR2
        b2 = r0 * UR2 - r1 * UR3 + r2 * UR0 + r3 * UR1
        b3 = r0 * UR3 + r1 * UR2 - r2 * UR1 + r3 * UR0
        gUL0 = b0 * v0 + b1 * vt1 + b2 * vt2 + b3 * vt3
        gUL1 = -b0 * vt1 + b1 * v0 - b2 * vt3 + b3 * vt2
        gUL2 = -b0 * vt2 + b1 * vt3 + b2 * v0 - b3 * vt1
        gUL3 = -b0 * vt3 - b1 * vt2 + b2 * vt1 + b3 * v0

        # gUR = conj(dr) * UL * v_tilde
        c0 = r0 * UL0 + r1 * UL1 + r2 * UL2 + r3 * UL3
        c1 = r0 * UL1 - r1 * UL0 - r2 * UL3 + r3 * UL2
        c2 = r0 * UL2 + r1 * UL3 - r2 * UL0 - r3 * UL1
        c3 = r0 * UL3 - r1 * UL2 + r2 * UL1 - r3 * UL0
        gUR0 = c0 * v0 - c1 * vt1 - c2 * vt2 - c3 * vt3
        gUR1 = c0 * vt1 + c1 * v0 + c2 * vt3 - c3 * vt2
        gUR2 = c0 * vt2 - c1 * vt3 + c2 * v0 + c3 * vt1
        gUR3 = c0 * vt3 + c1 * vt2 - c2 * vt1 + c3 * v0
        return gUL0, gUL1, gUL2, gUL3, gUR0, gUR1, gUR2, gUR3, gP_apply

    @triton.jit
    def _pin4_fwd_recompute_kernel(
        U_ptr,         # (N_rows, T, 6)
        PL_ptr,        # (N_rows, T) parity logits
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        Q_out_ptr,     # (N_rows, T, 4)
        K_out_ptr,     # (N_rows, T, 4)
        T_len,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Fused single-block Triton SRAM forward for Pin(4) -> O(4) (det = +-1)."""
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
        p_logit = tl.load(PL_ptr + row * T_len + offs_t, mask=mask, other=1.0).to(tl.float32)
        p_hard = tl.where(mask, tl.where(p_logit >= 0.0, 1.0, -1.0), 1.0)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3, UP = tl.associative_scan(
            (qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, p_hard),
            axis=0,
            combine_fn=_pin4_mul_combine,
        )
        base4 = row * T_len * 4 + offs_t * 4
        _pin4_rot_store(Q_ptr, Q_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3, UP)
        _pin4_rot_store(K_ptr, K_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3, UP)

    @triton.jit
    def _pin4_vjp_store(dU_out_ptr, base_u, mask, u1, u2, u3, q0, q1, q2, q3, dq0, dq1, dq2, dq3,
                        SIDE_OFFSET: tl.constexpr, USE_EXP: tl.constexpr):
        if USE_EXP:
            t2 = u1 * u1 + u2 * u2 + u3 * u3
            small = t2 < 1e-8
            safe_t2 = tl.where(small, 1.0, t2)
            theta = tl.sqrt(safe_t2)
            sinc = tl.where(small, 1.0 - t2 / 6.0 + (t2 * t2) / 120.0, tl.sin(theta) / theta)
            cos_t = tl.where(small, 1.0 - 0.5 * t2 + (t2 * t2) / 24.0, tl.cos(theta))
            gamma = tl.where(small, -1.0 / 3.0 + t2 / 30.0 - (t2 * t2) / 840.0, (cos_t - sinc) / safe_t2)
            dot_wv = dq1 * u1 + dq2 * u2 + dq3 * u3
            coeff = gamma * dot_wv - sinc * dq0
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 0, sinc * dq1 + coeff * u1, mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 1, sinc * dq2 + coeff * u2, mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 2, sinc * dq3 + coeff * u3, mask=mask)
        else:
            dot = dq0 * q0 + dq1 * q1 + dq2 * q2 + dq3 * q3
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 0, q0 * (dq1 - dot * q1), mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 1, q0 * (dq2 - dot * q2), mask=mask)
            tl.store(dU_out_ptr + base_u + SIDE_OFFSET + 2, q0 * (dq3 - dot * q3), mask=mask)

    @triton.jit
    def _pin4_bwd_recompute_kernel(
        U_ptr,         # (N_rows, T, 6)
        PL_ptr,        # (N_rows, T)
        Q_ptr,         # (N_rows, T, 4)
        K_ptr,         # (N_rows, T, 4)
        dQ_rot_ptr,    # (N_rows, T, 4)
        dK_rot_ptr,    # (N_rows, T, 4)
        dU_out_ptr,    # (N_rows, T, 6)
        dPL_out_ptr,   # (N_rows, T)
        dQ_out_ptr,    # (N_rows, T, 4)
        dK_out_ptr,    # (N_rows, T, 4)
        T_len,
        INV_TEMP,
        BLOCK_T: tl.constexpr,
        USE_EXP: tl.constexpr,
    ):
        """Exact single-pass SRAM recompute backward for Pin(4) -> O(4) using our semidirect-product
        Lie-algebra adjoint + exact parity STE reverse-cumsum theorem (zero HBM saved frames).
        """
        row = tl.program_id(0)
        offs_t = tl.arange(0, BLOCK_T)
        mask = offs_t < T_len

        base_u = row * T_len * 6 + offs_t * 6
        base4 = row * T_len * 4 + offs_t * 4
        base_p = row * T_len + offs_t

        uL1 = tl.load(U_ptr + base_u + 0, mask=mask, other=0.0).to(tl.float32)
        uL2 = tl.load(U_ptr + base_u + 1, mask=mask, other=0.0).to(tl.float32)
        uL3 = tl.load(U_ptr + base_u + 2, mask=mask, other=0.0).to(tl.float32)
        uR1 = tl.load(U_ptr + base_u + 3, mask=mask, other=0.0).to(tl.float32)
        uR2 = tl.load(U_ptr + base_u + 4, mask=mask, other=0.0).to(tl.float32)
        uR3 = tl.load(U_ptr + base_u + 5, mask=mask, other=0.0).to(tl.float32)
        p_logit = tl.load(PL_ptr + base_p, mask=mask, other=1.0).to(tl.float32)
        p_hard = tl.where(mask, tl.where(p_logit >= 0.0, 1.0, -1.0), 1.0)

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3, UP = tl.associative_scan(
            (qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, p_hard),
            axis=0,
            combine_fn=_pin4_mul_combine,
        )

        qUL0, qUL1, qUL2, qUL3, qUR0, qUR1, qUR2, qUR3, qGP = _pin4_local_bwd(
            Q_ptr, dQ_rot_ptr, dQ_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3, UP
        )
        kUL0, kUL1, kUL2, kUL3, kUR0, kUR1, kUR2, kUR3, kGP = _pin4_local_bwd(
            K_ptr, dK_rot_ptr, dK_out_ptr, base4, mask, UL0, UL1, UL2, UL3, UR0, UR1, UR2, UR3, UP
        )
        gUL0, gUL1, gUL2, gUL3 = qUL0 + kUL0, qUL1 + kUL1, qUL2 + kUL2, qUL3 + kUL3
        gUR0, gUR1, gUR2, gUR3 = qUR0 + kUR0, qUR1 + kUR1, qUR2 + kUR2, qUR3 + kUR3
        gP_apply = qGP + kGP

        # Left-invariant Lie-algebra suffix sums (exact for Pin(4) since left action preserves L/R!)
        AL1 = tl.where(mask, -gUL0 * UL1 + gUL1 * UL0 - gUL2 * UL3 + gUL3 * UL2, 0.0)
        AL2 = tl.where(mask, -gUL0 * UL2 + gUL1 * UL3 + gUL2 * UL0 - gUL3 * UL1, 0.0)
        AL3 = tl.where(mask, -gUL0 * UL3 - gUL1 * UL2 + gUL2 * UL1 + gUL3 * UL0, 0.0)
        AR1 = tl.where(mask, -gUR0 * UR1 + gUR1 * UR0 - gUR2 * UR3 + gUR3 * UR2, 0.0)
        AR2 = tl.where(mask, -gUR0 * UR2 + gUR1 * UR3 + gUR2 * UR0 - gUR3 * UR1, 0.0)
        AR3 = tl.where(mask, -gUR0 * UR3 - gUR1 * UR2 + gUR2 * UR1 + gUR3 * UR0, 0.0)

        SL1 = tl.cumsum(AL1, axis=0, reverse=True)
        SL2 = tl.cumsum(AL2, axis=0, reverse=True)
        SL3 = tl.cumsum(AL3, axis=0, reverse=True)
        SR1 = tl.cumsum(AR1, axis=0, reverse=True)
        SR2 = tl.cumsum(AR2, axis=0, reverse=True)
        SR3 = tl.cumsum(AR3, axis=0, reverse=True)

        # GL = (0, SL) * UL, HL = conj(UL) * GL
        GL0 = -SL1 * UL1 - SL2 * UL2 - SL3 * UL3
        GL1 = SL1 * UL0 + SL2 * UL3 - SL3 * UL2
        GL2 = -SL1 * UL3 + SL2 * UL0 + SL3 * UL1
        GL3 = SL1 * UL2 - SL2 * UL1 + SL3 * UL0
        HL0 = UL0 * GL0 + UL1 * GL1 + UL2 * GL2 + UL3 * GL3
        HL1 = UL0 * GL1 - UL1 * GL0 - UL2 * GL3 + UL3 * GL2
        HL2 = UL0 * GL2 + UL1 * GL3 - UL2 * GL0 - UL3 * GL1
        HL3 = UL0 * GL3 - UL1 * GL2 + UL2 * GL1 - UL3 * GL0

        GR0 = -SR1 * UR1 - SR2 * UR2 - SR3 * UR3
        GR1 = SR1 * UR0 + SR2 * UR3 - SR3 * UR2
        GR2 = -SR1 * UR3 + SR2 * UR0 + SR3 * UR1
        GR3 = SR1 * UR2 - SR2 * UR1 + SR3 * UR0
        HR0 = UR0 * GR0 + UR1 * GR1 + UR2 * GR2 + UR3 * GR3
        HR1 = UR0 * GR1 - UR1 * GR0 - UR2 * GR3 + UR3 * GR2
        HR2 = UR0 * GR2 + UR1 * GR3 - UR2 * GR0 - UR3 * GR1
        HR3 = UR0 * GR3 - UR1 * GR2 + UR2 * GR1 - UR3 * GR0

        P_prev = UP * p_hard
        pos_prev = P_prev >= 0.0
        eL0 = tl.where(pos_prev, qL0, qR0)
        eL1 = tl.where(pos_prev, qL1, qR1)
        eL2 = tl.where(pos_prev, qL2, qR2)
        eL3 = tl.where(pos_prev, qL3, qR3)
        eR0 = tl.where(pos_prev, qR0, qL0)
        eR1 = tl.where(pos_prev, qR1, qL1)
        eR2 = tl.where(pos_prev, qR2, qL2)
        eR3 = tl.where(pos_prev, qR3, qL3)

        # g_tilde_L = eL * HL = conj(U_{L,t-1}) * GL; g_tilde_R = eR * HR
        gtL0 = eL0 * HL0 - eL1 * HL1 - eL2 * HL2 - eL3 * HL3
        gtL1 = eL0 * HL1 + eL1 * HL0 + eL2 * HL3 - eL3 * HL2
        gtL2 = eL0 * HL2 - eL1 * HL3 + eL2 * HL0 + eL3 * HL1
        gtL3 = eL0 * HL3 + eL1 * HL2 - eL2 * HL1 + eL3 * HL0

        gtR0 = eR0 * HR0 - eR1 * HR1 - eR2 * HR2 - eR3 * HR3
        gtR1 = eR0 * HR1 + eR1 * HR0 + eR2 * HR3 - eR3 * HR2
        gtR2 = eR0 * HR2 - eR1 * HR3 + eR2 * HR0 + eR3 * HR1
        gtR3 = eR0 * HR3 + eR1 * HR2 - eR2 * HR1 + eR3 * HR0

        dqL0 = tl.where(pos_prev, gtL0, gtR0)
        dqL1 = tl.where(pos_prev, gtL1, gtR1)
        dqL2 = tl.where(pos_prev, gtL2, gtR2)
        dqL3 = tl.where(pos_prev, gtL3, gtR3)
        dqR0 = tl.where(pos_prev, gtR0, gtL0)
        dqR1 = tl.where(pos_prev, gtR1, gtL1)
        dqR2 = tl.where(pos_prev, gtR2, gtL2)
        dqR3 = tl.where(pos_prev, gtR3, gtL3)

        _pin4_vjp_store(dU_out_ptr, base_u, mask, uL1, uL2, uL3, qL0, qL1, qL2, qL3,
                        dqL0, dqL1, dqL2, dqL3, SIDE_OFFSET=0, USE_EXP=USE_EXP)
        _pin4_vjp_store(dU_out_ptr, base_u, mask, uR1, uR2, uR3, qR0, qR1, qR2, qR3,
                        dqR0, dqR1, dqR2, dqR3, SIDE_OFFSET=3, USE_EXP=USE_EXP)

        # Exact parity STE adjoint reverse-cumsum theorem:
        #   C_t = P_{t-1} * 0.5 * <gtL_t - gtR_t, qL_t - qR_t> (t > 0)
        #   T_k = reverse_cumsum(UP * gP_apply + C)_k - C_k
        #   dp_k = p_hard_k * T_k
        gP_swap_prev = 0.5 * (
            (gtL0 - gtR0) * (qL0 - qR0)
            + (gtL1 - gtR1) * (qL1 - qR1)
            + (gtL2 - gtR2) * (qL2 - qR2)
            + (gtL3 - gtR3) * (qL3 - qR3)
        )
        B_apply = tl.where(mask, UP * gP_apply, 0.0)
        C_swap = tl.where(mask & (offs_t > 0), P_prev * gP_swap_prev, 0.0)
        T_p = tl.cumsum(B_apply + C_swap, axis=0, reverse=True) - C_swap
        dp = p_hard * T_p
        th = _tanh_safe(p_logit * INV_TEMP)
        d_logit = dp * (1.0 - th * th) * INV_TEMP
        tl.store(dPL_out_ptr + base_p, d_logit, mask=mask)

    @triton.jit
    def _spin4_decode_step_kernel(
        raw_ptr,        # (B * hs, n_blk, 6)
        gate_ptr,       # (B * hs,) or dummy
        omega_ptr,      # (n_blk,) or dummy
        bias_ptr,       # (hs, n_blk, 6) or dummy
        prev_UL_ptr,    # (B * hs, n_blk, 4)
        prev_UR_ptr,    # (B * hs, n_blk, 4)
        q_in_ptr,       # (B * hs, G, n_blk, 4)
        k_in_ptr,       # (B * hs, n_blk, 4)
        q_out_ptr,      # (B * hs, G, n_blk, 4)
        k_out_ptr,      # (B * hs, n_blk, 4)
        next_UL_ptr,    # (B * hs, n_blk, 4)
        next_UR_ptr,    # (B * hs, n_blk, 4)
        hs_len,
        n_blk,
        max_delta,
        G_GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        USE_EXP: tl.constexpr,
        ISOTROPIC: tl.constexpr,
        HAS_GATE: tl.constexpr,
        HAS_OMEGA: tl.constexpr,
        HAS_ROPE_BIAS: tl.constexpr,
        ABELIAN_ONLY: tl.constexpr,
    ):
        """Item 4b: 1-launch fused single-token (T=1) Spin(4) KV-cache decode kernel.

        Fuses generator squash (tanh or isotropic_ball_squash), optional boundary gate,
        optional RoPE bias, SU(2) exp/cayley lift, cumulative quaternion state update,
        and Q/K 4D frame rotations (MHA & GQA) into a single SRAM kernel launch!
        """
        bh = tl.program_id(0)
        offs_m = tl.arange(0, BLOCK_M)
        mask = offs_m < n_blk

        if HAS_GATE:
            gl = tl.load(gate_ptr + bh).to(tl.float32)
            gate = 1.0 / (1.0 + tl.exp(-gl))
        else:
            gate = 1.0

        if HAS_OMEGA:
            rad = tl.load(omega_ptr + offs_m, mask=mask, other=max_delta).to(tl.float32)
        else:
            rad = max_delta

        base6 = bh * n_blk * 6 + offs_m * 6
        rL1 = tl.load(raw_ptr + base6 + 0, mask=mask, other=0.0).to(tl.float32)
        rL2 = tl.load(raw_ptr + base6 + 1, mask=mask, other=0.0).to(tl.float32)
        rL3 = tl.load(raw_ptr + base6 + 2, mask=mask, other=0.0).to(tl.float32)
        rR1 = tl.load(raw_ptr + base6 + 3, mask=mask, other=0.0).to(tl.float32)
        rR2 = tl.load(raw_ptr + base6 + 4, mask=mask, other=0.0).to(tl.float32)
        rR3 = tl.load(raw_ptr + base6 + 5, mask=mask, other=0.0).to(tl.float32)

        if ISOTROPIC:
            nL2 = rL1 * rL1 + rL2 * rL2 + rL3 * rL3
            sL = nL2 < 1e-8
            rL = tl.sqrt(tl.where(sL, 1.0, nL2))
            scL = tl.where(sL, 1.0 - nL2 / 3.0 + (2.0 / 15.0) * (nL2 * nL2), _tanh_safe(rL) / rL) * rad * gate
            uL1, uL2, uL3 = rL1 * scL, rL2 * scL, rL3 * scL

            nR2 = rR1 * rR1 + rR2 * rR2 + rR3 * rR3
            sR = nR2 < 1e-8
            rR = tl.sqrt(tl.where(sR, 1.0, nR2))
            scR = tl.where(sR, 1.0 - nR2 / 3.0 + (2.0 / 15.0) * (nR2 * nR2), _tanh_safe(rR) / rR) * rad * gate
            uR1, uR2, uR3 = rR1 * scR, rR2 * scR, rR3 * scR
        else:
            rg = rad * gate
            uL1 = rg * _tanh_safe(rL1)
            uL2 = rg * _tanh_safe(rL2)
            uL3 = rg * _tanh_safe(rL3)
            uR1 = rg * _tanh_safe(rR1)
            uR2 = rg * _tanh_safe(rR2)
            uR3 = rg * _tanh_safe(rR3)

        if HAS_ROPE_BIAS:
            h_idx = bh % hs_len
            b_off = h_idx * n_blk * 6 + offs_m * 6
            uL1 = uL1 + tl.load(bias_ptr + b_off + 0, mask=mask, other=0.0).to(tl.float32)
            uL2 = uL2 + tl.load(bias_ptr + b_off + 1, mask=mask, other=0.0).to(tl.float32)
            uL3 = uL3 + tl.load(bias_ptr + b_off + 2, mask=mask, other=0.0).to(tl.float32)
            uR1 = uR1 + tl.load(bias_ptr + b_off + 3, mask=mask, other=0.0).to(tl.float32)
            uR2 = uR2 + tl.load(bias_ptr + b_off + 4, mask=mask, other=0.0).to(tl.float32)
            uR3 = uR3 + tl.load(bias_ptr + b_off + 5, mask=mask, other=0.0).to(tl.float32)

        if ABELIAN_ONLY:
            uL2, uL3, uR2, uR3 = uL2 * 0.0, uL3 * 0.0, uR2 * 0.0, uR3 * 0.0

        qL0, qL1, qL2, qL3 = _su2_lift_triton(uL1, uL2, uL3, USE_EXP=USE_EXP)
        qR0, qR1, qR2, qR3 = _su2_lift_triton(uR1, uR2, uR3, USE_EXP=USE_EXP)

        base4 = bh * n_blk * 4 + offs_m * 4
        pL0 = tl.load(prev_UL_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        pL1 = tl.load(prev_UL_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        pL2 = tl.load(prev_UL_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        pL3 = tl.load(prev_UL_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)
        pR0 = tl.load(prev_UR_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        pR1 = tl.load(prev_UR_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        pR2 = tl.load(prev_UR_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        pR3 = tl.load(prev_UR_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        nL0, nL1, nL2, nL3 = _quat_mul_combine(pL0, pL1, pL2, pL3, qL0, qL1, qL2, qL3)
        nR0, nR1, nR2, nR3 = _quat_mul_combine(pR0, pR1, pR2, pR3, qR0, qR1, qR2, qR3)

        tl.store(next_UL_ptr + base4 + 0, nL0, mask=mask)
        tl.store(next_UL_ptr + base4 + 1, nL1, mask=mask)
        tl.store(next_UL_ptr + base4 + 2, nL2, mask=mask)
        tl.store(next_UL_ptr + base4 + 3, nL3, mask=mask)
        tl.store(next_UR_ptr + base4 + 0, nR0, mask=mask)
        tl.store(next_UR_ptr + base4 + 1, nR1, mask=mask)
        tl.store(next_UR_ptr + base4 + 2, nR2, mask=mask)
        tl.store(next_UR_ptr + base4 + 3, nR3, mask=mask)

        _spin4_rot_store(k_in_ptr, k_out_ptr, base4, mask, nL0, nL1, nL2, nL3, nR0, nR1, nR2, nR3)
        for g in tl.static_range(G_GROUPS):
            base_q = (bh * G_GROUPS + g) * n_blk * 4 + offs_m * 4
            _spin4_rot_store(q_in_ptr, q_out_ptr, base_q, mask, nL0, nL1, nL2, nL3, nR0, nR1, nR2, nR3)


def _adjoint_backward_torch(
    gen: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
    U_l: torch.Tensor,
    U_r: torch.Tensor,
    grad_q_rot: torch.Tensor,
    grad_k_rot: torch.Tensor,
    grad_U_l: torch.Tensor | None = None,
    grad_U_r: torch.Tensor | None = None,
    map_type: str = "cayley",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact SU(2) Lie-algebra reverse-cumsum backward pass in pure PyTorch."""
    work_dtype = U_l.dtype
    q4_w = q4.to(dtype=work_dtype)
    k4_w = k4.to(dtype=work_dtype)
    gq_w = grad_q_rot.to(dtype=work_dtype)
    gk_w = grad_k_rot.to(dtype=work_dtype)
    gen_w = gen.to(dtype=work_dtype)

    U_l_conj = quat_conj(U_l)
    U_r_conj = quat_conj(U_r)

    grad_q4 = spin4_apply(U_l_conj, U_r_conj, gq_w)
    grad_k4 = spin4_apply(U_l_conj, U_r_conj, gk_w)

    gU_l = quat_mul(quat_mul(gq_w, U_r), quat_conj(q4_w)) + quat_mul(quat_mul(gk_w, U_r), quat_conj(k4_w))
    gU_r = quat_mul(quat_mul(quat_conj(gq_w), U_l), q4_w) + quat_mul(quat_mul(quat_conj(gk_w), U_l), k4_w)

    if grad_U_l is not None:
        gU_l = gU_l + grad_U_l.to(dtype=work_dtype)
    if grad_U_r is not None:
        gU_r = gU_r + grad_U_r.to(dtype=work_dtype)

    U_both = torch.stack((U_l, U_r), dim=0)
    gU_both = torch.stack((gU_l, gU_r), dim=0)

    A_full = quat_mul(gU_both, quat_conj(U_both))
    A_imag = A_full[..., 1:]

    S_imag = torch.flip(torch.cumsum(torch.flip(A_imag, dims=(-2,)), dim=-2), dims=(-2,))
    S_quat = torch.cat((torch.zeros_like(S_imag[..., :1]), S_imag), dim=-1)

    G_both = quat_mul(S_quat, U_both)

    id_q = torch.zeros_like(U_both[..., :1, :])
    id_q[..., 0] = 1.0
    if U_both.shape[-2] > 1:
        U_prev = torch.cat((id_q, U_both[..., :-1, :]), dim=-2)
    else:
        U_prev = id_q

    dq_both = quat_mul(quat_conj(U_prev), G_both)

    u_both = torch.stack((gen_w[..., :3], gen_w[..., 3:]), dim=0)
    if map_type == "exp":
        du_both = exp_unit_quaternion_vjp(u_both, dq_both)
    else:
        q_both = cayley_unit_quaternion(u_both)
        q0 = q_both[..., :1]
        qv = q_both[..., 1:]
        dot = torch.sum(dq_both * q_both, dim=-1, keepdim=True)
        du_both = q0 * (dq_both[..., 1:] - dot * qv)

    grad_gen = torch.cat((du_both[0], du_both[1]), dim=-1)
    return grad_gen.to(dtype=gen.dtype), grad_q4.to(dtype=q4.dtype), grad_k4.to(dtype=k4.dtype)


CHUNK_BLOCK_T = 512

_LAST_DISPATCH_BACKEND: Dict[str, str] = {"forward": "uncalled", "backward": "uncalled"}


def resolve_spin4_backend(
    gen: torch.Tensor,
    *,
    backward: bool = False,
    grad_U_is_none: bool = True,
    recompute: bool = False,
    map_type: str = "cayley",
    gqa: bool = False,
) -> str:
    """Return exact execution backend name without ever obscuring fallback paths."""
    T = int(gen.shape[-2])
    is_fp64 = gen.dtype == torch.float64
    suf = "_exp" if map_type == "exp" else ""
    if recompute:
        gqa_tag = "_gqa" if gqa else ""
        if not gen.is_cuda or is_fp64:
            if gen.is_cuda and is_fp64:
                return f"pytorch_cuda{gqa_tag}_recompute_fp64{suf}"
            return f"pytorch_cpu{gqa_tag}_recompute{suf}"
        if HAS_TRITON and map_type in ("cayley", "exp"):
            if T <= 2048:
                return f"triton_{'gqa' if gqa else 'single_block'}_sram_recompute{suf}"
            return f"triton_{'gqa_' if gqa else ''}chunked_{CHUNK_BLOCK_T}_recompute{suf}"
        return f"pytorch_cuda{gqa_tag}_recompute{suf}"
    if not gen.is_cuda:
        return "pytorch_cpu_fallback" if map_type == "cayley" else f"pytorch_cpu_{map_type}"
    if not HAS_TRITON or is_fp64 or (backward and not grad_U_is_none):
        return "pytorch_cuda_fallback" if map_type == "cayley" else f"pytorch_cuda_{map_type}"
    if map_type == "exp":
        return "triton_single_block_sram_exp" if T <= 2048 else f"triton_chunked_{CHUNK_BLOCK_T}_exp"
    return "triton_single_block_sram" if T <= 2048 else f"triton_chunked_{CHUNK_BLOCK_T}"


def get_last_dispatch_backend() -> Dict[str, str]:
    """Return the exact backend dispatched on the most recent forward & backward transport calls."""
    return dict(_LAST_DISPATCH_BACKEND)


def _exclusive_chunk_offsets_torch(p_both: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exclusive chunk start frames O_c = prod_{k < c} P_k for (2, ..., C, 4)."""
    p_inc = quat_parallel_prefix(p_both, dim=-2)
    id_c = torch.zeros_like(p_inc[..., :1, :])
    id_c[..., 0] = 1.0
    o_exc = torch.cat((id_c, p_inc[..., :-1, :]), dim=-2)
    return o_exc[0].contiguous(), o_exc[1].contiguous()


def _exclusive_chunk_suffix_sum_torch(m_chunk: torch.Tensor) -> torch.Tensor:
    """Compute exclusive suffix sum E_c = sum_{k > c} M_k along dim=-2 for (..., C, 6)."""
    m_rev = torch.flip(torch.cumsum(torch.flip(m_chunk, dims=(-2,)), dim=-2), dims=(-2,))
    z_end = torch.zeros_like(m_rev[..., :1, :])
    return torch.cat((m_rev[..., 1:, :], z_end), dim=-2).contiguous()


def _chunked_forward_torch_ref(
    gen: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
    *,
    chunk_size: int = CHUNK_BLOCK_T,
    map_type: str = "cayley",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch exact block-factored SU(2) prefix scan (mirrors arbitrary-T Triton kernels)."""
    T = gen.shape[-2]
    u_both = torch.stack((gen[..., :3], gen[..., 3:]), dim=0)
    q_both = exp_unit_quaternion(u_both) if map_type == "exp" else cayley_unit_quaternion(u_both)
    if T <= chunk_size:
        U_both = quat_parallel_prefix(q_both, dim=-2)
    else:
        n_chunks = (T + chunk_size - 1) // chunk_size
        pad = n_chunks * chunk_size - T
        if pad > 0:
            id_pad = torch.zeros((*q_both.shape[:-2], pad, 4), dtype=q_both.dtype, device=q_both.device)
            id_pad[..., 0] = 1.0
            q_pad = torch.cat((q_both, id_pad), dim=-2)
        else:
            q_pad = q_both
        q_chunks = q_pad.reshape(*q_both.shape[:-2], n_chunks, chunk_size, 4)
        U_loc = quat_parallel_prefix(q_chunks, dim=-2)  # (2, ..., C, B, 4)
        P_sum = U_loc[..., -1, :]                       # (2, ..., C, 4)
        ol, or_ = _exclusive_chunk_offsets_torch(P_sum)
        O_exc = torch.stack((ol, or_), dim=0)
        U_glob = quat_mul(O_exc.unsqueeze(-2), U_loc)
        U_glob = U_glob / torch.linalg.vector_norm(U_glob, dim=-1, keepdim=True).clamp_min(1e-12)
        U_both = U_glob.reshape(*q_both.shape[:-2], n_chunks * chunk_size, 4)[..., :T, :]
    U_l, U_r = U_both[0], U_both[1]
    q_rot = spin4_apply(U_l, U_r, q4.to(dtype=U_l.dtype)).to(dtype=q4.dtype)
    k_rot = spin4_apply(U_l, U_r, k4.to(dtype=U_l.dtype)).to(dtype=k4.dtype)
    return q_rot, k_rot, U_l, U_r


def _chunked_recompute_forward_torch_ref(
    gen: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
    *,
    chunk_size: int = CHUNK_BLOCK_T,
    map_type: str = "exp",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch bit-mirrored 2-pass chunked SRAM recompute forward (MHA).

    Returns ``(q_rot, k_rot, ol, or_)`` where ``(ol, or_)`` have shape ``(..., C, 4)``
    with ``C = ceil(T / chunk_size)`` — mirroring exact O(T/B) saved state of the Triton kernels.
    """
    work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
    T = int(gen.shape[-2])
    n_chunks = (T + chunk_size - 1) // chunk_size
    pad = n_chunks * chunk_size - T
    gen_w = gen.to(dtype=work_dtype)
    if pad > 0:
        z_pad = torch.zeros((*gen_w.shape[:-2], pad, 6), dtype=work_dtype, device=gen.device)
        gen_pad = torch.cat((gen_w, z_pad), dim=-2)
    else:
        gen_pad = gen_w
    gen_chunks = gen_pad.reshape(*gen_w.shape[:-2], n_chunks, chunk_size, 6)

    # Pass 1: chunk endpoint summaries ONLY
    u_both = torch.stack((gen_chunks[..., :3], gen_chunks[..., 3:]), dim=0)
    q_both = exp_unit_quaternion(u_both) if map_type == "exp" else cayley_unit_quaternion(u_both)
    U_loc = quat_parallel_prefix(q_both, dim=-2)
    P_sum = U_loc[..., -1, :]
    ol, or_ = _exclusive_chunk_offsets_torch(P_sum)

    # Pass 2: recompute chunk local prefixes + left-multiply (ol, or_) -> rotate Q, K
    O_exc = torch.stack((ol, or_), dim=0)
    U_glob = quat_mul(O_exc.unsqueeze(-2), U_loc)
    U_glob = U_glob / torch.linalg.vector_norm(U_glob, dim=-1, keepdim=True).clamp_min(1e-12)
    U_l = U_glob[0].reshape(*q4.shape[:-2], n_chunks * chunk_size, 4)[..., :T, :]
    U_r = U_glob[1].reshape(*q4.shape[:-2], n_chunks * chunk_size, 4)[..., :T, :]
    q_rot = spin4_apply(U_l, U_r, q4.to(dtype=work_dtype)).to(dtype=q4.dtype)
    k_rot = spin4_apply(U_l, U_r, k4.to(dtype=work_dtype)).to(dtype=k4.dtype)
    return q_rot, k_rot, ol, or_


def _chunked_recompute_backward_torch_ref(
    gen: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
    ol: torch.Tensor,
    or_: torch.Tensor,
    grad_q_rot: torch.Tensor,
    grad_k_rot: torch.Tensor,
    *,
    chunk_size: int = CHUNK_BLOCK_T,
    map_type: str = "exp",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch bit-mirrored 2-pass chunked SRAM recompute backward (MHA).

    Uses ONLY ``(ol, or_)`` chunk offsets and the exact Lie identity
    ``conj(U_{t-1}) = q_t * conj(U_t)`` at every token (including chunk boundaries!).
    """
    work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
    T = int(gen.shape[-2])
    n_chunks = (T + chunk_size - 1) // chunk_size
    pad = n_chunks * chunk_size - T

    def _pad_t(x: torch.Tensor) -> torch.Tensor:
        xw = x.to(dtype=work_dtype)
        if pad == 0:
            return xw.reshape(*xw.shape[:-2], n_chunks, chunk_size, xw.shape[-1])
        zp = torch.zeros((*xw.shape[:-2], pad, xw.shape[-1]), dtype=work_dtype, device=xw.device)
        return torch.cat((xw, zp), dim=-2).reshape(*xw.shape[:-2], n_chunks, chunk_size, xw.shape[-1])

    gen_c = _pad_t(gen)
    q_c = _pad_t(q4)
    k_c = _pad_t(k4)
    gq_c = _pad_t(grad_q_rot)
    gk_c = _pad_t(grad_k_rot)
    mask = (torch.arange(n_chunks * chunk_size, device=gen.device) < T).reshape(n_chunks, chunk_size, 1).to(dtype=work_dtype)

    u_both = torch.stack((gen_c[..., :3], gen_c[..., 3:]), dim=0)
    q_both = exp_unit_quaternion(u_both) if map_type == "exp" else cayley_unit_quaternion(u_both)
    U_loc = quat_parallel_prefix(q_both, dim=-2)
    O_exc = torch.stack((ol.to(dtype=work_dtype), or_.to(dtype=work_dtype)), dim=0)
    U_both = quat_mul(O_exc.unsqueeze(-2), U_loc)
    U_both = U_both / torch.linalg.vector_norm(U_both, dim=-1, keepdim=True).clamp_min(1e-12)
    U_l, U_r = U_both[0], U_both[1]

    # Pass 1: local dQ, dK and chunk total M_chunk ONLY
    dq_c = spin4_apply(quat_conj(U_l), quat_conj(U_r), gq_c)
    dk_c = spin4_apply(quat_conj(U_l), quat_conj(U_r), gk_c)
    gU_l = quat_mul(quat_mul(gq_c, U_r), quat_conj(q_c)) + quat_mul(quat_mul(gk_c, U_r), quat_conj(k_c))
    gU_r = quat_mul(quat_mul(quat_conj(gq_c), U_l), q_c) + quat_mul(quat_mul(quat_conj(gk_c), U_l), k_c)
    gU_both = torch.stack((gU_l, gU_r), dim=0)
    A_imag = quat_mul(gU_both, quat_conj(U_both))[..., 1:] * mask
    S_loc = torch.flip(torch.cumsum(torch.flip(A_imag, dims=(-2,)), dim=-2), dims=(-2,))
    M_chunk = torch.cat((S_loc[0, ..., 0, :], S_loc[1, ..., 0, :]), dim=-1)  # (..., C, 6)

    # Inter-chunk exclusive suffix sum
    E_chunk = _exclusive_chunk_suffix_sum_torch(M_chunk)
    E_both = torch.stack((E_chunk[..., :3], E_chunk[..., 3:]), dim=0).unsqueeze(-2)

    # Pass 2: S_global = S_loc + E_chunk, exact Lie identity dq = q_t * (conj(U_t) * (0, S) * U_t)
    S_glob = S_loc + E_both
    S_quat = torch.cat((torch.zeros_like(S_glob[..., :1]), S_glob), dim=-1)
    G_both = quat_mul(S_quat, U_both)
    H_both = quat_mul(quat_conj(U_both), G_both)
    dq_both = quat_mul(q_both, H_both)
    if map_type == "exp":
        du_both = exp_unit_quaternion_vjp(u_both, dq_both)
    else:
        q0 = q_both[..., :1]
        qv = q_both[..., 1:]
        dot = torch.sum(dq_both * q_both, dim=-1, keepdim=True)
        du_both = q0 * (dq_both[..., 1:] - dot * qv)

    grad_gen = torch.cat((du_both[0], du_both[1]), dim=-1).reshape(*gen.shape[:-2], n_chunks * chunk_size, 6)[..., :T, :]
    grad_q4 = dq_c.reshape(*q4.shape[:-2], n_chunks * chunk_size, 4)[..., :T, :]
    grad_k4 = dk_c.reshape(*k4.shape[:-2], n_chunks * chunk_size, 4)[..., :T, :]
    return grad_gen.to(dtype=gen.dtype), grad_q4.to(dtype=q4.dtype), grad_k4.to(dtype=k4.dtype)


def _chunked_gqa_recompute_forward_torch_ref(
    gen: torch.Tensor,
    q4_g: torch.Tensor,
    k4: torch.Tensor,
    *,
    chunk_size: int = CHUNK_BLOCK_T,
    map_type: str = "exp",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch bit-mirrored 2-pass chunked SRAM recompute forward (GQA)."""
    work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
    T = int(gen.shape[-2])
    n_chunks = (T + chunk_size - 1) // chunk_size
    pad = n_chunks * chunk_size - T
    gen_w = gen.to(dtype=work_dtype)
    if pad > 0:
        z_pad = torch.zeros((*gen_w.shape[:-2], pad, 6), dtype=work_dtype, device=gen.device)
        gen_pad = torch.cat((gen_w, z_pad), dim=-2)
    else:
        gen_pad = gen_w
    gen_chunks = gen_pad.reshape(*gen_w.shape[:-2], n_chunks, chunk_size, 6)
    u_both = torch.stack((gen_chunks[..., :3], gen_chunks[..., 3:]), dim=0)
    q_both = exp_unit_quaternion(u_both) if map_type == "exp" else cayley_unit_quaternion(u_both)
    U_loc = quat_parallel_prefix(q_both, dim=-2)
    ol, or_ = _exclusive_chunk_offsets_torch(U_loc[..., -1, :])
    O_exc = torch.stack((ol, or_), dim=0)
    U_glob = quat_mul(O_exc.unsqueeze(-2), U_loc)
    U_glob = U_glob / torch.linalg.vector_norm(U_glob, dim=-1, keepdim=True).clamp_min(1e-12)
    U_l = U_glob[0].reshape(*k4.shape[:-2], n_chunks * chunk_size, 4)[..., :T, :]
    U_r = U_glob[1].reshape(*k4.shape[:-2], n_chunks * chunk_size, 4)[..., :T, :]
    k_rot = spin4_apply(U_l, U_r, k4.to(dtype=work_dtype)).to(dtype=k4.dtype)
    q_rot_g = spin4_apply(U_l.unsqueeze(2), U_r.unsqueeze(2), q4_g.to(dtype=work_dtype)).to(dtype=q4_g.dtype)
    return q_rot_g, k_rot, ol, or_


def _chunked_gqa_recompute_backward_torch_ref(
    gen: torch.Tensor,
    q4_g: torch.Tensor,
    k4: torch.Tensor,
    ol: torch.Tensor,
    or_: torch.Tensor,
    grad_q_rot_g: torch.Tensor,
    grad_k_rot: torch.Tensor,
    *,
    chunk_size: int = CHUNK_BLOCK_T,
    map_type: str = "exp",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch bit-mirrored 2-pass chunked SRAM recompute backward (GQA)."""
    work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
    T = int(gen.shape[-2])
    n_chunks = (T + chunk_size - 1) // chunk_size
    pad = n_chunks * chunk_size - T

    def _pad_t(x: torch.Tensor) -> torch.Tensor:
        xw = x.to(dtype=work_dtype)
        if pad == 0:
            return xw.reshape(*xw.shape[:-2], n_chunks, chunk_size, xw.shape[-1])
        zp = torch.zeros((*xw.shape[:-2], pad, xw.shape[-1]), dtype=work_dtype, device=xw.device)
        return torch.cat((xw, zp), dim=-2).reshape(*xw.shape[:-2], n_chunks, chunk_size, xw.shape[-1])

    gen_c = _pad_t(gen)
    k_c = _pad_t(k4)
    gk_c = _pad_t(grad_k_rot)
    qg_c = _pad_t(q4_g)
    gqg_c = _pad_t(grad_q_rot_g)
    mask = (torch.arange(n_chunks * chunk_size, device=gen.device) < T).reshape(n_chunks, chunk_size, 1).to(dtype=work_dtype)

    u_both = torch.stack((gen_c[..., :3], gen_c[..., 3:]), dim=0)
    q_both = exp_unit_quaternion(u_both) if map_type == "exp" else cayley_unit_quaternion(u_both)
    U_loc = quat_parallel_prefix(q_both, dim=-2)
    O_exc = torch.stack((ol.to(dtype=work_dtype), or_.to(dtype=work_dtype)), dim=0)
    U_both = quat_mul(O_exc.unsqueeze(-2), U_loc)
    U_both = U_both / torch.linalg.vector_norm(U_both, dim=-1, keepdim=True).clamp_min(1e-12)
    U_l, U_r = U_both[0], U_both[1]
    U_l_u, U_r_u = U_l.unsqueeze(2), U_r.unsqueeze(2)

    dk_c = spin4_apply(quat_conj(U_l), quat_conj(U_r), gk_c)
    dqg_c = spin4_apply(quat_conj(U_l_u), quat_conj(U_r_u), gqg_c)
    gU_l = (
        quat_mul(quat_mul(gk_c, U_r), quat_conj(k_c))
        + quat_mul(quat_mul(gqg_c, U_r_u), quat_conj(qg_c)).sum(dim=2)
    )
    gU_r = (
        quat_mul(quat_mul(quat_conj(gk_c), U_l), k_c)
        + quat_mul(quat_mul(quat_conj(gqg_c), U_l_u), qg_c).sum(dim=2)
    )
    gU_both = torch.stack((gU_l, gU_r), dim=0)
    A_imag = quat_mul(gU_both, quat_conj(U_both))[..., 1:] * mask
    S_loc = torch.flip(torch.cumsum(torch.flip(A_imag, dims=(-2,)), dim=-2), dims=(-2,))
    M_chunk = torch.cat((S_loc[0, ..., 0, :], S_loc[1, ..., 0, :]), dim=-1)
    E_chunk = _exclusive_chunk_suffix_sum_torch(M_chunk)
    E_both = torch.stack((E_chunk[..., :3], E_chunk[..., 3:]), dim=0).unsqueeze(-2)

    S_glob = S_loc + E_both
    S_quat = torch.cat((torch.zeros_like(S_glob[..., :1]), S_glob), dim=-1)
    G_both = quat_mul(S_quat, U_both)
    dq_both = quat_mul(q_both, quat_mul(quat_conj(U_both), G_both))
    if map_type == "exp":
        du_both = exp_unit_quaternion_vjp(u_both, dq_both)
    else:
        q0 = q_both[..., :1]
        qv = q_both[..., 1:]
        dot = torch.sum(dq_both * q_both, dim=-1, keepdim=True)
        du_both = q0 * (dq_both[..., 1:] - dot * qv)

    grad_gen = torch.cat((du_both[0], du_both[1]), dim=-1).reshape(*gen.shape[:-2], n_chunks * chunk_size, 6)[..., :T, :]
    grad_q4_g = dqg_c.reshape(*q4_g.shape[:-2], n_chunks * chunk_size, 4)[..., :T, :]
    grad_k4 = dk_c.reshape(*k4.shape[:-2], n_chunks * chunk_size, 4)[..., :T, :]
    return grad_gen.to(dtype=gen.dtype), grad_q4_g.to(dtype=q4_g.dtype), grad_k4.to(dtype=k4.dtype)


class Spin4TransportFunction(torch.autograd.Function):
    """Differentiable fused Spin(4) transport with exact Lie-algebra reverse-cumsum backward.

    Supports arbitrary sequence length ``T`` on CUDA via single-block SRAM Triton kernels
    (``T <= 2048``) and exact 2-pass multi-block associative chunked Triton kernels
    (``T > 2048``, tested up to ``8192+`` with zero PyTorch fallback).
    """

    @staticmethod
    def forward(ctx, gen: torch.Tensor, q4: torch.Tensor, k4: torch.Tensor, map_type: str = "cayley"):
        ctx.map_type = map_type
        backend = resolve_spin4_backend(gen, backward=False, map_type=map_type)
        use_triton = backend.startswith("triton_")
        _LAST_DISPATCH_BACKEND["forward"] = backend
        if use_triton:
            orig_shape = q4.shape
            T = orig_shape[-2]
            n_rows = q4.numel() // (T * 4)
            gen_c = gen.contiguous().reshape(n_rows, T, 6)
            q_c = q4.contiguous().reshape(n_rows, T, 4)
            k_c = k4.contiguous().reshape(n_rows, T, 4)
            q_out = torch.empty_like(q_c)
            k_out = torch.empty_like(k_c)
            # Always store cumulative unit-quaternion frames in FP32 to avoid FP16 drift
            ul_out = torch.empty_like(q_c, dtype=torch.float32)
            ur_out = torch.empty_like(q_c, dtype=torch.float32)
            if T <= 2048:
                block_t = max(16, triton.next_power_of_2(T))
                _spin4_fused_fwd_kernel[(n_rows,)](
                    gen_c, q_c, k_c, q_out, k_out, ul_out, ur_out,
                    T_len=T, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
            else:
                block_t = CHUNK_BLOCK_T
                n_chunks = (T + block_t - 1) // block_t
                pl = torch.empty((n_rows, n_chunks, 4), dtype=torch.float32, device=gen.device)
                pr = torch.empty((n_rows, n_chunks, 4), dtype=torch.float32, device=gen.device)
                _spin4_chunk_scan_fwd_kernel[(n_rows, n_chunks)](
                    gen_c, ul_out, ur_out, pl, pr,
                    T_len=T, C_len=n_chunks, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
                ol, or_ = _exclusive_chunk_offsets_torch(torch.stack((pl, pr), dim=0))
                _spin4_chunk_apply_fwd_kernel[(n_rows, n_chunks)](
                    q_c, k_c, ul_out, ur_out, ol, or_, q_out, k_out,
                    T_len=T, C_len=n_chunks, BLOCK_T=block_t,
                )
            q_rot = q_out.reshape(orig_shape)
            k_rot = k_out.reshape(orig_shape)
            U_l = ul_out.reshape(orig_shape)
            U_r = ur_out.reshape(orig_shape)
        else:
            work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
            gen_w = gen.to(dtype=work_dtype)
            u_both = torch.stack((gen_w[..., :3], gen_w[..., 3:]), dim=0)
            q_both = exp_unit_quaternion(u_both) if map_type == "exp" else cayley_unit_quaternion(u_both)
            U_both = quat_parallel_prefix(q_both, dim=-2)
            U_l, U_r = U_both[0], U_both[1]
            q_rot = spin4_apply(U_l, U_r, q4.to(dtype=U_l.dtype)).to(dtype=q4.dtype)
            k_rot = spin4_apply(U_l, U_r, k4.to(dtype=U_l.dtype)).to(dtype=k4.dtype)

        ctx.save_for_backward(gen, q4, k4, U_l, U_r)
        return q_rot, k_rot, U_l, U_r

    @staticmethod
    def backward(ctx, grad_q_rot, grad_k_rot, grad_U_l, grad_U_r):
        gen, q4, k4, U_l, U_r = ctx.saved_tensors
        map_type = ctx.map_type
        if grad_q_rot is None:
            grad_q_rot = torch.zeros_like(q4)
        else:
            grad_q_rot = grad_q_rot.to(dtype=q4.dtype)
        if grad_k_rot is None:
            grad_k_rot = torch.zeros_like(k4)
        else:
            grad_k_rot = grad_k_rot.to(dtype=k4.dtype)

        backend = resolve_spin4_backend(
            gen,
            backward=True,
            grad_U_is_none=(grad_U_l is None and grad_U_r is None),
            map_type=map_type,
        )
        use_triton_bwd = backend.startswith("triton_")
        _LAST_DISPATCH_BACKEND["backward"] = backend
        if use_triton_bwd:
            orig_shape = q4.shape
            T = orig_shape[-2]
            n_rows = q4.numel() // (T * 4)
            gen_c = gen.contiguous().reshape(n_rows, T, 6)
            q_c = q4.contiguous().reshape(n_rows, T, 4)
            k_c = k4.contiguous().reshape(n_rows, T, 4)
            ul_c = U_l.contiguous().reshape(n_rows, T, 4)
            ur_c = U_r.contiguous().reshape(n_rows, T, 4)
            dq_r_c = grad_q_rot.contiguous().reshape(n_rows, T, 4)
            dk_r_c = grad_k_rot.contiguous().reshape(n_rows, T, 4)
            du_out = torch.empty_like(gen_c)
            dq_out = torch.empty_like(q_c)
            dk_out = torch.empty_like(k_c)
            if T <= 2048:
                block_t = max(16, triton.next_power_of_2(T))
                _spin4_fused_bwd_kernel[(n_rows,)](
                    gen_c, q_c, k_c, ul_c, ur_c, dq_r_c, dk_r_c,
                    du_out, dq_out, dk_out, T_len=T, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
            else:
                block_t = CHUNK_BLOCK_T
                n_chunks = (T + block_t - 1) // block_t
                s_loc = torch.empty((n_rows, T, 6), dtype=torch.float32, device=gen.device)
                m_chunk = torch.empty((n_rows, n_chunks, 6), dtype=torch.float32, device=gen.device)
                _spin4_chunk_bwd_local_kernel[(n_rows, n_chunks)](
                    q_c, k_c, ul_c, ur_c, dq_r_c, dk_r_c, dq_out, dk_out,
                    s_loc, m_chunk, T_len=T, C_len=n_chunks, BLOCK_T=block_t,
                )
                e_chunk = _exclusive_chunk_suffix_sum_torch(m_chunk)
                _spin4_chunk_bwd_finish_kernel[(n_rows, n_chunks)](
                    gen_c, ul_c, ur_c, s_loc, e_chunk, du_out,
                    T_len=T, C_len=n_chunks, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
            return (
                du_out.reshape(gen.shape),
                dq_out.reshape(orig_shape),
                dk_out.reshape(orig_shape),
                None,
            )

        dg, dq, dk = _adjoint_backward_torch(
            gen, q4, k4, U_l, U_r, grad_q_rot, grad_k_rot, grad_U_l, grad_U_r, map_type=map_type
        )
        return dg, dq, dk, None


class Spin4RecomputeTransportFunction(torch.autograd.Function):
    """Memory-lean Spin(4) transport saving ZERO full-sequence (U_L, U_R) frames.

    - For ``T <= 2048``: single-block SRAM recompute (0 saved frame tensors).
    - For ``T > 2048`` (tested up to ``128K+``): exact 2-pass associative chunked SRAM
      recompute (both ``cayley`` and surjective ``exp``), saving ONLY ``O(T / 512)``
      chunk start quaternions ``(OL, OR)`` (99.8% frame HBM reduction) and ZERO
      full-sequence ``(U_L, U_R)`` or ``S_loc`` buffers in HBM.
    """

    @staticmethod
    def forward(ctx, gen: torch.Tensor, q4: torch.Tensor, k4: torch.Tensor, map_type: str = "cayley"):
        ctx.map_type = map_type
        T = int(gen.shape[-2])
        backend = resolve_spin4_backend(gen, backward=False, recompute=True, map_type=map_type, gqa=False)
        use_triton_recomp = bool(
            backend.startswith("triton_") and q4.dtype != torch.float64 and map_type in ("cayley", "exp")
        )
        if use_triton_recomp:
            _LAST_DISPATCH_BACKEND["forward"] = backend
            orig_shape = q4.shape
            n_rows = q4.numel() // (T * 4)
            gen_c = gen.contiguous().reshape(n_rows, T, 6)
            q_c = q4.contiguous().reshape(n_rows, T, 4)
            k_c = k4.contiguous().reshape(n_rows, T, 4)
            q_out = torch.empty_like(q_c)
            k_out = torch.empty_like(k_c)
            if T <= 2048:
                block_t = max(16, triton.next_power_of_2(T))
                _spin4_fused_fwd_recompute_kernel[(n_rows,)](
                    gen_c, q_c, k_c, q_out, k_out, T_len=T, BLOCK_T=block_t, USE_EXP=(map_type == "exp")
                )
                ctx.chunked = False
                ctx.save_for_backward(gen, q4, k4)
            else:
                block_t = CHUNK_BLOCK_T
                n_chunks = (T + block_t - 1) // block_t
                pl = torch.empty((n_rows, n_chunks, 4), dtype=torch.float32, device=gen.device)
                pr = torch.empty((n_rows, n_chunks, 4), dtype=torch.float32, device=gen.device)
                _spin4_chunk_recompute_summary_fwd_kernel[(n_rows, n_chunks)](
                    gen_c, pl, pr, T_len=T, C_len=n_chunks, BLOCK_T=block_t, USE_EXP=(map_type == "exp")
                )
                ol, or_ = _exclusive_chunk_offsets_torch(torch.stack((pl, pr), dim=0))
                _spin4_chunk_recompute_apply_fwd_kernel[(n_rows, n_chunks)](
                    gen_c, q_c, k_c, ol, or_, q_out, k_out,
                    T_len=T, C_len=n_chunks, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
                ctx.chunked = True
                ctx.save_for_backward(gen, q4, k4, ol, or_)
            q_rot = q_out.reshape(orig_shape)
            k_rot = k_out.reshape(orig_shape)
        else:
            _LAST_DISPATCH_BACKEND["forward"] = f"pytorch_{'cuda' if gen.is_cuda else 'cpu'}_recompute_{map_type}"
            work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
            gen_w = gen.to(dtype=work_dtype)
            u_both = torch.stack((gen_w[..., :3], gen_w[..., 3:]), dim=0)
            q_both = exp_unit_quaternion(u_both) if map_type == "exp" else cayley_unit_quaternion(u_both)
            U_both = quat_parallel_prefix(q_both, dim=-2)
            q_rot = spin4_apply(U_both[0], U_both[1], q4.to(dtype=U_both.dtype)).to(dtype=q4.dtype)
            k_rot = spin4_apply(U_both[0], U_both[1], k4.to(dtype=U_both.dtype)).to(dtype=k4.dtype)
            ctx.chunked = False
            ctx.save_for_backward(gen, q4, k4)
        return q_rot, k_rot

    @staticmethod
    def backward(ctx, grad_q_rot, grad_k_rot):
        map_type = ctx.map_type
        if ctx.chunked:
            gen, q4, k4, ol, or_ = ctx.saved_tensors
        else:
            gen, q4, k4 = ctx.saved_tensors
            ol = or_ = None
        grad_q_rot = torch.zeros_like(q4) if grad_q_rot is None else grad_q_rot.to(dtype=q4.dtype)
        grad_k_rot = torch.zeros_like(k4) if grad_k_rot is None else grad_k_rot.to(dtype=k4.dtype)
        T = int(gen.shape[-2])
        backend = resolve_spin4_backend(gen, backward=True, recompute=True, map_type=map_type, gqa=False)
        use_triton_recomp = bool(
            backend.startswith("triton_") and q4.dtype != torch.float64 and map_type in ("cayley", "exp")
        )
        if use_triton_recomp:
            _LAST_DISPATCH_BACKEND["backward"] = backend
            orig_shape = q4.shape
            n_rows = q4.numel() // (T * 4)
            gen_c = gen.contiguous().reshape(n_rows, T, 6)
            q_c = q4.contiguous().reshape(n_rows, T, 4)
            k_c = k4.contiguous().reshape(n_rows, T, 4)
            dq_r_c = grad_q_rot.contiguous().reshape(n_rows, T, 4)
            dk_r_c = grad_k_rot.contiguous().reshape(n_rows, T, 4)
            du_out = torch.empty_like(gen_c)
            dq_out = torch.empty_like(q_c)
            dk_out = torch.empty_like(k_c)
            if T <= 2048:
                block_t = max(16, triton.next_power_of_2(T))
                _spin4_fused_bwd_recompute_kernel[(n_rows,)](
                    gen_c, q_c, k_c, dq_r_c, dk_r_c, du_out, dq_out, dk_out,
                    T_len=T, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
            else:
                assert ol is not None and or_ is not None
                block_t = CHUNK_BLOCK_T
                n_chunks = (T + block_t - 1) // block_t
                m_chunk = torch.empty((n_rows, n_chunks, 6), dtype=torch.float32, device=gen.device)
                _spin4_chunk_recompute_bwd_pass1_kernel[(n_rows, n_chunks)](
                    gen_c, q_c, k_c, ol, or_, dq_r_c, dk_r_c, dq_out, dk_out, m_chunk,
                    T_len=T, C_len=n_chunks, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
                e_chunk = _exclusive_chunk_suffix_sum_torch(m_chunk)
                _spin4_chunk_recompute_bwd_pass2_kernel[(n_rows, n_chunks)](
                    gen_c, q_c, k_c, ol, or_, dq_r_c, dk_r_c, e_chunk, du_out,
                    T_len=T, C_len=n_chunks, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
            return du_out.reshape(gen.shape), dq_out.reshape(orig_shape), dk_out.reshape(orig_shape), None

        _LAST_DISPATCH_BACKEND["backward"] = f"pytorch_{'cuda' if gen.is_cuda else 'cpu'}_recompute_{map_type}"
        work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
        gen_w = gen.to(dtype=work_dtype)
        u_both = torch.stack((gen_w[..., :3], gen_w[..., 3:]), dim=0)
        q_both = exp_unit_quaternion(u_both) if map_type == "exp" else cayley_unit_quaternion(u_both)
        U_both = quat_parallel_prefix(q_both, dim=-2)
        dg, dq, dk = _adjoint_backward_torch(
            gen, q4, k4, U_both[0], U_both[1], grad_q_rot, grad_k_rot, None, None, map_type=map_type
        )
        return dg, dq, dk, None


class Spin4GQARecomputeTransportFunction(torch.autograd.Function):
    """Memory-lean GQA Spin(4) transport saving ZERO full-sequence (U_L, U_R) frames
    and rotating k4 once across G query heads per KV head (both T <= 2048 & T > 2048).
    """

    @staticmethod
    def forward(ctx, gen: torch.Tensor, q4_g: torch.Tensor, k4: torch.Tensor, map_type: str = "cayley"):
        ctx.map_type = map_type
        # gen:  (B, hs, n_blk, T, 6)
        # q4_g: (B, hs, G, n_blk, T, 4)
        # k4:   (B, hs, n_blk, T, 4)
        T = int(gen.shape[-2])
        G = int(q4_g.shape[2])
        backend = resolve_spin4_backend(gen, backward=False, recompute=True, map_type=map_type, gqa=True)
        use_triton_gqa = bool(
            backend.startswith("triton_") and q4_g.dtype != torch.float64 and map_type in ("cayley", "exp")
        )
        if use_triton_gqa:
            _LAST_DISPATCH_BACKEND["forward"] = backend
            n_rows = k4.numel() // (T * 4)
            gen_c = gen.contiguous().reshape(n_rows, T, 6)
            k_c = k4.contiguous().reshape(n_rows, T, 4)
            q_perm = q4_g.permute(0, 1, 3, 2, 4, 5).contiguous()
            q_c = q_perm.reshape(n_rows, G, T, 4)
            q_out = torch.empty_like(q_c)
            k_out = torch.empty_like(k_c)
            if T <= 2048:
                block_t = max(16, triton.next_power_of_2(T))
                _spin4_gqa_fwd_recompute_kernel[(n_rows,)](
                    gen_c, q_c, k_c, q_out, k_out,
                    T_len=T, G_GROUPS=G, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
                ctx.chunked = False
                ctx.save_for_backward(gen, q4_g, k4)
            else:
                block_t = CHUNK_BLOCK_T
                n_chunks = (T + block_t - 1) // block_t
                pl = torch.empty((n_rows, n_chunks, 4), dtype=torch.float32, device=gen.device)
                pr = torch.empty((n_rows, n_chunks, 4), dtype=torch.float32, device=gen.device)
                _spin4_chunk_recompute_summary_fwd_kernel[(n_rows, n_chunks)](
                    gen_c, pl, pr, T_len=T, C_len=n_chunks, BLOCK_T=block_t, USE_EXP=(map_type == "exp")
                )
                ol, or_ = _exclusive_chunk_offsets_torch(torch.stack((pl, pr), dim=0))
                _spin4_gqa_chunk_recompute_apply_fwd_kernel[(n_rows, n_chunks)](
                    gen_c, q_c, k_c, ol, or_, q_out, k_out,
                    T_len=T, C_len=n_chunks, G_GROUPS=G, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
                ctx.chunked = True
                ctx.save_for_backward(gen, q4_g, k4, ol, or_)
            q_rot_g = q_out.reshape(q_perm.shape).permute(0, 1, 3, 2, 4, 5)
            k_rot = k_out.reshape(k4.shape)
            return q_rot_g, k_rot

        _LAST_DISPATCH_BACKEND["forward"] = f"pytorch_{'cuda' if gen.is_cuda else 'cpu'}_gqa_recompute_{map_type}"
        work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
        gen_w = gen.to(dtype=work_dtype)
        u_both = torch.stack((gen_w[..., :3], gen_w[..., 3:]), dim=0)
        q_both = exp_unit_quaternion(u_both) if map_type == "exp" else cayley_unit_quaternion(u_both)
        U_both = quat_parallel_prefix(q_both, dim=-2)
        U_l, U_r = U_both[0], U_both[1]

        k_rot = spin4_apply(U_l, U_r, k4.to(dtype=work_dtype)).to(dtype=k4.dtype)
        q_rot_g = spin4_apply(
            U_l.unsqueeze(2), U_r.unsqueeze(2), q4_g.to(dtype=work_dtype)
        ).to(dtype=q4_g.dtype)
        ctx.chunked = False
        ctx.save_for_backward(gen, q4_g, k4)
        return q_rot_g, k_rot

    @staticmethod
    def backward(ctx, grad_q_rot_g, grad_k_rot):
        map_type = ctx.map_type
        if ctx.chunked:
            gen, q4_g, k4, ol, or_ = ctx.saved_tensors
        else:
            gen, q4_g, k4 = ctx.saved_tensors
            ol = or_ = None
        T = int(gen.shape[-2])
        G = int(q4_g.shape[2])
        backend = resolve_spin4_backend(gen, backward=True, recompute=True, map_type=map_type, gqa=True)
        use_triton_gqa = bool(
            backend.startswith("triton_") and q4_g.dtype != torch.float64 and map_type in ("cayley", "exp")
        )
        if use_triton_gqa:
            _LAST_DISPATCH_BACKEND["backward"] = backend
            gq = torch.zeros_like(q4_g) if grad_q_rot_g is None else grad_q_rot_g.to(dtype=q4_g.dtype)
            gk = torch.zeros_like(k4) if grad_k_rot is None else grad_k_rot.to(dtype=k4.dtype)
            n_rows = k4.numel() // (T * 4)
            gen_c = gen.contiguous().reshape(n_rows, T, 6)
            k_c = k4.contiguous().reshape(n_rows, T, 4)
            dk_r_c = gk.contiguous().reshape(n_rows, T, 4)
            q_perm = q4_g.permute(0, 1, 3, 2, 4, 5).contiguous()
            dq_perm = gq.permute(0, 1, 3, 2, 4, 5).contiguous()
            q_c = q_perm.reshape(n_rows, G, T, 4)
            dq_r_c = dq_perm.reshape(n_rows, G, T, 4)
            du_out = torch.empty_like(gen_c)
            dq_out = torch.empty_like(q_c)
            dk_out = torch.empty_like(k_c)
            if T <= 2048:
                block_t = max(16, triton.next_power_of_2(T))
                _spin4_gqa_bwd_recompute_kernel[(n_rows,)](
                    gen_c, q_c, k_c, dq_r_c, dk_r_c, du_out, dq_out, dk_out,
                    T_len=T, G_GROUPS=G, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
            else:
                assert ol is not None and or_ is not None
                block_t = CHUNK_BLOCK_T
                n_chunks = (T + block_t - 1) // block_t
                m_chunk = torch.empty((n_rows, n_chunks, 6), dtype=torch.float32, device=gen.device)
                _spin4_gqa_chunk_recompute_bwd_pass1_kernel[(n_rows, n_chunks)](
                    gen_c, q_c, k_c, ol, or_, dq_r_c, dk_r_c, dq_out, dk_out, m_chunk,
                    T_len=T, C_len=n_chunks, G_GROUPS=G, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
                e_chunk = _exclusive_chunk_suffix_sum_torch(m_chunk)
                _spin4_gqa_chunk_recompute_bwd_pass2_kernel[(n_rows, n_chunks)](
                    gen_c, q_c, k_c, ol, or_, dq_r_c, dk_r_c, e_chunk, du_out,
                    T_len=T, C_len=n_chunks, G_GROUPS=G, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
                )
            return (
                du_out.reshape(gen.shape),
                dq_out.reshape(q_perm.shape).permute(0, 1, 3, 2, 4, 5),
                dk_out.reshape(k4.shape),
                None,
            )

        _LAST_DISPATCH_BACKEND["backward"] = f"pytorch_{'cuda' if gen.is_cuda else 'cpu'}_gqa_recompute_{map_type}"
        work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
        gen_w = gen.to(dtype=work_dtype)
        u_both = torch.stack((gen_w[..., :3], gen_w[..., 3:]), dim=0)
        q_both = exp_unit_quaternion(u_both) if map_type == "exp" else cayley_unit_quaternion(u_both)
        U_both = quat_parallel_prefix(q_both, dim=-2)
        U_l, U_r = U_both[0], U_both[1]
        U_l_c, U_r_c = quat_conj(U_l), quat_conj(U_r)

        gq_w = (
            torch.zeros_like(q4_g, dtype=work_dtype)
            if grad_q_rot_g is None
            else grad_q_rot_g.to(dtype=work_dtype)
        )
        gk_w = (
            torch.zeros_like(k4, dtype=work_dtype)
            if grad_k_rot is None
            else grad_k_rot.to(dtype=work_dtype)
        )
        q4_w = q4_g.to(dtype=work_dtype)
        k4_w = k4.to(dtype=work_dtype)

        grad_q4_g = spin4_apply(U_l_c.unsqueeze(2), U_r_c.unsqueeze(2), gq_w)
        grad_k4 = spin4_apply(U_l_c, U_r_c, gk_w)

        # Sum Lie-algebra tangent contributions over k4 and all G grouped query heads
        U_l_u, U_r_u = U_l.unsqueeze(2), U_r.unsqueeze(2)
        gU_l = (
            quat_mul(quat_mul(gk_w, U_r), quat_conj(k4_w))
            + quat_mul(quat_mul(gq_w, U_r_u), quat_conj(q4_w)).sum(dim=2)
        )
        gU_r = (
            quat_mul(quat_mul(quat_conj(gk_w), U_l), k4_w)
            + quat_mul(quat_mul(quat_conj(gq_w), U_l_u), q4_w).sum(dim=2)
        )

        gU_both = torch.stack((gU_l, gU_r), dim=0)
        A_imag = quat_mul(gU_both, quat_conj(U_both))[..., 1:]
        S_imag = torch.flip(torch.cumsum(torch.flip(A_imag, dims=(-2,)), dim=-2), dims=(-2,))
        S_quat = torch.cat((torch.zeros_like(S_imag[..., :1]), S_imag), dim=-1)
        G_both = quat_mul(S_quat, U_both)

        id_q = torch.zeros_like(U_both[..., :1, :])
        id_q[..., 0] = 1.0
        U_prev = torch.cat((id_q, U_both[..., :-1, :]), dim=-2) if U_both.shape[-2] > 1 else id_q
        dq_both = quat_mul(quat_conj(U_prev), G_both)

        if map_type == "exp":
            du_both = exp_unit_quaternion_vjp(u_both, dq_both)
        else:
            q0 = q_both[..., :1]
            qv = q_both[..., 1:]
            dot = torch.sum(dq_both * q_both, dim=-1, keepdim=True)
            du_both = q0 * (dq_both[..., 1:] - dot * qv)
        grad_gen = torch.cat((du_both[0], du_both[1]), dim=-1)
        return (
            grad_gen.to(dtype=gen.dtype),
            grad_q4_g.to(dtype=q4_g.dtype),
            grad_k4.to(dtype=k4.dtype),
            None,
        )


def fused_spin4_transport_gqa_recompute(
    gen: torch.Tensor,
    q4_g: torch.Tensor,
    k4: torch.Tensor,
    *,
    map_type: str = "cayley",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Memory-lean GQA Spin(4) transport saving ZERO (U_L, U_R) frames and scanning k4 once."""
    return Spin4GQARecomputeTransportFunction.apply(gen, q4_g, k4, map_type)


def fused_spin4_transport_qk_recompute(
    gen: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
    *,
    map_type: str = "cayley",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Memory-lean Spin(4) transport saving ZERO (U_L, U_R) frames (-57% transport VRAM)."""
    return Spin4RecomputeTransportFunction.apply(gen, q4, k4, map_type)


def fused_spin4_transport_qk(
    gen: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
    *,
    map_type: str = "cayley",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply Spin(4) Cayley or surjective SU(2) exponential + parallel prefix scan + Q/K rotation
    with exact Lie-algebra adjoint reverse-cumsum backward.
    """
    return Spin4TransportFunction.apply(gen, q4, k4, map_type)


def _pin4_adjoint_backward_torch(
    gen: torch.Tensor,
    parity_logit: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
    grad_q_rot: torch.Tensor,
    grad_k_rot: torch.Tensor,
    *,
    map_type: str = "exp",
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact semidirect-product Lie-algebra + parity STE reverse-cumsum backward for Pin(4) -> O(4)."""
    work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
    gen_w = gen.to(dtype=work_dtype)
    pl_w = parity_logit.to(dtype=work_dtype)
    if pl_w.ndim == gen_w.ndim - 1:
        pl_w = pl_w.unsqueeze(-1)
    q4_w = q4.to(dtype=work_dtype)
    k4_w = k4.to(dtype=work_dtype)
    gq_w = grad_q_rot.to(dtype=work_dtype)
    gk_w = grad_k_rot.to(dtype=work_dtype)

    u_l, u_r = gen_w[..., :3], gen_w[..., 3:]
    q_l = exp_unit_quaternion(u_l) if map_type == "exp" else cayley_unit_quaternion(u_l)
    q_r = exp_unit_quaternion(u_r) if map_type == "exp" else cayley_unit_quaternion(u_r)
    p_hard = torch.where(pl_w >= 0.0, torch.ones_like(pl_w), -torch.ones_like(pl_w))
    U_l, U_r, U_p = pin4_parallel_prefix(q_l, q_r, p_hard, dim=-2)

    U_l_c, U_r_c = quat_conj(U_l), quat_conj(U_r)
    dt_q = spin4_apply(U_l_c, U_r_c, gq_w)
    dt_k = spin4_apply(U_l_c, U_r_c, gk_w)
    grad_q4 = torch.cat((dt_q[..., :1], U_p * dt_q[..., 1:]), dim=-1)
    grad_k4 = torch.cat((dt_k[..., :1], U_p * dt_k[..., 1:]), dim=-1)

    gP_apply = (
        torch.sum(dt_q[..., 1:] * q4_w[..., 1:], dim=-1, keepdim=True)
        + torch.sum(dt_k[..., 1:] * k4_w[..., 1:], dim=-1, keepdim=True)
    )
    q4_tilde = torch.cat((q4_w[..., :1], U_p * q4_w[..., 1:]), dim=-1)
    k4_tilde = torch.cat((k4_w[..., :1], U_p * k4_w[..., 1:]), dim=-1)

    gU_l = quat_mul(quat_mul(gq_w, U_r), quat_conj(q4_tilde)) + quat_mul(quat_mul(gk_w, U_r), quat_conj(k4_tilde))
    gU_r = quat_mul(quat_mul(quat_conj(gq_w), U_l), q4_tilde) + quat_mul(quat_mul(quat_conj(gk_w), U_l), k4_tilde)

    U_both = torch.stack((U_l, U_r), dim=0)
    gU_both = torch.stack((gU_l, gU_r), dim=0)
    A_imag = quat_mul(gU_both, quat_conj(U_both))[..., 1:]
    S_imag = torch.flip(torch.cumsum(torch.flip(A_imag, dims=(-2,)), dim=-2), dims=(-2,))
    S_quat = torch.cat((torch.zeros_like(S_imag[..., :1]), S_imag), dim=-1)
    G_both = quat_mul(S_quat, U_both)
    H_both = quat_mul(quat_conj(U_both), G_both)

    P_prev = U_p * p_hard
    pos_prev = P_prev >= 0.0
    e_l = torch.where(pos_prev, q_l, q_r)
    e_r = torch.where(pos_prev, q_r, q_l)
    gt_l = quat_mul(e_l, H_both[0])
    gt_r = quat_mul(e_r, H_both[1])

    dq_l = torch.where(pos_prev, gt_l, gt_r)
    dq_r = torch.where(pos_prev, gt_r, gt_l)
    if map_type == "exp":
        du_l = exp_unit_quaternion_vjp(u_l, dq_l)
        du_r = exp_unit_quaternion_vjp(u_r, dq_r)
    else:
        dot_l = torch.sum(dq_l * q_l, dim=-1, keepdim=True)
        dot_r = torch.sum(dq_r * q_r, dim=-1, keepdim=True)
        du_l = q_l[..., :1] * (dq_l[..., 1:] - dot_l * q_l[..., 1:])
        du_r = q_r[..., :1] * (dq_r[..., 1:] - dot_r * q_r[..., 1:])
    grad_gen = torch.cat((du_l, du_r), dim=-1)

    gP_swap_prev = 0.5 * torch.sum((gt_l - gt_r) * (q_l - q_r), dim=-1, keepdim=True)
    C_swap = P_prev * gP_swap_prev
    C_swap = torch.cat((torch.zeros_like(C_swap[..., :1, :]), C_swap[..., 1:, :]), dim=-2)
    B_apply = U_p * gP_apply
    T_p = torch.flip(torch.cumsum(torch.flip(B_apply + C_swap, dims=(-2,)), dim=-2), dims=(-2,)) - C_swap
    dp = p_hard * T_p
    inv_temp = 1.0 / max(float(temperature), 1e-6)
    th = torch.tanh(pl_w * inv_temp)
    grad_pl = dp * (1.0 - th * th) * inv_temp
    if parity_logit.ndim == gen.ndim - 1:
        grad_pl = grad_pl.squeeze(-1)
    return (
        grad_gen.to(dtype=gen.dtype),
        grad_pl.to(dtype=parity_logit.dtype),
        grad_q4.to(dtype=q4.dtype),
        grad_k4.to(dtype=k4.dtype),
    )


class Pin4RecomputeTransportFunction(torch.autograd.Function):
    """Memory-lean Pin(4) -> O(4) transport (det = +-1) with single-pass SRAM recompute on CUDA
    for T <= 2048 and exact semidirect-product Lie-algebra + parity STE reverse-cumsum backward.
    """

    @staticmethod
    def forward(
        ctx,
        gen: torch.Tensor,
        parity_logit: torch.Tensor,
        q4: torch.Tensor,
        k4: torch.Tensor,
        map_type: str = "exp",
        temperature: float = 1.0,
    ):
        ctx.map_type = map_type
        ctx.temperature = float(temperature)
        T = int(gen.shape[-2])
        use_triton = bool(
            HAS_TRITON
            and gen.is_cuda
            and gen.dtype != torch.float64
            and q4.dtype != torch.float64
            and T <= 2048
            and map_type in ("exp", "cayley")
        )
        ctx.save_for_backward(gen, parity_logit, q4, k4)
        if use_triton:
            _LAST_DISPATCH_BACKEND["forward"] = f"triton_pin4_sram_recompute_{map_type}"
            n_rows = q4.numel() // (T * 4)
            gen_c = gen.contiguous().reshape(n_rows, T, 6)
            pl_c = parity_logit.contiguous().reshape(n_rows, T)
            q_c = q4.contiguous().reshape(n_rows, T, 4)
            k_c = k4.contiguous().reshape(n_rows, T, 4)
            q_out = torch.empty_like(q_c)
            k_out = torch.empty_like(k_c)
            block_t = max(16, triton.next_power_of_2(T))
            _pin4_fwd_recompute_kernel[(n_rows,)](
                gen_c, pl_c, q_c, k_c, q_out, k_out,
                T_len=T, BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
            )
            return q_out.reshape(q4.shape), k_out.reshape(k4.shape)

        _LAST_DISPATCH_BACKEND["forward"] = f"pytorch_{'cuda' if gen.is_cuda else 'cpu'}_pin4_{map_type}"
        work_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
        gen_w = gen.to(dtype=work_dtype)
        pl_w = parity_logit.to(dtype=work_dtype)
        if pl_w.ndim == gen_w.ndim - 1:
            pl_w = pl_w.unsqueeze(-1)
        q_l = exp_unit_quaternion(gen_w[..., :3]) if map_type == "exp" else cayley_unit_quaternion(gen_w[..., :3])
        q_r = exp_unit_quaternion(gen_w[..., 3:]) if map_type == "exp" else cayley_unit_quaternion(gen_w[..., 3:])
        p_hard = torch.where(pl_w >= 0.0, torch.ones_like(pl_w), -torch.ones_like(pl_w))
        U_l, U_r, U_p = pin4_parallel_prefix(q_l, q_r, p_hard, dim=-2)
        q_rot = pin4_apply(U_l, U_r, U_p, q4.to(dtype=work_dtype)).to(dtype=q4.dtype)
        k_rot = pin4_apply(U_l, U_r, U_p, k4.to(dtype=work_dtype)).to(dtype=k4.dtype)
        return q_rot, k_rot

    @staticmethod
    def backward(ctx, grad_q_rot, grad_k_rot):
        gen, parity_logit, q4, k4 = ctx.saved_tensors
        map_type = ctx.map_type
        temperature = ctx.temperature
        T = int(gen.shape[-2])
        gq = torch.zeros_like(q4) if grad_q_rot is None else grad_q_rot.to(dtype=q4.dtype)
        gk = torch.zeros_like(k4) if grad_k_rot is None else grad_k_rot.to(dtype=k4.dtype)
        use_triton = bool(
            HAS_TRITON
            and gen.is_cuda
            and gen.dtype != torch.float64
            and q4.dtype != torch.float64
            and T <= 2048
            and map_type in ("exp", "cayley")
        )
        if use_triton:
            _LAST_DISPATCH_BACKEND["backward"] = f"triton_pin4_sram_recompute_{map_type}"
            n_rows = q4.numel() // (T * 4)
            gen_c = gen.contiguous().reshape(n_rows, T, 6)
            pl_c = parity_logit.contiguous().reshape(n_rows, T)
            q_c = q4.contiguous().reshape(n_rows, T, 4)
            k_c = k4.contiguous().reshape(n_rows, T, 4)
            dq_r_c = gq.contiguous().reshape(n_rows, T, 4)
            dk_r_c = gk.contiguous().reshape(n_rows, T, 4)
            du_out = torch.empty_like(gen_c)
            dpl_out = torch.empty_like(pl_c)
            dq_out = torch.empty_like(q_c)
            dk_out = torch.empty_like(k_c)
            block_t = max(16, triton.next_power_of_2(T))
            _pin4_bwd_recompute_kernel[(n_rows,)](
                gen_c, pl_c, q_c, k_c, dq_r_c, dk_r_c, du_out, dpl_out, dq_out, dk_out,
                T_len=T, INV_TEMP=1.0 / max(temperature, 1e-6),
                BLOCK_T=block_t, USE_EXP=(map_type == "exp"),
            )
            return (
                du_out.reshape(gen.shape),
                dpl_out.reshape(parity_logit.shape),
                dq_out.reshape(q4.shape),
                dk_out.reshape(k4.shape),
                None,
                None,
            )

        _LAST_DISPATCH_BACKEND["backward"] = f"pytorch_{'cuda' if gen.is_cuda else 'cpu'}_pin4_{map_type}"
        dgen, dpl, dq, dk = _pin4_adjoint_backward_torch(
            gen, parity_logit, q4, k4, gq, gk, map_type=map_type, temperature=temperature
        )
        return dgen, dpl, dq, dk, None, None


def fused_pin4_transport_qk_recompute(
    gen: torch.Tensor,
    parity_logit: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
    *,
    map_type: str = "exp",
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Pin(4) -> O(4) reflections/rotations + associative prefix scan + Q/K rotation."""
    return Pin4RecomputeTransportFunction.apply(gen, parity_logit, q4, k4, map_type, temperature)


def fused_spin4_decode_step(
    raw_lin: torch.Tensor,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    prev_U_l: torch.Tensor,
    prev_U_r: torch.Tensor,
    *,
    gate_logit: torch.Tensor | None = None,
    block_omega: torch.Tensor | None = None,
    rope_bias: torch.Tensor | None = None,
    max_bivector_delta: float = 1.5,
    map_type: str = "exp",
    isotropic_squash: bool = False,
    abelian_only: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Item 4b: 1-launch fused single-token (T=1) Spin(4) KV-cache decode step (MHA & GQA).

    Shapes:
      - ``raw_lin``: ``(B, hs, n_blk, 6)``
      - ``q_in``:    ``(B, hs, G, n_blk, 4)``
      - ``k_in``:    ``(B, hs, n_blk, 4)``
      - ``prev_U_l``, ``prev_U_r``: ``(B, hs, n_blk, 4)``
    Returns:
      ``(q_rot, k_rot, next_U_l, next_U_r)`` matching input shapes and dtypes.
    """
    B, hs, n_blk, _ = raw_lin.shape
    G = int(q_in.shape[2])
    use_triton = bool(
        HAS_TRITON
        and raw_lin.is_cuda
        and raw_lin.dtype != torch.float64
        and q_in.dtype != torch.float64
        and map_type in ("exp", "cayley")
    )
    if use_triton:
        _LAST_DISPATCH_BACKEND["forward"] = f"triton_decode_step_{map_type}"
        raw_c = raw_lin.contiguous()
        q_c = q_in.contiguous()
        k_c = k_in.contiguous()
        pL_c = prev_U_l.contiguous()
        pR_c = prev_U_r.contiguous()
        q_out = torch.empty_like(q_c)
        k_out = torch.empty_like(k_c)
        nL_out = torch.empty_like(pL_c)
        nR_out = torch.empty_like(pR_c)
        dummy = raw_c
        gate_c = gate_logit.contiguous() if gate_logit is not None else dummy
        omega_c = block_omega.contiguous().reshape(-1) if block_omega is not None else dummy
        bias_c = rope_bias.contiguous() if rope_bias is not None else dummy
        block_m = max(16, triton.next_power_of_2(n_blk))
        _spin4_decode_step_kernel[(B * hs,)](
            raw_c, gate_c, omega_c, bias_c, pL_c, pR_c, q_c, k_c, q_out, k_out, nL_out, nR_out,
            hs_len=hs, n_blk=n_blk, max_delta=float(max_bivector_delta),
            G_GROUPS=G, BLOCK_M=block_m,
            USE_EXP=(map_type == "exp"),
            ISOTROPIC=bool(isotropic_squash),
            HAS_GATE=(gate_logit is not None),
            HAS_OMEGA=(block_omega is not None),
            HAS_ROPE_BIAS=(rope_bias is not None),
            ABELIAN_ONLY=bool(abelian_only),
        )
        return q_out, k_out, nL_out, nR_out

    _LAST_DISPATCH_BACKEND["forward"] = f"pytorch_{'cuda' if raw_lin.is_cuda else 'cpu'}_decode_step_{map_type}"
    work_dtype = torch.float64 if raw_lin.dtype == torch.float64 else torch.float32
    raw_w = raw_lin.to(dtype=work_dtype)
    rad = (
        block_omega.to(dtype=work_dtype, device=raw_w.device).reshape(1, 1, n_blk, 1)
        if block_omega is not None
        else float(max_bivector_delta)
    )
    if isotropic_squash:
        delta = torch.cat(
            (isotropic_ball_squash(raw_w[..., :3], rad), isotropic_ball_squash(raw_w[..., 3:], rad)), dim=-1
        )
    else:
        delta = rad * torch.tanh(raw_w)
    if gate_logit is not None:
        g = torch.sigmoid(gate_logit.to(dtype=work_dtype)).reshape(B, hs, 1, 1)
        delta = delta * g
    if rope_bias is not None:
        delta = delta + rope_bias.to(dtype=work_dtype, device=raw_w.device).reshape(1, hs, n_blk, 6)
    if abelian_only:
        mask = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=work_dtype, device=raw_w.device)
        delta = delta * mask

    q_l = exp_unit_quaternion(delta[..., :3]) if map_type == "exp" else cayley_unit_quaternion(delta[..., :3])
    q_r = exp_unit_quaternion(delta[..., 3:]) if map_type == "exp" else cayley_unit_quaternion(delta[..., 3:])
    n_l = quat_mul(prev_U_l.to(dtype=work_dtype), q_l)
    n_r = quat_mul(prev_U_r.to(dtype=work_dtype), q_r)
    n_l = n_l * torch.rsqrt(torch.sum(n_l * n_l, dim=-1, keepdim=True).clamp_min(1e-12))
    n_r = n_r * torch.rsqrt(torch.sum(n_r * n_r, dim=-1, keepdim=True).clamp_min(1e-12))

    k_rot = spin4_apply(n_l, n_r, k_in.to(dtype=work_dtype)).to(dtype=k_in.dtype)
    q_rot = spin4_apply(n_l.unsqueeze(2), n_r.unsqueeze(2), q_in.to(dtype=work_dtype)).to(dtype=q_in.dtype)
    return q_rot, k_rot, n_l.to(dtype=prev_U_l.dtype), n_r.to(dtype=prev_U_r.dtype)
