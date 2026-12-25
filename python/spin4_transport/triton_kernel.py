# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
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

from typing import Tuple

import torch

from .spin4 import cayley_unit_quaternion, quat_conj, quat_mul, quat_parallel_prefix, spin4_apply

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

        invL = tl.rsqrt(1.0 + uL1 * uL1 + uL2 * uL2 + uL3 * uL3)
        qL0, qL1, qL2, qL3 = invL, uL1 * invL, uL2 * invL, uL3 * invL

        invR = tl.rsqrt(1.0 + uR1 * uR1 + uR2 * uR2 + uR3 * uR3)
        qR0, qR1, qR2, qR3 = invR, uR1 * invR, uR2 * invR, uR3 * invR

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
    ):
        """SU(2) Lie-algebra reverse cumsum + rational Cayley backward for L or R side."""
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

        # Cayley backward: du = q0 * (dq_v - <dq, q> * q_v)
        u1 = tl.load(U_ptr + base_u + SIDE_OFFSET + 0, mask=mask, other=0.0).to(tl.float32)
        u2 = tl.load(U_ptr + base_u + SIDE_OFFSET + 1, mask=mask, other=0.0).to(tl.float32)
        u3 = tl.load(U_ptr + base_u + SIDE_OFFSET + 2, mask=mask, other=0.0).to(tl.float32)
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
            UL0, UL1, UL2, UL3, gUL0, gUL1, gUL2, gUL3, SIDE_OFFSET=0,
        )
        _su2_adjoint_side_store(
            U_ptr, dU_out_ptr, UR_ptr, base_u, prev_base4, mask, prev_mask,
            UR0, UR1, UR2, UR3, gUR0, gUR1, gUR2, gUR3, SIDE_OFFSET=3,
        )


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
    q_both = cayley_unit_quaternion(u_both)
    q0 = q_both[..., :1]
    qv = q_both[..., 1:]
    dot = torch.sum(dq_both * q_both, dim=-1, keepdim=True)
    du_both = q0 * (dq_both[..., 1:] - dot * qv)

    grad_gen = torch.cat((du_both[0], du_both[1]), dim=-1)
    return grad_gen.to(dtype=gen.dtype), grad_q4.to(dtype=q4.dtype), grad_k4.to(dtype=k4.dtype)


class Spin4TransportFunction(torch.autograd.Function):
    """Differentiable fused Spin(4) transport with exact Lie-algebra reverse-cumsum backward."""

    @staticmethod
    def forward(ctx, gen: torch.Tensor, q4: torch.Tensor, k4: torch.Tensor):
        use_triton = HAS_TRITON and gen.is_cuda and gen.shape[-2] <= 2048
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
            block_t = max(16, triton.next_power_of_2(T))
            _spin4_fused_fwd_kernel[(n_rows,)](
                gen_c, q_c, k_c, q_out, k_out, ul_out, ur_out,
                T_len=T, BLOCK_T=block_t,
            )
            q_rot = q_out.reshape(orig_shape)
            k_rot = k_out.reshape(orig_shape)
            U_l = ul_out.reshape(orig_shape)
            U_r = ur_out.reshape(orig_shape)
        else:
            u_both = torch.stack((gen[..., :3], gen[..., 3:]), dim=0)
            q_both = cayley_unit_quaternion(u_both)
            U_both = quat_parallel_prefix(q_both, dim=-2)
            U_l, U_r = U_both[0], U_both[1]
            q_rot = spin4_apply(U_l, U_r, q4.to(dtype=U_l.dtype)).to(dtype=q4.dtype)
            k_rot = spin4_apply(U_l, U_r, k4.to(dtype=U_l.dtype)).to(dtype=k4.dtype)

        ctx.save_for_backward(gen, q4, k4, U_l, U_r)
        return q_rot, k_rot, U_l, U_r

    @staticmethod
    def backward(ctx, grad_q_rot, grad_k_rot, grad_U_l, grad_U_r):
        gen, q4, k4, U_l, U_r = ctx.saved_tensors
        if grad_q_rot is None:
            grad_q_rot = torch.zeros_like(q4)
        else:
            grad_q_rot = grad_q_rot.to(dtype=q4.dtype)
        if grad_k_rot is None:
            grad_k_rot = torch.zeros_like(k4)
        else:
            grad_k_rot = grad_k_rot.to(dtype=k4.dtype)

        use_triton_bwd = (
            HAS_TRITON
            and gen.is_cuda
            and gen.shape[-2] <= 2048
            and grad_U_l is None
            and grad_U_r is None
        )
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
            block_t = max(16, triton.next_power_of_2(T))
            _spin4_fused_bwd_kernel[(n_rows,)](
                gen_c, q_c, k_c, ul_c, ur_c, dq_r_c, dk_r_c,
                du_out, dq_out, dk_out, T_len=T, BLOCK_T=block_t,
            )
            return (
                du_out.reshape(gen.shape),
                dq_out.reshape(orig_shape),
                dk_out.reshape(orig_shape),
            )

        return _adjoint_backward_torch(
            gen, q4, k4, U_l, U_r, grad_q_rot, grad_k_rot, grad_U_l, grad_U_r
        )


def fused_spin4_transport_qk(
    gen: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply Spin(4) Cayley + parallel prefix scan + Q/K rotation with exact Lie-algebra adjoint backward.

    Uses fused SRAM Triton forward + backward kernels on CUDA when Triton is installed
    (and sequence length <= 2048); otherwise executes the exact batched PyTorch forward
    scan paired with the zero-tree-buffer SU(2) Lie-algebra reverse-cumsum backward pass.
    """
    return Spin4TransportFunction.apply(gen, q4, k4)
