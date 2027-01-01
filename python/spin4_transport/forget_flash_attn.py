# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Pure-Triton FlashAttention-2 + FP32 Scalar Forgetting-Gate Kernel (Zero External Dependencies).

Implements O(T)-memory exact causal FlashAttention-2 with per-head cumulative FP32 scalar
log-decay bias:

    S_{b,h,i,j} = (q_{b,h,i} . k_{b,h_kv,j}) / sqrt(D_h) - (A_{b,h,i} - A_{b,h,j}),   j <= i

where A_{b,h,t} = sum_{u=0}^t alpha_{b,h,u} >= 0 is strictly accumulated in FP32/FP64 so that
-(A_i - A_j) <= 0 for all causal pairs j <= i (never overflows exp and avoids BF16 cumsum drift
up to T = 32,768+).

Exact first-principles backward pass (zero atomics, zero extra HBM passes for dA):
  - D_i = sum_d O_{i,d} dO_{i,d}
  - dS_{i,j} = P_{i,j} * (dP_{i,j} - D_i)
  - Exact softmax row-shift invariance:
        dA_i = -sum_{j <= i} dS_{i,j} == -(D_i - D_i) == 0  identically!
  - Therefore ONLY dA_j = +sum_{i >= j} dS_{i,j} is non-zero and accumulates directly in
    registers inside the K/V outer loop alongside dK_j and dV_j, while PyTorch's FP32
    ``torch.cumsum`` autograd maps dA -> d(alpha) cleanly in O(T).

Also provides ``fused_forget_decode_t1``: a 1-launch online-softmax Triton T=1 KV-cache
decode kernel that attends over arbitrary cached context T_kv (2K..32K+) with FP32
-(A_q - A_k) bias directly in SRAM (zero dense bias materialization).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


_LAST_FORGET_ATTN_BACKEND: Dict[str, str] = {
    "forward": "uninitialized",
    "backward": "uninitialized",
    "decode_t1": "uninitialized",
}

_LOG2E = 1.4426950408889634


def get_last_forget_attn_backend() -> Dict[str, str]:
    """Return explicit forward/backward/decode backend telemetry for the forget-gate attention kernels."""
    return dict(_LAST_FORGET_ATTN_BACKEND)


def compute_forget_cumsum(
    x: torch.Tensor,
    forget_proj: nn.Linear,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-head non-negative forget rates alpha_{b,h,t} >= 0 and FP32/FP64 cumsum A_{b,h,t}.

    Args:
        x: Hidden states ``(B, T, D)``.
        forget_proj: Linear projection ``D -> H`` (with bias initialized e.g. ``-4.0``).
    Returns:
        ``(alpha_fg, A_fg)`` each of shape ``(B, H, T)`` in FP64 (if ``x.dtype == float64``) else FP32.
    """
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        fg_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        w_f = forget_proj.weight.to(dtype=fg_dt)
        b_f = forget_proj.bias.to(dtype=fg_dt) if forget_proj.bias is not None else None
        alpha_fg = F.softplus(F.linear(x.to(dtype=fg_dt), w_f, b_f)).transpose(1, 2).contiguous()
        A_fg = torch.cumsum(alpha_fg, dim=-1)
    return alpha_fg, A_fg


def forget_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    A_fg: torch.Tensor,
    *,
    causal: bool = True,
) -> torch.Tensor:
    """Exact dense PyTorch reference for attention with FP32/FP64 scalar forget bias -(A_i - A_j).

    Supports MHA and GQA (``H_q % H_kv == 0``), FP64 gradcheck, and arbitrary ``T`` and ``D_h``.
    """
    B, H, T, D_h = q.shape
    H_kv = k.shape[1]
    assert H % H_kv == 0, f"H={H} must be divisible by H_kv={H_kv}"
    G = H // H_kv
    work_dt = torch.float64 if (q.dtype == torch.float64 or A_fg.dtype == torch.float64) else torch.float32
    qf = q.to(dtype=work_dt)
    kf = k.to(dtype=work_dt)
    vf = v.to(dtype=work_dt)
    Af = A_fg.to(dtype=work_dt)
    if G > 1:
        kf = kf.repeat_interleave(G, dim=1)
        vf = vf.repeat_interleave(G, dim=1)
    scale = 1.0 / math.sqrt(float(D_h))
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    bias = -(Af.unsqueeze(-1) - Af.unsqueeze(-2))  # (B, H, T, T)
    scores = scores + bias
    if causal:
        tri_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(tri_mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vf)
    return out.to(dtype=q.dtype)


def forget_decode_t1_reference(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    A_q: torch.Tensor,
    A_k_all: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch reference for single-token T=1 KV-cache decode with FP32 scalar forget bias.

    Args:
        q: ``(B, H, 1, D_h)``
        k_all, v_all: ``(B, H_kv, T_kv, D_h)``
        A_q: ``(B, H)`` or ``(B, H, 1)`` FP32/FP64 cumulative forget state at current decode step
        A_k_all: ``(B, H, T_kv)`` FP32/FP64 cumulative forget states for all cached keys ``0..T_kv-1``
    Returns:
        ``out`` of shape ``(B, H, 1, D_h)`` matching ``q.dtype``.
    """
    B, H, T_q, D_h = q.shape
    assert T_q == 1, f"Expected T_q == 1, got {T_q}"
    H_kv = k_all.shape[1]
    assert H % H_kv == 0
    G = H // H_kv
    work_dt = torch.float64 if (q.dtype == torch.float64 or A_q.dtype == torch.float64) else torch.float32
    qf = q.to(dtype=work_dt)
    kf = k_all.to(dtype=work_dt)
    vf = v_all.to(dtype=work_dt)
    if G > 1:
        kf = kf.repeat_interleave(G, dim=1)
        vf = vf.repeat_interleave(G, dim=1)
    aq = A_q.to(dtype=work_dt).reshape(B, H, 1, 1)
    ak = A_k_all.to(dtype=work_dt).unsqueeze(2)  # (B, H, 1, T_kv)
    scale = 1.0 / math.sqrt(float(D_h))
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale - (aq - ak)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vf)
    return out.to(dtype=q.dtype)


if HAS_TRITON:

    @triton.jit
    def _forget_flash_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        A_ptr,
        O_ptr,
        L_ptr,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_ab, stride_ah, stride_at,
        stride_ob, stride_oh, stride_ot, stride_od,
        stride_lb, stride_lh, stride_lt,
        H_q,
        H_kv,
        T_len,
        sm_scale_log2,
        G_GROUPS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CAUSAL: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_q
        h = pid_bh % H_q
        h_kv = h // G_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < T_len

        q_ptrs = Q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        a_m = tl.load(A_ptr + b * stride_ab + h * stride_ah + offs_m * stride_at, mask=mask_m, other=0.0).to(tl.float32)

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        end_n = tl.minimum(T_len, (pid_m + 1) * BLOCK_M) if CAUSAL else T_len
        start_n = 0
        while start_n < end_n:
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T_len

            k_ptrs = K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd
            v_ptrs = V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
            a_n = tl.load(A_ptr + b * stride_ab + h * stride_ah + offs_n * stride_at, mask=mask_n, other=0.0).to(tl.float32)

            if IS_FP32:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
            # Sterbenz-exact subtraction BEFORE LOG2E scaling eliminates catastrophic cancellation at large A_t
            scores = qk * sm_scale_log2 - (a_m[:, None] - a_n[None, :]) * 1.4426950408889634

            if CAUSAL:
                valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
            else:
                valid = mask_m[:, None] & mask_n[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            row_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, row_max)
            safe_m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(tl.where(m_i == float("-inf"), -1.0e9, m_i - safe_m_new)))
            p = tl.where(valid, tl.math.exp2(tl.where(valid, scores - safe_m_new[:, None], -1.0e9)), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            if IS_FP32:
                acc = acc + tl.dot(p.to(tl.float32), v.to(tl.float32), input_precision="ieee")
            else:
                acc = acc + tl.dot(p.to(v.dtype), v)
            m_i = m_new
            start_n += BLOCK_N

        safe_l = tl.where(l_i > 0.0, l_i, 1.0)
        out = acc / safe_l[:, None]
        lse = m_i + tl.math.log2(safe_l)

        o_ptrs = O_ptr + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), mask=mask_m[:, None])
        tl.store(L_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lt, lse, mask=mask_m)

    @triton.jit
    def _forget_flash_bwd_preprocess_kernel(
        O_ptr,
        dO_ptr,
        D_ptr,
        stride_ob, stride_oh, stride_ot, stride_od,
        stride_dob, stride_doh, stride_dot, stride_dod,
        stride_db, stride_dh, stride_dt,
        H_q,
        T_len,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_q
        h = pid_bh % H_q
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < T_len

        o = tl.load(
            O_ptr + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od,
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            dO_ptr + b * stride_dob + h * stride_doh + offs_m[:, None] * stride_dot + offs_d[None, :] * stride_dod,
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(D_ptr + b * stride_db + h * stride_dh + offs_m * stride_dt, delta, mask=mask_m)

    @triton.jit
    def _forget_flash_bwd_dkdvda_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        A_ptr,
        dO_ptr,
        L_ptr,
        D_ptr,
        dK_ptr,
        dV_ptr,
        dA_ptr,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_ab, stride_ah, stride_at,
        stride_dob, stride_doh, stride_dot, stride_dod,
        stride_lb, stride_lh, stride_lt,
        stride_db, stride_dh, stride_dt,
        stride_dkb, stride_dkh, stride_dkt, stride_dkd,
        stride_dvb, stride_dvh, stride_dvt, stride_dvd,
        stride_dab, stride_dah, stride_dat,
        H_kv,
        T_len,
        sm_scale,
        sm_scale_log2,
        G_GROUPS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CAUSAL: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bhkv = tl.program_id(1)
        b = pid_bhkv // H_kv
        h_kv = pid_bhkv % H_kv

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_n = offs_n < T_len

        k = tl.load(
            K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd,
            mask=mask_n[:, None],
            other=0.0,
        )
        v = tl.load(
            V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
            mask=mask_n[:, None],
            other=0.0,
        )

        dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

        m_start_init = ((pid_n * BLOCK_N) // BLOCK_M) * BLOCK_M if CAUSAL else 0

        for g in range(G_GROUPS):
            h = h_kv * G_GROUPS + g
            a_n = tl.load(A_ptr + b * stride_ab + h * stride_ah + offs_n * stride_at, mask=mask_n, other=0.0).to(tl.float32)
            da_n = tl.zeros((BLOCK_N,), dtype=tl.float32)

            start_m = m_start_init
            while start_m < T_len:
                offs_m = start_m + tl.arange(0, BLOCK_M)
                mask_m = offs_m < T_len

                q = tl.load(
                    Q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                do = tl.load(
                    dO_ptr + b * stride_dob + h * stride_doh + offs_m[:, None] * stride_dot + offs_d[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                lse_m = tl.load(L_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
                delta_m = tl.load(D_ptr + b * stride_db + h * stride_dh + offs_m * stride_dt, mask=mask_m, other=0.0).to(tl.float32)
                a_m = tl.load(A_ptr + b * stride_ab + h * stride_ah + offs_m * stride_at, mask=mask_m, other=0.0).to(tl.float32)

                if IS_FP32:
                    qk = tl.dot(q, tl.trans(k), input_precision="ieee")
                else:
                    qk = tl.dot(q, tl.trans(k))
                scores = qk * sm_scale_log2 - (a_m[:, None] - a_n[None, :]) * 1.4426950408889634

                if CAUSAL:
                    valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
                else:
                    valid = mask_m[:, None] & mask_n[None, :]
                p = tl.where(valid, tl.math.exp2(tl.where(valid, scores - lse_m[:, None], -1.0e9)), 0.0)

                if IS_FP32:
                    dv = dv + tl.dot(tl.trans(p.to(tl.float32)), do.to(tl.float32), input_precision="ieee")
                    dp = tl.dot(do.to(tl.float32), tl.trans(v.to(tl.float32)), input_precision="ieee")
                else:
                    dv = dv + tl.dot(tl.trans(p.to(do.dtype)), do)
                    dp = tl.dot(do, tl.trans(v))

                ds = tl.where(valid, p * (dp - delta_m[:, None]), 0.0)
                # Exact first-principles forget-gate gradient:
                #   dA_i = -sum_j dS_{i,j} == 0 (softmax row-shift invariance),
                #   dA_j = +sum_i dS_{i,j} (accumulated in registers, zero atomics!)
                da_n = da_n + tl.sum(ds, axis=0)

                if IS_FP32:
                    dk = dk + tl.dot(tl.trans(ds.to(tl.float32)), q.to(tl.float32), input_precision="ieee")
                else:
                    dk = dk + tl.dot(tl.trans(ds.to(q.dtype)), q)

                start_m += BLOCK_M

            tl.store(dA_ptr + b * stride_dab + h * stride_dah + offs_n * stride_dat, da_n, mask=mask_n)

        dk = dk * sm_scale
        tl.store(
            dK_ptr + b * stride_dkb + h_kv * stride_dkh + offs_n[:, None] * stride_dkt + offs_d[None, :] * stride_dkd,
            dk.to(dK_ptr.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dV_ptr + b * stride_dvb + h_kv * stride_dvh + offs_n[:, None] * stride_dvt + offs_d[None, :] * stride_dvd,
            dv.to(dV_ptr.dtype.element_ty),
            mask=mask_n[:, None],
        )

    @triton.jit
    def _forget_flash_bwd_dq_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        A_ptr,
        dO_ptr,
        L_ptr,
        D_ptr,
        dQ_ptr,
        dA_row_ptr,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_ab, stride_ah, stride_at,
        stride_dob, stride_doh, stride_dot, stride_dod,
        stride_lb, stride_lh, stride_lt,
        stride_db, stride_dh, stride_dt,
        stride_dqb, stride_dqh, stride_dqt, stride_dqd,
        stride_dab, stride_dah, stride_dat,
        H_q,
        T_len,
        sm_scale,
        sm_scale_log2,
        G_GROUPS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CAUSAL: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_q
        h = pid_bh % H_q
        h_kv = h // G_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < T_len

        q = tl.load(
            Q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )
        do = tl.load(
            dO_ptr + b * stride_dob + h * stride_doh + offs_m[:, None] * stride_dot + offs_d[None, :] * stride_dod,
            mask=mask_m[:, None],
            other=0.0,
        )
        lse_m = tl.load(L_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta_m = tl.load(D_ptr + b * stride_db + h * stride_dh + offs_m * stride_dt, mask=mask_m, other=0.0).to(tl.float32)
        a_m = tl.load(A_ptr + b * stride_ab + h * stride_ah + offs_m * stride_at, mask=mask_m, other=0.0).to(tl.float32)

        dq = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        # Exact discrete gauge conservation: in exact arithmetic dA_row = -sum_j dS_{i,j} == 0,
        # while in finite-precision FP32 adding dA_row + dA_col enforces sum_t dA_t == 0 identically,
        # preventing O(T) drift amplification through torch.cumsum backward at T = 2K..32K!
        da_m = tl.zeros((BLOCK_M,), dtype=tl.float32)
        end_n = tl.minimum(T_len, (pid_m + 1) * BLOCK_M) if CAUSAL else T_len
        start_n = 0
        while start_n < end_n:
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T_len

            k = tl.load(
                K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            v = tl.load(
                V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            a_n = tl.load(A_ptr + b * stride_ab + h * stride_ah + offs_n * stride_at, mask=mask_n, other=0.0).to(tl.float32)

            if IS_FP32:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
            scores = qk * sm_scale_log2 - (a_m[:, None] - a_n[None, :]) * 1.4426950408889634

            if CAUSAL:
                valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
            else:
                valid = mask_m[:, None] & mask_n[None, :]
            p = tl.where(valid, tl.math.exp2(tl.where(valid, scores - lse_m[:, None], -1.0e9)), 0.0)

            if IS_FP32:
                dp = tl.dot(do.to(tl.float32), tl.trans(v.to(tl.float32)), input_precision="ieee")
            else:
                dp = tl.dot(do, tl.trans(v))
            ds = tl.where(valid, p * (dp - delta_m[:, None]), 0.0)
            da_m = da_m - tl.sum(ds, axis=1)

            if IS_FP32:
                dq = dq + tl.dot(ds.to(tl.float32), k.to(tl.float32), input_precision="ieee")
            else:
                dq = dq + tl.dot(ds.to(k.dtype), k)
            start_n += BLOCK_N

        dq = dq * sm_scale
        tl.store(
            dQ_ptr + b * stride_dqb + h * stride_dqh + offs_m[:, None] * stride_dqt + offs_d[None, :] * stride_dqd,
            dq.to(dQ_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.store(dA_row_ptr + b * stride_dab + h * stride_dah + offs_m * stride_dat, da_m, mask=mask_m)

    @triton.jit
    def _forget_decode_t1_splitk_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Aq_ptr,
        Ak_ptr,
        MidO_ptr,
        MidM_ptr,
        MidL_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_aqb, stride_aqh,
        stride_akb, stride_akh, stride_akt,
        stride_mob, stride_moh, stride_mos, stride_mod,
        stride_mmb, stride_mmh, stride_mms,
        H_q,
        T_kv,
        split_len,
        sm_scale_log2,
        G_GROUPS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """FlashDecoding split-K T=1 kernel with FP32 -(A_q - A_k) forget bias (full GPU SM occupancy at 32K)."""
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_q
        h = pid_bh % H_q
        h_kv = h // G_GROUPS

        s_start = pid_s * split_len
        s_end = tl.minimum(T_kv, s_start + split_len)
        offs_d = tl.arange(0, HEAD_DIM)

        q = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_d * stride_qd).to(tl.float32)
        aq = tl.load(Aq_ptr + b * stride_aqb + h * stride_aqh).to(tl.float32)

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

        start_n = s_start
        while start_n < s_end:
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < s_end

            k = tl.load(
                K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            v = tl.load(
                V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            ak = tl.load(
                Ak_ptr + b * stride_akb + h * stride_akh + offs_n * stride_akt,
                mask=mask_n,
                other=0.0,
            ).to(tl.float32)

            qk = tl.sum(k * q[None, :], axis=1)
            scores = tl.where(mask_n, qk * sm_scale_log2 - (aq - ak) * 1.4426950408889634, float("-inf"))

            blk_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, blk_max)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(tl.where(m_i == float("-inf"), -1.0e9, m_i - m_new)))
            p = tl.where(mask_n, tl.math.exp2(tl.where(mask_n, scores - m_new, -1.0e9)), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
            start_n += BLOCK_N

        tl.store(MidM_ptr + b * stride_mmb + h * stride_mmh + pid_s * stride_mms, m_i)
        tl.store(MidL_ptr + b * stride_mmb + h * stride_mmh + pid_s * stride_mms, l_i)
        tl.store(MidO_ptr + b * stride_mob + h * stride_moh + pid_s * stride_mos + offs_d * stride_mod, acc)

    @triton.jit
    def _forget_decode_t1_reduce_kernel(
        MidO_ptr,
        MidM_ptr,
        MidL_ptr,
        O_ptr,
        stride_mob, stride_moh, stride_mos, stride_mod,
        stride_mmb, stride_mmh, stride_mms,
        stride_ob, stride_oh, stride_od,
        H_q,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        b = pid_bh // H_q
        h = pid_bh % H_q
        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)

        m_s = tl.load(MidM_ptr + b * stride_mmb + h * stride_mmh + offs_s * stride_mms).to(tl.float32)
        l_s = tl.load(MidL_ptr + b * stride_mmb + h * stride_mmh + offs_s * stride_mms).to(tl.float32)
        m_global = tl.max(m_s, axis=0)
        valid = l_s > 0.0
        w_s = tl.where(valid, tl.math.exp2(tl.where(valid, m_s - m_global, -1.0e9)), 0.0)
        l_tot = tl.sum(w_s * l_s, axis=0)

        o_s = tl.load(
            MidO_ptr + b * stride_mob + h * stride_moh + offs_s[:, None] * stride_mos + offs_d[None, :] * stride_mod
        ).to(tl.float32)
        acc = tl.sum(w_s[:, None] * o_s, axis=0)
        out = acc / tl.maximum(l_tot, 1e-30)
        tl.store(O_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od, out.to(O_ptr.dtype.element_ty))


def _can_use_triton_forget_flash(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, A_fg: torch.Tensor) -> bool:
    if not (HAS_TRITON and q.is_cuda and k.is_cuda and v.is_cuda and A_fg.is_cuda):
        return False
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if A_fg.dtype == torch.float64:
        return False
    D_h = int(q.shape[-1])
    if D_h not in (16, 32, 64, 128):
        return False
    return True


class _ForgetFlashAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        A_fg: torch.Tensor,
        causal: bool,
    ) -> torch.Tensor:
        B, H, T, D_h = q.shape
        H_kv = k.shape[1]
        G = H // H_kv
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        a_c = A_fg.to(dtype=torch.float32).contiguous()

        out = torch.empty_like(q_c)
        lse = torch.empty((B, H, T), dtype=torch.float32, device=q_c.device)

        is_fp32 = q_c.dtype == torch.float32
        block_m = 32 if (D_h >= 128 or (is_fp32 and D_h >= 64)) else 64
        block_n = 32 if (D_h >= 128 or (is_fp32 and D_h >= 64)) else 64
        n_stages = 1 if is_fp32 else 2
        sm_scale = 1.0 / math.sqrt(float(D_h))
        sm_scale_log2 = sm_scale * _LOG2E

        grid = (triton.cdiv(T, block_m), B * H)
        _forget_flash_fwd_kernel[grid](
            q_c, k_c, v_c, a_c, out, lse,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            a_c.stride(0), a_c.stride(1), a_c.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            H_q=H, H_kv=H_kv, T_len=T,
            sm_scale_log2=sm_scale_log2,
            G_GROUPS=G, HEAD_DIM=D_h,
            BLOCK_M=block_m, BLOCK_N=block_n,
            CAUSAL=bool(causal), IS_FP32=is_fp32,
            num_warps=4, num_stages=n_stages,
        )
        _LAST_FORGET_ATTN_BACKEND["forward"] = f"triton_forget_flash_fwd_{'fp32' if is_fp32 else 'amp'}"
        ctx.save_for_backward(q_c, k_c, v_c, a_c, out, lse)
        ctx.causal = bool(causal)
        ctx.orig_a_dtype = A_fg.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_c, k_c, v_c, a_c, out, lse = ctx.saved_tensors
        causal = ctx.causal
        B, H, T, D_h = q_c.shape
        H_kv = k_c.shape[1]
        G = H // H_kv
        do_c = grad_out.to(dtype=q_c.dtype).contiguous()

        delta = torch.empty((B, H, T), dtype=torch.float32, device=q_c.device)
        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        da = torch.empty((B, H, T), dtype=torch.float32, device=q_c.device)
        da_row = torch.empty((B, H, T), dtype=torch.float32, device=q_c.device)

        is_fp32 = q_c.dtype == torch.float32
        block_m = 32 if (D_h >= 128 or (is_fp32 and D_h >= 64)) else 64
        block_n = 32 if (D_h >= 128 or (is_fp32 and D_h >= 64)) else 64
        n_stages = 1 if is_fp32 else 2
        sm_scale = 1.0 / math.sqrt(float(D_h))
        sm_scale_log2 = sm_scale * _LOG2E

        grid_m = (triton.cdiv(T, block_m), B * H)
        _forget_flash_bwd_preprocess_kernel[grid_m](
            out, do_c, delta,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            do_c.stride(0), do_c.stride(1), do_c.stride(2), do_c.stride(3),
            delta.stride(0), delta.stride(1), delta.stride(2),
            H_q=H, T_len=T, HEAD_DIM=D_h, BLOCK_M=block_m,
            num_warps=4,
        )

        grid_n = (triton.cdiv(T, block_n), B * H_kv)
        _forget_flash_bwd_dkdvda_kernel[grid_n](
            q_c, k_c, v_c, a_c, do_c, lse, delta, dk, dv, da,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            a_c.stride(0), a_c.stride(1), a_c.stride(2),
            do_c.stride(0), do_c.stride(1), do_c.stride(2), do_c.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            delta.stride(0), delta.stride(1), delta.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
            dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
            da.stride(0), da.stride(1), da.stride(2),
            H_kv=H_kv, T_len=T,
            sm_scale=sm_scale, sm_scale_log2=sm_scale_log2,
            G_GROUPS=G, HEAD_DIM=D_h,
            BLOCK_M=block_m, BLOCK_N=block_n,
            CAUSAL=causal, IS_FP32=is_fp32,
            num_warps=4, num_stages=n_stages,
        )

        _forget_flash_bwd_dq_kernel[grid_m](
            q_c, k_c, v_c, a_c, do_c, lse, delta, dq, da_row,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            a_c.stride(0), a_c.stride(1), a_c.stride(2),
            do_c.stride(0), do_c.stride(1), do_c.stride(2), do_c.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            delta.stride(0), delta.stride(1), delta.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
            da_row.stride(0), da_row.stride(1), da_row.stride(2),
            H_q=H, T_len=T,
            sm_scale=sm_scale, sm_scale_log2=sm_scale_log2,
            G_GROUPS=G, HEAD_DIM=D_h,
            BLOCK_M=block_m, BLOCK_N=block_n,
            CAUSAL=causal, IS_FP32=is_fp32,
            num_warps=4, num_stages=n_stages,
        )
        _LAST_FORGET_ATTN_BACKEND["backward"] = f"triton_forget_flash_bwd_{'fp32' if is_fp32 else 'amp'}"
        da_total = da + da_row
        return dq, dk, dv, da_total.to(dtype=ctx.orig_a_dtype), None


def fused_forget_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    A_fg: torch.Tensor,
    *,
    causal: bool = True,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Compute O(T)-memory causal FlashAttention-2 with FP32 scalar forgetting gate -(A_i - A_j).

    Dispatches to the pure-Triton FlashAttention-2 + FP32 forget-gate kernel on CUDA (for
    ``D_h in {16, 32, 64, 128}``, ``dropout_p == 0.0``, non-FP64), and falls back cleanly
    to the exact PyTorch reference on CPU / FP64 / dropout.
    """
    if dropout_p == 0.0 and _can_use_triton_forget_flash(q, k, v, A_fg):
        return _ForgetFlashAttentionFunction.apply(q, k, v, A_fg, bool(causal))
    dev_tag = "cuda" if q.is_cuda else "cpu"
    _LAST_FORGET_ATTN_BACKEND["forward"] = f"pytorch_{dev_tag}_forget_ref"
    _LAST_FORGET_ATTN_BACKEND["backward"] = f"pytorch_{dev_tag}_forget_ref"
    if dropout_p > 0.0:
        B, H, T, D_h = q.shape
        H_kv = k.shape[1]
        G = H // H_kv
        kf = k.repeat_interleave(G, dim=1) if G > 1 else k
        vf = v.repeat_interleave(G, dim=1) if G > 1 else v
        bias = -(A_fg.unsqueeze(-1) - A_fg.unsqueeze(-2))
        if causal:
            tri = torch.triu(torch.ones((T, T), dtype=torch.bool, device=q.device), diagonal=1)
            bias = bias.masked_fill(tri, float("-inf"))
        return F.scaled_dot_product_attention(q, kf, vf, attn_mask=bias.to(dtype=q.dtype), dropout_p=dropout_p, is_causal=False)
    return forget_attention_reference(q, k, v, A_fg, causal=causal)


def fused_forget_decode_t1(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    A_q: torch.Tensor,
    A_k_all: torch.Tensor,
) -> torch.Tensor:
    """1-launch fused T=1 KV-cache decode with FP32 scalar forget bias -(A_q - A_k).

    Args:
        q: ``(B, H, 1, D_h)``
        k_all, v_all: ``(B, H_kv, T_kv, D_h)``
        A_q: ``(B, H)`` or ``(B, H, 1)`` FP32 cumulative forget state at step ``t``
        A_k_all: ``(B, H, T_kv)`` FP32 cumulative forget states for cached keys ``0..T_kv-1``
    """
    B, H, T_q, D_h = q.shape
    assert T_q == 1, f"fused_forget_decode_t1 requires T_q == 1, got {T_q}"
    H_kv = k_all.shape[1]
    T_kv = k_all.shape[2]
    G = H // H_kv

    if HAS_TRITON and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16, torch.float32) and A_q.dtype != torch.float64 and D_h in (16, 32, 64, 128):
        q_c = q.squeeze(2).contiguous()          # (B, H, D_h)
        k_c = k_all.contiguous()                 # (B, H_kv, T_kv, D_h)
        v_c = v_all.contiguous()                 # (B, H_kv, T_kv, D_h)
        aq_c = A_q.to(dtype=torch.float32).reshape(B, H).contiguous()
        ak_c = A_k_all.to(dtype=torch.float32).contiguous()
        out = torch.empty_like(q_c)
        sm_scale_log2 = (1.0 / math.sqrt(float(D_h))) * _LOG2E
        block_n = 64 if (D_h >= 128 or T_kv < 128) else 128
        if T_kv >= 16384:
            num_splits = 32
        elif T_kv >= 1024:
            num_splits = 16
        else:
            num_splits = 4
        split_len = max(block_n, triton.cdiv(T_kv, num_splits))
        mid_o = torch.empty((B, H, num_splits, D_h), dtype=torch.float32, device=q_c.device)
        mid_m = torch.empty((B, H, num_splits), dtype=torch.float32, device=q_c.device)
        mid_l = torch.empty((B, H, num_splits), dtype=torch.float32, device=q_c.device)
        _forget_decode_t1_splitk_kernel[(num_splits, B * H)](
            q_c, k_c, v_c, aq_c, ak_c, mid_o, mid_m, mid_l,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            aq_c.stride(0), aq_c.stride(1),
            ak_c.stride(0), ak_c.stride(1), ak_c.stride(2),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
            mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
            H_q=H, T_kv=T_kv, split_len=split_len, sm_scale_log2=sm_scale_log2,
            G_GROUPS=G, HEAD_DIM=D_h, BLOCK_N=block_n,
            num_warps=4,
        )
        _forget_decode_t1_reduce_kernel[(B * H,)](
            mid_o, mid_m, mid_l, out,
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
            mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            H_q=H, NUM_SPLITS=num_splits, HEAD_DIM=D_h,
            num_warps=4,
        )
        _LAST_FORGET_ATTN_BACKEND["decode_t1"] = f"triton_forget_decode_t1_split{num_splits}"
        return out.unsqueeze(2)

    _LAST_FORGET_ATTN_BACKEND["decode_t1"] = f"pytorch_{'cuda' if q.is_cuda else 'cpu'}_forget_decode_t1_ref"
    return forget_decode_t1_reference(q, k_all, v_all, A_q, A_k_all)
