# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Exact Clifford Spin(4) ~= SU(2)_L x SU(2)_R -> SO(4) paired unit-quaternion algebra.

Every rotation R in SO(4) is represented cleanly and without matrix inversion by
a pair of independent unit quaternions (q_L, q_R) in S^3 x S^3 ~= SU(2)_L x SU(2)_R
acting on v in R^4 ~= H via:

    R_{(q_L, q_R)}(v) = q_L * v * conj(q_R).

Mathematical distinction:
    (q_L, q_R) in SU(2)_L x SU(2)_R is a *pair of unit quaternions* covering SO(4),
    NOT a conventional rigid-body SE(3) dual quaternion (q_real + eps * q_dual, eps^2 = 0).

Key mathematical properties guaranteed unconditionally:
  1. Exact isometry (zero residual erasure): ||R(v)||_2 == ||v||_2 and
     <R(u), R(v)> == <u, v> to machine precision.
  2. Exact rational Cayley parameterization without matrix inversion:
     u in R^3  |-->  q(u) = (1, u_1, u_2, u_3) / sqrt(1 + ||u||^2) in S^3.
  3. Exact inverse / clause-close cancellation:
     q(-u) = conj(q(u))  =>  q(u) * q(-u) = (1, 0, 0, 0).
  4. Non-commutative composition:
     R_{(q_L1, q_R1)} o R_{(q_L2, q_R2)} = R_{(q_L1 * q_L2, q_R1 * q_R2)},
     supporting O(log T) associative parallel prefix scan along sequence length T.
  5. Exact Abelian RoPE inclusion SO(2) x SO(2) subset SO(4):
     For planar angles (theta_1, theta_2) on coordinates (0,1) and (2,3),
         alpha = (theta_2 + theta_1) / 2,  beta = (theta_2 - theta_1) / 2,
         q_L = (cos alpha, sin alpha, 0, 0),  q_R = (cos beta, sin beta, 0, 0)
     recovers standard RoPE identically at initialization (W_biv = 0).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton product of quaternions ``a, b`` of shape ``(..., 4)``."""
    a0, a1, a2, a3 = a.unbind(dim=-1)
    b0, b1, b2, b3 = b.unbind(dim=-1)
    return torch.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate ``(q0, -q1, -q2, -q3)`` (exact inverse for unit quaternions)."""
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def cayley_unit_quaternion(u: torch.Tensor) -> torch.Tensor:
    """Exact rational stereographic/Cayley map ``R^3 -> S^3 ~= SU(2)`` (zero matrix inverse).

    For ``u = (u1, u2, u3)``:
        ``q(u) = (1, u1, u2, u3) / sqrt(1 + u1^2 + u2^2 + u3^2)``
    Satisfies ``||q(u)||_2 == 1`` and ``q(-u) == conj(q(u))`` identically.
    """
    if u.shape[-1] != 3:
        raise ValueError(f"Expected last dim 3 for su(2) generator u, got {u.shape[-1]}")
    ones = torch.ones_like(u[..., :1])
    raw = torch.cat([ones, u], dim=-1)
    inv_norm = torch.rsqrt(1.0 + torch.sum(u * u, dim=-1, keepdim=True))
    return raw * inv_norm


def exp_unit_quaternion(w: torch.Tensor) -> torch.Tensor:
    """Exact surjective SU(2) Lie-group exponential map ``R^3 -> S^3 ~= SU(2)``.

    For ``w = (w1, w2, w3)`` with ``theta = ||w||_2``:
        ``exp(w) = (cos(theta), sinc(theta) * w) in S^3,   sinc(theta) = sin(theta) / theta``.

    Unlike single-hemisphere Cayley (which forces ``q_{L,0} > 0`` and ``q_{R,0} > 0``,
    topologically excluding half of ``SO(4)`` and all 180-deg involutions ``q_0 = 0``),
    ``exp_unit_quaternion`` surjectively covers 100% of ``Spin(4) = S^3 x S^3 -> SO(4)``
    — including exact non-solvable ``A_5`` 4-simplex elements (e.g. ``CYC5`` with
    ``q_{L,0} > 0, q_{R,0} < 0`` and order-2 double transpositions with ``q_0 = 0``) —
    with exact unit norm ``||exp(w)||_2 == 1``, exact step-0 identity ``exp(0) = (1,0,0,0)``,
    and zero gradient singularities at ``theta = 0``, ``pi/2``, or ``pi``.
    """
    if w.shape[-1] != 3:
        raise ValueError(f"Expected last dim 3 for su(2) exponential generator w, got {w.shape[-1]}")
    theta2 = torch.sum(w * w, dim=-1, keepdim=True)
    small = theta2 < 1e-8
    safe_t2 = torch.where(small, torch.ones_like(theta2), theta2)
    theta = torch.sqrt(safe_t2)
    sinc = torch.where(small, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, torch.sin(theta) / theta)
    cos_t = torch.where(small, 1.0 - 0.5 * theta2 + (theta2 * theta2) / 24.0, torch.cos(theta))
    return torch.cat([cos_t, sinc * w], dim=-1)


def exp_unit_quaternion_vjp(w: torch.Tensor, dq: torch.Tensor) -> torch.Tensor:
    """Exact analytical VJP ``dL/dw`` for ``q = exp_unit_quaternion(w)`` given ``dq = dL/dq``.

        ``dL/dw = sinc(theta) * dq_v + (gamma(theta) * <dq_v, w> - sinc(theta) * dq_0) * w``
        ``gamma(theta) = (cos(theta) - sinc(theta)) / theta^2 = -1/3 + theta^2/30 - theta^4/840 + ...``
    """
    theta2 = torch.sum(w * w, dim=-1, keepdim=True)
    small = theta2 < 1e-8
    safe_t2 = torch.where(small, torch.ones_like(theta2), theta2)
    theta = torch.sqrt(safe_t2)
    sinc = torch.where(small, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, torch.sin(theta) / theta)
    cos_t = torch.where(small, 1.0 - 0.5 * theta2 + (theta2 * theta2) / 24.0, torch.cos(theta))
    gamma = torch.where(
        small,
        -1.0 / 3.0 + theta2 / 30.0 - (theta2 * theta2) / 840.0,
        (cos_t - sinc) / safe_t2,
    )
    dq0 = dq[..., :1]
    dqv = dq[..., 1:]
    dot_wv = torch.sum(dqv * w, dim=-1, keepdim=True)
    return sinc * dqv + (gamma * dot_wv - sinc * dq0) * w


def spin4_apply(q_l: torch.Tensor, q_r: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply Spin(4) rotor ``(q_l, q_r)`` to 4D vector ``v``: ``q_l * v * conj(q_r)``."""
    return quat_mul(quat_mul(q_l, v), quat_conj(q_r))


def spin4_compose(
    q_l1: torch.Tensor,
    q_r1: torch.Tensor,
    q_l2: torch.Tensor,
    q_r2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compose two Spin(4) rotors: ``R1 o R2`` -> ``(q_l1 * q_l2, q_r1 * q_r2)``."""
    return quat_mul(q_l1, q_l2), quat_mul(q_r1, q_r2)


def quat_parallel_prefix(q: torch.Tensor, dim: int = -2) -> torch.Tensor:
    """Associative O(log T) Hillis-Steele parallel prefix product along ``dim``.

    Given step quaternions ``q_0, q_1, ..., q_{T-1}`` along ``dim``, returns
    cumulative frames ``U_t = q_0 * q_1 * ... * q_t`` normalized to exact unit
    length to eliminate floating-point drift over long sequences.
    """
    ndim = q.ndim
    d = dim if dim >= 0 else ndim + dim
    if d != ndim - 2:
        q = q.movedim(d, -2)
    T = q.shape[-2]
    U = q
    step = 1
    while step < T:
        left = U[..., :-step, :]
        right = U[..., step:, :]
        prod = quat_mul(left, right)
        U = torch.cat([U[..., :step, :], prod], dim=-2)
        step *= 2
    # Project tiny FP32 rounding back onto exact S^3 (unit norm invariant).
    U = U * torch.rsqrt(torch.sum(U * U, dim=-1, keepdim=True).clamp_min(1e-12))
    if d != ndim - 2:
        U = U.movedim(-2, d)
    return U


def exact_rope_spin4_bias(
    head_dim: int,
    *,
    base: float = 10000.0,
    map_type: str = "cayley",
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute exact Spin(4) generator bias ``(head_dim // 4, 6)`` reproducing RoPE.

    Standard RoPE rotates 2D planes ``(0,1), (2,3), ...`` by frequencies
    ``omega_k = base^{-2k / head_dim}``. Grouping consecutive planes ``(2m, 2m+1)``
    into 4D Spin(4) blocks, setting:
      - for ``map_type == "cayley"``:
            ``u_L1 = tan((omega_{2m+1} + omega_{2m}) / 2)``
            ``u_R1 = tan((omega_{2m+1} - omega_{2m}) / 2)``
      - for ``map_type == "exp"``:
            ``w_L1 = (omega_{2m+1} + omega_{2m}) / 2``
            ``w_R1 = (omega_{2m+1} - omega_{2m}) / 2``
    and all cross-plane generators ``L2, L3, R2, R3 = 0`` reproduces standard RoPE
    identically at step 0.
    """
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim must be divisible by 4 for Spin(4) blocks, got {head_dim}")
    if map_type not in ("cayley", "exp"):
        raise ValueError(f"Unsupported map_type '{map_type}'; use 'cayley' or 'exp'")
    half = head_dim // 2
    n_blocks = head_dim // 4
    freqs = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float64, device=device) / half))
    w1 = freqs[0::2]  # (n_blocks,) plane (0,1)
    w2 = freqs[1::2]  # (n_blocks,) plane (2,3)
    alpha = 0.5 * (w2 + w1)
    beta = 0.5 * (w2 - w1)
    bias = torch.zeros((n_blocks, 6), dtype=torch.float64, device=device)
    if map_type == "exp":
        bias[:, 0] = alpha  # w_L1
        bias[:, 3] = beta   # w_R1
    else:
        bias[:, 0] = torch.tan(alpha)  # u_L1
        bias[:, 3] = torch.tan(beta)   # u_R1
    return bias.to(dtype=dtype)


def spin4_to_so4_matrix(q_l: torch.Tensor, q_r: torch.Tensor) -> torch.Tensor:
    """Convert Spin(4) unit quaternion pair ``(q_l, q_r)`` into explicit 4x4 SO(4) matrix."""
    eye4 = torch.eye(4, dtype=q_l.dtype, device=q_l.device)
    cols = []
    for k in range(4):
        ek = eye4[k].expand_as(q_l)
        cols.append(spin4_apply(q_l, q_r, ek))
    return torch.stack(cols, dim=-1)
