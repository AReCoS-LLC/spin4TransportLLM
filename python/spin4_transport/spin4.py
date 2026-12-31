# SPDX-License-Identifier: Apache-2.0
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


# ---------------------------------------------------------------------------
# Item 2 Primitives: Multi-Scale Angular-Velocity Spectrum, Isotropic Ball
# Diffeomorphism on su(2) (eliminating S^3 phase-wrapping at ||w|| > pi),
# and Token-Selectivity Gate Diagnostics.
# ---------------------------------------------------------------------------


def multiscale_angular_spectrum(
    n_blocks: int,
    *,
    omega_max: float = math.pi,
    omega_min: float = math.pi / 32.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Exact log-spaced angular-velocity ceiling ``Omega_m`` across ``n_blocks`` Spin(4) blocks.

        ``Omega_m = omega_max * (omega_min / omega_max) ** (m / max(n_blocks - 1, 1))``

    High-frequency local blocks (m = 0) retain full surjective reach ``[0, omega_max]``
    while low-frequency global scope blocks (m = n_blocks - 1) are bounded by ``omega_min``,
    preventing random-walk BCH phase saturation across 4x+ context extrapolation.
    """
    M = int(n_blocks)
    if M <= 0:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
    if not (0.0 < float(omega_min) <= float(omega_max)):
        raise ValueError(f"Require 0 < omega_min ({omega_min}) <= omega_max ({omega_max})")
    if M == 1:
        return torch.tensor([float(omega_max)], dtype=dtype, device=device)
    t = torch.arange(M, dtype=torch.float64, device=device) / float(M - 1)
    log_vals = math.log(float(omega_max)) * (1.0 - t) + math.log(float(omega_min)) * t
    return torch.exp(log_vals).to(dtype=dtype)


def isotropic_ball_squash(v: torch.Tensor, radius: torch.Tensor | float) -> torch.Tensor:
    """Exact SO(3)-equivariant diffeomorphism ``R^3 -> B(0, radius) subset su(2)``.

        ``w(v) = radius * (tanh(||v||_2) / ||v||_2) * v``

    Unlike coordinate-wise ``radius * tanh(v)`` — whose diagonal corner ``(r, r, r)`` has
    norm ``sqrt(3) * r = 5.44 rad > pi`` when ``r = pi``, causing non-injective S^3 phase
    wrapping under ``exp_unit_quaternion`` — ``isotropic_ball_squash`` preserves rotation
    axis identically and guarantees ``||w(v)||_2 < radius`` for all ``v in R^3``, with an
    exact smooth Taylor branch ``1 - r2/3 + 2*r2^2/15`` near ``v = 0``.
    """
    if v.shape[-1] != 3:
        raise ValueError(f"Expected last dim 3 for su(2) vector v, got {v.shape[-1]}")
    r2 = torch.sum(v * v, dim=-1, keepdim=True)
    small = r2 < 1e-8
    safe_r2 = torch.where(small, torch.ones_like(r2), r2)
    r = torch.sqrt(safe_r2)
    scale = torch.where(small, 1.0 - r2 / 3.0 + (2.0 / 15.0) * (r2 * r2), torch.tanh(r) / r)
    return (radius * scale) * v


def compute_gate_selectivity_diagnostics(
    gates: torch.Tensor,
    is_delimiter_mask: torch.Tensor | None = None,
) -> dict:
    """Compute exact distribution & delimiter-vs-filler selectivity diagnostics for boundary gates.

    Directly tests whether a learned gate acts as a token-selective structural switch
    (``gate_delim_vs_filler_ratio >> 1`` and non-trivial ``gate_std``) or collapses to a
    uniform global shrinker (``gate_std ~ 0``, ``ratio ~ 1``).
    """
    g = gates.detach().float()
    flat = g.reshape(-1)
    q = torch.quantile(flat, torch.tensor([0.10, 0.50, 0.90], device=flat.device, dtype=flat.dtype))
    out = {
        "gate_mean": round(float(flat.mean().item()), 6),
        "gate_std": round(float(flat.std(unbiased=False).item()), 6),
        "gate_p10": round(float(q[0].item()), 6),
        "gate_p50": round(float(q[1].item()), 6),
        "gate_p90": round(float(q[2].item()), 6),
    }
    if is_delimiter_mask is not None:
        m = is_delimiter_mask.to(device=g.device, dtype=torch.bool)
        # Broadcast (B, T) mask onto (B, T, H) if needed
        while m.ndim < g.ndim:
            m = m.unsqueeze(-1)
        m = m.expand_as(g)
        d_vals = g[m]
        f_vals = g[~m]
        d_mean = float(d_vals.mean().item()) if d_vals.numel() > 0 else float("nan")
        f_mean = float(f_vals.mean().item()) if f_vals.numel() > 0 else float("nan")
        out["gate_delim_mean"] = round(d_mean, 6)
        out["gate_filler_mean"] = round(f_mean, 6)
        out["gate_delim_vs_filler_ratio"] = (
            round(d_mean / max(f_mean, 1e-8), 6) if (math.isfinite(d_mean) and math.isfinite(f_mean)) else float("nan")
        )
    return out


# ---------------------------------------------------------------------------
# Item 3 Primitives: Exact Pin(4) -> O(4) Reflection / Parity Extension
# Cl(4, 0) Semidirect Product: Pin(4) / {+-1} ~= O(4) = (SU(2)_L x SU(2)_R) ⋊_sigma Z_2
# Unlocks det = -1 reflections, 4D Householder reflections, and 1-layer S_5
# while preserving exact Q_rot @ K_rot^T FlashAttention factorization!
# ---------------------------------------------------------------------------


def pin4_apply(q_l: torch.Tensor, q_r: torch.Tensor, parity: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply exact Pin(4) -> O(4) orthogonal operator ``(q_l, q_r, p)`` to ``v in R^4``.

        ``R_{(q_L, q_R, +1)}(v) = q_L * v * conj(q_R)``        (proper rotation, det = +1)
        ``R_{(q_L, q_R, -1)}(v) = q_L * conj(v) * conj(q_R)``  (improper reflection, det = -1)

    ``parity`` has shape ``(..., 1)`` with values in ``{+1, -1}`` (or smooth STE ``p in [-1, 1]``).
    For exact ``parity in {+1, -1}``, ``||R(v)||_2 == ||v||_2`` and ``<R(u), R(v)> == <u, v>``.
    """
    if parity.shape[-1] != 1:
        parity = parity.unsqueeze(-1)
    # Unified algebraic formula: v_tilde = (v0, p * v1, p * v2, p * v3)
    # At p = +1 -> v; at p = -1 -> conj(v) = (v0, -v1, -v2, -v3)!
    v_tilde = torch.cat((v[..., :1], parity * v[..., 1:]), dim=-1)
    return quat_mul(quat_mul(q_l, v_tilde), quat_conj(q_r))


def pin4_compose(
    q_l1: torch.Tensor,
    q_r1: torch.Tensor,
    p1: torch.Tensor,
    q_l2: torch.Tensor,
    q_r2: torch.Tensor,
    p2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact strictly associative Pin(4) semidirect product ``R1 o R2`` in ``(SU(2) x SU(2)) ⋊_sigma Z_2``.

    Because quaternion conjugation is an anti-automorphism ``conj(a b c) = conj(c) conj(b) conj(a)``,
    an improper left factor (``p1 = -1``) swaps the right factor's ``(q_L2, q_R2) -> (q_R2, q_L2)``:
        ``(q_L1, q_R1, +1) * (q_L2, q_R2, p2) = (q_L1 * q_L2, q_R1 * q_R2, +p2)``
        ``(q_L1, q_R1, -1) * (q_L2, q_R2, p2) = (q_L1 * q_R2, q_R1 * q_L2, -p2)``
    """
    if p1.shape[-1] != 1:
        p1 = p1.unsqueeze(-1)
    if p2.shape[-1] != 1:
        p2 = p2.unsqueeze(-1)
    # Smooth exact selector: at p1=+1 -> (q_l2, q_r2); at p1=-1 -> (q_r2, q_l2)
    alpha = 0.5 * (1.0 + p1)
    beta = 0.5 * (1.0 - p1)
    eff_l2 = alpha * q_l2 + beta * q_r2
    eff_r2 = alpha * q_r2 + beta * q_l2
    return quat_mul(q_l1, eff_l2), quat_mul(q_r1, eff_r2), p1 * p2


def pin4_inverse(
    q_l: torch.Tensor, q_r: torch.Tensor, parity: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact inverse ``(q_l, q_r, p)^{-1}`` in Pin(4):
        ``p = +1 -> (conj(q_l), conj(q_r), +1)``
        ``p = -1 -> (conj(q_r), conj(q_l), -1)``
    """
    if parity.shape[-1] != 1:
        parity = parity.unsqueeze(-1)
    alpha = 0.5 * (1.0 + parity)
    beta = 0.5 * (1.0 - parity)
    inv_l = quat_conj(alpha * q_l + beta * q_r)
    inv_r = quat_conj(alpha * q_r + beta * q_l)
    return inv_l, inv_r, parity


def pin4_parallel_prefix(
    q_l: torch.Tensor,
    q_r: torch.Tensor,
    parity: torch.Tensor,
    dim: int = -2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Associative O(log T) Hillis-Steele parallel prefix product in ``Pin(4) -> O(4)``.

    Computes cumulative orthogonal frames ``U_t = R_0 o R_1 o ... o R_t in O(4)``
    preserving exact FlashAttention factorization ``<U_i(q_i), U_j(k_j)> = <q_i, (U_i^{-1} o U_j)(k_j)>``
    across arbitrary sequences of proper rotations (det=+1) and improper reflections (det=-1).
    """
    if parity.shape[-1] != 1:
        parity = parity.unsqueeze(-1)
    ndim = q_l.ndim
    d = dim if dim >= 0 else ndim + dim
    if d != ndim - 2:
        q_l = q_l.movedim(d, -2)
        q_r = q_r.movedim(d, -2)
        parity = parity.movedim(d, -2)
    T = q_l.shape[-2]
    Ul, Ur, Up = q_l, q_r, parity
    step = 1
    while step < T:
        nl, nr, np_ = pin4_compose(
            Ul[..., :-step, :], Ur[..., :-step, :], Up[..., :-step, :],
            Ul[..., step:, :], Ur[..., step:, :], Up[..., step:, :],
        )
        Ul = torch.cat((Ul[..., :step, :], nl), dim=-2)
        Ur = torch.cat((Ur[..., :step, :], nr), dim=-2)
        Up = torch.cat((Up[..., :step, :], np_), dim=-2)
        step *= 2
    Ul = Ul * torch.rsqrt(torch.sum(Ul * Ul, dim=-1, keepdim=True).clamp_min(1e-12))
    Ur = Ur * torch.rsqrt(torch.sum(Ur * Ur, dim=-1, keepdim=True).clamp_min(1e-12))
    if d != ndim - 2:
        Ul = Ul.movedim(-2, d)
        Ur = Ur.movedim(-2, d)
        Up = Up.movedim(-2, d)
    return Ul, Ur, Up


def pin4_householder(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 4D Householder reflection ``P_u = I - 2 u_hat u_hat^T in O(4)`` in Pin(4) form.

    Algebraic identity: for unit quaternion ``u_hat in S^3 subset H``,
        ``R_{(-u_hat, conj(u_hat), -1)}(v) = -u_hat * conj(v) * u_hat = v - 2 <u_hat, v> u_hat``.
    """
    if u.shape[-1] != 4:
        raise ValueError(f"Expected 4D reflection normal u, got last dim {u.shape[-1]}")
    u_hat = u * torch.rsqrt(torch.sum(u * u, dim=-1, keepdim=True).clamp_min(1e-12))
    q_l = -u_hat
    q_r = quat_conj(u_hat)
    parity = -torch.ones_like(u_hat[..., :1])
    return q_l, q_r, parity


def pin4_from_o4_step(
    w_l: torch.Tensor,
    w_r: torch.Tensor,
    parity_logit: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Straight-Through Pin(4) step with exact det = +-1 forward isometry.

    Forward uses hard ``p_hard in {+1, -1}`` so ``||R(v)||_2 == ||v||_2`` identically;
    backward passes smooth ``tanh(parity_logit / temperature)`` gradients into ``parity_logit``.
    """
    q_l = exp_unit_quaternion(w_l)
    q_r = exp_unit_quaternion(w_r)
    if parity_logit.shape[-1] != 1:
        parity_logit = parity_logit.unsqueeze(-1)
    p_hard = torch.where(parity_logit >= 0.0, torch.ones_like(parity_logit), -torch.ones_like(parity_logit))
    p_soft = torch.tanh(parity_logit / max(float(temperature), 1e-6))
    p_ste = p_hard + (p_soft - p_soft.detach())
    return q_l, q_r, p_ste


def pin4_to_o4_matrix(q_l: torch.Tensor, q_r: torch.Tensor, parity: torch.Tensor) -> torch.Tensor:
    """Convert Pin(4) element ``(q_l, q_r, parity)`` into explicit 4x4 orthogonal matrix in O(4)."""
    eye4 = torch.eye(4, dtype=q_l.dtype, device=q_l.device)
    cols = []
    for k in range(4):
        ek = eye4[k].expand_as(q_l)
        cols.append(pin4_apply(q_l, q_r, parity, ek))
    return torch.stack(cols, dim=-1)
