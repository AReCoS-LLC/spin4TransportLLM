# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Drop-in PyTorch Spin(4) Clifford Frame-Transport Attention & Transformer Block."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spin4 import (
    cayley_unit_quaternion,
    exact_rope_spin4_bias,
    quat_mul,
    quat_parallel_prefix,
    spin4_apply,
)
from .triton_kernel import fused_spin4_transport_qk


def apply_rope_so2(q: torch.Tensor, k: torch.Tensor, *, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standard Abelian SO(2) Rotary Positional Embedding on ``(B, H, T, Dh)``."""
    _, _, T, Dh = q.shape
    half = Dh // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=q.device, dtype=q.dtype) / half))
    pos = torch.arange(T, device=q.device, dtype=q.dtype)
    angles = torch.outer(pos, freqs)
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    return _rot(q), _rot(k)


def alibi_slopes(n_heads: int) -> list[float]:
    """Exact geometric head slopes from Press et al. (2022) ALiBi (ICLR 2022).

    For power-of-2 ``n_heads``, returns ``2^{-8k/H}`` for ``k = 1..H``.
    For non-power-of-2 ``n_heads``, uses the official Press et al. interpolation
    combining the largest power-of-2 base ``n = 2^floor(log2 H)`` with the first
    ``H - n`` half-step slopes ``2^{-4(2j-1)/n}``.
    """
    if n_heads <= 0:
        raise ValueError(f"n_heads must be positive, got {n_heads}")

    def _pow2_slopes(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3.0)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    if (n_heads & (n_heads - 1)) == 0:
        return _pow2_slopes(n_heads)
    closest_pow2 = 1 << (n_heads.bit_length() - 1)
    base = _pow2_slopes(closest_pow2)
    extra_base = _pow2_slopes(2 * closest_pow2)
    return base + extra_base[0::2][: n_heads - closest_pow2]


def build_alibi_bias(
    seq_len: int,
    n_heads: int,
    *,
    causal: bool = True,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build exact ALiBi additive attention bias ``(1, H, T, T)`` for causal or bidirectional attention."""
    slopes = torch.tensor(alibi_slopes(n_heads), dtype=dtype, device=device)[:, None, None]
    pos = torch.arange(seq_len, dtype=dtype, device=device)
    rel = pos[:, None] - pos[None, :]  # i - j
    if causal:
        bias = -slopes * rel.clamp_min(0.0)[None, :, :]
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
        bias = bias.masked_fill(mask[None, :, :], float("-inf"))
        return bias.unsqueeze(0)
    return (-slopes * rel.abs()[None, :, :]).unsqueeze(0)


@dataclass
class Spin4KVCache:
    """Exact O(1)-frame incremental KV-cache for autoregressive Spin(4) decoding.

    Because keys are stored already rotated into the global frame
    ``k_rot_j = U_{L,j} k_j conj(U_{R,j})`` and cumulative Spin(4) transport satisfies
    ``U_t = U_{t-1} q_t``, incremental decoding only needs to store the single latest
    FP32 unit-quaternion pair ``(last_U_l, last_U_r)`` (8 floats per head-block) and
    updates frames in O(1) per generated token with exact mathematical parity to
    full-sequence causal prefill.
    """

    k_rot: torch.Tensor
    v: torch.Tensor
    last_U_l: torch.Tensor
    last_U_r: torch.Tensor

    @property
    def seq_len(self) -> int:
        return int(self.k_rot.shape[2])


class Spin4FrameTransportAttention(nn.Module):
    """Non-Commutative Clifford Spin(4) / SO(4) Frame-Transport Multi-Head Attention.

    Generalizes standard Abelian SO(2) RoPE to input-dependent non-commutative
    SO(4) parallel transport via the exact double cover Spin(4) ~= SU(2)_L x SU(2)_R:

      1. Each token hidden state ``h_t`` predicts a bounded Lie-algebra residual
             ``gen_t = b_RoPE + max_delta * tanh(W_up (W_down h_t))``
         with ``W_down`` orthonormal and ``W_up = 0`` at step 0, giving exact
         RoPE equivalence (``< 1e-11`` FP64) with immediate non-zero first-step
         gradient (``tanh'(0) = 1``) and bounded phase drift on OOD tokens.
      2. Exact rational Cayley unit quaternions ``(q_{L,t}, q_{R,t}) in S^3 x S^3``
         (zero matrix inversion) are composed via an O(log T) associative parallel
         prefix scan (using fused Triton SRAM kernels on CUDA inference when available).
      3. Setting ``abelian_only=True`` zeroes only the 4 cross-plane non-commutative
         bivector channels ``(u_L2, u_L3, u_R2, u_R3)`` while keeping the exact same
         parameter count, enabling a strict confound-free ablation isolating
         non-commutativity from extra learned parameters.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        causal: bool = True,
        bivector_rank: int = 16,
        rope_base: float = 10000.0,
        max_bivector_delta: float = 1.5,
        abelian_only: bool = False,
        n_spin4_heads: Optional[int] = None,
        n_structural_cues: int = 0,
        dropout: float = 0.0,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_spin4_heads = self.n_heads if n_spin4_heads is None else int(n_spin4_heads)
        if not (1 <= self.n_spin4_heads <= self.n_heads):
            raise ValueError(f"n_spin4_heads ({self.n_spin4_heads}) must be in [1, {self.n_heads}]")
        self.n_rope_heads = self.n_heads - self.n_spin4_heads
        self.head_dim = self.d_model // self.n_heads
        if self.head_dim % 4 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 4 for Spin(4) blocks")
        self.n_blocks = self.head_dim // 4
        self.causal = bool(causal)
        self.bivector_rank = int(bivector_rank)
        self.rope_base = float(rope_base)
        self.max_bivector_delta = float(max_bivector_delta)
        self.abelian_only = bool(abelian_only)
        self.dropout = float(dropout)
        factory = {"dtype": dtype, "device": device}

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False, **factory)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False, **factory)

        # Saddle-free bounded Lie-algebra residual around exact RoPE frequencies
        # for the `n_spin4_heads` non-commutative heads (remaining `n_rope_heads` use drift-free RoPE):
        #   gen = rope_bias + max_bivector_delta * tanh(biv_up(biv_down(x)))
        # Exact step-0 RoPE (W_up = 0) with immediate non-zero gradient (tanh'(0) = 1).
        self.n_gen = self.n_spin4_heads * self.n_blocks * 6
        self.biv_down = nn.Linear(self.d_model, self.bivector_rank, bias=False, **factory)
        self.biv_up = nn.Linear(self.bivector_rank, self.n_gen, bias=False, **factory)
        nn.init.orthogonal_(self.biv_down.weight)
        nn.init.zeros_(self.biv_up.weight)

        bias_dtype = dtype if dtype is not None else torch.float32
        rope_bias = exact_rope_spin4_bias(self.head_dim, base=self.rope_base, dtype=bias_dtype, device=device)
        full_bias = rope_bias.unsqueeze(0).expand(self.n_spin4_heads, self.n_blocks, 6).reshape(-1).clone()
        self.rope_bias = nn.Parameter(full_bias)

        # Channel mask for strict Abelian SO(2)xSO(2) ablation: keeps ONLY (u_L1, u_R1) at indices (0, 3)
        ab_mask = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=bias_dtype, device=device)
        self.register_buffer("_abelian_mask", ab_mask, persistent=False)

        if n_structural_cues > 0:
            self.cue_emb = nn.Embedding(n_structural_cues, self.n_gen, **factory)
            nn.init.zeros_(self.cue_emb.weight)
        else:
            self.cue_emb = None

    @classmethod
    def from_rope_weights(
        cls,
        qkv_weight: torch.Tensor,
        out_weight: torch.Tensor,
        n_heads: int,
        *,
        causal: bool = True,
        bivector_rank: int = 16,
        rope_base: float = 10000.0,
        max_bivector_delta: float = 1.5,
        abelian_only: bool = False,
        n_spin4_heads: Optional[int] = None,
    ) -> "Spin4FrameTransportAttention":
        """Warm-start a Spin(4) attention layer from pretrained RoPE QKV & output weights.

        At step 0 after loading, forward outputs match the source RoPE layer to machine
        precision (zero warm-start loss spike), ready for Spin(4) continual pretraining or fine-tuning.
        """
        d_model = out_weight.shape[0]
        mod = cls(
            d_model=d_model,
            n_heads=n_heads,
            causal=causal,
            bivector_rank=bivector_rank,
            rope_base=rope_base,
            max_bivector_delta=max_bivector_delta,
            abelian_only=abelian_only,
            n_spin4_heads=n_spin4_heads,
            dtype=qkv_weight.dtype,
            device=qkv_weight.device,
        )
        with torch.no_grad():
            mod.qkv.weight.copy_(qkv_weight)
            mod.out_proj.weight.copy_(out_weight)
        return mod

    def _compute_generators(self, x: torch.Tensor, cue_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x.shape
        # Under FP16/BF16 AMP with FP32 master weights (even when LayerNorm outputs FP32),
        # keep Lie-algebra generators in FP32 so Cayley & reverse-cumsum adjoints never overflow FP16.
        try:
            autocast_active = torch.is_autocast_enabled(x.device.type)
        except TypeError:
            autocast_active = (
                (x.device.type == "cuda" and torch.is_autocast_enabled())
                or (x.device.type == "cpu" and torch.is_autocast_cpu_enabled())
            )
        in_amp = x.dtype in (torch.float16, torch.bfloat16) or autocast_active
        if in_amp and self.biv_down.weight.dtype == torch.float32:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x.float()
                delta = self.max_bivector_delta * torch.tanh(self.biv_up(self.biv_down(xf)))
                if self.cue_emb is not None and cue_ids is not None:
                    delta = delta + self.cue_emb(cue_ids).float()
                gen = (self.rope_bias.float() + delta).reshape(B, T, self.n_spin4_heads, self.n_blocks, 6).permute(0, 2, 3, 1, 4)
        else:
            delta = self.max_bivector_delta * torch.tanh(self.biv_up(self.biv_down(x)))
            if self.cue_emb is not None and cue_ids is not None:
                delta = delta + self.cue_emb(cue_ids)
            gen = (self.rope_bias + delta).reshape(B, T, self.n_spin4_heads, self.n_blocks, 6).permute(0, 2, 3, 1, 4)
        if self.abelian_only:
            gen = gen * self._abelian_mask.to(dtype=gen.dtype, device=gen.device)
        return gen

    def compute_transport_frames(
        self,
        x: torch.Tensor,
        cue_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-step and cumulative Spin(4) frames ``(q_l, q_r, U_l, U_r)``."""
        gen = self._compute_generators(x, cue_ids=cue_ids)
        u_both = torch.stack((gen[..., :3], gen[..., 3:]), dim=0)
        q_both = cayley_unit_quaternion(u_both)
        U_both = quat_parallel_prefix(q_both, dim=-2)
        return q_both[0], q_both[1], U_both[0], U_both[1]

    def _curvature_from_gen(self, gen: torch.Tensor, *, smoothness_weight: float = 0.5) -> torch.Tensor:
        """Compute discrete Taha-Hertz Appellian geodesic curvature directly from already-computed ``gen``."""
        b_rope = self.rope_bias.to(dtype=gen.dtype, device=gen.device).reshape(1, self.n_spin4_heads, self.n_blocks, 1, 6)
        if self.abelian_only:
            b_rope = b_rope * self._abelian_mask.to(dtype=gen.dtype, device=gen.device)
        dev = gen - b_rope
        e_dev = 0.5 * torch.mean(dev * dev)
        if gen.shape[-2] >= 3 and smoothness_weight > 0.0:
            accel = dev[..., 2:, :] - 2.0 * dev[..., 1:-1, :] + dev[..., :-2, :]
            e_acc = 0.5 * float(smoothness_weight) * torch.mean(accel * accel)
            return e_dev + e_acc
        return e_dev

    def geodesic_curvature_energy(
        self,
        x: torch.Tensor,
        *,
        cue_ids: Optional[torch.Tensor] = None,
        smoothness_weight: float = 0.5,
    ) -> torch.Tensor:
        """Compute discrete Taha-Hertz Appellian geodesic curvature of the Spin(4) connection.

        Measures mean squared deviation from the flat constant-velocity Abelian RoPE geodesic
        plus discrete second-difference acceleration (trajectory bending energy) along T:
            A_Spin4 = 0.5 * E[||gen_t - b_RoPE||^2] + 0.5 * w * E[||gen_{t+1} - 2 gen_t + gen_{t-1}||^2].
        Minimizing A_Spin4 keeps transport on the flat RoPE geodesic on routine prose and
        concentrates non-commutative curvature at true structural boundaries.
        """
        gen = self._compute_generators(x, cue_ids=cue_ids)  # (B, H, NB, T, 6)
        return self._curvature_from_gen(gen, smoothness_weight=smoothness_weight)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cue_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[Spin4KVCache] = None,
        use_cache: bool = False,
        return_curvature: bool = False,
        curvature_smoothness_weight: float = 0.5,
        return_diagnostics: bool = False,
    ) -> Union[torch.Tensor, Tuple]:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        gen = self._compute_generators(x, cue_ids=cue_ids)
        hs = self.n_spin4_heads
        q_s, k_s = q[:, :hs], k[:, :hs]
        q4 = q_s.reshape(B, hs, T, self.n_blocks, 4).permute(0, 1, 3, 2, 4)
        k4 = k_s.reshape(B, hs, T, self.n_blocks, 4).permute(0, 1, 3, 2, 4)

        if kv_cache is None:
            q_rot4, k_rot4, U_l, U_r = fused_spin4_transport_qk(gen, q4, k4)
            q_rot_s = q_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, self.head_dim)
            k_rot_s = k_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, self.head_dim)
            if self.n_rope_heads > 0:
                q_rot_r, k_rot_r = apply_rope_so2(q[:, hs:], k[:, hs:], base=self.rope_base)
                q_rot = torch.cat((q_rot_s, q_rot_r), dim=1)
                k_rot = torch.cat((k_rot_s, k_rot_r), dim=1)
            else:
                q_rot, k_rot = q_rot_s, k_rot_s
            v_all = v
            drop_p = self.dropout if self.training else 0.0
            out = F.scaled_dot_product_attention(q_rot, k_rot, v_all, dropout_p=drop_p, is_causal=self.causal)
            next_cache = (
                Spin4KVCache(
                    k_rot=k_rot,
                    v=v_all,
                    last_U_l=U_l[..., -1, :],
                    last_U_r=U_r[..., -1, :],
                )
                if use_cache
                else None
            )
        else:
            # Incremental O(1)-frame decoding: left-multiply local chunk prefix by cached (U_L, U_R)
            u_both = torch.stack((gen[..., :3], gen[..., 3:]), dim=0)
            q_both = cayley_unit_quaternion(u_both)
            U_loc = quat_parallel_prefix(q_both, dim=-2)
            prev_both = torch.stack((kv_cache.last_U_l, kv_cache.last_U_r), dim=0).to(dtype=U_loc.dtype, device=U_loc.device)
            U_both = quat_mul(prev_both.unsqueeze(-2), U_loc)
            U_both = U_both / torch.linalg.vector_norm(U_both, dim=-1, keepdim=True).clamp_min(1e-12)
            U_l, U_r = U_both[0], U_both[1]
            q_rot4 = spin4_apply(U_l, U_r, q4.to(dtype=U_l.dtype)).to(dtype=q4.dtype)
            k_rot4 = spin4_apply(U_l, U_r, k4.to(dtype=U_l.dtype)).to(dtype=k4.dtype)
            q_rot_s = q_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, self.head_dim)
            k_rot_s = k_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, self.head_dim)
            if self.n_rope_heads > 0:
                past_len = kv_cache.seq_len
                half = self.head_dim // 2
                freqs = 1.0 / (self.rope_base ** (torch.arange(0, half, device=q.device, dtype=q.dtype) / half))
                pos = torch.arange(past_len, past_len + T, device=q.device, dtype=q.dtype)
                angles = torch.outer(pos, freqs)
                cos = angles.cos()[None, None, :, :]
                sin = angles.sin()[None, None, :, :]

                def _rot_off(x_in: torch.Tensor) -> torch.Tensor:
                    x1, x2 = x_in[..., 0::2], x_in[..., 1::2]
                    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

                q_rot = torch.cat((q_rot_s, _rot_off(q[:, hs:])), dim=1)
                k_rot_new = torch.cat((k_rot_s, _rot_off(k[:, hs:])), dim=1)
            else:
                q_rot, k_rot_new = q_rot_s, k_rot_s
            k_rot = torch.cat((kv_cache.k_rot, k_rot_new), dim=2)
            v_all = torch.cat((kv_cache.v, v), dim=2)
            drop_p = self.dropout if self.training else 0.0
            if T == 1 or not self.causal:
                out = F.scaled_dot_product_attention(q_rot, k_rot, v_all, dropout_p=drop_p, is_causal=False)
            else:
                past_len = kv_cache.seq_len
                total_len = past_len + T
                q_pos = torch.arange(past_len, total_len, device=x.device)[:, None]
                k_pos = torch.arange(total_len, device=x.device)[None, :]
                attn_mask = k_pos <= q_pos
                out = F.scaled_dot_product_attention(q_rot, k_rot, v_all, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
            next_cache = Spin4KVCache(
                k_rot=k_rot,
                v=v_all,
                last_U_l=U_l[..., -1, :],
                last_U_r=U_r[..., -1, :],
            )

        y = self.out_proj(out.transpose(1, 2).reshape(B, T, D))

        if not return_diagnostics and not return_curvature and not use_cache:
            return y
        extras = []
        if use_cache:
            extras.append(next_cache)
        if return_curvature:
            extras.append(self._curvature_from_gen(gen, smoothness_weight=curvature_smoothness_weight))
        if return_diagnostics:
            norm_err = (
                (torch.linalg.vector_norm(q_rot, dim=-1) - torch.linalg.vector_norm(q, dim=-1))
                .abs()
                .max()
            )
            if T >= 2:
                q_l = cayley_unit_quaternion(gen[..., :3])
                q_r = cayley_unit_quaternion(gen[..., 3:])
                c_l = quat_mul(q_l[..., :-1, :], q_l[..., 1:, :]) - quat_mul(q_l[..., 1:, :], q_l[..., :-1, :])
                c_r = quat_mul(q_r[..., :-1, :], q_r[..., 1:, :]) - quat_mul(q_r[..., 1:, :], q_r[..., :-1, :])
                noncomm = (c_l.norm(dim=-1).mean() + c_r.norm(dim=-1).mean()) * 0.5
            else:
                noncomm = x.new_tensor(0.0)
            extras.append({"isometry_norm_error": norm_err, "mean_adjacent_noncommutativity": noncomm})
        return (y, *extras)


class Spin4TransformerBlock(nn.Module):
    """Pre-norm Transformer block powered by Spin(4) Frame-Transport Attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: Optional[int] = None,
        *,
        causal: bool = True,
        bivector_rank: int = 16,
        rope_base: float = 10000.0,
        max_bivector_delta: float = 1.5,
        abelian_only: bool = False,
        n_spin4_heads: Optional[int] = None,
        n_structural_cues: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        ff = d_ff if d_ff is not None else 4 * d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = Spin4FrameTransportAttention(
            d_model,
            n_heads,
            causal=causal,
            bivector_rank=bivector_rank,
            rope_base=rope_base,
            max_bivector_delta=max_bivector_delta,
            abelian_only=abelian_only,
            n_spin4_heads=n_spin4_heads,
            n_structural_cues=n_structural_cues,
            dropout=dropout,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff),
            nn.GELU(),
            nn.Linear(ff, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        cue_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[Spin4KVCache] = None,
        use_cache: bool = False,
        return_curvature: bool = False,
        curvature_smoothness_weight: float = 0.5,
    ):
        attn_out = self.attn(
            self.ln1(x),
            cue_ids=cue_ids,
            kv_cache=kv_cache,
            use_cache=use_cache,
            return_curvature=return_curvature,
            curvature_smoothness_weight=curvature_smoothness_weight,
        )
        if isinstance(attn_out, tuple):
            y_attn = attn_out[0]
            rest = attn_out[1:]
            x = x + y_attn
            x = x + self.ff(self.ln2(x))
            return (x, *rest)
        x = x + attn_out
        x = x + self.ff(self.ln2(x))
        return x
