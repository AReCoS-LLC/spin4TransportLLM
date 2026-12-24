# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Drop-in PyTorch Spin(4) Clifford Frame-Transport Attention & Transformer Block."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spin4 import (
    cayley_unit_quaternion,
    exact_rope_spin4_bias,
    quat_parallel_prefix,
    spin4_apply,
)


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


class Spin4FrameTransportAttention(nn.Module):
    """Non-Commutative Clifford Spin(4) / SO(4) Frame-Transport Multi-Head Attention.

    Generalizes standard Abelian SO(2) RoPE to input-dependent non-commutative
    SO(4) parallel transport via the exact double cover Spin(4) ~= SU(2)_L x SU(2)_R:

      1. Each token hidden state ``h_t`` predicts 6 Clifford bivector / su(2)xsu(2)
         generators ``(u_{L,t}, u_{R,t})`` per 4D head block via a lightweight
         low-rank bottleneck (zero-initialized around exact RoPE frequencies!).
      2. The exact rational Cayley map converts ``(u_{L,t}, u_{R,t})`` to unit
         quaternions ``(q_{L,t}, q_{R,t}) in S^3 x S^3`` with ZERO matrix inversion.
      3. An O(log T) associative parallel prefix scan builds path-ordered frames
         ``(U_{L,t}, U_{R,t})`` so attention inner products depend strictly on the
         relative non-commutative orthogonal transport ``U_i^T U_j in SO(4)``:
             ``<U_i q_i, U_j k_j> = q_i^T (U_i^T U_j) k_j``.
      4. At initialization (step 0), ``W_up == 0`` makes this layer mathematically
         identical to standard RoPE (SO(2) x SO(2) subset SO(4)) to machine
         precision, then smoothly unlocks non-commutative clause/role transport
         during training without shrinking FFN width or erasing residual energy.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        causal: bool = True,
        bivector_rank: int = 16,
        rope_base: float = 10000.0,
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
        self.head_dim = self.d_model // self.n_heads
        if self.head_dim % 4 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 4 for Spin(4) blocks")
        self.n_blocks = self.head_dim // 4
        self.causal = bool(causal)
        self.bivector_rank = int(bivector_rank)
        self.rope_base = float(rope_base)
        self.dropout = float(dropout)
        factory = {"dtype": dtype, "device": device}

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False, **factory)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False, **factory)

        # Low-rank bivector generator bottleneck: tiny param overhead (<2% at GPT scale)
        # Zero-init W_up so at step 0 the layer reproduces standard RoPE EXACTLY!
        self.n_gen = self.n_heads * self.n_blocks * 6
        self.biv_down = nn.Linear(self.d_model, self.bivector_rank, bias=False, **factory)
        self.biv_up = nn.Linear(self.bivector_rank, self.n_gen, bias=True, **factory)
        nn.init.normal_(self.biv_down.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
        nn.init.zeros_(self.biv_up.weight)

        # Exact RoPE SO(2) x SO(2) subset SO(4) bias initialization
        bias_dtype = dtype if dtype is not None else torch.float32
        rope_bias = exact_rope_spin4_bias(self.head_dim, base=self.rope_base, dtype=bias_dtype, device=device)
        full_bias = rope_bias.unsqueeze(0).expand(self.n_heads, self.n_blocks, 6).reshape(-1)
        with torch.no_grad():
            self.biv_up.bias.copy_(full_bias)

        if n_structural_cues > 0:
            self.cue_emb = nn.Embedding(n_structural_cues, self.n_gen, **factory)
            nn.init.zeros_(self.cue_emb.weight)
        else:
            self.cue_emb = None

    def compute_transport_frames(
        self,
        x: torch.Tensor,
        cue_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-step and cumulative Spin(4) frames ``(q_l, q_r, U_l, U_r)``."""
        B, T, _ = x.shape
        # Low-rank input-dependent Clifford bivector generators (zero-init delta around RoPE)
        gen = self.biv_up(F.silu(self.biv_down(x)))  # (B, T, H*NB*6)
        if self.cue_emb is not None and cue_ids is not None:
            gen = gen + self.cue_emb(cue_ids)
        gen = gen.reshape(B, T, self.n_heads, self.n_blocks, 6).permute(0, 2, 3, 1, 4)
        u_l = gen[..., :3]  # (B, H, NB, T, 3)
        u_r = gen[..., 3:]  # (B, H, NB, T, 3)
        q_l = cayley_unit_quaternion(u_l)
        q_r = cayley_unit_quaternion(u_r)
        # Parallel prefix product: U_t = q_0 * q_1 * ... * q_t
        U_l = quat_parallel_prefix(q_l, dim=-2)
        U_r = quat_parallel_prefix(q_r, dim=-2)
        return q_l, q_r, U_l, U_r

    def forward(
        self,
        x: torch.Tensor,
        *,
        cue_ids: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, T, Dh)

        q_l, q_r, U_l, U_r = self.compute_transport_frames(x, cue_ids=cue_ids)

        # Reshape (B, H, T, Dh) -> (B, H, NB, T, 4) and apply exact Spin(4) isometry
        q4 = q.reshape(B, self.n_heads, T, self.n_blocks, 4).permute(0, 1, 3, 2, 4)
        k4 = k.reshape(B, self.n_heads, T, self.n_blocks, 4).permute(0, 1, 3, 2, 4)
        q_rot = spin4_apply(U_l, U_r, q4).permute(0, 1, 3, 2, 4).reshape(B, self.n_heads, T, self.head_dim)
        k_rot = spin4_apply(U_l, U_r, k4).permute(0, 1, 3, 2, 4).reshape(B, self.n_heads, T, self.head_dim)

        scores = torch.matmul(q_rot, k_rot.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if self.causal:
            causal_mask = torch.triu(
                torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype),
                diagonal=1,
            )
            scores = scores + causal_mask
        attn = F.softmax(scores, dim=-1)
        if self.dropout > 0.0 and self.training:
            attn = F.dropout(attn, p=self.dropout)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        y = self.out_proj(out)

        if not return_diagnostics:
            return y
        norm_err = (
            (torch.linalg.vector_norm(q_rot, dim=-1) - torch.linalg.vector_norm(q, dim=-1))
            .abs()
            .max()
        )
        # Measure non-commutativity across adjacent tokens (zero at pure-RoPE step 0)
        if T >= 2:
            from .spin4 import quat_mul
            c_l = quat_mul(q_l[..., :-1, :], q_l[..., 1:, :]) - quat_mul(q_l[..., 1:, :], q_l[..., :-1, :])
            c_r = quat_mul(q_r[..., :-1, :], q_r[..., 1:, :]) - quat_mul(q_r[..., 1:, :], q_r[..., :-1, :])
            noncomm = (c_l.norm(dim=-1).mean() + c_r.norm(dim=-1).mean()) * 0.5
        else:
            noncomm = x.new_tensor(0.0)
        return y, {"isometry_norm_error": norm_err, "mean_adjacent_noncommutativity": noncomm}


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
            n_structural_cues=n_structural_cues,
            dropout=dropout,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff),
            nn.GELU(),
            nn.Linear(ff, d_model),
        )

    def forward(self, x: torch.Tensor, *, cue_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cue_ids=cue_ids)
        x = x + self.ff(self.ln2(x))
        return x
