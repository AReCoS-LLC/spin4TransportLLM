# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Exact, first-principles implementations of closest non-commuting / state-tracking
prior-work baselines for parameter-matched comparison against Spin(4) transport:

Verified citations (checked against published arXiv / conference records):
  1. PaTH Attention (NeurIPS 2025):
     Songlin Yang, Yikang Shen, Kaiyue Wen, Shawn Tan, Mayank Mishra, Liliang Ren,
     Rameswar Panda, Yoon Kim. "PaTH Attention: Position Encoding via Accumulating
     Householder Transformations." NeurIPS 2025, arXiv:2505.16381.
     - Causal attention logit: q_i^T (prod_{t=j+1}^i P_t) k_j / sqrt(d_h),
       where P_t = I - beta_t w_t w_t^T, ||w_t||_2 = 1, beta_t = 2 * sigmoid(u^T x_t + b) in (0, 2).
     - Computed via exact singularity-free causal key propagation (no matrix inverse,
       completely well-defined at beta_t = 1 where P_t is singular, and exact orthogonal
       Householder reflection with det(P_t) = -1 as beta_t -> 2).

  2. DeltaNet (NeurIPS 2024):
     Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim.
     "Parallelizing Linear Transformers with the Delta Rule over Sequence Length."
     NeurIPS 2024, arXiv:2406.06484.
     - Exact Delta Rule recurrence per head:
         S_t = S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,   y_t = S_t q_t,
       with ||k_t||_2 = 1 and beta_t = sigmoid(w_beta^T x_t + b_beta) in (0, 1),
       restricting transition eigenvalues to (0, 1].

  3. Negative-Eigenvalue DeltaNet (ICLR 2025 Oral):
     Riccardo Grazzi, Julien Siems, Arber Zela, Jorg K.H. Franke, Frank Hutter,
     Massimiliano Pontil. "Unlocking State-Tracking in Linear RNNs Through Negative
     Eigenvalues." ICLR 2025 (Oral), arXiv:2411.12537.
     - Identical DeltaNet recurrence with extended step size
         beta_t = 2 * sigmoid(w_beta^T x_t + b_beta) in (0, 2),
       expanding eigenvalues of (I - beta_t k_t k_t^T) from (0, 1] to (-1, 1] and
       enabling exact Householder reflections (eigenvalue -1) for parity and S_5.

  4. Gated DeltaNet (ICLR 2025):
     Songlin Yang, Jan Kautz, Ali Hatamizadeh. "Gated Delta Networks: Improving
     Mamba2 with Delta Rule." ICLR 2025, arXiv:2412.06464.
     - Adds scalar decay gate alpha_t = sigmoid(w_alpha^T x_t + b_alpha) in (0, 1):
         S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T.

  5. Additional related positional encodings (for literature context; commuting/static):
     - LieRE (ICML 2025): Ostmeier et al., "LieRE: Lie Rotational Positional Encodings",
       arXiv:2406.10322 (data-independent position-indexed matrix exponential).
     - ComRoPE (CVPR 2025): Yu et al., "ComRoPE: Scalable and Robust Rotary Position
       Embedding Parameterized by Trainable Commuting Angle Matrices", arXiv:2506.03737.
     - State-Tracking Theory (ICML 2024): Merrill, Petty, Sabharwal,
       "The Illusion of State in State-Space Models", arXiv:2404.08819.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from spin4_transport import apply_rope_so2, build_alibi_bias


def apply_yarn_ntk_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    train_max_len: int = 32,
    base: float = 10000.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """YaRN NTK-by-parts frequency scaling (Peng et al., ICLR 2024, arXiv:2309.00071).

    For inference length T <= train_max_len, reduces exactly to standard RoPE (scale s = 1).
    For OOD length T > train_max_len (scale s = T / train_max_len), blends high-frequency
    extrapolation and low-frequency interpolation using the smooth YaRN ramp + attention
    temperature factor sqrt(1/t) = 0.1 * ln(s) + 1 applied to both Q and K.
    """
    _, _, T, Dh = q.shape
    half = Dh // 2
    s = max(1.0, float(T) / float(train_max_len))
    dim_idx = torch.arange(0, half, device=q.device, dtype=torch.float64)
    inv_freq = 1.0 / (base ** (dim_idx / float(half)))
    if s > 1.0:
        wavelengths = 2.0 * math.pi / inv_freq
        r = float(train_max_len) / wavelengths
        # Smooth ramp gamma in [0, 1]: 1 = keep high freq (extrapolate), 0 = interpolate by 1/s
        ramp = ((r - beta_slow) / max(beta_fast - beta_slow, 1e-6)).clamp(0.0, 1.0)
        inv_freq = inv_freq * ((1.0 - ramp) / s + ramp)
        mscale = 0.1 * math.log(s) + 1.0
    else:
        mscale = 1.0

    pos = torch.arange(0, T, device=q.device, dtype=torch.float64)
    angles = torch.outer(pos, inv_freq)
    cos = angles.cos().to(dtype=q.dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=q.dtype)[None, None, :, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    q_r, k_r = _rot(q), _rot(k)
    if mscale != 1.0:
        q_r = q_r * mscale
        k_r = k_r * mscale
    return q_r, k_r


def estimate_block_flops_per_token_seq(
    variant: str,
    d_model: int,
    n_heads: int,
    d_ff: int,
    seq_len: int,
    *,
    bivector_rank: int = 16,
    d_state: int = 16,
) -> int:
    """Analytical forward MACs*2 (FLOPs) per sequence of length T for a single block.

    Used alongside wall-clock seconds to document compute parity transparently.
    """
    T, D, H = int(seq_len), int(d_model), int(n_heads)
    dh = D // H
    ffn = 2 * T * (2 * D * d_ff)
    if variant in ("rope_tx", "yarn_rope_tx", "alibi_tx", "nope_tx"):
        proj = 2 * T * (4 * D * D)
        attn = 4 * H * T * T * dh
        return proj + attn + ffn
    if variant == "path_attn":
        proj = 2 * T * (5 * D * D + D * H)
        # Path key transport: sum_{i=1}^{T-1} i * 4 * H * dh ~= 2 * H * T^2 * dh + SDPA 4*H*T^2*dh
        attn = 6 * H * T * T * dh
        return proj + attn + ffn
    if variant in ("deltanet_pos", "deltanet_negeig", "gated_deltanet"):
        proj = 2 * T * (5 * D * D + D * H * (2 if variant == "gated_deltanet" else 1))
        # Per-step S @ k (2 dh^2), outer product (2 dh^2), S @ q (2 dh^2) -> 6 H T dh^2
        rec = 6 * H * T * dh * dh
        return proj + rec + ffn
    if variant == "diag_ssm":
        proj = 2 * T * (4 * D * D + 2 * D * d_state)
        rec = 6 * T * D * d_state
        return proj + rec + ffn
    # Spin(4) variants: QKVO + bivector generator + prefix scan + optional 4x4 LQR-OBLTR scan
    n_blocks = max(1, dh // 4)
    n_gen = H * n_blocks * 6
    proj = 2 * T * (4 * D * D + D * bivector_rank + bivector_rank * n_gen)
    attn = 4 * H * T * T * dh
    scan = int(math.ceil(math.log2(max(T, 2)))) * H * n_blocks * T * 32
    ctrl = 0
    if "obltr" in variant:
        ctrl = int(math.ceil(math.log2(max(T, 2)))) * n_gen * T * 32
    elif "pid" in variant:
        ctrl = int(math.ceil(math.log2(max(T, 2)))) * n_gen * T * 18
    return proj + attn + scan + ctrl + ffn


class _RMSNorm(nn.Module):
    """Root-mean-square normalization over the last dimension (matches FLA/DeltaNet)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def path_attention_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Exact causal PaTH attention (Yang et al., NeurIPS 2025, arXiv:2505.16381).

    Computes for every query index i in [0, T-1] and key index j <= i:
        s_{i, j} = (1 / sqrt(d_h)) * q_i^T (prod_{t=j+1}^i P_t) k_j,
        P_t = I - beta_t * w_hat_t w_hat_t^T,   ||w_hat_t||_2 = 1.

    Uses exact singularity-free causal key transport K^{(i)}_j = P_i K^{(i-1)}_j
    (so beta_t = 1 requires no inverse and introduces zero numerical singularity).

    Args:
        q, k, v, w: Tensors of shape (B, H, T, d_h).
        beta: Tensor of shape (B, H, T, 1) in (0, 2).
    Returns:
        out: Tensor of shape (B, H, T, d_h).
    """
    B, H, T, dh = q.shape
    scale = 1.0 / math.sqrt(float(dh))
    w_hat = F.normalize(w, p=2, dim=-1, eps=1e-12)

    # Maintain exact transformed key history K_hist of shape (B, H, i+1, d_h)
    k_hist = k[:, :, 0:1, :]  # j = 0: empty product = I
    outs = []

    # Step i = 0: only j = 0 is visible, softmax([s_{0,0}]) = [1.0]
    outs.append(v[:, :, 0:1, :])

    for i in range(1, T):
        w_i = w_hat[:, :, i : i + 1, :]  # (B, H, 1, dh)
        b_i = beta[:, :, i : i + 1, :]   # (B, H, 1, 1)
        # Apply P_i = I - b_i * w_i w_i^T to all past keys j < i
        proj = (k_hist * w_i).sum(dim=-1, keepdim=True)  # (B, H, i, 1)
        k_hist = k_hist - (b_i * proj) * w_i
        # Append unrotated current key k_i (empty product for j = i)
        k_hist = torch.cat((k_hist, k[:, :, i : i + 1, :]), dim=2)  # (B, H, i+1, dh)

        q_i = q[:, :, i : i + 1, :]  # (B, H, 1, dh)
        scores_i = (k_hist * q_i).sum(dim=-1) * scale  # (B, H, i+1)
        attn_i = F.softmax(scores_i, dim=-1)           # (B, H, i+1)
        v_hist = v[:, :, : i + 1, :]                   # (B, H, i+1, dh)
        out_i = torch.einsum("bhj,bhjd->bhd", attn_i, v_hist).unsqueeze(2)
        outs.append(out_i)

    return torch.cat(outs, dim=2)


class PaTHAttentionBlock(nn.Module):
    """Pre-Norm causal Transformer block with PaTH Householder-transport attention
    (Yang et al., NeurIPS 2025, arXiv:2505.16381).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        use_short_conv: bool = False,
        beta_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.use_short_conv = use_short_conv

        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.w_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, beta_init_bias)

        if use_short_conv:
            self.w_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3)
        else:
            self.w_conv = None

        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).reshape(B, T, self.n_heads, self.dh).transpose(1, 2)
        k = self.k_proj(h).reshape(B, T, self.n_heads, self.dh).transpose(1, 2)
        v = self.v_proj(h).reshape(B, T, self.n_heads, self.dh).transpose(1, 2)
        w_raw = self.w_proj(h)
        if self.w_conv is not None:
            w_raw = F.silu(self.w_conv(w_raw.transpose(1, 2))[..., :T].transpose(1, 2))
        w = w_raw.reshape(B, T, self.n_heads, self.dh).transpose(1, 2)
        # Exact PaTH step size beta_t in (0, 2) -> eigenvalues of P_t in (-1, 1]
        beta = 2.0 * torch.sigmoid(self.beta_proj(h)).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)

        out = path_attention_exact(q, k, v, w, beta)
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x


def deltanet_recurrence_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact sequential DeltaNet / Neg-Eig DeltaNet / Gated DeltaNet recurrence.

    Recurrence per head:
        S_t = alpha_t * S_{t-1} (I - beta_t k_hat_t k_hat_t^T) + beta_t v_t k_hat_t^T
            = alpha_t * S_{t-1} + beta_t (v_t - alpha_t * (S_{t-1} k_hat_t)) k_hat_t^T,
        y_t = S_t q_hat_t,
    with S_{-1} = 0, ||k_hat_t||_2 = 1, ||q_hat_t||_2 = 1.

    Note:
      - alpha = None, beta in (0, 1): Standard DeltaNet (Yang et al., NeurIPS 2024).
      - alpha = None, beta in (0, 2): Negative-Eigenvalue DeltaNet (Grazzi et al., ICLR 2025 Oral).
      - alpha in (0, 1), beta in (0, 2): Gated DeltaNet (Yang et al., ICLR 2025).

    Args:
        q, k, v: Tensors of shape (B, H, T, d_h).
        beta: Tensor of shape (B, H, T, 1).
        alpha: Optional decay gate of shape (B, H, T, 1).
    Returns:
        y: Tensor of shape (B, H, T, d_h).
    """
    B, H, T, dh = q.shape
    k_hat = F.normalize(k, p=2, dim=-1, eps=1e-12)
    q_hat = F.normalize(q, p=2, dim=-1, eps=1e-12)

    S = torch.zeros((B, H, dh, dh), dtype=q.dtype, device=q.device)
    ys = []
    for t in range(T):
        k_t = k_hat[:, :, t, :]   # (B, H, dh)
        q_t = q_hat[:, :, t, :]   # (B, H, dh)
        v_t = v[:, :, t, :]       # (B, H, dh)
        b_t = beta[:, :, t, :]    # (B, H, 1)

        if alpha is not None:
            a_t = alpha[:, :, t, :].unsqueeze(-1)  # (B, H, 1, 1)
            S_prev = a_t * S
        else:
            S_prev = S

        # m_t = S_prev @ k_t
        m_t = torch.einsum("bhij,bhj->bhi", S_prev, k_t)  # (B, H, dh)
        delta_t = b_t * (v_t - m_t)                       # (B, H, dh)
        S = S_prev + torch.einsum("bhi,bhj->bhij", delta_t, k_t)
        y_t = torch.einsum("bhij,bhj->bhi", S, q_t)       # (B, H, dh)
        ys.append(y_t.unsqueeze(2))

    return torch.cat(ys, dim=2)


class DeltaNetBlock(nn.Module):
    """Pre-Norm causal DeltaNet block supporting:
      - Standard DeltaNet (beta_scale=1.0, use_decay_gate=False) — Yang et al., NeurIPS 2024
      - Negative-Eigenvalue DeltaNet (beta_scale=2.0, use_decay_gate=False) — Grazzi et al., ICLR 2025 Oral
      - Gated DeltaNet (beta_scale=2.0, use_decay_gate=True) — Yang et al., ICLR 2025
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        beta_scale: float = 1.0,
        use_decay_gate: bool = False,
        use_short_conv: bool = False,
        beta_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if beta_scale <= 0.0 or beta_scale > 2.0:
            raise ValueError(f"beta_scale must lie in (0, 2], got {beta_scale}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.beta_scale = float(beta_scale)
        self.use_decay_gate = use_decay_gate
        self.use_short_conv = use_short_conv

        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, beta_init_bias)

        if use_decay_gate:
            self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.alpha_proj.bias, 2.0)  # start near alpha ~ 0.88 (gentle retention)
        else:
            self.alpha_proj = None

        if use_short_conv:
            self.q_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3)
            self.k_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3)
            self.v_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3)
        else:
            self.q_conv = self.k_conv = self.v_conv = None

        self.head_norm = _RMSNorm(self.dh)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        q_raw = self.q_proj(h)
        k_raw = self.k_proj(h)
        v_raw = self.v_proj(h)
        if self.q_conv is not None:
            q_raw = F.silu(self.q_conv(q_raw.transpose(1, 2))[..., :T].transpose(1, 2))
            k_raw = F.silu(self.k_conv(k_raw.transpose(1, 2))[..., :T].transpose(1, 2))
            v_raw = F.silu(self.v_conv(v_raw.transpose(1, 2))[..., :T].transpose(1, 2))

        q = q_raw.reshape(B, T, self.n_heads, self.dh).transpose(1, 2)
        k = k_raw.reshape(B, T, self.n_heads, self.dh).transpose(1, 2)
        v = v_raw.reshape(B, T, self.n_heads, self.dh).transpose(1, 2)

        beta = self.beta_scale * torch.sigmoid(self.beta_proj(h)).transpose(1, 2).unsqueeze(-1)
        alpha = (
            torch.sigmoid(self.alpha_proj(h)).transpose(1, 2).unsqueeze(-1)
            if self.alpha_proj is not None
            else None
        )

        y = deltanet_recurrence_exact(q, k, v, beta, alpha)
        y = self.head_norm(y).transpose(1, 2).reshape(B, T, D)
        y = y * F.silu(self.g_proj(h))
        x = x + self.out_proj(y)
        x = x + self.ff(self.ln2(x))
        return x


class StandardCausalAttentionBlock(nn.Module):
    """Pre-Norm standard causal attention block supporting RoPE, YaRN-RoPE, ALiBi, and NoPE."""

    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, *, mode: str = "rope", train_max_len: int = 32
    ) -> None:
        super().__init__()
        if mode not in ("rope", "yarn_rope", "alibi", "nope"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.mode = mode
        self.train_max_len = int(train_max_len)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.mode == "rope":
            q, k = apply_rope_so2(q, k)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.mode == "yarn_rope":
            q, k = apply_yarn_ntk_rope(q, k, train_max_len=self.train_max_len)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.mode == "alibi":
            bias = build_alibi_bias(T, self.n_heads, causal=True, dtype=q.dtype, device=q.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x
