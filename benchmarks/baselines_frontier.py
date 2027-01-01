# SPDX-License-Identifier: Apache-2.0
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
     - Faithful paper parameterization (matching fla/layers/gated_deltanet.py):
         beta_t = sigmoid(w_beta^T x_t + b_beta) in (0, 1),
         alpha_t = exp(-exp(A_log) * softplus(a_proj(x_t) + dt_bias)) in (0, 1),
         S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,
       with FLA short causal depthwise Conv1d (kernel_size=4, SiLU) on Q, K, V.

  5. DeltaProduct (NeurIPS 2025):
     Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil,
     Riccardo Grazzi. "DeltaProduct: Improving State-Tracking in Linear RNNs via
     Householder Products." NeurIPS 2025, arXiv:2502.10297.
     - Generalizes DeltaNet from 1 to n_h generalized Householder steps per token:
         S_t^{(0)} = alpha_t * S_{t-1},
         S_t^{(j)} = S_t^{(j-1)} (I - beta_{t,j} k_{t,j} k_{t,j}^T) + beta_{t,j} v_{t,j} k_{t,j}^T,
       for j = 1..n_h with ||k_{t,j}||_2 = 1 and beta_{t,j} in (0, 2) (allow_neg_eigval=True),
       giving a rank-n_h Householder product transition per token (unlocking A_5 at 1 layer).

  6. Additional related positional encodings (for literature context; commuting/static):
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

from spin4_transport import (
    apply_rope_so2,
    build_alibi_bias,
    compute_forget_cumsum,
    fused_forget_flash_attention,
)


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
    use_short_conv: bool = False,
    num_householder: int = 2,
) -> int:
    """Analytical forward MACs*2 (FLOPs) per sequence of length T for a single block.

    Used alongside wall-clock seconds to enforce hardware-independent FLOP-matched compute budgets.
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
        conv = (2 * T * D * 3) if use_short_conv else 0
        # Path key transport: sum_{i=1}^{T-1} i * 4 * H * dh ~= 2 * H * T^2 * dh + SDPA 4*H*T^2*dh
        attn = 6 * H * T * T * dh
        return proj + conv + attn + ffn
    if variant in ("deltanet_pos", "deltanet_negeig", "gated_deltanet", "gated_deltanet_paper"):
        is_gated = "gated" in variant
        proj = 2 * T * (5 * D * D + D * H * (2 if is_gated else 1))
        conv = (2 * T * 3 * D * 4) if use_short_conv else 0
        # Per-step S @ k (2 dh^2), outer product (2 dh^2), S @ q (2 dh^2) -> 6 H T dh^2
        rec = 6 * H * T * dh * dh
        return proj + conv + rec + ffn
    if variant.startswith("deltaproduct"):
        nh = 3 if variant.endswith("h3") else (2 if variant.endswith("h2") else int(num_householder))
        # Q, G, O (3*D^2) + nh*(K, V) (2*nh*D^2) + nh*beta (nh*D*H) + alpha (D*H)
        proj = 2 * T * ((3 + 2 * nh) * D * D + (nh + 1) * D * H)
        conv = (2 * T * (1 + 2 * nh) * D * 4) if use_short_conv else 0
        # nh Householder updates (4*nh*H*T*dh^2) + readout S@q (2*H*T*dh^2)
        rec = (4 * nh + 2) * H * T * dh * dh
        return proj + conv + rec + ffn
    if variant == "diag_ssm":
        proj = 2 * T * (4 * D * D + 2 * D * d_state)
        rec = 6 * T * D * d_state
        return proj + rec + ffn
    # Spin(4) variants: QKVO + bivector generator + prefix scan + optional controller scan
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
    elif "exp_decay" in variant:
        ctrl = int(math.ceil(math.log2(max(T, 2)))) * n_gen * T * 2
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
        conv_size: int = 3,
        beta_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.use_short_conv = use_short_conv
        self.conv_size = int(conv_size)

        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.w_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, beta_init_bias)

        if use_short_conv:
            # Matches fla/layers/path_attn.py: use_w_shortconv=True, conv_size=3, conv_bias=False
            self.w_conv = nn.Conv1d(
                d_model,
                d_model,
                kernel_size=self.conv_size,
                groups=d_model,
                padding=self.conv_size - 1,
                bias=False,
            )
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
      - Faithful Paper Gated DeltaNet (beta_scale=1.0, use_decay_gate=True, decay_mode="mamba2") —
        Yang, Kautz, Hatamizadeh, ICLR 2025, arXiv:2412.06464 (fla/layers/gated_deltanet.py)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        beta_scale: float = 1.0,
        use_decay_gate: bool = False,
        decay_mode: str = "mamba2",
        use_short_conv: bool = False,
        conv_size: int = 4,
        beta_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if beta_scale <= 0.0 or beta_scale > 2.0:
            raise ValueError(f"beta_scale must lie in (0, 2], got {beta_scale}")
        if decay_mode not in ("mamba2", "sigmoid"):
            raise ValueError(f"decay_mode must be 'mamba2' or 'sigmoid', got {decay_mode}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.beta_scale = float(beta_scale)
        self.use_decay_gate = use_decay_gate
        self.decay_mode = decay_mode
        self.use_short_conv = use_short_conv
        self.conv_size = int(conv_size)

        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, beta_init_bias)

        if use_decay_gate:
            if decay_mode == "mamba2":
                # Exact fla/layers/gated_deltanet.py Mamba2-style decay:
                #   g = -exp(A_log) * softplus(a_proj(h) + dt_bias),  alpha = exp(g) in (0, 1)
                self.a_proj = nn.Linear(d_model, n_heads, bias=False)
                A_init = torch.empty(n_heads, dtype=torch.float32).uniform_(0.0, 16.0).clamp_min(1e-2)
                self.A_log = nn.Parameter(torch.log(A_init))
                self.A_log._no_weight_decay = True  # type: ignore[attr-defined]
                dt_min, dt_max = 0.001, 0.1
                dt = torch.exp(
                    torch.rand(n_heads, dtype=torch.float32) * (math.log(dt_max) - math.log(dt_min))
                    + math.log(dt_min)
                ).clamp_min(1e-4)
                inv_dt = dt + torch.log(-torch.expm1(-dt))
                self.dt_bias = nn.Parameter(inv_dt)
                self.dt_bias._no_weight_decay = True  # type: ignore[attr-defined]
                self.alpha_proj = None
            else:
                self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
                nn.init.constant_(self.alpha_proj.bias, 2.0)
                self.a_proj = None
                self.A_log = None
                self.dt_bias = None
        else:
            self.alpha_proj = None
            self.a_proj = None
            self.A_log = None
            self.dt_bias = None

        if use_short_conv:
            # Matches fla/layers/gated_deltanet.py: ShortConvolution(kernel_size=4, bias=False, activation="silu")
            self.q_conv = nn.Conv1d(
                d_model, d_model, kernel_size=self.conv_size, groups=d_model, padding=self.conv_size - 1, bias=False
            )
            self.k_conv = nn.Conv1d(
                d_model, d_model, kernel_size=self.conv_size, groups=d_model, padding=self.conv_size - 1, bias=False
            )
            self.v_conv = nn.Conv1d(
                d_model, d_model, kernel_size=self.conv_size, groups=d_model, padding=self.conv_size - 1, bias=False
            )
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
        if self.use_decay_gate:
            if self.decay_mode == "mamba2":
                assert self.a_proj is not None and self.A_log is not None and self.dt_bias is not None
                g_log = -self.A_log.to(dtype=torch.float32).exp() * F.softplus(
                    self.a_proj(h).to(dtype=torch.float32) + self.dt_bias.to(dtype=torch.float32)
                )
                alpha = torch.exp(g_log).to(dtype=q.dtype).transpose(1, 2).unsqueeze(-1)
            else:
                assert self.alpha_proj is not None
                alpha = torch.sigmoid(self.alpha_proj(h)).transpose(1, 2).unsqueeze(-1)
        else:
            alpha = None

        y = deltanet_recurrence_exact(q, k, v, beta, alpha)
        y = self.head_norm(y).transpose(1, 2).reshape(B, T, D)
        y = y * F.silu(self.g_proj(h))
        x = x + self.out_proj(y)
        x = x + self.ff(self.ln2(x))
        return x


def deltaproduct_recurrence_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact sequential DeltaProduct recurrence (Siems et al., NeurIPS 2025, arXiv:2502.10297).

    Applies n_h sequential generalized Householder delta-rule updates per token t:
        S_t^{(0)} = alpha_t * S_{t-1}   (if alpha is given, else S_{t-1})
        For j = 0 .. n_h - 1:
            S_t^{(j+1)} = S_t^{(j)} (I - beta_{t,j} k_hat_{t,j} k_hat_{t,j}^T) + beta_{t,j} v_{t,j} k_hat_{t,j}^T
        S_t = S_t^{(n_h)},   y_t = S_t q_hat_t.

    Equivalently, S_t has transition matrix alpha_t * prod_{j=1}^{n_h} (I - beta_{t,j} k_hat_{t,j} k_hat_{t,j}^T),
    allowing products of n_h reflections per token (so n_h >= 2 can represent any SO(4)/A_5 rotation
    in a single layer!).

    Args:
        q: (B, H, T, d_h)
        k: (B, H, T, n_h, d_h)
        v: (B, H, T, n_h, d_h)
        beta: (B, H, T, n_h, 1) in (0, 2)
        alpha: optional (B, H, T, 1) in (0, 1)
    Returns:
        y: (B, H, T, d_h)
    """
    B, H, T, n_h, dh = k.shape
    k_hat = F.normalize(k, p=2, dim=-1, eps=1e-12)
    q_hat = F.normalize(q, p=2, dim=-1, eps=1e-12)

    S = torch.zeros((B, H, dh, dh), dtype=q.dtype, device=q.device)
    ys = []
    for t in range(T):
        if alpha is not None:
            S = alpha[:, :, t, :].unsqueeze(-1) * S
        for j in range(n_h):
            k_tj = k_hat[:, :, t, j, :]      # (B, H, dh)
            v_tj = v[:, :, t, j, :]          # (B, H, dh)
            b_tj = beta[:, :, t, j, :]       # (B, H, 1)
            m_tj = torch.einsum("bhij,bhj->bhi", S, k_tj)
            delta_tj = b_tj * (v_tj - m_tj)
            S = S + torch.einsum("bhi,bhj->bhij", delta_tj, k_tj)
        q_t = q_hat[:, :, t, :]
        y_t = torch.einsum("bhij,bhj->bhi", S, q_t)
        ys.append(y_t.unsqueeze(2))

    return torch.cat(ys, dim=2)


class DeltaProductBlock(nn.Module):
    """Pre-Norm causal DeltaProduct block (Siems et al., NeurIPS 2025, arXiv:2502.10297;
    matches fla/layers/gated_deltaproduct.py).

    Applies `num_householder` (n_h >= 2) sequential generalized Householder updates per token
    with allow_neg_eigval=True (beta in (0, 2)), optional Mamba2-style forget gate, and
    optional FLA short causal depthwise Conv1d (kernel_size=4, SiLU) on Q, K, V.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        num_householder: int = 2,
        allow_neg_eigval: bool = True,
        use_forget_gate: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        beta_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if num_householder < 1:
            raise ValueError(f"num_householder must be >= 1, got {num_householder}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.num_householder = int(num_householder)
        self.beta_scale = 2.0 if allow_neg_eigval else 1.0
        self.use_forget_gate = bool(use_forget_gate)
        self.use_short_conv = bool(use_short_conv)
        self.conv_size = int(conv_size)

        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model * self.num_householder, bias=False)
        self.v_proj = nn.Linear(d_model, d_model * self.num_householder, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads * self.num_householder, bias=True)
        nn.init.constant_(self.beta_proj.bias, beta_init_bias)

        if self.use_forget_gate:
            self.a_proj = nn.Linear(d_model, n_heads, bias=False)
            A_init = torch.empty(n_heads, dtype=torch.float32).uniform_(0.0, 16.0).clamp_min(1e-2)
            self.A_log = nn.Parameter(torch.log(A_init))
            self.A_log._no_weight_decay = True  # type: ignore[attr-defined]
            dt_min, dt_max = 0.001, 0.1
            dt = torch.exp(
                torch.rand(n_heads, dtype=torch.float32) * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            ).clamp_min(1e-4)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias = nn.Parameter(inv_dt)
            self.dt_bias._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.a_proj = None
            self.A_log = None
            self.dt_bias = None

        if self.use_short_conv:
            kv_dim = d_model * self.num_householder
            self.q_conv = nn.Conv1d(
                d_model, d_model, kernel_size=self.conv_size, groups=d_model, padding=self.conv_size - 1, bias=False
            )
            self.k_conv = nn.Conv1d(
                kv_dim, kv_dim, kernel_size=self.conv_size, groups=kv_dim, padding=self.conv_size - 1, bias=False
            )
            self.v_conv = nn.Conv1d(
                kv_dim, kv_dim, kernel_size=self.conv_size, groups=kv_dim, padding=self.conv_size - 1, bias=False
            )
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
        k = k_raw.reshape(B, T, self.num_householder, self.n_heads, self.dh).permute(0, 3, 1, 2, 4)
        v = v_raw.reshape(B, T, self.num_householder, self.n_heads, self.dh).permute(0, 3, 1, 2, 4)
        beta = (
            self.beta_scale
            * torch.sigmoid(self.beta_proj(h)).reshape(B, T, self.num_householder, self.n_heads, 1).permute(0, 3, 1, 2, 4)
        )

        if self.use_forget_gate:
            assert self.a_proj is not None and self.A_log is not None and self.dt_bias is not None
            g_log = -self.A_log.to(dtype=torch.float32).exp() * F.softplus(
                self.a_proj(h).to(dtype=torch.float32) + self.dt_bias.to(dtype=torch.float32)
            )
            alpha = torch.exp(g_log).to(dtype=q.dtype).transpose(1, 2).unsqueeze(-1)
        else:
            alpha = None

        y = deltaproduct_recurrence_exact(q, k, v, beta, alpha)
        y = self.head_norm(y).transpose(1, 2).reshape(B, T, D)
        y = y * F.silu(self.g_proj(h))
        x = x + self.out_proj(y)
        x = x + self.ff(self.ln2(x))
        return x


class StandardCausalAttentionBlock(nn.Module):
    """Pre-Norm standard causal attention block supporting RoPE, YaRN-RoPE, ALiBi, NoPE, and NoPE+ForgetGate (FoX)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        mode: str = "rope",
        train_max_len: int = 32,
        forget_gate_bias: float = -4.0,
    ) -> None:
        super().__init__()
        if mode not in ("rope", "yarn_rope", "alibi", "nope", "nope_forget"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.mode = mode
        self.train_max_len = int(train_max_len)
        self.forget_gate_bias = float(forget_gate_bias)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        if self.mode == "nope_forget":
            self.forget_proj: Optional[nn.Linear] = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.forget_proj.weight)
            nn.init.constant_(self.forget_proj.bias, self.forget_gate_bias)
        else:
            self.forget_proj = None
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def compute_forget_bias(self, h: torch.Tensor) -> torch.Tensor:
        """Exact per-head FP32/FP64 causal log-decay bias b_{h,t,s} = -(A_{h,t} - A_{h,s}),
        identical to Spin4FrameTransportAttention.compute_forget_bias (zero Spin(4) rotations).
        """
        assert self.forget_proj is not None
        _, T, _ = h.shape
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            fg_dt = torch.float64 if h.dtype == torch.float64 else torch.float32
            w_f = self.forget_proj.weight.to(dtype=fg_dt)
            b_f = self.forget_proj.bias.to(dtype=fg_dt)
            alpha_fg = F.softplus(F.linear(h.to(dtype=fg_dt), w_f, b_f))  # (B, T, H) >= 0
            A_fg = torch.cumsum(alpha_fg.transpose(1, 2), dim=-1)         # (B, H, T)
            bias_fg = -(A_fg.unsqueeze(-1) - A_fg.unsqueeze(-2))          # (B, H, T, T)
            tri_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=h.device), diagonal=1)
            bias_fg = bias_fg.masked_fill(tri_mask, float("-inf"))
        return bias_fg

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
        elif self.mode == "nope_forget":
            assert self.forget_proj is not None
            _, A_fg = compute_forget_cumsum(h, self.forget_proj)
            out = fused_forget_flash_attention(q, k, v, A_fg, causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x
