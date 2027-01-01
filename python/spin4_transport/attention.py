# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Drop-in PyTorch Spin(4) Clifford Frame-Transport Attention & Transformer Block."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spin4 import (
    cayley_unit_quaternion,
    compute_gate_selectivity_diagnostics,
    exact_rope_spin4_bias,
    exp_unit_quaternion,
    isotropic_ball_squash,
    multiscale_angular_spectrum,
    pin4_apply,
    pin4_compose,
    pin4_parallel_prefix,
    quat_mul,
    quat_parallel_prefix,
    spin4_apply,
)
from .control_dynamics import (
    LieAlgebraExpDecayFilter,
    LieAlgebraLQROBLTRController,
    LieAlgebraPIDController,
)
from .forget_flash_attn import (
    compute_forget_cumsum,
    fused_forget_decode_t1,
    fused_forget_flash_attention,
)
from .triton_kernel import (
    fused_pin4_transport_qk_recompute,
    fused_spin4_decode_step,
    fused_spin4_transport_gqa_recompute,
    fused_spin4_transport_qk,
    fused_spin4_transport_qk_recompute,
    resolve_spin4_backend,
)


def convert_split_half_rope_qk_to_interleaved(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    *,
    b_q: Optional[torch.Tensor] = None,
    b_k: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Exact orthogonal channel permutation mapping HuggingFace split-half RoPE (Llama/Qwen2.5)
    into interleaved pairs (2i, 2i+1) without modifying V or O projections.

    Because (P q)^T (P k) = q^T (P^T P) k = q^T k for any orthogonal permutation P,
    permuting Q and K rows identically preserves step-0 attention logits to machine precision.
    """
    dh = w_q.shape[0] // n_heads
    half = dh // 2
    perm = torch.empty(dh, dtype=torch.long, device=w_q.device)
    perm[0::2] = torch.arange(0, half, device=w_q.device)
    perm[1::2] = torch.arange(half, dh, device=w_q.device)

    wq_p = w_q.reshape(n_heads, dh, -1)[:, perm, :].reshape_as(w_q).contiguous()
    wk_p = w_k.reshape(n_kv_heads, dh, -1)[:, perm, :].reshape_as(w_k).contiguous()
    bq_p = b_q.reshape(n_heads, dh)[:, perm].reshape_as(b_q).contiguous() if b_q is not None else None
    bk_p = b_k.reshape(n_kv_heads, dh)[:, perm].reshape_as(b_k).contiguous() if b_k is not None else None
    return wq_p, wk_p, bq_p, bk_p


def _apply_rope_block_slice(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    pair_start: int,
    pair_end: int,
    full_head_dim: int,
    base: float = 10000.0,
    past_len: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply exact SO(2) RoPE to a slice of frequency pairs [pair_start, pair_end) with offset past_len."""
    T = q.shape[-2]
    half = full_head_dim // 2
    # Compute frequencies and positions in FP32 (or FP64 when input is FP64) to prevent
    # BF16/FP16 integer position quantization collapse at long contexts (T >= 256).
    angle_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    pair_idx = torch.arange(pair_start, pair_end, device=q.device, dtype=angle_dtype)
    freqs = 1.0 / (base ** (pair_idx / float(half)))
    pos = torch.arange(past_len, past_len + T, device=q.device, dtype=angle_dtype)
    angles = torch.outer(pos, freqs)
    cos = angles.cos()[None, None, :, :].to(dtype=q.dtype)
    sin = angles.sin()[None, None, :, :].to(dtype=q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    return _rot(q), _rot(k)


def apply_rope_so2(
    q: torch.Tensor, k: torch.Tensor, *, base: float = 10000.0, past_len: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standard Abelian SO(2) Rotary Positional Embedding on ``(B, H, T, Dh)``."""
    _, _, T, Dh = q.shape
    half = Dh // 2
    angle_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    freqs = 1.0 / (base ** (torch.arange(0, half, device=q.device, dtype=angle_dtype) / float(half)))
    pos = torch.arange(past_len, past_len + T, device=q.device, dtype=angle_dtype)
    angles = torch.outer(pos, freqs)
    cos = angles.cos()[None, None, :, :].to(dtype=q.dtype)
    sin = angles.sin()[None, None, :, :].to(dtype=q.dtype)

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
    """Build exact ALiBi additive attention bias ``(1, H, T, T)`` for causal or bidirectional attention.

    Computes positions, slopes, and relative distances in FP32 (or FP64 when ``dtype == torch.float64``)
    and casts only the final bias tensor to ``dtype`` so BF16/FP16 AMP never quantizes integer positions > 256.
    """
    calc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    slopes = torch.tensor(alibi_slopes(n_heads), dtype=calc_dtype, device=device)[:, None, None]
    pos = torch.arange(seq_len, dtype=calc_dtype, device=device)
    rel = pos[:, None] - pos[None, :]  # i - j
    if causal:
        bias = -slopes * rel.clamp_min(0.0)[None, :, :]
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
        bias = bias.masked_fill(mask[None, :, :], float("-inf"))
        return bias.unsqueeze(0).to(dtype=dtype)
    return (-slopes * rel.abs()[None, :, :]).unsqueeze(0).to(dtype=dtype)


def _sdpa_with_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> torch.Tensor:
    """Run PyTorch SDPA with native GQA support when n_heads != n_kv_heads."""
    if q.shape[1] != k.shape[1]:
        try:
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, enable_gqa=True
            )
        except TypeError:
            rep = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal
    )


def _paged_sdpa(
    q: torch.Tensor,
    k_pages: List[torch.Tensor],
    v_pages: List[torch.Tensor],
    total_len: int,
    page_size: int,
    *,
    past_len: int,
    causal: bool = True,
) -> torch.Tensor:
    """Exact online-softmax block-paged attention across physical KV pages (ZERO torch.cat!).

    Matches dense SDPA to machine precision while eliminating O(T_gen^2) KV copy traffic
    and supporting both MHA and GQA without repeating K/V tensors in memory.
    """
    B, H, T_q, D_h = q.shape
    H_kv = k_pages[0].shape[1]
    G = H // H_kv
    scale = 1.0 / math.sqrt(D_h)

    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q_g = q.reshape(B, H_kv, G, T_q, D_h).to(dtype=work_dtype)
    m = torch.full((B, H_kv, G, T_q, 1), float("-inf"), dtype=work_dtype, device=q.device)
    l = torch.zeros((B, H_kv, G, T_q, 1), dtype=work_dtype, device=q.device)
    acc = torch.zeros((B, H_kv, G, T_q, D_h), dtype=work_dtype, device=q.device)

    q_pos = torch.arange(past_len, past_len + T_q, device=q.device)[None, None, None, :, None] if (causal and T_q > 1) else None

    for p_idx, (kp_full, vp_full) in enumerate(zip(k_pages, v_pages)):
        start = p_idx * page_size
        if start >= total_len:
            break
        plen = min(page_size, total_len - start)
        kp = kp_full[:, :, :plen, :].to(dtype=work_dtype).unsqueeze(2)  # (B, H_kv, 1, plen, D_h)
        vp = vp_full[:, :, :plen, :].to(dtype=work_dtype).unsqueeze(2)  # (B, H_kv, 1, plen, D_h)
        scores = torch.matmul(q_g, kp.transpose(-1, -2)) * scale  # (B, H_kv, G, T_q, plen)
        if q_pos is not None:
            k_pos = torch.arange(start, start + plen, device=q.device)[None, None, None, None, :]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        p_max = scores.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, p_max)
        # Guard rows that are completely masked (-inf) so exp(-inf - (-inf)) never produces NaN
        safe_m_new = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
        alpha = torch.where(torch.isinf(m), torch.zeros_like(m), torch.exp(m - safe_m_new))
        w = torch.where(torch.isinf(scores), torch.zeros_like(scores), torch.exp(scores - safe_m_new))
        l = alpha * l + w.sum(dim=-1, keepdim=True)
        acc = alpha * acc + torch.matmul(w, vp)
        m = m_new

    out = acc / l.clamp_min(1e-30)
    return out.reshape(B, H, T_q, D_h).to(dtype=q.dtype)


class Spin4KVCache:
    """Incremental KV-cache for autoregressive Spin(4) decoding with three storage backends:

      - ``storage="preallocated"`` (default): preallocates contiguous ``(B, H_kv, capacity, D_h)``
        buffers once and writes new tokens in-place (zero repeated ``torch.cat`` copies; geometric
        2x growth only if sequence exceeds ``capacity``).
      - ``storage="paged"``: allocates fixed-size ``(B, H_kv, page_size, D_h)`` physical pages
        lazily on demand and attends via exact online-softmax ``_paged_sdpa`` (zero ``torch.cat``,
        bounded memory fragmentation ``< page_size`` tokens).
      - ``storage="cat"``: legacy dynamic ``torch.cat`` concatenation (retained strictly for
        profiling A/B comparisons).

    **Important architectural clarification:** Storing cumulative frames ``(last_U_l, last_U_r)``
    requires only constant-size ``O(B * H_spin4_kv * N_b * 8)`` FP32 transport state, which does
    **NOT** make the complete KV cache constant-size: full KV storage still scales linearly as
    ``O(B * H_kv * T * D_h)`` identically to standard Transformers.
    """

    def __init__(
        self,
        *,
        last_U_l: torch.Tensor,
        last_U_r: torch.Tensor,
        last_U_p: Optional[torch.Tensor] = None,
        last_A_fg: Optional[torch.Tensor] = None,
        conv_state: Optional[torch.Tensor] = None,
        ctrl_state: Optional[torch.Tensor] = None,
        leaf_path: Optional[str] = None,
        storage: str = "preallocated",
        k_rot: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        k_A_fg: Optional[torch.Tensor] = None,
        max_cache_len: Optional[int] = None,
        page_size: int = 64,
    ) -> None:
        if storage not in ("preallocated", "paged", "cat"):
            raise ValueError(f"Unsupported KV cache storage '{storage}'; use 'preallocated', 'paged', or 'cat'")
        self.storage = storage
        self.last_U_l = last_U_l
        self.last_U_r = last_U_r
        self.last_U_p = last_U_p
        self.last_A_fg = last_A_fg
        self.conv_state = conv_state
        self.ctrl_state = ctrl_state
        self.leaf_path = leaf_path
        self.page_size = int(page_size)
        self._seq_len = 0
        self._capacity = 0
        self._k_buf: Optional[torch.Tensor] = None
        self._v_buf: Optional[torch.Tensor] = None
        self._a_buf: Optional[torch.Tensor] = None
        self._k_pages: List[torch.Tensor] = []
        self._v_pages: List[torch.Tensor] = []
        self._a_pages: List[torch.Tensor] = []
        self.allocation_count: int = 0
        self.bytes_copied: int = 0
        self._init_capacity_hint = max_cache_len

        if k_rot is not None and v is not None:
            self.append(
                k_rot, v, last_U_l, last_U_r,
                last_U_p=last_U_p, last_A_fg=last_A_fg, k_A_new=k_A_fg,
                conv_state=conv_state, ctrl_state=ctrl_state,
            )

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @property
    def capacity(self) -> int:
        if self.storage == "paged":
            return len(self._k_pages) * self.page_size
        return self._capacity

    @property
    def k_rot(self) -> torch.Tensor:
        if self.storage == "preallocated":
            assert self._k_buf is not None
            return self._k_buf[:, :, : self._seq_len, :]
        if self.storage == "cat":
            assert self._k_buf is not None
            return self._k_buf
        if not self._k_pages:
            raise RuntimeError("Empty paged cache")
        chunks = []
        rem = self._seq_len
        for kp in self._k_pages:
            take = min(self.page_size, rem)
            if take > 0:
                chunks.append(kp[:, :, :take, :])
                rem -= take
        return torch.cat(chunks, dim=2)

    @property
    def v(self) -> torch.Tensor:
        if self.storage == "preallocated":
            assert self._v_buf is not None
            return self._v_buf[:, :, : self._seq_len, :]
        if self.storage == "cat":
            assert self._v_buf is not None
            return self._v_buf
        if not self._v_pages:
            raise RuntimeError("Empty paged cache")
        chunks = []
        rem = self._seq_len
        for vp in self._v_pages:
            take = min(self.page_size, rem)
            if take > 0:
                chunks.append(vp[:, :, :take, :])
                rem -= take
        return torch.cat(chunks, dim=2)

    @property
    def k_A_fg(self) -> Optional[torch.Tensor]:
        if self.storage == "preallocated":
            if self._a_buf is None:
                return None
            return self._a_buf[:, :, : self._seq_len]
        if self.storage == "cat":
            return self._a_buf
        if not self._a_pages:
            return None
        chunks = []
        rem = self._seq_len
        for ap in self._a_pages:
            take = min(self.page_size, rem)
            if take > 0:
                chunks.append(ap[:, :, :take])
                rem -= take
        return torch.cat(chunks, dim=2)

    def append(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        new_U_l: torch.Tensor,
        new_U_r: torch.Tensor,
        last_U_p: Optional[torch.Tensor] = None,
        last_A_fg: Optional[torch.Tensor] = None,
        k_A_new: Optional[torch.Tensor] = None,
        conv_state: Optional[torch.Tensor] = None,
        ctrl_state: Optional[torch.Tensor] = None,
    ) -> None:
        B, H_kv, T_new, D_h = k_new.shape
        elem_bytes = k_new.element_size()
        self.last_U_l = new_U_l
        self.last_U_r = new_U_r
        if last_U_p is not None:
            self.last_U_p = last_U_p
        if last_A_fg is not None:
            self.last_A_fg = last_A_fg
        if conv_state is not None:
            self.conv_state = conv_state
        if ctrl_state is not None:
            self.ctrl_state = ctrl_state

        if self.storage == "cat":
            if self._k_buf is None:
                self._k_buf = k_new
                self._v_buf = v_new
                self.allocation_count += 2
                self.bytes_copied += 2 * k_new.numel() * elem_bytes
                if k_A_new is not None:
                    self._a_buf = k_A_new
                    self.allocation_count += 1
                    self.bytes_copied += k_A_new.numel() * k_A_new.element_size()
            else:
                assert self._v_buf is not None
                self._k_buf = torch.cat((self._k_buf, k_new), dim=2)
                self._v_buf = torch.cat((self._v_buf, v_new), dim=2)
                self.allocation_count += 2
                self.bytes_copied += 2 * self._k_buf.numel() * elem_bytes
                if k_A_new is not None:
                    assert self._a_buf is not None
                    self._a_buf = torch.cat((self._a_buf, k_A_new), dim=2)
                    self.allocation_count += 1
                    self.bytes_copied += self._a_buf.numel() * self._a_buf.element_size()
            self._seq_len = int(self._k_buf.shape[2])
            self._capacity = self._seq_len
            return

        if self.storage == "preallocated":
            needed = self._seq_len + T_new
            if self._k_buf is None:
                if self._init_capacity_hint is not None:
                    cap = max(int(self._init_capacity_hint), needed)
                else:
                    cap = max(512, 1 << (max(needed * 2, 1) - 1).bit_length())
                self._k_buf = torch.empty((B, H_kv, cap, D_h), dtype=k_new.dtype, device=k_new.device)
                self._v_buf = torch.empty((B, H_kv, cap, D_h), dtype=v_new.dtype, device=v_new.device)
                self._capacity = cap
                self.allocation_count += 2
                if k_A_new is not None:
                    H_q = k_A_new.shape[1]
                    self._a_buf = torch.empty((B, H_q, cap), dtype=k_A_new.dtype, device=k_A_new.device)
                    self.allocation_count += 1
            elif needed > self._capacity:
                new_cap = max(needed, self._capacity * 2)
                nk = torch.empty((B, H_kv, new_cap, D_h), dtype=k_new.dtype, device=k_new.device)
                nv = torch.empty((B, H_kv, new_cap, D_h), dtype=v_new.dtype, device=v_new.device)
                assert self._v_buf is not None
                nk[:, :, : self._seq_len, :].copy_(self._k_buf[:, :, : self._seq_len, :])
                nv[:, :, : self._seq_len, :].copy_(self._v_buf[:, :, : self._seq_len, :])
                self.bytes_copied += 2 * B * H_kv * self._seq_len * D_h * elem_bytes
                self._k_buf, self._v_buf = nk, nv
                self._capacity = new_cap
                self.allocation_count += 2
                if k_A_new is not None and self._a_buf is not None:
                    H_q = k_A_new.shape[1]
                    na = torch.empty((B, H_q, new_cap), dtype=k_A_new.dtype, device=k_A_new.device)
                    na[:, :, : self._seq_len].copy_(self._a_buf[:, :, : self._seq_len])
                    self.bytes_copied += B * H_q * self._seq_len * k_A_new.element_size()
                    self._a_buf = na
                    self.allocation_count += 1
            assert self._v_buf is not None
            self._k_buf[:, :, self._seq_len : needed, :] = k_new
            self._v_buf[:, :, self._seq_len : needed, :] = v_new
            self.bytes_copied += 2 * k_new.numel() * elem_bytes
            if k_A_new is not None:
                assert self._a_buf is not None
                self._a_buf[:, :, self._seq_len : needed] = k_A_new
                self.bytes_copied += k_A_new.numel() * k_A_new.element_size()
            self._seq_len = needed
            return

        # storage == "paged"
        written = 0
        while written < T_new:
            pos = self._seq_len + written
            p_idx = pos // self.page_size
            p_off = pos % self.page_size
            while p_idx >= len(self._k_pages):
                self._k_pages.append(torch.empty((B, H_kv, self.page_size, D_h), dtype=k_new.dtype, device=k_new.device))
                self._v_pages.append(torch.empty((B, H_kv, self.page_size, D_h), dtype=v_new.dtype, device=v_new.device))
                self.allocation_count += 2
                if k_A_new is not None:
                    H_q = k_A_new.shape[1]
                    self._a_pages.append(torch.empty((B, H_q, self.page_size), dtype=k_A_new.dtype, device=k_A_new.device))
                    self.allocation_count += 1
            chunk = min(T_new - written, self.page_size - p_off)
            self._k_pages[p_idx][:, :, p_off : p_off + chunk, :] = k_new[:, :, written : written + chunk, :]
            self._v_pages[p_idx][:, :, p_off : p_off + chunk, :] = v_new[:, :, written : written + chunk, :]
            self.bytes_copied += 2 * B * H_kv * chunk * D_h * elem_bytes
            if k_A_new is not None:
                self._a_pages[p_idx][:, :, p_off : p_off + chunk] = k_A_new[:, :, written : written + chunk]
                self.bytes_copied += B * k_A_new.shape[1] * chunk * k_A_new.element_size()
            written += chunk
        self._seq_len += T_new

    def memory_breakdown(self) -> Dict[str, Union[int, str]]:
        """Explicitly separate linear O(T) KV-cache storage from constant-size O(1)-in-T transport state."""
        transport_bytes = (
            self.last_U_l.numel() * self.last_U_l.element_size()
            + self.last_U_r.numel() * self.last_U_r.element_size()
            + (self.last_U_p.numel() * self.last_U_p.element_size() if self.last_U_p is not None else 0)
            + (self.last_A_fg.numel() * self.last_A_fg.element_size() if self.last_A_fg is not None else 0)
            + (self.conv_state.numel() * self.conv_state.element_size() if self.conv_state is not None else 0)
            + (self.ctrl_state.numel() * self.ctrl_state.element_size() if self.ctrl_state is not None else 0)
        )
        if self.storage == "paged":
            kv_alloc = (
                sum(t.numel() * t.element_size() for t in self._k_pages)
                + sum(t.numel() * t.element_size() for t in self._v_pages)
                + sum(t.numel() * t.element_size() for t in self._a_pages)
            )
            sample = self._k_pages[0] if self._k_pages else None
            sample_a = self._a_pages[0] if self._a_pages else None
        else:
            kv_alloc = (
                (self._k_buf.numel() * self._k_buf.element_size() if self._k_buf is not None else 0)
                + (self._v_buf.numel() * self._v_buf.element_size() if self._v_buf is not None else 0)
                + (self._a_buf.numel() * self._a_buf.element_size() if self._a_buf is not None else 0)
            )
            sample = self._k_buf
            sample_a = self._a_buf
        if sample is not None:
            B, H_kv, _, D_h = sample.shape
            kv_active = 2 * B * H_kv * self._seq_len * D_h * sample.element_size()
            if sample_a is not None:
                kv_active += B * sample_a.shape[1] * self._seq_len * sample_a.element_size()
        else:
            kv_active = 0
        return {
            "storage": self.storage,
            "seq_len": self._seq_len,
            "capacity": self.capacity,
            "page_size": self.page_size if self.storage == "paged" else 0,
            "num_pages": len(self._k_pages) if self.storage == "paged" else 0,
            "kv_allocated_bytes": int(kv_alloc),
            "kv_active_bytes": int(kv_active),
            "transport_state_bytes": int(transport_bytes),
            "allocation_count": int(self.allocation_count),
            "bytes_copied": int(self.bytes_copied),
        }


def _init_orthogonal_fp32_safe(w: torch.Tensor) -> None:
    """Compute exact QR orthogonal init in FP32 when weight is FP16/BF16 (geqrf_cuda lacks BF16)."""
    if w.dtype in (torch.float16, torch.bfloat16):
        tmp = torch.empty(w.shape, dtype=torch.float32, device=w.device)
        nn.init.orthogonal_(tmp)
        with torch.no_grad():
            w.copy_(tmp.to(dtype=w.dtype))
    else:
        nn.init.orthogonal_(w)


def _butterfly_cross_block_permute(t: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal 16x4 -> 4x16 -> 16x4 channel transpose P (P^T P = I) mixing 4D blocks.

    Maps (..., n_blk, T, 4) so every Stage-2 4D block receives 1 coordinate from 4 distinct
    Stage-1 blocks, yielding genuine non-block-diagonal SO(4 * n_blk) coupling with zero extra kernels.
    """
    if t.ndim == 5:
        B, hs, n_blk, T, c = t.shape
        return t.permute(0, 1, 4, 2, 3).reshape(B, hs, n_blk, c, T).permute(0, 1, 2, 4, 3).contiguous()
    if t.ndim == 6:
        B, hs, G, n_blk, T, c = t.shape
        return t.permute(0, 1, 2, 5, 3, 4).reshape(B, hs, G, n_blk, c, T).permute(0, 1, 2, 3, 5, 4).contiguous()
    raise ValueError(f"Expected 5D or 6D tensor for butterfly permutation, got shape {tuple(t.shape)}")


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
        n_kv_heads: Optional[int] = None,
        causal: bool = True,
        bivector_rank: int = 16,
        rope_base: float = 10000.0,
        max_bivector_delta: float = 1.5,
        abelian_only: bool = False,
        n_spin4_heads: Optional[int] = None,
        spin4_block_fraction: float = 1.0,
        boundary_gate: bool = False,
        boundary_gate_bias: float = 2.0,
        dynamics_mode: str = "static",
        interaction_picture: Optional[bool] = None,
        zero_carrier_structural: bool = False,
        structural_map: str = "group_scan",
        map_type: str = "cayley",
        multiscale_delay: bool = False,
        max_delay_scale: float = 40.0,
        recompute_backward: bool = False,
        qkv_bias: bool = False,
        n_structural_cues: int = 0,
        multiscale_omega_min: Optional[float] = None,
        isotropic_squash: bool = False,
        gen_conv_kernel_size: int = 0,
        use_pin4: bool = False,
        pin4_parity_bias: float = 0.5,
        pin4_temperature: float = 1.0,
        butterfly_stages: int = 1,
        use_forget_gate: bool = False,
        forget_gate_bias: float = -4.0,
        dropout: float = 0.0,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = self.n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        self.kv_group_size = self.n_heads // self.n_kv_heads
        self.n_spin4_heads = self.n_kv_heads if n_spin4_heads is None else int(n_spin4_heads)
        if not (1 <= self.n_spin4_heads <= self.n_kv_heads):
            raise ValueError(
                f"n_spin4_heads ({self.n_spin4_heads}) must be in [1, n_kv_heads={self.n_kv_heads}]"
            )
        self.n_rope_heads = self.n_kv_heads - self.n_spin4_heads
        self.head_dim = self.d_model // self.n_heads
        if self.head_dim % 4 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 4 for Spin(4) blocks")
        self.n_blocks = self.head_dim // 4
        if not (0.0 < float(spin4_block_fraction) <= 1.0):
            raise ValueError(f"spin4_block_fraction must be in (0, 1], got {spin4_block_fraction}")
        self.spin4_block_fraction = float(spin4_block_fraction)
        # Frequency-selective harmonic split: keep high-frequency local blocks as drift-free RoPE
        # and assign non-commutative Spin(4) strictly to the low-frequency global blocks!
        self.n_spin4_blocks = max(1, min(self.n_blocks, int(round(self.n_blocks * self.spin4_block_fraction))))
        self.n_rope_blocks = self.n_blocks - self.n_spin4_blocks
        self.boundary_gate = bool(boundary_gate)
        self.boundary_gate_bias = float(boundary_gate_bias)
        if dynamics_mode not in ("static", "pid", "lqr_obltr", "exp_decay"):
            raise ValueError(
                f"Unsupported dynamics_mode '{dynamics_mode}'; use 'static', 'pid', 'lqr_obltr', or 'exp_decay'"
            )
        self.dynamics_mode = str(dynamics_mode)
        if structural_map not in ("group_scan", "direct_rotor"):
            raise ValueError(f"Unsupported structural_map '{structural_map}'; use 'group_scan' or 'direct_rotor'")
        self.structural_map = str(structural_map)
        if map_type not in ("cayley", "exp"):
            raise ValueError(f"Unsupported map_type '{map_type}'; use 'cayley' or 'exp'")
        self.map_type = str(map_type)
        # Dirac interaction-picture gauge factorization U_t = V_t * R_RoPE(t):
        # enabled by default for all closed-loop control modes (and whenever direct_rotor is chosen)
        # to analytically eliminate the RoPE carrier commutator [omega e_1, delta_u] at all T.
        if interaction_picture is None:
            self.interaction_picture = bool(
                self.dynamics_mode != "static" or self.structural_map == "direct_rotor" or zero_carrier_structural
            )
        else:
            self.interaction_picture = bool(interaction_picture)
        self.zero_carrier_structural = bool(zero_carrier_structural)
        self.recompute_backward = bool(recompute_backward)
        self.multiscale_delay = bool(multiscale_delay)
        self.max_delay_scale = float(max_delay_scale)
        self.causal = bool(causal)
        self.bivector_rank = int(bivector_rank)
        self.rope_base = float(rope_base)
        self.max_bivector_delta = float(max_bivector_delta)
        self.multiscale_omega_min = None if multiscale_omega_min is None else float(multiscale_omega_min)
        self.isotropic_squash = bool(isotropic_squash)
        self.gen_conv_kernel_size = int(gen_conv_kernel_size)
        self.use_pin4 = bool(use_pin4)
        self.pin4_parity_bias = float(pin4_parity_bias)
        self.pin4_temperature = float(pin4_temperature)
        self.butterfly_stages = int(butterfly_stages)
        if self.butterfly_stages not in (1, 2):
            raise ValueError(f"butterfly_stages must be 1 or 2, got {butterfly_stages}")
        if self.butterfly_stages == 2 and self.n_spin4_blocks < 2:
            raise ValueError(f"butterfly_stages=2 requires n_spin4_blocks >= 2, got {self.n_spin4_blocks}")
        self.use_forget_gate = bool(use_forget_gate)
        self.forget_gate_bias = float(forget_gate_bias)
        self.abelian_only = bool(abelian_only)
        self.dropout = float(dropout)
        self.last_gate_values: Optional[torch.Tensor] = None
        self.last_parity_neg_fraction: Optional[float] = None
        factory = {"dtype": dtype, "device": device}

        qkv_out_dim = (self.n_heads + 2 * self.n_kv_heads) * self.head_dim
        self.qkv = nn.Linear(self.d_model, qkv_out_dim, bias=bool(qkv_bias), **factory)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False, **factory)

        # Optional causal depthwise short convolution on generator input (exact identity-impulse init)
        if self.gen_conv_kernel_size > 1:
            self.gen_conv: Optional[nn.Conv1d] = nn.Conv1d(
                self.d_model,
                self.d_model,
                kernel_size=self.gen_conv_kernel_size,
                groups=self.d_model,
                padding=0,
                bias=False,
                **factory,
            )
            with torch.no_grad():
                nn.init.zeros_(self.gen_conv.weight)
                self.gen_conv.weight[:, 0, -1] = 1.0
        else:
            self.gen_conv = None

        # Saddle-free bounded Lie-algebra residual around exact RoPE frequencies
        # for the `n_spin4_heads` x `n_spin4_blocks` non-commutative sub-blocks:
        #   gen = rope_bias + g_t * max_bivector_delta * tanh(biv_up(biv_down(x)))
        # Exact step-0 RoPE (W_up = 0) with immediate non-zero gradient (tanh'(0) = 1).
        self.n_gen = self.n_spin4_heads * self.n_spin4_blocks * 6
        self.biv_down = nn.Linear(self.d_model, self.bivector_rank, bias=False, **factory)
        self.biv_up = nn.Linear(self.bivector_rank, self.n_gen, bias=False, **factory)
        _init_orthogonal_fp32_safe(self.biv_down.weight)
        nn.init.zeros_(self.biv_up.weight)

        if self.use_pin4:
            # Pin(4) -> O(4) reflection/parity logit per (head, block); bias > 0 => step-0 p_hard = +1 (SO(4))
            self.parity_proj: Optional[nn.Linear] = nn.Linear(
                self.bivector_rank,
                self.n_spin4_heads * self.n_spin4_blocks,
                bias=True,
                **factory,
            )
            nn.init.zeros_(self.parity_proj.weight)
            nn.init.constant_(self.parity_proj.bias, self.pin4_parity_bias)
        else:
            self.parity_proj = None

        if self.boundary_gate:
            # Sparse zero-holonomy boundary gate: sigmoid(w_g^T x - b_0) initialized near 0
            # on filler tokens to suppress BCH random-walk drift across long spans.
            self.gate_proj = nn.Linear(self.d_model, self.n_spin4_heads, bias=True, **factory)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.constant_(self.gate_proj.bias, -self.boundary_gate_bias)
        else:
            self.gate_proj = None

        if self.butterfly_stages == 2:
            # Stage-2 orthogonal Spin(4) generators operating after channel transpose P:
            # M_t = U_t^{(2)} P U_t^{(1)} in SO(4 * n_spin4_blocks), exact step-0 identity (biv_up_s2 = 0).
            self.biv_down_s2: Optional[nn.Linear] = nn.Linear(self.d_model, self.bivector_rank, bias=False, **factory)
            self.biv_up_s2: Optional[nn.Linear] = nn.Linear(self.bivector_rank, self.n_gen, bias=False, **factory)
            _init_orthogonal_fp32_safe(self.biv_down_s2.weight)
            nn.init.zeros_(self.biv_up_s2.weight)
            if self.boundary_gate:
                self.gate_proj_s2: Optional[nn.Linear] = nn.Linear(self.d_model, self.n_spin4_heads, bias=True, **factory)
                nn.init.zeros_(self.gate_proj_s2.weight)
                nn.init.constant_(self.gate_proj_s2.bias, -self.boundary_gate_bias)
            else:
                self.gate_proj_s2 = None
        else:
            self.biv_down_s2 = None
            self.biv_up_s2 = None
            self.gate_proj_s2 = None

        if self.use_forget_gate:
            # Per-head non-negative scalar forget rate alpha_{h,t} = softplus(w_f^T x_t + b_f) >= 0
            # (zero-init weight, b_f = -4.0 => step-0 decay ~ 0.018), cumsum computed strictly in FP32/FP64.
            self.forget_proj: Optional[nn.Linear] = nn.Linear(self.d_model, self.n_heads, bias=True, **factory)
            nn.init.zeros_(self.forget_proj.weight)
            nn.init.constant_(self.forget_proj.bias, self.forget_gate_bias)
        else:
            self.forget_proj = None

        if self.dynamics_mode == "pid":
            self.dynamics_ctrl: Optional[nn.Module] = LieAlgebraPIDController(
                self.n_spin4_heads,
                multiscale_delay=self.multiscale_delay,
                max_delay_scale=self.max_delay_scale,
                **factory,
            )
        elif self.dynamics_mode == "lqr_obltr":
            self.dynamics_ctrl = LieAlgebraLQROBLTRController(
                self.n_spin4_heads,
                multiscale_delay=self.multiscale_delay,
                max_delay_scale=self.max_delay_scale,
                **factory,
            )
        elif self.dynamics_mode == "exp_decay":
            self.dynamics_ctrl = LieAlgebraExpDecayFilter(
                self.n_spin4_heads,
                multiscale_init=self.multiscale_delay,
                **factory,
            )
        else:
            self.dynamics_ctrl = None

        bias_dtype = dtype if dtype is not None else torch.float32
        rope_bias_all = exact_rope_spin4_bias(
            self.head_dim, base=self.rope_base, map_type=self.map_type, dtype=bias_dtype, device=device
        )
        rope_bias_s4 = rope_bias_all[self.n_rope_blocks :]  # low-frequency global blocks
        full_bias = rope_bias_s4.unsqueeze(0).expand(self.n_spin4_heads, self.n_spin4_blocks, 6).reshape(-1).clone()
        if self.interaction_picture:
            # Non-trainable buffer: RoPE carrier R(t) is applied analytically outside V_t,
            # preventing AdamW weight decay from corrupting base RoPE frequencies.
            self.register_buffer("rope_bias", full_bias, persistent=True)
        else:
            self.rope_bias = nn.Parameter(full_bias)

        # Channel mask for strict Abelian SO(2)xSO(2) ablation: keeps ONLY (u_L1, u_R1) at indices (0, 3)
        ab_mask = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=bias_dtype, device=device)
        self.register_buffer("_abelian_mask", ab_mask, persistent=False)

        # Optional per-block geometric angular-velocity ceiling (Item 2): shape (1, 1, 1, n_spin4_blocks, 1)
        if self.multiscale_omega_min is not None:
            spec = multiscale_angular_spectrum(
                self.n_spin4_blocks,
                omega_max=self.max_bivector_delta,
                omega_min=self.multiscale_omega_min,
                dtype=bias_dtype,
                device=device,
            )
            self.register_buffer("_block_omega_scale", spec.view(1, 1, 1, self.n_spin4_blocks, 1), persistent=True)
        else:
            self._block_omega_scale = None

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
        qkv_bias: Optional[torch.Tensor] = None,
        n_kv_heads: Optional[int] = None,
        causal: bool = True,
        bivector_rank: int = 16,
        rope_base: float = 10000.0,
        max_bivector_delta: float = 1.5,
        abelian_only: bool = False,
        n_spin4_heads: Optional[int] = None,
        spin4_block_fraction: float = 1.0,
        boundary_gate: bool = False,
        boundary_gate_bias: float = 2.0,
        dynamics_mode: str = "static",
        interaction_picture: Optional[bool] = None,
        zero_carrier_structural: bool = False,
        structural_map: str = "group_scan",
        map_type: str = "cayley",
        multiscale_delay: bool = False,
        max_delay_scale: float = 40.0,
        recompute_backward: bool = False,
    ) -> "Spin4FrameTransportAttention":
        """Warm-start a Spin(4) attention layer from pretrained RoPE QKV & output weights.

        Supports MHA/GQA/MQA, optional QKV bias (e.g., Qwen2.5), sparse zero-holonomy
        boundary gating, continuous-time PID / LQR-OBLTR Lie-algebra dynamics, Dirac
        interaction-picture factorization U_t = V_t * R_RoPE(t), surjective SU(2) exponential
        mapping (``map_type="exp"``), and frequency-selective low-frequency block allocation.
        """
        d_model = out_weight.shape[0]
        mod = cls(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            causal=causal,
            bivector_rank=bivector_rank,
            rope_base=rope_base,
            max_bivector_delta=max_bivector_delta,
            abelian_only=abelian_only,
            n_spin4_heads=n_spin4_heads,
            spin4_block_fraction=spin4_block_fraction,
            boundary_gate=boundary_gate,
            boundary_gate_bias=boundary_gate_bias,
            dynamics_mode=dynamics_mode,
            interaction_picture=interaction_picture,
            zero_carrier_structural=zero_carrier_structural,
            structural_map=structural_map,
            map_type=map_type,
            multiscale_delay=multiscale_delay,
            max_delay_scale=max_delay_scale,
            recompute_backward=recompute_backward,
            qkv_bias=(qkv_bias is not None),
            dtype=qkv_weight.dtype,
            device=qkv_weight.device,
        )
        with torch.no_grad():
            mod.qkv.weight.copy_(qkv_weight)
            if qkv_bias is not None and mod.qkv.bias is not None:
                mod.qkv.bias.copy_(qkv_bias)
            mod.out_proj.weight.copy_(out_weight)
        return mod

    def _apply_gen_conv(
        self,
        x: torch.Tensor,
        prev_conv_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply strictly causal depthwise short convolution on generator input x (B, T, D)."""
        if self.gen_conv is None:
            return x, None
        k = self.gen_conv_kernel_size
        xt = x.transpose(1, 2)  # (B, D, T)
        if prev_conv_state is None:
            padded = F.pad(xt, (k - 1, 0))
        else:
            padded = torch.cat((prev_conv_state.to(dtype=xt.dtype, device=xt.device), xt), dim=-1)
        out = self.gen_conv(padded).transpose(1, 2)
        next_state = padded[:, :, -(k - 1) :].detach()
        return out, next_state

    def _compute_generators(
        self,
        x: torch.Tensor,
        cue_ids: Optional[torch.Tensor] = None,
        *,
        prev_ctrl_state: Optional[torch.Tensor] = None,
        prev_conv_state: Optional[torch.Tensor] = None,
        return_gate: bool = False,
        return_ctrl_state: bool = False,
        return_parity: bool = False,
        return_conv_state: bool = False,
    ):
        B, T, _ = x.shape
        x_gen, next_conv_state = self._apply_gen_conv(x, prev_conv_state=prev_conv_state)
        try:
            autocast_active = torch.is_autocast_enabled(x.device.type)
        except TypeError:
            autocast_active = (
                (x.device.type == "cuda" and torch.is_autocast_enabled())
                or (x.device.type == "cpu" and torch.is_autocast_cpu_enabled())
            )
        in_amp = x.dtype in (torch.float16, torch.bfloat16) or autocast_active
        gate_vals: Optional[torch.Tensor] = None
        next_ctrl_state: Optional[torch.Tensor] = None
        parity_logit: Optional[torch.Tensor] = None
        if in_amp and self.biv_down.weight.dtype == torch.float32:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x_gen.float()
                z = self.biv_down(xf)
                raw_lin = self.biv_up(z)
                if self.parity_proj is not None:
                    parity_logit = self.parity_proj(z).reshape(
                        B, T, self.n_spin4_heads, self.n_spin4_blocks
                    ).permute(0, 2, 3, 1)
                    self.last_parity_neg_fraction = float((parity_logit.detach() < 0.0).float().mean().item())
                if self.cue_emb is not None and cue_ids is not None:
                    raw_lin = raw_lin + self.cue_emb(cue_ids).float()
                delta_5d = self._squash_raw_delta(raw_lin, B, T)
                if self.gate_proj is not None:
                    gate_vals = torch.sigmoid(self.gate_proj(xf))
                    self.last_gate_values = gate_vals.detach()
                    delta_5d = delta_5d * gate_vals[:, :, :, None, None]
                else:
                    self.last_gate_values = None
                delta_perm = delta_5d.permute(0, 2, 3, 1, 4)
                theta_perm = None
                if self.dynamics_ctrl is not None:
                    delta_perm, next_ctrl_state, theta_perm = self.dynamics_ctrl(
                        delta_perm, prev_state=prev_ctrl_state, return_theta=True
                    )
                if self.interaction_picture:
                    gen = theta_perm if (self.structural_map == "direct_rotor" and theta_perm is not None) else delta_perm
                else:
                    b_5d = self.rope_bias.float().reshape(1, self.n_spin4_heads, self.n_spin4_blocks, 1, 6)
                    gen = b_5d + delta_perm
        else:
            z = self.biv_down(x_gen)
            raw_lin = self.biv_up(z)
            if self.parity_proj is not None:
                parity_logit = self.parity_proj(z).reshape(
                    B, T, self.n_spin4_heads, self.n_spin4_blocks
                ).permute(0, 2, 3, 1)
                self.last_parity_neg_fraction = float((parity_logit.detach() < 0.0).float().mean().item())
            if self.cue_emb is not None and cue_ids is not None:
                raw_lin = raw_lin + self.cue_emb(cue_ids)
            delta_5d = self._squash_raw_delta(raw_lin, B, T)
            if self.gate_proj is not None:
                gate_vals = torch.sigmoid(self.gate_proj(x_gen))
                self.last_gate_values = gate_vals.detach()
                delta_5d = delta_5d * gate_vals[:, :, :, None, None]
            else:
                self.last_gate_values = None
            delta_perm = delta_5d.permute(0, 2, 3, 1, 4)
            theta_perm = None
            if self.dynamics_ctrl is not None:
                delta_perm, next_ctrl_state, theta_perm = self.dynamics_ctrl(
                    delta_perm, prev_state=prev_ctrl_state, return_theta=True
                )
            if self.interaction_picture:
                gen = theta_perm if (self.structural_map == "direct_rotor" and theta_perm is not None) else delta_perm
            else:
                b_5d = self.rope_bias.reshape(1, self.n_spin4_heads, self.n_spin4_blocks, 1, 6)
                gen = b_5d + delta_perm
        if self.abelian_only:
            gen = gen * self._abelian_mask.to(dtype=gen.dtype, device=gen.device)
        if not (return_gate or return_ctrl_state or return_parity or return_conv_state):
            return gen
        res = [gen]
        if return_gate:
            res.append(gate_vals)
        if return_ctrl_state:
            res.append(next_ctrl_state)
        if return_parity:
            res.append(parity_logit)
        if return_conv_state:
            res.append(next_conv_state)
        return tuple(res)

    def _squash_raw_delta(self, raw_lin: torch.Tensor, B: int, T: int) -> torch.Tensor:
        """Map unconstrained bivector output (B, T, n_gen) -> (B, T, hs, n_blk, 6) with optional
        multi-scale angular spectrum and isotropic SO(3)-equivariant su(2) ball squashing.
        """
        raw_5d = raw_lin.reshape(B, T, self.n_spin4_heads, self.n_spin4_blocks, 6)
        rad = (
            self._block_omega_scale.to(dtype=raw_5d.dtype, device=raw_5d.device)
            if self._block_omega_scale is not None
            else self.max_bivector_delta
        )
        if self.isotropic_squash:
            w_l = isotropic_ball_squash(raw_5d[..., :3], rad)
            w_r = isotropic_ball_squash(raw_5d[..., 3:], rad)
            return torch.cat((w_l, w_r), dim=-1)
        return rad * torch.tanh(raw_5d)

    def _compute_stage2_generators(self, x: torch.Tensor, prev_conv_state: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute Stage-2 Spin(4) generators (B, hs, n_s4_blk, T, 6) for 2-stage Butterfly SO(4*n_blk)."""
        assert self.biv_down_s2 is not None and self.biv_up_s2 is not None
        B, T, _ = x.shape
        x_gen, _ = self._apply_gen_conv(x, prev_conv_state=prev_conv_state)
        try:
            autocast_active = torch.is_autocast_enabled(x.device.type)
        except TypeError:
            autocast_active = (
                (x.device.type == "cuda" and torch.is_autocast_enabled())
                or (x.device.type == "cpu" and torch.is_autocast_cpu_enabled())
            )
        in_amp = x.dtype in (torch.float16, torch.bfloat16) or autocast_active
        if in_amp and self.biv_down_s2.weight.dtype == torch.float32:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x_gen.float()
                raw_lin = self.biv_up_s2(self.biv_down_s2(xf))
                delta_5d = self._squash_raw_delta(raw_lin, B, T)
                if self.gate_proj_s2 is not None:
                    g2 = torch.sigmoid(self.gate_proj_s2(xf))
                    delta_5d = delta_5d * g2[:, :, :, None, None]
                gen2 = delta_5d.permute(0, 2, 3, 1, 4)
        else:
            raw_lin = self.biv_up_s2(self.biv_down_s2(x_gen))
            delta_5d = self._squash_raw_delta(raw_lin, B, T)
            if self.gate_proj_s2 is not None:
                g2 = torch.sigmoid(self.gate_proj_s2(x_gen))
                delta_5d = delta_5d * g2[:, :, :, None, None]
            gen2 = delta_5d.permute(0, 2, 3, 1, 4)
        if self.abelian_only:
            gen2 = gen2 * self._abelian_mask.to(dtype=gen2.dtype, device=gen2.device)
        return gen2

    def compute_forget_bias(self, x: torch.Tensor) -> torch.Tensor:
        """Compute exact causal scalar log-decay bias b_{h,t,s} = -(A_{h,t} - A_{h,s}) strictly in FP32/FP64.

        Guarantees b_{h,t,t} == 0.0, b_{h,t,s} <= 0.0 for s <= t, and -inf for s > t (causal),
        avoiding BF16 cumulative-sum quantization error at long context lengths.
        """
        assert self.forget_proj is not None
        B, T, _ = x.shape
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            fg_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
            w_f = self.forget_proj.weight.to(dtype=fg_dt)
            b_f = self.forget_proj.bias.to(dtype=fg_dt)
            alpha_fg = F.softplus(F.linear(x.to(dtype=fg_dt), w_f, b_f))  # (B, T, H) >= 0
            A_fg = torch.cumsum(alpha_fg.transpose(1, 2), dim=-1)         # (B, H, T)
            bias_fg = -(A_fg.unsqueeze(-1) - A_fg.unsqueeze(-2))          # (B, H, T, T)
            if self.causal:
                tri_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=x.device), diagonal=1)
                bias_fg = bias_fg.masked_fill(tri_mask, float("-inf"))
        return bias_fg

    def gate_selectivity_diagnostics(self, is_delimiter_mask: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """Return exact gate statistics & delimiter-vs-filler selectivity from the latest forward pass."""
        if self.last_gate_values is None:
            return {}
        return compute_gate_selectivity_diagnostics(self.last_gate_values, is_delimiter_mask=is_delimiter_mask)

    def _lift_unit_quaternion(self, u: torch.Tensor) -> torch.Tensor:
        """Map su(2) generator ``(..., 3)`` to unit quaternion ``S^3`` via Cayley or surjective exp."""
        return exp_unit_quaternion(u) if self.map_type == "exp" else cayley_unit_quaternion(u)

    def compute_transport_frames(
        self,
        x: torch.Tensor,
        cue_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-step and cumulative Spin(4) frames ``(q_l, q_r, U_l, U_r)``."""
        gen = self._compute_generators(x, cue_ids=cue_ids)
        u_both = torch.stack((gen[..., :3], gen[..., 3:]), dim=0)
        q_both = self._lift_unit_quaternion(u_both)
        if self.interaction_picture and self.structural_map == "direct_rotor":
            return q_both[0], q_both[1], q_both[0], q_both[1]
        U_both = quat_parallel_prefix(q_both, dim=-2)
        return q_both[0], q_both[1], U_both[0], U_both[1]

    def _curvature_from_gen(
        self,
        gen: torch.Tensor,
        *,
        smoothness_weight: float = 0.5,
        gate_vals: Optional[torch.Tensor] = None,
        gate_sparsity_weight: float = 0.05,
    ) -> torch.Tensor:
        """Compute discrete Taha-Hertz Appellian geodesic curvature + optional sparse gate impulse."""
        if self.interaction_picture:
            dev = gen
        else:
            b_rope = self.rope_bias.to(dtype=gen.dtype, device=gen.device).reshape(
                1, self.n_spin4_heads, self.n_spin4_blocks, 1, 6
            )
            if self.abelian_only:
                b_rope = b_rope * self._abelian_mask.to(dtype=gen.dtype, device=gen.device)
            dev = gen - b_rope
        e_tot = 0.5 * torch.mean(dev * dev)
        if gen.shape[-2] >= 3 and smoothness_weight > 0.0:
            accel = dev[..., 2:, :] - 2.0 * dev[..., 1:-1, :] + dev[..., :-2, :]
            e_tot = e_tot + 0.5 * float(smoothness_weight) * torch.mean(accel * accel)
        if gate_vals is not None and gate_sparsity_weight > 0.0:
            e_tot = e_tot + float(gate_sparsity_weight) * torch.mean(gate_vals.to(dtype=gen.dtype))
        return e_tot

    def geodesic_curvature_energy(
        self,
        x: torch.Tensor,
        *,
        cue_ids: Optional[torch.Tensor] = None,
        smoothness_weight: float = 0.5,
    ) -> torch.Tensor:
        """Compute discrete Taha-Hertz Appellian geodesic curvature of the Spin(4) connection."""
        gen, gate_vals = self._compute_generators(x, cue_ids=cue_ids, return_gate=True)
        return self._curvature_from_gen(gen, smoothness_weight=smoothness_weight, gate_vals=gate_vals)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cue_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[Spin4KVCache] = None,
        use_cache: bool = False,
        cache_storage: str = "preallocated",
        max_cache_len: Optional[int] = None,
        page_size: int = 64,
        return_curvature: bool = False,
        curvature_smoothness_weight: float = 0.5,
        return_diagnostics: bool = False,
    ) -> Union[torch.Tensor, Tuple]:
        B, T, D = x.shape
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        qkv_proj = self.qkv(x)
        q = qkv_proj[..., :q_dim].reshape(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k = qkv_proj[..., q_dim : q_dim + kv_dim].reshape(B, T, self.n_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = qkv_proj[..., q_dim + kv_dim :].reshape(B, T, self.n_kv_heads, self.head_dim).permute(0, 2, 1, 3)

        prev_cstate = kv_cache.ctrl_state if kv_cache is not None else None
        prev_conv = kv_cache.conv_state if kv_cache is not None else None
        hs = self.n_spin4_heads
        G = self.kv_group_size
        q_hs = hs * G
        q_s, k_s = q[:, :q_hs], k[:, :hs]
        rope_dim_split = self.n_rope_blocks * 4
        s4_dim = self.n_spin4_blocks * 4
        if rope_dim_split > 0:
            q_s_hi, q_s_lo = q_s[..., :rope_dim_split], q_s[..., rope_dim_split:]
            k_s_hi, k_s_lo = k_s[..., :rope_dim_split], k_s[..., rope_dim_split:]
        else:
            q_s_hi, q_s_lo = None, q_s
            k_s_hi, k_s_lo = None, k_s

        past_len_ip = 0 if kv_cache is None else kv_cache.seq_len
        if self.interaction_picture and not self.zero_carrier_structural:
            q_s_lo, k_s_lo = _apply_rope_block_slice(
                q_s_lo, k_s_lo,
                pair_start=2 * self.n_rope_blocks,
                pair_end=self.head_dim // 2,
                full_head_dim=self.head_dim,
                base=self.rope_base,
                past_len=past_len_ip,
            )

        # Item 4b + Step C: 1-launch fused single-token (T=1) decode fast path (supports use_forget_gate!)
        if self.butterfly_stages > 1 and (use_cache or kv_cache is not None):
            raise NotImplementedError("KV-cache incremental decoding is not implemented for butterfly_stages>1.")
        use_fused_decode = bool(
            kv_cache is not None
            and T == 1
            and self.dynamics_mode == "static"
            and self.structural_map == "group_scan"
            and not self.use_pin4
            and self.butterfly_stages == 1
            and self.cue_emb is None
            and not return_curvature
            and not return_diagnostics
        )
        gen = gate_vals = next_ctrl_state = parity_logit = next_conv_state = None
        U_p_last_cache: Optional[torch.Tensor] = None

        if use_fused_decode:
            assert kv_cache is not None
            past_len = kv_cache.seq_len
            x_gen, next_conv_state = self._apply_gen_conv(x, prev_conv_state=prev_conv)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x_gen.float() if (self.biv_down.weight.dtype == torch.float32) else x_gen
                raw_lin = self.biv_up(self.biv_down(xf)).reshape(B, hs, self.n_spin4_blocks, 6)
                gate_logit = self.gate_proj(xf).reshape(B, hs) if self.gate_proj is not None else None
            q_in_g = q_s_lo.reshape(B, hs, G, self.n_spin4_blocks, 4)
            k_in_4 = k_s_lo.reshape(B, hs, self.n_spin4_blocks, 4)
            rb = (
                None
                if self.interaction_picture
                else self.rope_bias.reshape(hs, self.n_spin4_blocks, 6)
            )
            q_rot_g, k_rot_4, U_l_next, U_r_next = fused_spin4_decode_step(
                raw_lin,
                q_in_g,
                k_in_4,
                kv_cache.last_U_l,
                kv_cache.last_U_r,
                gate_logit=gate_logit,
                block_omega=self._block_omega_scale,
                rope_bias=rb,
                max_bivector_delta=self.max_bivector_delta,
                map_type=self.map_type,
                isotropic_squash=self.isotropic_squash,
                abelian_only=self.abelian_only,
            )
            q_rot_s_lo = q_rot_g.reshape(B, q_hs, 1, s4_dim)
            k_rot_s_lo = k_rot_4.reshape(B, hs, 1, s4_dim)
            if rope_dim_split > 0:
                q_rot_s_hi, k_rot_s_hi = _apply_rope_block_slice(
                    q_s_hi, k_s_hi,
                    pair_start=0, pair_end=2 * self.n_rope_blocks,
                    full_head_dim=self.head_dim, base=self.rope_base, past_len=past_len,
                )
                q_rot_s = torch.cat((q_rot_s_hi, q_rot_s_lo), dim=-1)
                k_rot_s = torch.cat((k_rot_s_hi, k_rot_s_lo), dim=-1)
            else:
                q_rot_s, k_rot_s = q_rot_s_lo, k_rot_s_lo
            if self.n_rope_heads > 0:
                q_rot_r, k_rot_r = _apply_rope_block_slice(
                    q[:, q_hs:], k[:, hs:],
                    pair_start=0, pair_end=self.head_dim // 2,
                    full_head_dim=self.head_dim, base=self.rope_base, past_len=past_len,
                )
                q_rot = torch.cat((q_rot_s, q_rot_r), dim=1)
                k_rot_new = torch.cat((k_rot_s, k_rot_r), dim=1)
            else:
                q_rot, k_rot_new = q_rot_s, k_rot_s

            A_next: Optional[torch.Tensor] = None
            k_A_new: Optional[torch.Tensor] = None
            if self.use_forget_gate:
                assert self.forget_proj is not None and kv_cache.last_A_fg is not None
                alpha_1, _ = compute_forget_cumsum(x, self.forget_proj)  # (B, H, 1) FP32/FP64
                A_next = kv_cache.last_A_fg.to(dtype=alpha_1.dtype, device=alpha_1.device) + alpha_1.squeeze(-1)
                k_A_new = A_next.unsqueeze(-1).detach()
                A_next_store = A_next.detach()
            else:
                A_next_store = None

            kv_cache.append(
                k_rot_new, v, U_l_next, U_r_next,
                last_A_fg=A_next_store, k_A_new=k_A_new,
                conv_state=next_conv_state, ctrl_state=None,
            )
            next_cache = kv_cache
            drop_p = self.dropout if self.training else 0.0
            if self.use_forget_gate:
                assert A_next is not None and kv_cache.k_A_fg is not None
                out = fused_forget_decode_t1(q_rot, kv_cache.k_rot, kv_cache.v, A_next, kv_cache.k_A_fg)
            elif kv_cache.storage == "paged":
                out = _paged_sdpa(
                    q_rot, kv_cache._k_pages, kv_cache._v_pages,
                    kv_cache.seq_len, kv_cache.page_size, past_len=past_len, causal=self.causal,
                )
            else:
                out = _sdpa_with_gqa(q_rot, kv_cache.k_rot, kv_cache.v, dropout_p=drop_p, is_causal=False)
            y = self.out_proj(out.transpose(1, 2).reshape(B, 1, D))
            return (y, next_cache) if use_cache else y

        gen, gate_vals, next_ctrl_state, parity_logit, next_conv_state = self._compute_generators(
            x,
            cue_ids=cue_ids,
            prev_ctrl_state=prev_cstate,
            prev_conv_state=prev_conv,
            return_gate=True,
            return_ctrl_state=True,
            return_parity=True,
            return_conv_state=True,
        )  # (B, hs, n_s4_blk, T, 6)

        k4 = k_s_lo.reshape(B, hs, T, self.n_spin4_blocks, 4).permute(0, 1, 3, 2, 4)

        if kv_cache is None:
            U_l = U_r = None
            if self.use_pin4:
                assert parity_logit is not None
                if G == 1 and not use_cache:
                    q4 = q_s_lo.reshape(B, hs, T, self.n_spin4_blocks, 4).permute(0, 1, 3, 2, 4)
                    q_rot4, k_rot4 = fused_pin4_transport_qk_recompute(
                        gen, parity_logit, q4, k4, map_type=self.map_type, temperature=self.pin4_temperature
                    )
                    q_rot_s_lo = q_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                    k_rot_s_lo = k_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                    U_l_last_cache = U_r_last_cache = U_p_last_cache = None
                else:
                    work_dt = torch.float64 if gen.dtype == torch.float64 else torch.float32
                    gw = gen.to(dtype=work_dt)
                    pl_w = parity_logit.to(dtype=work_dt).unsqueeze(-1)
                    q_l = self._lift_unit_quaternion(gw[..., :3])
                    q_r = self._lift_unit_quaternion(gw[..., 3:])
                    p_hard = torch.where(pl_w >= 0.0, torch.ones_like(pl_w), -torch.ones_like(pl_w))
                    p_soft = torch.tanh(pl_w / max(self.pin4_temperature, 1e-6))
                    p_ste = p_hard + (p_soft - p_soft.detach())
                    U_l, U_r, U_p = pin4_parallel_prefix(q_l, q_r, p_ste, dim=-2)
                    k_rot4 = pin4_apply(U_l, U_r, U_p, k4.to(dtype=work_dt)).to(dtype=k4.dtype)
                    k_rot_s_lo = k_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                    if G == 1:
                        q4 = q_s_lo.reshape(B, hs, T, self.n_spin4_blocks, 4).permute(0, 1, 3, 2, 4)
                        q_rot4 = pin4_apply(U_l, U_r, U_p, q4.to(dtype=work_dt)).to(dtype=q4.dtype)
                        q_rot_s_lo = q_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                    else:
                        q4_g = q_s_lo.reshape(B, hs, G, T, self.n_spin4_blocks, 4).permute(0, 1, 2, 4, 3, 5)
                        q_rot4_g = pin4_apply(
                            U_l.unsqueeze(2), U_r.unsqueeze(2), U_p.unsqueeze(2), q4_g.to(dtype=work_dt)
                        ).to(dtype=q_s_lo.dtype)
                        q_rot_s_lo = q_rot4_g.permute(0, 1, 2, 4, 3, 5).reshape(B, q_hs, T, s4_dim)
                    U_l_last_cache = U_l[..., -1, :]
                    U_r_last_cache = U_r[..., -1, :]
                    U_p_last_cache = U_p[..., -1, :]
            elif self.interaction_picture and self.structural_map == "direct_rotor":
                # Direct smooth state rotor V(t) = Lift(theta(t)): zero O(sqrt(T)) Levy area!
                u_both = torch.stack((gen[..., :3], gen[..., 3:]), dim=0)
                V_both = self._lift_unit_quaternion(u_both)
                U_l, U_r = V_both[0], V_both[1]
                k_rot4 = spin4_apply(U_l, U_r, k4.to(dtype=U_l.dtype)).to(dtype=k4.dtype)
                k_rot_s_lo = k_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                if G == 1:
                    q4 = q_s_lo.reshape(B, hs, T, self.n_spin4_blocks, 4).permute(0, 1, 3, 2, 4)
                    q_rot4 = spin4_apply(U_l, U_r, q4.to(dtype=U_l.dtype)).to(dtype=q4.dtype)
                    q_rot_s_lo = q_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                else:
                    q4_g = q_s_lo.reshape(B, hs, G, T, self.n_spin4_blocks, 4).permute(0, 1, 2, 4, 3, 5)
                    q_rot4_g = spin4_apply(U_l.unsqueeze(2), U_r.unsqueeze(2), q4_g.to(dtype=U_l.dtype)).to(dtype=q_s_lo.dtype)
                    q_rot_s_lo = q_rot4_g.permute(0, 1, 2, 4, 3, 5).reshape(B, q_hs, T, s4_dim)
                # Direct rotor carries state strictly via ctrl_state (store unit identity for U_last)
                id_last = torch.zeros((B, hs, self.n_spin4_blocks, 4), dtype=U_l.dtype, device=U_l.device)
                id_last[..., 0] = 1.0
                U_l_last_cache, U_r_last_cache = id_last, id_last
            elif G == 1:
                q4 = q_s_lo.reshape(B, hs, T, self.n_spin4_blocks, 4).permute(0, 1, 3, 2, 4)
                if self.recompute_backward and not use_cache:
                    q_rot4, k_rot4 = fused_spin4_transport_qk_recompute(gen, q4, k4, map_type=self.map_type)
                else:
                    q_rot4, k_rot4, U_l, U_r = fused_spin4_transport_qk(gen, q4, k4, map_type=self.map_type)
                if self.butterfly_stages == 2:
                    q1_perm = _butterfly_cross_block_permute(q_rot4)
                    k1_perm = _butterfly_cross_block_permute(k_rot4)
                    gen2 = self._compute_stage2_generators(x, prev_conv_state=prev_conv)
                    if self.recompute_backward and not use_cache:
                        q_rot4, k_rot4 = fused_spin4_transport_qk_recompute(gen2, q1_perm, k1_perm, map_type=self.map_type)
                    else:
                        q_rot4, k_rot4, _, _ = fused_spin4_transport_qk(gen2, q1_perm, k1_perm, map_type=self.map_type)
                q_rot_s_lo = q_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                k_rot_s_lo = k_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                U_l_last_cache = U_l[..., -1, :] if U_l is not None else None
                U_r_last_cache = U_r[..., -1, :] if U_r is not None else None
            else:
                q4_g = q_s_lo.reshape(B, hs, G, T, self.n_spin4_blocks, 4).permute(0, 1, 2, 4, 3, 5)
                if self.recompute_backward and not use_cache:
                    q_rot4_g, k_rot4 = fused_spin4_transport_gqa_recompute(gen, q4_g, k4, map_type=self.map_type)
                    U_l_last_cache = U_r_last_cache = None
                else:
                    _, k_rot4, U_l, U_r = fused_spin4_transport_qk(gen, k4, k4, map_type=self.map_type)
                    q_rot4_g = spin4_apply(
                        U_l.unsqueeze(2), U_r.unsqueeze(2), q4_g.to(dtype=U_l.dtype)
                    ).to(dtype=q_s_lo.dtype)
                    U_l_last_cache, U_r_last_cache = U_l[..., -1, :], U_r[..., -1, :]
                if self.butterfly_stages == 2:
                    q1_perm_g = _butterfly_cross_block_permute(q_rot4_g)
                    k1_perm = _butterfly_cross_block_permute(k_rot4)
                    gen2 = self._compute_stage2_generators(x, prev_conv_state=prev_conv)
                    if self.recompute_backward and not use_cache:
                        q_rot4_g, k_rot4 = fused_spin4_transport_gqa_recompute(
                            gen2, q1_perm_g, k1_perm, map_type=self.map_type
                        )
                    else:
                        _, k_rot4, U2_l, U2_r = fused_spin4_transport_qk(gen2, k1_perm, k1_perm, map_type=self.map_type)
                        q_rot4_g = spin4_apply(
                            U2_l.unsqueeze(2), U2_r.unsqueeze(2), q1_perm_g.to(dtype=U2_l.dtype)
                        ).to(dtype=q_s_lo.dtype)
                k_rot_s_lo = k_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                q_rot_s_lo = q_rot4_g.permute(0, 1, 2, 4, 3, 5).reshape(B, q_hs, T, s4_dim)

            if rope_dim_split > 0:
                q_rot_s_hi, k_rot_s_hi = _apply_rope_block_slice(
                    q_s_hi, k_s_hi,
                    pair_start=0, pair_end=2 * self.n_rope_blocks,
                    full_head_dim=self.head_dim, base=self.rope_base, past_len=0,
                )
                q_rot_s = torch.cat((q_rot_s_hi, q_rot_s_lo), dim=-1)
                k_rot_s = torch.cat((k_rot_s_hi, k_rot_s_lo), dim=-1)
            else:
                q_rot_s, k_rot_s = q_rot_s_lo, k_rot_s_lo

            if self.n_rope_heads > 0:
                q_rot_r, k_rot_r = apply_rope_so2(q[:, q_hs:], k[:, hs:], base=self.rope_base)
                q_rot = torch.cat((q_rot_s, q_rot_r), dim=1)
                k_rot = torch.cat((k_rot_s, k_rot_r), dim=1)
            else:
                q_rot, k_rot = q_rot_s, k_rot_s
            drop_p = self.dropout if self.training else 0.0
            A_fg_prefill: Optional[torch.Tensor] = None
            if self.use_forget_gate:
                assert self.forget_proj is not None
                _, A_fg_prefill = compute_forget_cumsum(x, self.forget_proj)
                out = fused_forget_flash_attention(
                    q_rot, k_rot, v, A_fg_prefill, causal=self.causal, dropout_p=drop_p
                )
            else:
                out = _sdpa_with_gqa(q_rot, k_rot, v, dropout_p=drop_p, is_causal=self.causal)
            next_cache = (
                Spin4KVCache(
                    last_U_l=U_l_last_cache,
                    last_U_r=U_r_last_cache,
                    last_U_p=U_p_last_cache,
                    last_A_fg=(A_fg_prefill[:, :, -1].detach() if A_fg_prefill is not None else None),
                    conv_state=next_conv_state,
                    ctrl_state=next_ctrl_state,
                    storage=cache_storage,
                    k_rot=k_rot,
                    v=v,
                    k_A_fg=(A_fg_prefill.detach() if A_fg_prefill is not None else None),
                    max_cache_len=max_cache_len,
                    page_size=page_size,
                )
                if use_cache
                else None
            )
        else:
            # Incremental decoding: constant-size O(B*hs*n_s4_blk*8) transport state update
            past_len = kv_cache.seq_len
            u_both = torch.stack((gen[..., :3], gen[..., 3:]), dim=0)
            q_both = self._lift_unit_quaternion(u_both)
            U_p_next: Optional[torch.Tensor] = None
            if self.use_pin4:
                assert parity_logit is not None and kv_cache.last_U_p is not None
                pl_w = parity_logit.to(dtype=q_both.dtype).unsqueeze(-1)
                p_hard = torch.where(pl_w >= 0.0, torch.ones_like(pl_w), -torch.ones_like(pl_w))
                Ul_loc, Ur_loc, Up_loc = pin4_parallel_prefix(q_both[0], q_both[1], p_hard, dim=-2)
                U_l, U_r, U_p = pin4_compose(
                    kv_cache.last_U_l.to(dtype=Ul_loc.dtype).unsqueeze(-2),
                    kv_cache.last_U_r.to(dtype=Ur_loc.dtype).unsqueeze(-2),
                    kv_cache.last_U_p.to(dtype=Up_loc.dtype).unsqueeze(-2),
                    Ul_loc, Ur_loc, Up_loc,
                )
                U_l = U_l / torch.linalg.vector_norm(U_l, dim=-1, keepdim=True).clamp_min(1e-12)
                U_r = U_r / torch.linalg.vector_norm(U_r, dim=-1, keepdim=True).clamp_min(1e-12)
                U_l_next, U_r_next, U_p_next = U_l[..., -1, :], U_r[..., -1, :], U_p[..., -1, :]
                k_rot4 = pin4_apply(U_l, U_r, U_p, k4.to(dtype=U_l.dtype)).to(dtype=k4.dtype)
                k_rot_s_lo = k_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                if G == 1:
                    q4 = q_s_lo.reshape(B, hs, T, self.n_spin4_blocks, 4).permute(0, 1, 3, 2, 4)
                    q_rot4 = pin4_apply(U_l, U_r, U_p, q4.to(dtype=U_l.dtype)).to(dtype=q4.dtype)
                    q_rot_s_lo = q_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                else:
                    q4_g = q_s_lo.reshape(B, hs, G, T, self.n_spin4_blocks, 4).permute(0, 1, 2, 4, 3, 5)
                    q_rot4_g = pin4_apply(
                        U_l.unsqueeze(2), U_r.unsqueeze(2), U_p.unsqueeze(2), q4_g.to(dtype=U_l.dtype)
                    ).to(dtype=q_s_lo.dtype)
                    q_rot_s_lo = q_rot4_g.permute(0, 1, 2, 4, 3, 5).reshape(B, q_hs, T, s4_dim)
            else:
                if self.interaction_picture and self.structural_map == "direct_rotor":
                    U_l, U_r = q_both[0], q_both[1]
                    id_last = torch.zeros_like(kv_cache.last_U_l)
                    id_last[..., 0] = 1.0
                    U_l_next, U_r_next = id_last, id_last
                else:
                    U_loc = quat_parallel_prefix(q_both, dim=-2)
                    prev_both = torch.stack((kv_cache.last_U_l, kv_cache.last_U_r), dim=0).to(
                        dtype=U_loc.dtype, device=U_loc.device
                    )
                    U_both = quat_mul(prev_both.unsqueeze(-2), U_loc)
                    U_both = U_both / torch.linalg.vector_norm(U_both, dim=-1, keepdim=True).clamp_min(1e-12)
                    U_l, U_r = U_both[0], U_both[1]
                    U_l_next, U_r_next = U_l[..., -1, :], U_r[..., -1, :]
                k_rot4 = spin4_apply(U_l, U_r, k4.to(dtype=U_l.dtype)).to(dtype=k4.dtype)
                k_rot_s_lo = k_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                if G == 1:
                    q4 = q_s_lo.reshape(B, hs, T, self.n_spin4_blocks, 4).permute(0, 1, 3, 2, 4)
                    q_rot4 = spin4_apply(U_l, U_r, q4.to(dtype=U_l.dtype)).to(dtype=q4.dtype)
                    q_rot_s_lo = q_rot4.permute(0, 1, 3, 2, 4).reshape(B, hs, T, s4_dim)
                else:
                    q4_g = q_s_lo.reshape(B, hs, G, T, self.n_spin4_blocks, 4).permute(0, 1, 2, 4, 3, 5)
                    q_rot4_g = spin4_apply(
                        U_l.unsqueeze(2), U_r.unsqueeze(2), q4_g.to(dtype=U_l.dtype)
                    ).to(dtype=q_s_lo.dtype)
                    q_rot_s_lo = q_rot4_g.permute(0, 1, 2, 4, 3, 5).reshape(B, q_hs, T, s4_dim)

            if rope_dim_split > 0:
                q_rot_s_hi, k_rot_s_hi = _apply_rope_block_slice(
                    q_s_hi, k_s_hi,
                    pair_start=0, pair_end=2 * self.n_rope_blocks,
                    full_head_dim=self.head_dim, base=self.rope_base, past_len=past_len,
                )
                q_rot_s = torch.cat((q_rot_s_hi, q_rot_s_lo), dim=-1)
                k_rot_s = torch.cat((k_rot_s_hi, k_rot_s_lo), dim=-1)
            else:
                q_rot_s, k_rot_s = q_rot_s_lo, k_rot_s_lo

            if self.n_rope_heads > 0:
                q_rot_r, k_rot_r = _apply_rope_block_slice(
                    q[:, q_hs:], k[:, hs:],
                    pair_start=0, pair_end=self.head_dim // 2,
                    full_head_dim=self.head_dim, base=self.rope_base, past_len=past_len,
                )
                q_rot = torch.cat((q_rot_s, q_rot_r), dim=1)
                k_rot_new = torch.cat((k_rot_s, k_rot_r), dim=1)
            else:
                q_rot, k_rot_new = q_rot_s, k_rot_s

            A_inc: Optional[torch.Tensor] = None
            if self.use_forget_gate:
                assert self.forget_proj is not None and kv_cache.last_A_fg is not None
                _, A_loc = compute_forget_cumsum(x, self.forget_proj)  # (B, H, T)
                A_inc = kv_cache.last_A_fg.to(dtype=A_loc.dtype, device=A_loc.device).unsqueeze(-1) + A_loc
                kv_cache.append(
                    k_rot_new, v, U_l_next, U_r_next,
                    last_U_p=U_p_next,
                    last_A_fg=A_inc[:, :, -1].detach(),
                    k_A_new=A_inc.detach(),
                    conv_state=next_conv_state,
                    ctrl_state=next_ctrl_state,
                )
            else:
                kv_cache.append(
                    k_rot_new, v, U_l_next, U_r_next,
                    last_U_p=U_p_next, conv_state=next_conv_state, ctrl_state=next_ctrl_state,
                )
            next_cache = kv_cache
            drop_p = self.dropout if self.training else 0.0

            if self.use_forget_gate:
                assert A_inc is not None and kv_cache.k_A_fg is not None
                k_rot_all = kv_cache.k_rot
                v_all = kv_cache.v
                k_A_all = kv_cache.k_A_fg
                if T == 1:
                    out = fused_forget_decode_t1(q_rot, k_rot_all, v_all, A_inc[:, :, -1], k_A_all)
                else:
                    total_len = kv_cache.seq_len
                    bias_inc = -(A_inc.unsqueeze(-1) - k_A_all.unsqueeze(-2))
                    if self.causal:
                        q_pos = torch.arange(past_len, total_len, device=x.device)[:, None]
                        k_pos = torch.arange(total_len, device=x.device)[None, :]
                        bias_inc = bias_inc.masked_fill(k_pos > q_pos, float("-inf"))
                    out = _sdpa_with_gqa(
                        q_rot, k_rot_all, v_all, attn_mask=bias_inc.to(dtype=q_rot.dtype),
                        dropout_p=drop_p, is_causal=False,
                    )
            elif kv_cache.storage == "paged":
                out = _paged_sdpa(
                    q_rot,
                    kv_cache._k_pages,
                    kv_cache._v_pages,
                    kv_cache.seq_len,
                    kv_cache.page_size,
                    past_len=past_len,
                    causal=self.causal,
                )
            else:
                k_rot_all = kv_cache.k_rot
                v_all = kv_cache.v
                if T == 1 or not self.causal:
                    out = _sdpa_with_gqa(q_rot, k_rot_all, v_all, dropout_p=drop_p, is_causal=False)
                else:
                    total_len = kv_cache.seq_len
                    q_pos = torch.arange(past_len, total_len, device=x.device)[:, None]
                    k_pos = torch.arange(total_len, device=x.device)[None, :]
                    attn_mask = k_pos <= q_pos
                    out = _sdpa_with_gqa(
                        q_rot, k_rot_all, v_all, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
                    )

        y = self.out_proj(out.transpose(1, 2).reshape(B, T, D))

        if not return_diagnostics and not return_curvature and not use_cache:
            return y
        extras = []
        if use_cache:
            extras.append(next_cache)
        if return_curvature:
            extras.append(
                self._curvature_from_gen(
                    gen, smoothness_weight=curvature_smoothness_weight, gate_vals=gate_vals
                )
            )
        if return_diagnostics:
            norm_err = (
                (torch.linalg.vector_norm(q_rot, dim=-1) - torch.linalg.vector_norm(q, dim=-1))
                .abs()
                .max()
            )
            if T >= 2:
                q_l = self._lift_unit_quaternion(gen[..., :3])
                q_r = self._lift_unit_quaternion(gen[..., 3:])
                c_l = quat_mul(q_l[..., :-1, :], q_l[..., 1:, :]) - quat_mul(q_l[..., 1:, :], q_l[..., :-1, :])
                c_r = quat_mul(q_r[..., :-1, :], q_r[..., 1:, :]) - quat_mul(q_r[..., 1:, :], q_r[..., :-1, :])
                noncomm = (c_l.norm(dim=-1).mean() + c_r.norm(dim=-1).mean()) * 0.5
            else:
                noncomm = x.new_tensor(0.0)
            extras.append({
                "isometry_norm_error": norm_err,
                "mean_adjacent_noncommutativity": noncomm,
                "transport_backend": resolve_spin4_backend(gen, backward=False),
            })
        return (y, *extras)


class Spin4TransformerBlock(nn.Module):
    """Pre-norm Transformer block powered by Spin(4) Frame-Transport Attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: Optional[int] = None,
        *,
        n_kv_heads: Optional[int] = None,
        causal: bool = True,
        bivector_rank: int = 16,
        rope_base: float = 10000.0,
        max_bivector_delta: float = 1.5,
        abelian_only: bool = False,
        n_spin4_heads: Optional[int] = None,
        spin4_block_fraction: float = 1.0,
        boundary_gate: bool = False,
        boundary_gate_bias: float = 2.0,
        dynamics_mode: str = "static",
        interaction_picture: Optional[bool] = None,
        zero_carrier_structural: bool = False,
        structural_map: str = "group_scan",
        map_type: str = "cayley",
        multiscale_delay: bool = False,
        max_delay_scale: float = 40.0,
        recompute_backward: bool = False,
        qkv_bias: bool = False,
        n_structural_cues: int = 0,
        multiscale_omega_min: Optional[float] = None,
        isotropic_squash: bool = False,
        gen_conv_kernel_size: int = 0,
        use_pin4: bool = False,
        pin4_parity_bias: float = 0.5,
        pin4_temperature: float = 1.0,
        butterfly_stages: int = 1,
        use_forget_gate: bool = False,
        forget_gate_bias: float = -4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        ff = d_ff if d_ff is not None else 4 * d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = Spin4FrameTransportAttention(
            d_model,
            n_heads,
            n_kv_heads=n_kv_heads,
            causal=causal,
            bivector_rank=bivector_rank,
            rope_base=rope_base,
            max_bivector_delta=max_bivector_delta,
            abelian_only=abelian_only,
            n_spin4_heads=n_spin4_heads,
            spin4_block_fraction=spin4_block_fraction,
            boundary_gate=boundary_gate,
            boundary_gate_bias=boundary_gate_bias,
            dynamics_mode=dynamics_mode,
            interaction_picture=interaction_picture,
            zero_carrier_structural=zero_carrier_structural,
            structural_map=structural_map,
            map_type=map_type,
            multiscale_delay=multiscale_delay,
            max_delay_scale=max_delay_scale,
            recompute_backward=recompute_backward,
            qkv_bias=qkv_bias,
            n_structural_cues=n_structural_cues,
            multiscale_omega_min=multiscale_omega_min,
            isotropic_squash=isotropic_squash,
            gen_conv_kernel_size=gen_conv_kernel_size,
            use_pin4=use_pin4,
            pin4_parity_bias=pin4_parity_bias,
            pin4_temperature=pin4_temperature,
            butterfly_stages=butterfly_stages,
            use_forget_gate=use_forget_gate,
            forget_gate_bias=forget_gate_bias,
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
        cache_storage: str = "preallocated",
        max_cache_len: Optional[int] = None,
        page_size: int = 64,
        return_curvature: bool = False,
        curvature_smoothness_weight: float = 0.5,
    ):
        attn_out = self.attn(
            self.ln1(x),
            cue_ids=cue_ids,
            kv_cache=kv_cache,
            use_cache=use_cache,
            cache_storage=cache_storage,
            max_cache_len=max_cache_len,
            page_size=page_size,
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
