# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""3-Line Plug-and-Play HuggingFace Attention Adapters for Qwen2, Llama & Google Gemma2.

Provides zero-spike step-0 RoPE warm-start (`< 1e-12` FP64 parity) around frozen pretrained
HuggingFace causal LMs without requiring `transformers` as a hard install dependency:

  >>> from spin4_transport import attach_spin4_adapter, attach_spin4_subdomain_tree
  >>> handle = attach_spin4_adapter(model, layers=[3, 7, 11, 15, 19, 23],
  ...                               dynamics_mode="lqr_obltr", transport_mode="direct_rotor")
  >>> tree = attach_spin4_subdomain_tree(model, ["coding/python", "physics/sciq", "biomed/pubmedqa"],
  ...                                    layers=[3, 7, 11, 15, 19, 23])

First-principles support for:
  - **Qwen2 / Qwen2.5 & Llama / Mistral:** split-half RoPE GQA (`q_proj`, `k_proj`, `v_proj`, `o_proj`),
    optional QKV biases, exact orthogonal split-half -> interleaved channel permutation (`P^T P = I`).
  - **Google Gemma2 (`gemma-2-2b-it`, `gemma-2-9b-it`, `gemma-2-27b-it`):** explicit decoupling of
    `hidden_size` vs `n_heads * head_dim` (e.g., `2304` vs `8 * 256 = 2048`), custom attention scaling
    `query_pre_attn_scalar ** -0.5`, smooth tanh `attn_logit_softcapping`, and alternating
    `sliding_window` causal banded attention layers.
  - **Option A (Associative Group Scan, Cayley or Surjective Exp-Spin(4)) & Option B (Direct Smooth
    Rotor `V_t = q(theta_t)`):** Option B directly maps the bounded closed-loop controller state
    `theta_t` to `Spin(4)` without cumulative product integration, eliminating `O(sqrt(T))`
    stochastic Levy-area drift at 4K-8K+ contexts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import (
    _sdpa_with_gqa,
    apply_rope_so2,
    convert_split_half_rope_qk_to_interleaved,
)
from .control_dynamics import (
    LieAlgebraLQROBLTRController,
    LieAlgebraPIDController,
    build_zero_wd_param_groups,
)
from .spin4 import (
    cayley_unit_quaternion,
    exp_unit_quaternion,
    quat_parallel_prefix,
    spin4_apply,
)
from .subdomain_tree import (
    IDENTITY_ROPE_LEAF,
    OrthogonalTreeRouter,
    RoutingDecision,
    SubdomainLeafController,
    leaf_key_from_path,
    leaf_path_str,
)
from .triton_kernel import fused_spin4_transport_gqa_recompute


def _extract_rope_theta(config: Any, orig_attn: nn.Module) -> float:
    """Resolve RoPE base frequency across transformers v4 & v5 (Qwen2, Llama, Gemma2)."""
    if hasattr(orig_attn, "rope_theta") and getattr(orig_attn, "rope_theta") is not None:
        return float(getattr(orig_attn, "rope_theta"))
    if config is not None:
        if getattr(config, "rope_theta", None) is not None:
            return float(config.rope_theta)
        rp = getattr(config, "rope_parameters", None)
        if isinstance(rp, dict) and "rope_theta" in rp:
            return float(rp["rope_theta"])
        rs = getattr(config, "rope_scaling", None)
        if isinstance(rs, dict) and "rope_theta" in rs:
            return float(rs["rope_theta"])
    return 10000.0


def _extract_hf_attn_geometry(orig_attn: nn.Module, config: Any = None) -> Dict[str, Any]:
    """Inspect any HuggingFace Qwen2 / Llama / Gemma2 self_attn module cleanly."""
    cfg = config if config is not None else getattr(orig_attn, "config", None)
    q_proj = orig_attn.q_proj
    k_proj = orig_attn.k_proj
    v_proj = orig_attn.v_proj
    o_proj = orig_attn.o_proj

    hidden_size = int(q_proj.in_features)
    q_out = int(q_proj.out_features)
    k_out = int(k_proj.out_features)

    head_dim = getattr(orig_attn, "head_dim", None)
    if head_dim is None and cfg is not None:
        head_dim = getattr(cfg, "head_dim", None)
    if head_dim is None:
        n_heads_cfg = getattr(orig_attn, "num_heads", None) or (
            getattr(cfg, "num_attention_heads", None) if cfg is not None else None
        )
        if n_heads_cfg is None:
            raise ValueError("Cannot infer head_dim; orig_attn must expose head_dim or config.num_attention_heads.")
        head_dim = q_out // int(n_heads_cfg)
    head_dim = int(head_dim)
    if head_dim % 4 != 0:
        raise ValueError(f"Spin(4) requires head_dim % 4 == 0, got head_dim={head_dim}.")

    n_heads = q_out // head_dim
    n_kv_heads = k_out // head_dim
    if n_heads * head_dim != q_out or n_kv_heads * head_dim != k_out:
        raise ValueError(
            f"Incompatible Q/K projection dimensions: q_out={q_out}, k_out={k_out}, head_dim={head_dim}."
        )

    # Attention scale: Google Gemma2 uses query_pre_attn_scalar ** -0.5 instead of head_dim ** -0.5!
    attn_scale = getattr(orig_attn, "scaling", None)
    if attn_scale is None:
        qpas = getattr(cfg, "query_pre_attn_scalar", None) if cfg is not None else None
        attn_scale = (float(qpas) ** -0.5) if qpas is not None else (float(head_dim) ** -0.5)
    attn_scale = float(attn_scale)

    # Google Gemma2 tanh attention logit soft-capping (None on Qwen2/Llama)
    softcap = getattr(orig_attn, "attn_logit_softcapping", None)
    if softcap is None and cfg is not None:
        softcap = getattr(cfg, "attn_logit_softcapping", None)
    softcap = float(softcap) if softcap is not None else None

    # Google Gemma2 alternating sliding-window layers (even layers sliding, odd layers full)
    sliding_window = getattr(orig_attn, "sliding_window", None)
    is_sliding = getattr(orig_attn, "is_sliding", None)
    layer_type = getattr(orig_attn, "layer_type", None)
    if sliding_window is None and cfg is not None:
        cfg_sw = getattr(cfg, "sliding_window", None)
        if is_sliding is True or layer_type == "sliding_attention":
            sliding_window = cfg_sw
        elif is_sliding is None and layer_type is None and cfg_sw is not None:
            # Gemma2 fallback: even layer indices use sliding window when layer_types not explicitly set
            layer_idx = getattr(orig_attn, "layer_idx", None)
            if layer_idx is not None and getattr(cfg, "model_type", "") == "gemma2" and (int(layer_idx) % 2 == 0):
                sliding_window = cfg_sw
    if is_sliding is False or layer_type == "full_attention":
        sliding_window = None
    sliding_window = int(sliding_window) if sliding_window is not None else None

    rope_theta = _extract_rope_theta(cfg, orig_attn)

    return {
        "hidden_size": hidden_size,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "attn_scale": attn_scale,
        "attn_logit_softcapping": softcap,
        "sliding_window": sliding_window,
        "rope_theta": rope_theta,
        "has_qkv_bias": (q_proj.bias is not None) or (k_proj.bias is not None) or (v_proj.bias is not None),
        "has_o_bias": o_proj.bias is not None,
    }


def _exact_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_scale: float,
    attn_logit_softcapping: Optional[float] = None,
    sliding_window: Optional[int] = None,
) -> torch.Tensor:
    """Exact causal GQA/MHA attention supporting both standard SDPA and Google Gemma2
    (`query_pre_attn_scalar`, `attn_logit_softcapping`, and `sliding_window`).
    """
    B, H, T, D_h = q.shape
    default_scale = float(D_h) ** -0.5
    use_fast_sdpa = (
        attn_logit_softcapping is None
        and (sliding_window is None or T <= sliding_window)
        and abs(attn_scale - default_scale) < 1e-12
    )
    if use_fast_sdpa:
        return _sdpa_with_gqa(q, k, v, is_causal=True)

    # Exact GQA attention with custom scale, Gemma2 soft-capping, and/or sliding window
    if q.shape[1] != k.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

    scores = torch.matmul(q, k.transpose(-1, -2)) * float(attn_scale)
    if attn_logit_softcapping is not None and attn_logit_softcapping > 0.0:
        scores = torch.tanh(scores / float(attn_logit_softcapping)) * float(attn_logit_softcapping)

    # Exact causal + optional sliding-window mask
    q_idx = torch.arange(T, device=q.device)[:, None]
    k_idx = torch.arange(T, device=q.device)[None, :]
    mask = k_idx > q_idx
    if sliding_window is not None:
        mask = mask | ((q_idx - k_idx) >= int(sliding_window))
    scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))

    # Softmax in float32 (or float64 when testing FP64 parity) matching HF eager Gemma2
    soft_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    probs = F.softmax(scores, dim=-1, dtype=soft_dtype).to(dtype=v.dtype)
    return torch.matmul(probs, v)


def _check_hf_mask_and_cache(hidden_states: torch.Tensor, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
    """Reject non-causal / padded masks and populated HF DynamicCache explicitly (zero silent fallback)."""
    attn_mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
    past_kv = kwargs.get("past_key_value", kwargs.get("past_key_values", None))
    if attn_mask is not None:
        is_trivial_causal = False
        if hidden_states.shape[0] == 1 and attn_mask.ndim == 4 and attn_mask.shape[-1] == attn_mask.shape[-2]:
            # Allow standard HF causal 4D lower-triangular (or sliding-band) additive mask
            diag = torch.diagonal(attn_mask[0, 0], dim1=-2, dim2=-1)
            if float(diag.abs().max().item()) < 1e-6:
                is_trivial_causal = True
        if not is_trivial_causal:
            raise NotImplementedError(
                "Spin4HFAdapter only supports unpadded causal single-sequence masks in HF drop-in mode."
            )
    if past_kv is not None:
        cached_len = past_kv.get_seq_length() if hasattr(past_kv, "get_seq_length") else 1
        if int(cached_len) > 0:
            raise NotImplementedError(
                "Spin4HFAdapter does not accept populated HF DynamicCache; use Spin4KVCache directly."
            )


def _apply_spin4_stage2_gqa(
    q_s4: torch.Tensor,
    k_s4: torch.Tensor,
    gen_s4: torch.Tensor,
    *,
    transport_mode: str,
    map_type: str,
    recompute_backward: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Stage-2 pure zero-carrier Spin(4) transport to low-frequency structural blocks.

    Args:
        q_s4: (B, H_kv, G, N_s4, T, 4)
        k_s4: (B, H_kv, N_s4, T, 4)
        gen_s4: (B, H_kv, N_s4, T, 6) — either incremental `delta_u` (Option A group scan) or
                direct bounded controller angle `theta_t` (Option B direct smooth rotor).
    """
    orig_dtype = q_s4.dtype
    lie_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    g_lie = gen_s4.to(dtype=lie_dtype)

    if transport_mode == "direct_rotor":
        # Option B: Direct smooth rotor V_t = q(theta_t) — ZERO cumulative product, ZERO O(sqrt(T)) Levy-area drift!
        u_l, u_r = g_lie[..., :3], g_lie[..., 3:]
        if map_type == "exp":
            q_l = exp_unit_quaternion(u_l)
            q_r = exp_unit_quaternion(u_r)
        else:
            q_l = cayley_unit_quaternion(u_l)
            q_r = cayley_unit_quaternion(u_r)
        k_rot = spin4_apply(q_l, q_r, k_s4.to(dtype=lie_dtype)).to(dtype=orig_dtype)
        q_rot = spin4_apply(q_l.unsqueeze(2), q_r.unsqueeze(2), q_s4.to(dtype=lie_dtype)).to(dtype=orig_dtype)
        return q_rot, k_rot

    if transport_mode != "group_scan":
        raise ValueError(f"Unsupported transport_mode={transport_mode!r}; use 'group_scan' or 'direct_rotor'.")

    # Option A: Associative non-commutative group prefix scan V_t = prod_{s<=t} q(delta_u_s)
    if recompute_backward and map_type in ("cayley", "exp"):
        return fused_spin4_transport_gqa_recompute(g_lie, q_s4, k_s4, map_type=map_type)

    u_l, u_r = g_lie[..., :3], g_lie[..., 3:]
    if map_type == "exp":
        q_l = exp_unit_quaternion(u_l)
        q_r = exp_unit_quaternion(u_r)
    else:
        q_l = cayley_unit_quaternion(u_l)
        q_r = cayley_unit_quaternion(u_r)
    U_l = quat_parallel_prefix(q_l)
    U_r = quat_parallel_prefix(q_r)
    k_rot = spin4_apply(U_l, U_r, k_s4.to(dtype=lie_dtype)).to(dtype=orig_dtype)
    q_rot = spin4_apply(U_l.unsqueeze(2), U_r.unsqueeze(2), q_s4.to(dtype=lie_dtype)).to(dtype=orig_dtype)
    return q_rot, k_rot


class Spin4HFAdapter(nn.Module):
    """Universal drop-in HuggingFace attention adapter for Qwen2, Llama & Google Gemma2.

    Preserves exact step-0 equivalence (`< 1e-12` FP64) to the original pretrained attention layer
    (including Gemma2 `head_dim != hidden_size/n_heads`, `query_pre_attn_scalar`, `attn_logit_softcapping`,
    and alternating `sliding_window` layers) while exposing only lightweight bivector + Hurwitz/Schur
    control parameters for training.
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        *,
        config: Any = None,
        dynamics_mode: str = "lqr_obltr",
        transport_mode: str = "group_scan",
        map_type: str = "cayley",
        spin4_block_fraction: float = 0.5,
        bivector_rank: int = 16,
        max_bivector_delta: float = 1.5,
        multiscale_delay: bool = True,
        max_delay_scale: float = 40.0,
        recompute_backward: bool = True,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        if dynamics_mode not in ("lqr_obltr", "pid", "static"):
            raise ValueError(f"Unsupported dynamics_mode={dynamics_mode!r}")
        if transport_mode not in ("group_scan", "direct_rotor"):
            raise ValueError(f"Unsupported transport_mode={transport_mode!r}")
        if map_type not in ("cayley", "exp"):
            raise ValueError(f"Unsupported map_type={map_type!r}")

        geom = _extract_hf_attn_geometry(orig_attn, config=config)
        self.hidden_size: int = geom["hidden_size"]
        self.n_heads: int = geom["n_heads"]
        self.n_kv_heads: int = geom["n_kv_heads"]
        self.head_dim: int = geom["head_dim"]
        self.kv_group_size: int = self.n_heads // self.n_kv_heads
        self.attn_scale: float = geom["attn_scale"]
        self.attn_logit_softcapping: Optional[float] = geom["attn_logit_softcapping"]
        self.sliding_window: Optional[int] = geom["sliding_window"]
        self.rope_theta: float = geom["rope_theta"]
        self.dynamics_mode = dynamics_mode
        self.transport_mode = transport_mode
        self.map_type = map_type
        self.max_bivector_delta = float(max_bivector_delta)
        self.recompute_backward = bool(recompute_backward)

        self.n_blocks = self.head_dim // 4
        self.n_spin4_blocks = max(1, min(self.n_blocks, int(round(self.n_blocks * float(spin4_block_fraction)))))
        self.n_rope_blocks = self.n_blocks - self.n_spin4_blocks

        dtype = orig_attn.q_proj.weight.dtype
        device = orig_attn.q_proj.weight.device

        wq_p, wk_p, bq_p, bk_p = convert_split_half_rope_qk_to_interleaved(
            orig_attn.q_proj.weight.detach(),
            orig_attn.k_proj.weight.detach(),
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            b_q=orig_attn.q_proj.bias.detach() if orig_attn.q_proj.bias is not None else None,
            b_k=orig_attn.k_proj.bias.detach() if orig_attn.k_proj.bias is not None else None,
        )
        qkv_w = torch.cat((wq_p, wk_p, orig_attn.v_proj.weight.detach()), dim=0)
        qkv_b: Optional[torch.Tensor] = None
        if geom["has_qkv_bias"]:
            zero_q = torch.zeros(wq_p.shape[0], dtype=dtype, device=device)
            zero_k = torch.zeros(wk_p.shape[0], dtype=dtype, device=device)
            zero_v = torch.zeros(orig_attn.v_proj.weight.shape[0], dtype=dtype, device=device)
            qkv_b = torch.cat(
                (
                    bq_p if bq_p is not None else zero_q,
                    bk_p if bk_p is not None else zero_k,
                    orig_attn.v_proj.bias.detach() if orig_attn.v_proj.bias is not None else zero_v,
                ),
                dim=0,
            )

        self.qkv = nn.Linear(self.hidden_size, qkv_w.shape[0], bias=(qkv_b is not None), dtype=dtype, device=device)
        self.out_proj = nn.Linear(
            self.n_heads * self.head_dim,
            self.hidden_size,
            bias=geom["has_o_bias"],
            dtype=dtype,
            device=device,
        )
        with torch.no_grad():
            self.qkv.weight.copy_(qkv_w)
            if qkv_b is not None and self.qkv.bias is not None:
                self.qkv.bias.copy_(qkv_b)
            self.out_proj.weight.copy_(orig_attn.o_proj.weight.detach())
            if geom["has_o_bias"] and self.out_proj.bias is not None:
                self.out_proj.bias.copy_(orig_attn.o_proj.bias.detach())

        if freeze_base:
            for p in self.qkv.parameters():
                p.requires_grad_(False)
            for p in self.out_proj.parameters():
                p.requires_grad_(False)

        # Low-rank zero-initialized structural bivector command generator (exact step-0 identity!)
        self.biv_down = nn.Linear(self.hidden_size, bivector_rank, bias=False, dtype=dtype, device=device)
        self.biv_up = nn.Linear(bivector_rank, self.n_kv_heads * self.n_spin4_blocks * 6, bias=False, dtype=dtype, device=device)
        nn.init.orthogonal_(self.biv_down.weight)
        nn.init.zeros_(self.biv_up.weight)

        if dynamics_mode == "lqr_obltr":
            self.dynamics_ctrl: Optional[nn.Module] = LieAlgebraLQROBLTRController(
                self.n_kv_heads,
                multiscale_delay=multiscale_delay,
                max_delay_scale=max_delay_scale,
                dtype=dtype,
                device=device,
            )
        elif dynamics_mode == "pid":
            self.dynamics_ctrl = LieAlgebraPIDController(
                self.n_kv_heads,
                multiscale_delay=multiscale_delay,
                max_delay_scale=max_delay_scale,
                dtype=dtype,
                device=device,
            )
        else:
            self.dynamics_ctrl = None

        self.last_curv: Optional[torch.Tensor] = None

    def _compute_curvature(self, gen_s4: torch.Tensor) -> torch.Tensor:
        g = gen_s4.float()
        speed = 0.5 * g.pow(2).mean()
        if g.shape[-2] >= 3:
            accel = g[..., 2:, :] - 2.0 * g[..., 1:-1, :] + g[..., :-2, :]
            return speed + 0.5 * accel.pow(2).mean()
        return speed

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, None]:
        _check_hf_mask_and_cache(hidden_states, args, kwargs)
        B, T, _ = hidden_states.shape
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        qkv_out = self.qkv(hidden_states)
        q, k, v = torch.split(qkv_out, (q_dim, kv_dim, kv_dim), dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Stage 1: Exact analytical RoPE R_RoPE(t) on interleaved pairs (step-0 identical to split-half HF!)
        q, k = apply_rope_so2(q, k, base=self.rope_theta, past_len=0)

        # Stage 2: Closed-loop Dirac interaction-picture structural Spin(4) transport V_t
        cmd = self.max_bivector_delta * torch.tanh(self.biv_up(self.biv_down(hidden_states)))
        cmd = cmd.view(B, T, self.n_kv_heads, self.n_spin4_blocks, 6).permute(0, 2, 3, 1, 4).contiguous()
        if self.dynamics_ctrl is not None:
            delta_u, _, theta = self.dynamics_ctrl(cmd, return_theta=True)
            gen_s4 = theta if self.transport_mode == "direct_rotor" else delta_u
        else:
            gen_s4 = cmd

        q4 = q.reshape(B, self.n_kv_heads, self.kv_group_size, T, self.n_blocks, 4).permute(0, 1, 2, 4, 3, 5).contiguous()
        k4 = k.reshape(B, self.n_kv_heads, T, self.n_blocks, 4).permute(0, 1, 3, 2, 4).contiguous()
        q_rope, q_s4 = q4[:, :, :, : self.n_rope_blocks], q4[:, :, :, self.n_rope_blocks :]
        k_rope, k_s4 = k4[:, :, : self.n_rope_blocks], k4[:, :, self.n_rope_blocks :]

        q_s4_rot, k_s4_rot = _apply_spin4_stage2_gqa(
            q_s4,
            k_s4,
            gen_s4,
            transport_mode=self.transport_mode,
            map_type=self.map_type,
            recompute_backward=self.recompute_backward,
        )

        q_rot = torch.cat((q_rope, q_s4_rot), dim=3).permute(0, 1, 2, 4, 3, 5).reshape(B, self.n_heads, T, self.head_dim)
        k_rot = torch.cat((k_rope, k_s4_rot), dim=2).permute(0, 1, 3, 2, 4).reshape(B, self.n_kv_heads, T, self.head_dim)

        attn_out = _exact_causal_attention(
            q_rot,
            k_rot,
            v,
            attn_scale=self.attn_scale,
            attn_logit_softcapping=self.attn_logit_softcapping,
            sliding_window=self.sliding_window,
        )
        out = self.out_proj(attn_out.transpose(1, 2).contiguous().view(B, T, q_dim))
        self.last_curv = self._compute_curvature(gen_s4) if self.training else None
        return out, None


class Spin4HFSubdomainTreeAdapter(nn.Module):
    """Drop-in HuggingFace attention adapter hosting a strictly isolated multi-domain plant bank
    (`Spin4SubdomainTree`) over frozen Qwen2, Llama, or Google Gemma2 layers with exact `0.00%`
    catastrophic forgetting and `IDENTITY_ROPE_LEAF` zero-perturbation fallback.
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        *,
        leaf_paths: Sequence[Union[str, Sequence[str]]] = (),
        config: Any = None,
        dynamics_mode: str = "lqr_obltr",
        transport_mode: str = "group_scan",
        map_type: str = "cayley",
        spin4_block_fraction: float = 0.5,
        bivector_rank: int = 16,
        max_bivector_delta: float = 1.5,
        multiscale_delay: bool = True,
        max_delay_scale: float = 40.0,
        recompute_backward: bool = True,
    ) -> None:
        super().__init__()
        geom = _extract_hf_attn_geometry(orig_attn, config=config)
        self.hidden_size: int = geom["hidden_size"]
        self.n_heads: int = geom["n_heads"]
        self.n_kv_heads: int = geom["n_kv_heads"]
        self.head_dim: int = geom["head_dim"]
        self.kv_group_size: int = self.n_heads // self.n_kv_heads
        self.attn_scale: float = geom["attn_scale"]
        self.attn_logit_softcapping: Optional[float] = geom["attn_logit_softcapping"]
        self.sliding_window: Optional[int] = geom["sliding_window"]
        self.rope_theta: float = geom["rope_theta"]
        self.bivector_rank = int(bivector_rank)
        self.max_bivector_delta = float(max_bivector_delta)
        self.transport_mode = transport_mode
        self.map_type = map_type
        self.recompute_backward = bool(recompute_backward)

        self.n_blocks = self.head_dim // 4
        self.n_spin4_blocks = max(1, min(self.n_blocks, int(round(self.n_blocks * float(spin4_block_fraction)))))
        self.n_rope_blocks = self.n_blocks - self.n_spin4_blocks

        dtype = orig_attn.q_proj.weight.dtype
        device = orig_attn.q_proj.weight.device

        wq_p, wk_p, bq_p, bk_p = convert_split_half_rope_qk_to_interleaved(
            orig_attn.q_proj.weight.detach(),
            orig_attn.k_proj.weight.detach(),
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            b_q=orig_attn.q_proj.bias.detach() if orig_attn.q_proj.bias is not None else None,
            b_k=orig_attn.k_proj.bias.detach() if orig_attn.k_proj.bias is not None else None,
        )
        qkv_w = torch.cat((wq_p, wk_p, orig_attn.v_proj.weight.detach()), dim=0)
        qkv_b: Optional[torch.Tensor] = None
        if geom["has_qkv_bias"]:
            zero_q = torch.zeros(wq_p.shape[0], dtype=dtype, device=device)
            zero_k = torch.zeros(wk_p.shape[0], dtype=dtype, device=device)
            zero_v = torch.zeros(orig_attn.v_proj.weight.shape[0], dtype=dtype, device=device)
            qkv_b = torch.cat(
                (
                    bq_p if bq_p is not None else zero_q,
                    bk_p if bk_p is not None else zero_k,
                    orig_attn.v_proj.bias.detach() if orig_attn.v_proj.bias is not None else zero_v,
                ),
                dim=0,
            )

        self.qkv = nn.Linear(self.hidden_size, qkv_w.shape[0], bias=(qkv_b is not None), dtype=dtype, device=device)
        self.out_proj = nn.Linear(
            self.n_heads * self.head_dim,
            self.hidden_size,
            bias=geom["has_o_bias"],
            dtype=dtype,
            device=device,
        )
        with torch.no_grad():
            self.qkv.weight.copy_(qkv_w)
            if qkv_b is not None and self.qkv.bias is not None:
                self.qkv.bias.copy_(qkv_b)
            self.out_proj.weight.copy_(orig_attn.o_proj.weight.detach())
            if geom["has_o_bias"] and self.out_proj.bias is not None:
                self.out_proj.bias.copy_(orig_attn.o_proj.bias.detach())

        for p in self.qkv.parameters():
            p.requires_grad_(False)
        for p in self.out_proj.parameters():
            p.requires_grad_(False)

        self.leaves = nn.ModuleDict()
        self.active_leaf: str = IDENTITY_ROPE_LEAF
        self.last_curv: Optional[torch.Tensor] = None
        ctrl_kwargs = {"multiscale_delay": multiscale_delay, "max_delay_scale": max_delay_scale}
        for lp in leaf_paths:
            self.register_leaf(lp, dynamics_mode=dynamics_mode, controller_kwargs=ctrl_kwargs)

    def register_leaf(
        self,
        leaf_path: Union[str, Sequence[str]],
        *,
        dynamics_mode: str = "lqr_obltr",
        boundary_gate: bool = False,
        boundary_gate_bias: float = 2.0,
        controller_kwargs: Optional[Dict[str, Any]] = None,
    ) -> SubdomainLeafController:
        key = leaf_key_from_path(leaf_path)
        if key in self.leaves:
            raise ValueError(f"Leaf already registered: {leaf_path_str(leaf_path)}")
        leaf = SubdomainLeafController(
            leaf_path_str(leaf_path),
            d_model=self.hidden_size,
            n_spin4_heads=self.n_kv_heads,
            n_spin4_blocks=self.n_spin4_blocks,
            bivector_rank=self.bivector_rank,
            max_bivector_delta=self.max_bivector_delta,
            dynamics_mode=dynamics_mode,
            map_type=self.map_type,
            boundary_gate=boundary_gate,
            boundary_gate_bias=boundary_gate_bias,
            controller_kwargs=controller_kwargs,
            dtype=self.qkv.weight.dtype,
            device=self.qkv.weight.device,
        )
        self.leaves[key] = leaf
        return leaf

    def set_active_leaf(self, leaf_path: Optional[Union[str, Sequence[str]]]) -> None:
        if leaf_path is None or leaf_path == IDENTITY_ROPE_LEAF:
            self.active_leaf = IDENTITY_ROPE_LEAF
            return
        lp_str = leaf_path_str(leaf_path)
        key = leaf_key_from_path(lp_str)
        if key not in self.leaves:
            raise KeyError(f"Unknown leaf_path={lp_str!r}")
        self.active_leaf = lp_str

    def set_trainable_leaf(self, leaf_path: Union[str, Sequence[str]]) -> List[nn.Parameter]:
        lp_str = leaf_path_str(leaf_path)
        target_key = leaf_key_from_path(lp_str)
        if target_key not in self.leaves:
            raise KeyError(f"Unknown leaf_path={lp_str!r}")
        self.active_leaf = lp_str
        params: List[nn.Parameter] = []
        for k, mod in self.leaves.items():
            is_tgt = k == target_key
            for p in mod.parameters():
                p.requires_grad_(is_tgt)
                if is_tgt:
                    params.append(p)
        return params

    def audit_all_leaves(self) -> Dict[str, Dict[str, Any]]:
        return {mod.leaf_path: mod.stability_certificate() for mod in self.leaves.values()}

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, None]:
        _check_hf_mask_and_cache(hidden_states, args, kwargs)
        B, T, _ = hidden_states.shape
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        qkv_out = self.qkv(hidden_states)
        q, k, v = torch.split(qkv_out, (q_dim, kv_dim, kv_dim), dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Stage 1: Exact analytical RoPE
        q, k = apply_rope_so2(q, k, base=self.rope_theta, past_len=0)

        # Stage 2: Hard-selected single isolated leaf (or exact zero-perturbation IDENTITY_ROPE_LEAF)
        if self.active_leaf != IDENTITY_ROPE_LEAF:
            leaf: SubdomainLeafController = self.leaves[leaf_key_from_path(self.active_leaf)]  # type: ignore[assignment]
            delta_u, _, theta = leaf(hidden_states, return_theta=True)
            gen_s4 = theta if self.transport_mode == "direct_rotor" else delta_u

            q4 = q.reshape(B, self.n_kv_heads, self.kv_group_size, T, self.n_blocks, 4).permute(0, 1, 2, 4, 3, 5).contiguous()
            k4 = k.reshape(B, self.n_kv_heads, T, self.n_blocks, 4).permute(0, 1, 3, 2, 4).contiguous()
            q_rope, q_s4 = q4[:, :, :, : self.n_rope_blocks], q4[:, :, :, self.n_rope_blocks :]
            k_rope, k_s4 = k4[:, :, : self.n_rope_blocks], k4[:, :, self.n_rope_blocks :]

            q_s4_rot, k_s4_rot = _apply_spin4_stage2_gqa(
                q_s4,
                k_s4,
                gen_s4,
                transport_mode=self.transport_mode,
                map_type=self.map_type,
                recompute_backward=self.recompute_backward,
            )
            q = torch.cat((q_rope, q_s4_rot), dim=3).permute(0, 1, 2, 4, 3, 5).reshape(B, self.n_heads, T, self.head_dim)
            k = torch.cat((k_rope, k_s4_rot), dim=2).permute(0, 1, 3, 2, 4).reshape(B, self.n_kv_heads, T, self.head_dim)

            if self.training:
                g = gen_s4.float()
                speed = 0.5 * g.pow(2).mean()
                if g.shape[-2] >= 3:
                    accel = g[..., 2:, :] - 2.0 * g[..., 1:-1, :] + g[..., :-2, :]
                    self.last_curv = speed + 0.5 * accel.pow(2).mean()
                else:
                    self.last_curv = speed
            else:
                self.last_curv = None
        else:
            self.last_curv = None

        attn_out = _exact_causal_attention(
            q,
            k,
            v,
            attn_scale=self.attn_scale,
            attn_logit_softcapping=self.attn_logit_softcapping,
            sliding_window=self.sliding_window,
        )
        out = self.out_proj(attn_out.transpose(1, 2).contiguous().view(B, T, q_dim))
        return out, None


def _resolve_hf_layers(model: nn.Module) -> nn.ModuleList:
    """Locate decoder layer list across HuggingFace CausalLM and bare backbone models."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers  # type: ignore[return-value]
    if hasattr(model, "layers"):
        return model.layers  # type: ignore[return-value]
    raise ValueError("Unsupported HuggingFace model layout: expected `model.model.layers` or `model.layers`.")


def _default_sparse_layers(n_layers: int) -> List[int]:
    """Select 1-in-4 sparse layers (always including the final layer)."""
    layers = [i for i in range(n_layers) if (i + 1) % 4 == 0]
    if not layers:
        layers = [n_layers - 1]
    elif layers[-1] != n_layers - 1:
        layers.append(n_layers - 1)
    return layers


@dataclass
class Spin4HFHandle:
    """Controller handle returned by `attach_spin4_adapter`."""

    model: nn.Module
    layer_indices: List[int]
    adapters: List[Spin4HFAdapter]

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for ad in self.adapters for p in ad.parameters() if p.requires_grad]

    def param_groups(self, *, lr: float = 1.5e-3, weight_decay: float = 0.01) -> List[Dict[str, Any]]:
        return build_zero_wd_param_groups(self.model, lr=lr, weight_decay=weight_decay)

    def collect_curvature_loss(self) -> torch.Tensor:
        curvs = [ad.last_curv for ad in self.adapters if ad.last_curv is not None]
        if not curvs:
            p = next(self.model.parameters())
            return p.new_tensor(0.0, dtype=torch.float32)
        return sum(curvs) / float(len(curvs))


@dataclass
class Spin4HFTreeHandle:
    """Controller handle returned by `attach_spin4_subdomain_tree`."""

    model: nn.Module
    layer_indices: List[int]
    adapters: List[Spin4HFSubdomainTreeAdapter]
    router: OrthogonalTreeRouter

    def register_leaf(
        self,
        leaf_path: Union[str, Sequence[str]],
        *,
        dynamics_mode: str = "lqr_obltr",
        boundary_gate: bool = False,
        boundary_gate_bias: float = 2.0,
        controller_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        for ad in self.adapters:
            ad.register_leaf(
                leaf_path,
                dynamics_mode=dynamics_mode,
                boundary_gate=boundary_gate,
                boundary_gate_bias=boundary_gate_bias,
                controller_kwargs=controller_kwargs,
            )

    def set_active_leaf(self, leaf_path: Optional[Union[str, Sequence[str]]]) -> None:
        for ad in self.adapters:
            ad.set_active_leaf(leaf_path)

    def set_trainable_leaf(self, leaf_path: Union[str, Sequence[str]]) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for ad in self.adapters:
            params.extend(ad.set_trainable_leaf(leaf_path))
        return params

    def route_and_activate(self, prefix_hidden: torch.Tensor) -> RoutingDecision:
        """Route a causal prefix activation tensor `(T_p, D)` or `(1, T_p, D)` and hard-lock the leaf."""
        dec = self.router.route_single(prefix_hidden)
        self.set_active_leaf(dec.leaf_path)
        return dec

    def audit_all_leaves(self) -> Dict[int, Dict[str, Dict[str, Any]]]:
        return {li: ad.audit_all_leaves() for li, ad in zip(self.layer_indices, self.adapters)}

    def collect_curvature_loss(self) -> torch.Tensor:
        curvs = [ad.last_curv for ad in self.adapters if ad.last_curv is not None]
        if not curvs:
            p = next(self.model.parameters())
            return p.new_tensor(0.0, dtype=torch.float32)
        return sum(curvs) / float(len(curvs))


def attach_spin4_adapter(
    model: nn.Module,
    *,
    layers: Optional[Sequence[int]] = None,
    dynamics_mode: str = "lqr_obltr",
    transport_mode: str = "group_scan",
    map_type: str = "cayley",
    spin4_block_fraction: float = 0.5,
    bivector_rank: int = 16,
    max_bivector_delta: float = 1.5,
    multiscale_delay: bool = True,
    max_delay_scale: float = 40.0,
    recompute_backward: bool = True,
    freeze_base: bool = True,
) -> Spin4HFHandle:
    """Attach zero-spike Spin(4) closed-loop adapters to any HuggingFace Qwen2, Llama, or Gemma2 model."""
    dec_layers = _resolve_hf_layers(model)
    n_layers = len(dec_layers)
    layer_indices = list(layers) if layers is not None else _default_sparse_layers(n_layers)
    cfg = getattr(model, "config", None)

    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    adapters: List[Spin4HFAdapter] = []
    for li in layer_indices:
        orig_attn = dec_layers[li].self_attn
        ad = Spin4HFAdapter(
            orig_attn,
            config=cfg,
            dynamics_mode=dynamics_mode,
            transport_mode=transport_mode,
            map_type=map_type,
            spin4_block_fraction=spin4_block_fraction,
            bivector_rank=bivector_rank,
            max_bivector_delta=max_bivector_delta,
            multiscale_delay=multiscale_delay,
            max_delay_scale=max_delay_scale,
            recompute_backward=recompute_backward,
            freeze_base=freeze_base,
        )
        dec_layers[li].self_attn = ad
        adapters.append(ad)

    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    return Spin4HFHandle(model=model, layer_indices=layer_indices, adapters=adapters)


def attach_spin4_subdomain_tree(
    model: nn.Module,
    *,
    leaf_paths: Sequence[Union[str, Sequence[str]]],
    layers: Optional[Sequence[int]] = None,
    dynamics_mode: str = "lqr_obltr",
    transport_mode: str = "group_scan",
    map_type: str = "cayley",
    spin4_block_fraction: float = 0.5,
    bivector_rank: int = 16,
    max_bivector_delta: float = 1.5,
    multiscale_delay: bool = True,
    max_delay_scale: float = 40.0,
    recompute_backward: bool = True,
    router_rank: int = 16,
    root_energy_threshold: float = 0.15,
) -> Spin4HFTreeHandle:
    """Attach a strictly isolated hierarchical `Spin4SubdomainTree` bank over a frozen Qwen2, Llama, or Gemma2 model."""
    dec_layers = _resolve_hf_layers(model)
    n_layers = len(dec_layers)
    layer_indices = list(layers) if layers is not None else _default_sparse_layers(n_layers)
    cfg = getattr(model, "config", None)

    for p in model.parameters():
        p.requires_grad_(False)

    adapters: List[Spin4HFSubdomainTreeAdapter] = []
    for li in layer_indices:
        orig_attn = dec_layers[li].self_attn
        ad = Spin4HFSubdomainTreeAdapter(
            orig_attn,
            leaf_paths=leaf_paths,
            config=cfg,
            dynamics_mode=dynamics_mode,
            transport_mode=transport_mode,
            map_type=map_type,
            spin4_block_fraction=spin4_block_fraction,
            bivector_rank=bivector_rank,
            max_bivector_delta=max_bivector_delta,
            multiscale_delay=multiscale_delay,
            max_delay_scale=max_delay_scale,
            recompute_backward=recompute_backward,
        )
        dec_layers[li].self_attn = ad
        adapters.append(ad)

    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    router = OrthogonalTreeRouter(max_rank=router_rank, root_energy_threshold=root_energy_threshold)
    return Spin4HFTreeHandle(model=model, layer_indices=layer_indices, adapters=adapters, router=router)
