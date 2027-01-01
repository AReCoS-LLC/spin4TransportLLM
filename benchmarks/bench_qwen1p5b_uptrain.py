#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Option B — Qwen2.5-1.5B Production-Scale Uptraining & Long-Context Evaluation Harness
Comparing 3 Matched Arms on Identical Corpus (T = 2048 Train -> 2K / 8K / 16K Eval):

  1. `rope_yarn`: Native Qwen/Qwen2.5-1.5B RoPE (rope_theta=1e6; optional YaRN scaling at 4x/8x).
  2. `pure_fox`:  RoPE removed on all 28 layers + per-head FP32 scalar forgetting gate
                  (weight=0, bias=-6.0) via pure-Triton `fused_forget_flash_attention`.
  3. `fox_spin4`: RoPE removed on all 28 layers + exact GQA (H_kv=2 shared across G=6 Q heads)
                  surjective `Exp-Spin(4)` transport (`biv_up=0` step-0 identity, `conv1d(k=4)`,
                  `bivector_rank=64`, `boundary_gate_bias=2.0`) + identical FP32 scalar forgetting
                  gate (`weight=0, bias=-6.0`) via `fused_spin4_transport_gqa_recompute` +
                  `fused_forget_flash_attention`.

Step-0 Mathematical Identity Property:
  Because `biv_up = 0` => `U_t = I` and `forget_proj` is initialized identically (`w=0, b=-6.0`)
  in both `pure_fox` and `fox_spin4`, the two arms produce bit-identical logits at step 0
  (`< 1e-6` FP32 / `< 1e-12` FP64), isolating learned non-commutative `SO(4)` transport cleanly.

Evaluation Suite (`2K (1x)`, `8K (4x)`, `16K (8x)`):
  - Held-out Python perplexity (strictly disjoint repos/files).
  - Deterministic Multi-Key Needle-in-a-Haystack (`RULER`-style passkey retrieval, K=8 keys, n=50/len).
  - Held-out Python `4x` AST scope & `d >= 3` delimiter accuracy.

Stages:
  - `--cpu-smoke`: Tiny 2-layer mock Qwen2 (`d=128, H_q=4, H_kv=2, D_h=32`), step-0 parity + grad
                   check + 3-arm smoke train & eval (zero `transformers` required locally).
  - `--stage canary`: 20M tokens/arm on Colab A100/L4 (`T=2048`, BF16, gradient checkpointing).
  - `--stage full`:   100M tokens/arm on Colab A100 (`T=2048`, BF16, gradient checkpointing).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from baselines_frontier import apply_yarn_ntk_rope
from bench_v090_code_structure_hybrid import (
    extract_delimiter_dedent_probes,
    extract_scope_resolution_probes,
)
from spin4_transport import (
    apply_rope_so2,
    compute_forget_cumsum,
    fused_forget_flash_attention,
    fused_spin4_transport_gqa_recompute,
    get_last_dispatch_backend,
    get_last_forget_attn_backend,
)
from spin4_transport.hf_adapter import _extract_hf_attn_geometry, _extract_rope_theta
from sys_metrics import collect_environment_disclosure


# ---------------------------------------------------------------------------
# 1. Drop-In Qwen2.5 Attention Modules (Zero Weight Copy, Preserves QKV Biases)
# ---------------------------------------------------------------------------


def _causal_depthwise_conv1d(x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
    k = conv.kernel_size[0]
    xt = x.transpose(1, 2)
    padded = F.pad(xt, (k - 1, 0))
    return conv(padded).transpose(1, 2)


class Qwen2FoXAttention(nn.Module):
    """Drop-in Qwen2 self_attn replacement: removes RoPE, adds FP32 scalar forgetting gate (`pure_fox`)."""

    def __init__(
        self,
        orig_attn: nn.Module,
        config: Any = None,
        *,
        forget_gate_bias: float = -6.0,
        return_3tuple: bool = False,
    ) -> None:
        super().__init__()
        geom = _extract_hf_attn_geometry(orig_attn, config=config)
        self.hidden_size = int(geom["hidden_size"])
        self.n_heads = int(geom["n_heads"])
        self.n_kv_heads = int(geom["n_kv_heads"])
        self.head_dim = int(geom["head_dim"])
        self.return_3tuple = bool(return_3tuple)

        # Keep pretrained projections (including Qwen2 q/k/v biases!) directly — zero weight copy
        self.q_proj = orig_attn.q_proj
        self.k_proj = orig_attn.k_proj
        self.v_proj = orig_attn.v_proj
        self.o_proj = orig_attn.o_proj

        dev = self.q_proj.weight.device
        fg_dt = torch.float64 if self.q_proj.weight.dtype == torch.float64 else torch.float32
        self.forget_proj = nn.Linear(self.hidden_size, self.n_heads, bias=True, dtype=fg_dt, device=dev)
        nn.init.zeros_(self.forget_proj.weight)
        nn.init.constant_(self.forget_proj.bias, float(forget_gate_bias))

    def forward(
        self,
        hidden_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ):
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        _, A_fg = compute_forget_cumsum(hidden_states, self.forget_proj)
        out = fused_forget_flash_attention(q, k, v, A_fg, causal=True)
        y = self.o_proj(out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))
        if self.return_3tuple:
            return y, None, kwargs.get("past_key_value", None)
        return y, None


class Qwen2FoXSpin4Attention(nn.Module):
    """Drop-in Qwen2 self_attn replacement: removes RoPE, adds exact GQA Exp-Spin(4) + FP32 forgetting gate.

    Exact GQA transport: generates `H_kv` cumulative `Spin(4)` frames `(U_L, U_R)` per token and
    applies the exact same orthogonal frame `U_{h_kv, t}` across all `G = H_q // H_kv` query heads
    in group `h_kv` and its paired key head `h_kv`, preserving `q_t^T (U_t^T U_s) k_s` and keeping
    KV cache at `H_kv` heads.

    Step-0 Identity Init: `biv_up = 0` => `gen_t = 0` => `U_t = I`, so step-0 outputs are
    mathematically identical to `Qwen2FoXAttention` (`pure_fox`).
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        config: Any = None,
        *,
        bivector_rank: int = 64,
        boundary_gate_bias: float = 2.0,
        gen_conv_kernel_size: int = 4,
        max_bivector_delta: float = math.pi,
        forget_gate_bias: float = -6.0,
        return_3tuple: bool = False,
    ) -> None:
        super().__init__()
        geom = _extract_hf_attn_geometry(orig_attn, config=config)
        self.hidden_size = int(geom["hidden_size"])
        self.n_heads = int(geom["n_heads"])
        self.n_kv_heads = int(geom["n_kv_heads"])
        self.head_dim = int(geom["head_dim"])
        self.G = self.n_heads // self.n_kv_heads
        self.n_blocks = self.head_dim // 4
        self.bivector_rank = int(bivector_rank)
        self.max_bivector_delta = float(max_bivector_delta)
        self.gen_conv_kernel_size = int(gen_conv_kernel_size)
        self.return_3tuple = bool(return_3tuple)

        # Keep pretrained projections (including Qwen2 q/k/v biases!) directly — zero weight copy
        self.q_proj = orig_attn.q_proj
        self.k_proj = orig_attn.k_proj
        self.v_proj = orig_attn.v_proj
        self.o_proj = orig_attn.o_proj

        dev = self.q_proj.weight.device
        ctrl_dt = torch.float64 if self.q_proj.weight.dtype == torch.float64 else torch.float32

        if self.gen_conv_kernel_size > 1:
            self.gen_conv: Optional[nn.Conv1d] = nn.Conv1d(
                self.hidden_size,
                self.hidden_size,
                kernel_size=self.gen_conv_kernel_size,
                groups=self.hidden_size,
                padding=0,
                bias=False,
                dtype=ctrl_dt,
                device=dev,
            )
            with torch.no_grad():
                nn.init.zeros_(self.gen_conv.weight)
                self.gen_conv.weight[:, 0, -1] = 1.0
        else:
            self.gen_conv = None

        n_gen = self.n_kv_heads * self.n_blocks * 6
        self.biv_down = nn.Linear(self.hidden_size, self.bivector_rank, bias=False, dtype=ctrl_dt, device=dev)
        self.biv_up = nn.Linear(self.bivector_rank, n_gen, bias=False, dtype=ctrl_dt, device=dev)
        nn.init.orthogonal_(self.biv_down.weight)
        nn.init.zeros_(self.biv_up.weight)

        self.gate_proj = nn.Linear(self.hidden_size, self.n_kv_heads, bias=True, dtype=ctrl_dt, device=dev)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -float(boundary_gate_bias))

        self.forget_proj = nn.Linear(self.hidden_size, self.n_heads, bias=True, dtype=ctrl_dt, device=dev)
        nn.init.zeros_(self.forget_proj.weight)
        nn.init.constant_(self.forget_proj.bias, float(forget_gate_bias))

    def _compute_gqa_generators(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, T, _ = hidden_states.shape
        with torch.amp.autocast(device_type=hidden_states.device.type, enabled=False):
            ctrl_dt = self.biv_down.weight.dtype
            xf = hidden_states.to(dtype=ctrl_dt)
            if self.gen_conv is not None:
                xf = _causal_depthwise_conv1d(xf, self.gen_conv)
            raw = self.biv_up(self.biv_down(xf)).reshape(B, T, self.n_kv_heads, self.n_blocks, 6)
            delta = self.max_bivector_delta * torch.tanh(raw)
            gate = torch.sigmoid(self.gate_proj(xf))  # (B, T, H_kv)
            delta = delta * gate[:, :, :, None, None]
            return delta.permute(0, 2, 3, 1, 4).contiguous()  # (B, H_kv, n_blocks, T, 6)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ):
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        gen = self._compute_gqa_generators(hidden_states)
        k4 = k.reshape(B, self.n_kv_heads, T, self.n_blocks, 4).permute(0, 1, 3, 2, 4)
        q4_g = q.reshape(B, self.n_kv_heads, self.G, T, self.n_blocks, 4).permute(0, 1, 2, 4, 3, 5)
        q_rot4_g, k_rot4 = fused_spin4_transport_gqa_recompute(gen, q4_g, k4, map_type="exp")
        q_rot = q_rot4_g.permute(0, 1, 2, 4, 3, 5).reshape(B, self.n_heads, T, self.head_dim)
        k_rot = k_rot4.permute(0, 1, 3, 2, 4).reshape(B, self.n_kv_heads, T, self.head_dim)

        _, A_fg = compute_forget_cumsum(hidden_states, self.forget_proj)
        out = fused_forget_flash_attention(q_rot, k_rot, v, A_fg, causal=True)
        y = self.o_proj(out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))
        if self.return_3tuple:
            return y, None, kwargs.get("past_key_value", None)
        return y, None


def _detect_needs_3tuple(model: nn.Module) -> bool:
    """Detect older transformers <= 4.47 where Qwen2DecoderLayer unpacks 3 values from self_attn."""
    try:
        import transformers

        parts = [int(x) for x in transformers.__version__.split(".")[:2]]
        return (parts[0], parts[1]) < (4, 48)
    except Exception:
        return False


def patch_qwen2_model_for_arm(
    model: nn.Module,
    arm: str,
    *,
    bivector_rank: int = 64,
    boundary_gate_bias: float = 2.0,
    gen_conv_kernel_size: int = 4,
    forget_gate_bias: float = -6.0,
) -> Dict[str, Any]:
    """Patch a Qwen2ForCausalLM (real HF or mock) in-place for `rope_yarn`, `pure_fox`, or `fox_spin4`."""
    if arm not in ("rope_yarn", "pure_fox", "fox_spin4"):
        raise ValueError(f"Unsupported arm={arm!r}; expected 'rope_yarn', 'pure_fox', or 'fox_spin4'.")
    layers = model.model.layers
    cfg = getattr(model, "config", None)
    needs_3tuple = _detect_needs_3tuple(model) and not getattr(model, "_is_mock_qwen2", False)

    n_patched = 0
    if arm != "rope_yarn":
        for layer in layers:
            orig_attn = layer.self_attn
            if arm == "pure_fox":
                layer.self_attn = Qwen2FoXAttention(
                    orig_attn,
                    config=cfg,
                    forget_gate_bias=forget_gate_bias,
                    return_3tuple=needs_3tuple,
                )
            elif arm == "fox_spin4":
                layer.self_attn = Qwen2FoXSpin4Attention(
                    orig_attn,
                    config=cfg,
                    bivector_rank=bivector_rank,
                    boundary_gate_bias=boundary_gate_bias,
                    gen_conv_kernel_size=gen_conv_kernel_size,
                    forget_gate_bias=forget_gate_bias,
                    return_3tuple=needs_3tuple,
                )
            n_patched += 1

    total_params = sum(p.numel() for p in model.parameters())
    new_params = sum(
        p.numel()
        for n, p in model.named_parameters()
        if any(k in n for k in ("forget_proj", "biv_down", "biv_up", "self_attn.gate_proj", "gen_conv"))
    )
    rope_mode = (
        "native_qwen25_rope_theta_1e6"
        if arm == "rope_yarn"
        else ("nope_forget_zero_rope" if arm == "pure_fox" else "exp_spin4_forget_zero_rope")
    )
    return {
        "arm": arm,
        "rope_mode": rope_mode,
        "n_layers": len(layers),
        "n_patched_layers": n_patched,
        "total_params": int(total_params),
        "added_transport_params": int(new_params),
        "rope_theta": _extract_rope_theta(cfg, layers[0].self_attn),
    }


def build_uptrain_param_groups(
    model: nn.Module,
    *,
    lr_backbone: float,
    transport_lr_mult: float = 3.0,
    weight_decay: float = 0.01,
) -> List[Dict[str, Any]]:
    """Build strict zero-WD param groups: zero WD on transport/forget/norm/bias; symmetric LR mult on new modules."""
    transport_tokens = ("forget_proj", "biv_down", "biv_up", "self_attn.gate_proj", "gen_conv")
    no_decay_tokens = ("norm", "layernorm", "ln", "bias", "embed_tokens", "lm_head")

    bb_decay: List[nn.Parameter] = []
    bb_nodecay: List[nn.Parameter] = []
    tr_nodecay: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if any(tok in lname for tok in transport_tokens):
            tr_nodecay.append(param)
        elif param.ndim <= 1 or any(tok in lname for tok in no_decay_tokens):
            bb_nodecay.append(param)
        else:
            bb_decay.append(param)

    groups: List[Dict[str, Any]] = []
    if bb_decay:
        groups.append({"name": "backbone_decay", "params": bb_decay, "lr": lr_backbone, "weight_decay": weight_decay})
    if bb_nodecay:
        groups.append({"name": "backbone_nodecay", "params": bb_nodecay, "lr": lr_backbone, "weight_decay": 0.0})
    if tr_nodecay:
        groups.append(
            {
                "name": "transport_forget_nodecay",
                "params": tr_nodecay,
                "lr": lr_backbone * float(transport_lr_mult),
                "weight_decay": 0.0,
            }
        )
    return groups


# ---------------------------------------------------------------------------
# 2. Zero-Dependency Mock Qwen2ForCausalLM (Matches Exact HF Qwen2 Contract)
# ---------------------------------------------------------------------------


@dataclass
class MockQwen2Config:
    vocab_size: int = 512
    hidden_size: int = 128
    intermediate_size: int = 256
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6


class _MockRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.float()
        return (w * torch.rsqrt(w.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class _MockQwen2Attention(nn.Module):
    def __init__(self, cfg: MockQwen2Config) -> None:
        super().__init__()
        self.config = cfg
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.num_heads = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_key_value_heads
        self.rope_theta = cfg.rope_theta
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(cfg.num_attention_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.yarn_train_max_len: Optional[int] = None

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any):
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        if self.yarn_train_max_len is not None and T > self.yarn_train_max_len:
            q, k = apply_yarn_ntk_rope(q, k, train_max_len=self.yarn_train_max_len, base=self.rope_theta)
        else:
            q, k = apply_rope_so2(q, k, base=self.rope_theta)
        G = self.num_heads // self.num_key_value_heads
        if G > 1:
            k = k.repeat_interleave(G, dim=1)
            v = v.repeat_interleave(G, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = self.o_proj(out.transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim))
        return y, None


class _MockQwen2MLP(nn.Module):
    def __init__(self, cfg: MockQwen2Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockQwen2DecoderLayer(nn.Module):
    def __init__(self, cfg: MockQwen2Config) -> None:
        super().__init__()
        self.input_layernorm = _MockRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = _MockQwen2Attention(cfg)
        self.post_attention_layernorm = _MockRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = _MockQwen2MLP(cfg)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(self.input_layernorm(hidden_states))[0]
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class _MockQwen2Backbone(nn.Module):
    def __init__(self, cfg: MockQwen2Config) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([_MockQwen2DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = _MockRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.gradient_checkpointing = False

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                h = grad_checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        return self.norm(h)


class _SimpleCausalOutput:
    def __init__(self, logits: torch.Tensor, loss: Optional[torch.Tensor] = None) -> None:
        self.logits = logits
        self.loss = loss


class MockQwen2ForCausalLM(nn.Module):
    """Lightweight mock matching Qwen/Qwen2.5-1.5B module hierarchy for fast CPU verification."""

    _is_mock_qwen2 = True

    def __init__(self, cfg: MockQwen2Config) -> None:
        super().__init__()
        self.config = cfg
        self.model = _MockQwen2Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight  # tied like Qwen2.5-1.5B

    def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
        self.model.gradient_checkpointing = True

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, **kwargs: Any) -> _SimpleCausalOutput:
        h = self.model(input_ids)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return _SimpleCausalOutput(logits=logits, loss=loss)


# ---------------------------------------------------------------------------
# 3. Deterministic Multi-Key Needle-in-a-Haystack (RULER-Style, Zero Judge)
# ---------------------------------------------------------------------------


def build_multikey_niah_sample(
    rng: random.Random,
    *,
    num_keys: int = 8,
    approx_chars: int = 6000,
    filler_lines: Optional[Sequence[str]] = None,
) -> Tuple[str, str]:
    """Build a deterministic multi-key Python variable-retrieval sample (`RULER`-style NIAH).

    Embeds `num_keys` distinct `key_i = "XXXXXX"` assignments across depths 10%..90% inside
    realistic Python filler code, then prompts for one randomly chosen target key.
    Returns `(prompt_text, target_6digit_code)`.
    """
    default_filler = [
        "def _process_step(records, scale=1.0):",
        "    total = 0.0",
        "    for idx, val in enumerate(records):",
        "        if val > 0.0:",
        "            total += (val * scale) / (idx + 1.0)",
        "    return total",
        "",
        "class FrameAccumulator:",
        "    def __init__(self, width=64):",
        "        self.width = width",
        "        self.state = [0.0] * width",
        "    def update(self, delta):",
        "        for i in range(min(self.width, len(delta))):",
        "            self.state[i] += delta[i]",
        "",
    ]
    pool = list(filler_lines) if filler_lines else default_filler

    keys = [f"secret_var_{i:02d}_{rng.randint(100, 999)}" for i in range(num_keys)]
    vals = [f"{rng.randint(100000, 999999)}" for _ in range(num_keys)]
    target_idx = rng.randrange(num_keys)

    lines: List[str] = ["# Multi-key configuration audit script\n"]
    cur_chars = len(lines[0])
    while cur_chars < approx_chars:
        line = pool[rng.randrange(len(pool))] + "\n"
        lines.append(line)
        cur_chars += len(line)

    n_lines = max(len(lines), num_keys + 4)
    for k_i in range(num_keys):
        frac = 0.10 + 0.80 * (k_i / max(num_keys - 1, 1))
        pos = min(max(1, int(frac * n_lines)), len(lines))
        lines.insert(pos, f'{keys[k_i]} = "{vals[k_i]}"\n')

    prompt = "".join(lines) + f'\n# Retrieval query:\nassert {keys[target_idx]} == "'
    return prompt, vals[target_idx]


def _forward_backbone_hidden(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Run Qwen2 backbone (real HF or mock) without materializing full (B, T, V) logits."""
    out = model.model(input_ids)
    if torch.is_tensor(out):
        return out
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    return out[0]


def _chunked_causal_lm_loss_backward(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    grad_accum_steps: int,
    amp_dtype: Optional[torch.dtype],
    use_amp: bool,
    lm_head_chunk: int = 512,
) -> float:
    """Exact chain-rule chunked lm_head cross-entropy backward (saves ~2.7 GiB on Qwen2.5 152K vocab).

    Mathematically identical to `(model(ids, labels=ids).loss / grad_accum_steps).backward()`
    to FP64 machine precision (< 1e-12), including tied `embed_tokens`/`lm_head` weights.
    Returns the unscaled micro-batch mean CE loss divided by `grad_accum_steps`.
    """
    B, T = input_ids.shape
    pred_len = T - 1
    total_pred_tokens = B * pred_len
    denom = float(total_pred_tokens * grad_accum_steps)

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        h = _forward_backbone_hidden(model, input_ids)  # (B, T, D)

    h_leaf = h.detach().requires_grad_(True)
    ce_sum = 0.0
    for s in range(0, pred_len, lm_head_chunk):
        e = min(pred_len, s + lm_head_chunk)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits_c = model.lm_head(h_leaf[:, s:e, :])
        logits_ce = logits_c if logits_c.dtype == torch.float64 else logits_c.float()
        loss_sum_c = F.cross_entropy(
            logits_ce.reshape(-1, logits_ce.size(-1)),
            input_ids[:, s + 1 : e + 1].reshape(-1),
            reduction="sum",
        )
        ce_sum += float(loss_sum_c.item())
        (loss_sum_c / denom).backward()

    h.backward(h_leaf.grad)
    return ce_sum / denom


@torch.no_grad()
def evaluate_multikey_niah(
    model: nn.Module,
    tokenizer: Any,
    *,
    seq_len: int,
    n_samples: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    seed: int = 2026,
    filler_lines: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate exact-match Multi-Key NIAH retrieval at `seq_len` (projects lm_head ONLY on target positions)."""
    model.eval()
    rng = random.Random(seed + seq_len)
    approx_chars = max(256, int(seq_len * 3.6))
    exact_hits = 0
    digit_hits = 0
    digit_total = 0
    use_amp = bool(device.type == "cuda" and amp_dtype is not None)

    for _ in range(n_samples):
        prompt, target = build_multikey_niah_sample(
            rng, num_keys=8, approx_chars=approx_chars, filler_lines=filler_lines
        )
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        t_ids = tokenizer.encode(target, add_special_tokens=False)
        if not t_ids:
            continue
        # Keep exact suffix ending at prompt so context fits cleanly at `seq_len`
        max_p = max(16, seq_len - len(t_ids))
        if len(p_ids) > max_p:
            p_ids = p_ids[-max_p:]
        full_ids = p_ids + t_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        start = len(p_ids) - 1
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            h = _forward_backbone_hidden(model, inp)
            # Project lm_head ONLY on the ~6 target positions (zero 16K x 151,936 logit allocation!)
            target_logits = model.lm_head(h[:, start : start + len(t_ids), :])
        preds = target_logits[0].argmax(dim=-1).tolist()
        matches = [int(a == b) for a, b in zip(preds, t_ids)]
        digit_hits += sum(matches)
        digit_total += len(matches)
        if all(matches):
            exact_hits += 1

    return {
        "seq_len": int(seq_len),
        "n_samples": int(n_samples),
        "exact_match_pct": round(100.0 * exact_hits / max(n_samples, 1), 2),
        "token_acc_pct": round(100.0 * digit_hits / max(digit_total, 1), 2),
    }


@torch.no_grad()
def evaluate_token_ppl(
    model: nn.Module,
    val_tokens: np.ndarray,
    *,
    seq_len: int,
    max_chunks: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    lm_head_chunk: int = 2048,
) -> Dict[str, Any]:
    """Compute held-out perplexity on disjoint chunks of length `seq_len` with chunked lm_head (<1.5 GB at 16K)."""
    model.eval()
    use_amp = bool(device.type == "cuda" and amp_dtype is not None)
    n_avail = len(val_tokens) // seq_len
    n_chunks = min(max_chunks, n_avail)
    if n_chunks <= 0:
        return {"seq_len": int(seq_len), "n_chunks": 0, "ppl": float("nan"), "ce_nats": float("nan")}

    ce_sum = 0.0
    tok_count = 0
    for i in range(n_chunks):
        chunk = val_tokens[i * seq_len : (i + 1) * seq_len]
        ids = torch.tensor(chunk, dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            h = _forward_backbone_hidden(model, ids)  # (1, T, D)
        pred_len = seq_len - 1
        for s in range(0, pred_len, lm_head_chunk):
            e = min(pred_len, s + lm_head_chunk)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits_c = model.lm_head(h[:, s:e, :])
            logits_ce = logits_c if logits_c.dtype == torch.float64 else logits_c.float()
            loss = F.cross_entropy(
                logits_ce.reshape(-1, logits_ce.size(-1)),
                ids[:, s + 1 : e + 1].reshape(-1),
                reduction="sum",
            )
            ce_sum += float(loss.item())
        tok_count += pred_len
    mean_ce = ce_sum / max(tok_count, 1)
    return {
        "seq_len": int(seq_len),
        "n_chunks": int(n_chunks),
        "ce_nats": round(mean_ce, 6),
        "ppl": round(math.exp(min(mean_ce, 20.0)), 4),
    }


def _tokenize_with_spans(tokenizer: Any, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Return `(token_ids, char_spans)` for both HuggingFace fast tokenizers and `_ByteToyTokenizer`."""
    if hasattr(tokenizer, "encode_with_spans"):
        return tokenizer.encode_with_spans(text)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return list(enc["input_ids"]), [(int(a), int(b)) for a, b in enc["offset_mapping"]]


@torch.no_grad()
def evaluate_python_ast_scope_and_depth(
    model: nn.Module,
    tokenizer: Any,
    code_files: Sequence[str],
    *,
    seq_len: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    min_scope_distance: int = 32,
    lm_head_chunk: int = 2048,
) -> Dict[str, Any]:
    """Evaluate exact held-out Python `d >= 3` delimiter/dedent and AST scope accuracy (chunked lm_head)."""
    model.eval()
    use_amp = bool(device.type == "cuda" and amp_dtype is not None)
    d3_hits = d3_tot = 0
    sc_hits = sc_tot = 0
    files_used = 0

    for code in code_files:
        ids, spans = _tokenize_with_spans(tokenizer, code)
        if len(ids) < 16:
            continue
        ids = ids[:seq_len]
        spans = spans[:seq_len]
        d_probes = [p for p in extract_delimiter_dedent_probes(code, spans) if p["depth"] >= 3 and 0 < p["token_idx"] < len(ids)]
        s_probes = [p for p in extract_scope_resolution_probes(code, spans, min_distance_tokens=min_scope_distance) if 0 < p["token_idx"] < len(ids)]
        if not d_probes and not s_probes:
            continue
        files_used += 1
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            h = _forward_backbone_hidden(model, inp)
        # Project lm_head ONLY at the unique probe prediction positions (in chunks <= lm_head_chunk)
        probe_pos = sorted({int(p["token_idx"]) - 1 for p in d_probes} | {int(p["token_idx"]) - 1 for p in s_probes})
        pred_map: Dict[int, int] = {}
        for s in range(0, len(probe_pos), lm_head_chunk):
            sub_pos = probe_pos[s : s + lm_head_chunk]
            pos_t = torch.tensor(sub_pos, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits_p = model.lm_head(h[:, pos_t, :])[0]
            top_ids = logits_p.argmax(dim=-1).tolist()
            for pi, tid in zip(sub_pos, top_ids):
                pred_map[pi] = int(tid)
        for p in d_probes:
            ti = int(p["token_idx"])
            d3_tot += 1
            if pred_map[ti - 1] == ids[ti]:
                d3_hits += 1
        for p in s_probes:
            ti = int(p["token_idx"])
            sc_tot += 1
            if pred_map[ti - 1] == ids[ti]:
                sc_hits += 1

    return {
        "seq_len": int(seq_len),
        "files_used": int(files_used),
        "delim_d3_acc_pct": round(100.0 * d3_hits / max(d3_tot, 1), 2) if d3_tot > 0 else float("nan"),
        "delim_d3_total": int(d3_tot),
        "scope_acc_pct": round(100.0 * sc_hits / max(sc_tot, 1), 2) if sc_tot > 0 else float("nan"),
        "scope_total": int(sc_tot),
    }


# ---------------------------------------------------------------------------
# 4. Core Uptraining Loop (Cosine LR, BF16, Grad Checkpoint, AdamW/8-bit)
# ---------------------------------------------------------------------------


@dataclass
class UptrainConfig:
    model_id: str = "Qwen/Qwen2.5-1.5B"
    arm: str = "fox_spin4"
    stage: str = "canary"
    train_tokens: int = 20_000_000
    seq_len: int = 2048
    micro_batch_size: int = 1
    grad_accum_steps: int = 32
    lr_backbone: float = 2.0e-5
    transport_lr_mult: float = 3.0
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    bivector_rank: int = 64
    boundary_gate_bias: float = 2.0
    gen_conv_kernel_size: int = 4
    forget_gate_bias: float = -6.0
    optim: str = "adamw8bit"
    seed: int = 101


def _build_optimizer(param_groups: List[Dict[str, Any]], optim_name: str, device: torch.device):
    if optim_name == "adamw8bit" and device.type == "cuda":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.95)), "adamw8bit"
        except Exception:
            pass
    use_fused = device.type == "cuda"
    try:
        return torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=use_fused), ("adamw_fused" if use_fused else "adamw")
    except TypeError:
        return torch.optim.AdamW(param_groups, betas=(0.9, 0.95)), "adamw"


def run_uptrain_arm(
    model: nn.Module,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    tokenizer: Any,
    cfg: UptrainConfig,
    *,
    device: torch.device,
    eval_lengths: Sequence[int] = (2048, 8192, 16384),
    niah_samples: int = 50,
    ppl_chunks: int = 16,
    eval_code_files: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run one complete uptraining arm (`rope_yarn`, `pure_fox`, or `fox_spin4`) + multi-length eval."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    amp_dtype = (torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None)
    use_amp = bool(device.type == "cuda" and amp_dtype is not None)

    patch_info = patch_qwen2_model_for_arm(
        model,
        cfg.arm,
        bivector_rank=cfg.bivector_rank,
        boundary_gate_bias=cfg.boundary_gate_bias,
        gen_conv_kernel_size=cfg.gen_conv_kernel_size,
        forget_gate_bias=cfg.forget_gate_bias,
    )
    model.to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    param_groups = build_uptrain_param_groups(
        model,
        lr_backbone=cfg.lr_backbone,
        transport_lr_mult=cfg.transport_lr_mult,
        weight_decay=cfg.weight_decay,
    )
    opt, actual_optim = _build_optimizer(param_groups, cfg.optim, device)

    tokens_per_step = cfg.micro_batch_size * cfg.grad_accum_steps * cfg.seq_len
    total_steps = max(1, cfg.train_tokens // tokens_per_step)
    warmup_steps = max(1, int(round(total_steps * cfg.warmup_frac)))

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    n_train = len(train_tokens)
    ptr = 0
    losses: List[float] = []
    t0 = time.perf_counter()

    for step in range(total_steps):
        if step < warmup_steps:
            scale = float(step + 1) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            base = cfg.lr_backbone * (cfg.transport_lr_mult if g.get("name") == "transport_forget_nodecay" else 1.0)
            g["lr"] = base * scale

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            need = cfg.micro_batch_size * cfg.seq_len
            if ptr + need >= n_train:
                ptr = 0
            batch_np = train_tokens[ptr : ptr + need].reshape(cfg.micro_batch_size, cfg.seq_len)
            ptr += need
            ids = torch.tensor(batch_np, dtype=torch.long, device=device)
            step_loss += _chunked_causal_lm_loss_backward(
                model,
                ids,
                grad_accum_steps=cfg.grad_accum_steps,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
                lm_head_chunk=512,
            )

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(step_loss)
        log_every = 100 if total_steps >= 500 else 25
        if step == 0 or (step + 1) == 25 or (step + 1) % log_every == 0 or (step + 1) == total_steps:
            elapsed = max(time.perf_counter() - t0, 1e-9)
            done_toks = (step + 1) * tokens_per_step
            tok_s = done_toks / elapsed
            rem_s = max(0.0, (total_steps - (step + 1)) * (elapsed / float(step + 1)))
            print(
                f"[{cfg.arm}] step {step + 1}/{total_steps} | loss={step_loss:.4f} | "
                f"{tok_s:.0f} tok/s | elapsed={elapsed/60.0:.1f}m | eta={rem_s/60.0:.1f}m",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = max(time.perf_counter() - t0, 1e-9)
    trained_tokens = total_steps * tokens_per_step
    peak_mib = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2) if device.type == "cuda" else 0.0

    # B1: Free optimizer states and gradients before 8K/16K evaluation to maximize VRAM headroom
    opt.zero_grad(set_to_none=True)
    del opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    eval_ppl = {}
    eval_niah = {}
    eval_ast = {}
    for elen in eval_lengths:
        eval_ppl[str(elen)] = evaluate_token_ppl(
            model, val_tokens, seq_len=int(elen), max_chunks=ppl_chunks, device=device, amp_dtype=amp_dtype
        )
        eval_niah[str(elen)] = evaluate_multikey_niah(
            model, tokenizer, seq_len=int(elen), n_samples=niah_samples, device=device, amp_dtype=amp_dtype, seed=cfg.seed
        )
        if eval_code_files:
            eval_ast[str(elen)] = evaluate_python_ast_scope_and_depth(
                model, tokenizer, eval_code_files, seq_len=int(elen), device=device, amp_dtype=amp_dtype,
                min_scope_distance=min(32, max(8, int(elen) // 4)),
            )

    return {
        "config": asdict(cfg),
        "patch_info": patch_info,
        "optimizer_used": actual_optim,
        "train": {
            "total_steps": int(total_steps),
            "trained_tokens": int(trained_tokens),
            "wall_s": round(wall_s, 2),
            "train_tok_per_s": round(trained_tokens / wall_s, 1),
            "peak_vram_mib": round(peak_mib, 1),
            "initial_loss": round(losses[0], 4),
            "final_loss": round(losses[-1], 4),
            "spin4_backend": get_last_dispatch_backend(),
            "forget_backend": get_last_forget_attn_backend(),
        },
        "eval_ppl": eval_ppl,
        "eval_multikey_niah": eval_niah,
        "eval_python_ast": eval_ast,
    }


# ---------------------------------------------------------------------------
# 5. Built-in CPU Smoke Test (Step-0 Identity + Grads + 3-Arm Canary & Eval)
# ---------------------------------------------------------------------------


class _ByteToyTokenizer:
    """Minimal byte-level tokenizer for zero-dependency CPU smoke testing."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [b % self.vocab_size for b in text.encode("utf-8")]

    def encode_with_spans(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        ids = [ord(ch) % self.vocab_size for ch in text]
        spans = [(i, i + 1) for i in range(len(text))]
        return ids, spans


def run_cpu_smoke() -> Dict[str, Any]:
    """Verify: (a) step-0 identity fox_spin4 == pure_fox < 1e-5, (b) non-zero grads into
    biv_up/forget_proj/backbone q/k/v, and (c) full 3-arm canary train + eval loop on CPU.
    """
    torch.manual_seed(2026)
    dev = torch.device("cpu")
    mcfg = MockQwen2Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base_model = MockQwen2ForCausalLM(mcfg)
    tok = _ByteToyTokenizer(vocab_size=mcfg.vocab_size)

    # (a) Exact step-0 identity check: fox_spin4 == pure_fox within < 1e-5
    m_fox = copy.deepcopy(base_model)
    m_s4 = copy.deepcopy(base_model)
    patch_qwen2_model_for_arm(m_fox, "pure_fox", forget_gate_bias=-6.0)
    patch_qwen2_model_for_arm(m_s4, "fox_spin4", bivector_rank=16, forget_gate_bias=-6.0)
    probe_ids = torch.randint(0, mcfg.vocab_size, (2, 32), dtype=torch.long)
    with torch.no_grad():
        y_fox = m_fox(probe_ids).logits
        y_s4 = m_s4(probe_ids).logits
    step0_max_diff = float((y_fox - y_s4).abs().max().item())
    assert step0_max_diff < 1e-5, f"Step-0 identity failed: max_diff={step0_max_diff}"

    # (b) Clean non-zero gradients into biv_up, forget_proj, and backbone q/k/v
    out_g = m_s4(probe_ids, labels=probe_ids)
    out_g.loss.backward()
    layer0 = m_s4.model.layers[0].self_attn
    grad_norms = {
        "biv_up": float(layer0.biv_up.weight.grad.norm().item()),
        "forget_proj_w": float(layer0.forget_proj.weight.grad.norm().item()),
        "forget_proj_b": float(layer0.forget_proj.bias.grad.norm().item()),
        "q_proj": float(layer0.q_proj.weight.grad.norm().item()),
        "k_proj": float(layer0.k_proj.weight.grad.norm().item()),
        "v_proj": float(layer0.v_proj.weight.grad.norm().item()),
    }
    for k, gn in grad_norms.items():
        assert gn > 0.0 and math.isfinite(gn), f"Zero or non-finite grad for {k}: {gn}"

    # (c) Full 3-arm canary train + eval loop
    rng = np.random.default_rng(101)
    tr_toks = rng.integers(0, mcfg.vocab_size, size=4096, dtype=np.int64)
    va_toks = rng.integers(0, mcfg.vocab_size, size=2048, dtype=np.int64)

    smoke_py = (
        "def outer(outer_val):\n"
        "    if outer_val > 0:\n"
        "        for i in range(3):\n"
        "            def inner(x):\n"
        "                return (outer_val + x + i)\n"
        "            res = inner(i)\n"
        "    return outer_val\n"
    )
    arm_reports = {}
    for arm in ("rope_yarn", "pure_fox", "fox_spin4"):
        m = copy.deepcopy(base_model)
        ucfg = UptrainConfig(
            model_id="mock-qwen2-128d",
            arm=arm,
            stage="cpu_smoke",
            train_tokens=256,
            seq_len=32,
            micro_batch_size=2,
            grad_accum_steps=2,
            lr_backbone=5e-4,
            bivector_rank=16,
            optim="adamw",
            seed=101,
        )
        arm_reports[arm] = run_uptrain_arm(
            m, tr_toks, va_toks, tok, ucfg,
            device=dev, eval_lengths=(32, 64), niah_samples=2, ppl_chunks=2,
            eval_code_files=[smoke_py],
        )

    return {
        "status": "CPU_SMOKE_PASS",
        "step0_fox_vs_foxspin4_max_abs_diff": step0_max_diff,
        "step1_grad_norms": grad_norms,
        "arms": arm_reports,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Option B: Qwen2.5-1.5B Uptraining (RoPE+YaRN vs Pure FoX vs FoX-Spin(4))")
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--stage", type=str, default="", choices=["", "canary", "full"])
    ap.add_argument("--arm", type=str, default="fox_spin4", choices=["rope_yarn", "pure_fox", "fox_spin4"])
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--train-shard", type=str, default="")
    ap.add_argument("--val-shard", type=str, default="")
    ap.add_argument("--val-code-jsonl", type=str, default="")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch-size", type=int, default=1)
    ap.add_argument("--grad-accum-steps", type=int, default=32)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--transport-lr-mult", type=float, default=3.0)
    ap.add_argument("--optim", type=str, default="adamw8bit", choices=["adamw", "adamw8bit"])
    ap.add_argument("--eval-lengths", type=str, default="2048,8192,16384")
    ap.add_argument("--niah-samples", type=int, default=50)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.cpu_smoke:
        res = run_cpu_smoke()
        print(json.dumps(res, indent=2))
        return 0

    if args.stage in ("canary", "full"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        env_info = collect_environment_disclosure(repo_root=ROOT, require_clean_git=True)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_tok_budget = 20_000_000 if args.stage == "canary" else 100_000_000
        if not args.train_shard or not args.val_shard:
            raise SystemExit("--train-shard and --val-shard (.npy uint32/int64 token arrays) are required.")
        tr_toks = np.load(args.train_shard, mmap_mode="r")
        va_toks = np.load(args.val_shard, mmap_mode="r")

        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        # B2: Strictly load FP32 master weights (~6.16 GB) so lr=2e-5 updates never underflow BF16 ULP;
        # BF16 Tensor Core matmuls & Triton kernels execute cleanly under torch.amp.autocast("cuda", bfloat16).
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=torch.float32,
        )
        ucfg = UptrainConfig(
            model_id=args.model_id,
            arm=args.arm,
            stage=args.stage,
            train_tokens=train_tok_budget,
            seq_len=args.seq_len,
            micro_batch_size=args.micro_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            lr_backbone=args.lr_backbone,
            transport_lr_mult=args.transport_lr_mult,
            optim=args.optim,
            seed=args.seed,
        )
        eval_code_files: Optional[List[str]] = None
        if args.val_code_jsonl and Path(args.val_code_jsonl).exists():
            eval_code_files = [
                json.loads(ln)["code"]
                for ln in Path(args.val_code_jsonl).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
        elens = [int(x) for x in args.eval_lengths.split(",") if x.strip()]
        res = run_uptrain_arm(
            model, tr_toks, va_toks, tokenizer, ucfg,
            device=dev, eval_lengths=elens, niah_samples=args.niah_samples,
            eval_code_files=eval_code_files,
        )
        payload = {"environment": env_info, "result": res}
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
