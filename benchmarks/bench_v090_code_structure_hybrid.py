#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.9.0 Phase A — Hybrid Exp-Spin(4) + RoPE Heads on Real Python Code.

Pre-registered in docs/PREREGISTRATION.md (Part 4, Section 7) BEFORE any confirmatory run:
  - Dataset: codeparrot/codeparrot-clean filtered strictly to permissive SPDX licenses
    {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc"}, globally SHA-256
    deduplicated, and split strictly by repository (90% train / 5% val / 5% test).
  - Confirmatory models (~29.94M params, parameter-matched within < 0.02%, baseline >= hybrid):
      1. rope_only            (6L, d=384, H=6, d_ff=1536 -> 29,937,024 params)
      2. hybrid_exp_spin4     (6L, d=384, H=6, n_spin4_heads=2, d_ff=1524 -> 29,936,952 params)
      3. path_noconv          (6L, d=384, H=6, use_short_conv=False, d_ff=1342 -> 29,940,504 params)
    Optional exploratory (excluded from m=2 family; NO LQR-OBLTR):
      4. hybrid_exp_spin4_ema (6L, d=384, H=6, n_spin4_heads=2, dynamics_mode="exp_decay",
                               d_ff=1524 -> 29,937,048 params)
  - Primary safety (no-harm): held-out test PPL at T_train=512; one-sided paired t non-inferiority
    test for delta_CE = CE(hybrid) - CE(rope) < ln(1.01) at alpha = 0.05.
  - Primary structure metric: real-code closing-delimiter & dedent next-token accuracy at
    4x training length (T=2048, positions t in [512, 2048), nesting depth d >= 3).
  - Secondary metrics: per-depth curves (1x/2x/4x), AST long-range scope-resolution probe,
    throughput (tok/s) & peak VRAM vs RoPE.
  - Confirmatory family: m = 2 (hybrid vs rope, hybrid vs path), n = 8 seeds (101..108),
    paired Student-t + exact 2^8 = 256 sign-flip permutation, Holm-Bonferroni adjusted.

Use `--smoke` for a fast local CPU verification smoke test (no GPU or network required).
Confirmatory `--phase-a` GPU runs require explicit owner approval before execution.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import re
import sys
import time
import tokenize
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    Spin4TransformerBlock,
    apply_rope_so2,
    build_zero_wd_param_groups,
)
from stats_ci import paired_seed_test, seed_summary_with_ci
from sys_metrics import collect_environment_disclosure

PERMISSIVE_SPDX_LICENSES = frozenset({"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc"})
PHASE_A_SEEDS: Tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107, 108)
PHASE_A_LR_GRID: Tuple[float, ...] = (3e-4, 6e-4, 1e-3, 1.5e-3, 2.5e-3, 4e-3)
NO_HARM_PPL_RATIO: float = 1.01
NO_HARM_CE_MARGIN: float = math.log(NO_HARM_PPL_RATIO)


# =============================================================================
# 1. Exact Compact-WY Block Householder PaTH Attention (Yang et al., NeurIPS 2025)
# =============================================================================
def _compact_wy_factor(
    w_chunk: torch.Tensor,
    beta_chunk: torch.Tensor,
) -> torch.Tensor:
    """Compute exact lower-triangular T_c for Q_c = prod_{r=C-1..0} (I - b_r w_r w_r^T) = I - W^T T_c W.

    Using the unit-lower-triangular identity:
        L = I + diag(beta) * strict_tril(W W^T),   det(L) === 1 (unconditionally invertible)
        T_c = L^{-1} diag(beta)
    so that for any row-vector matrix K (..., N, dh):
        K Q_c^T = K - (K W^T) T_c^T W.

    Args:
        w_chunk: Unit-normalized Householder vectors (..., C, dh).
        beta_chunk: Reflection strengths in (0, 2), shape (..., C, 1).
    Returns:
        T_c: Exact lower-triangular WY factor (..., C, C).
    """
    C = w_chunk.shape[-2]
    gram = torch.matmul(w_chunk, w_chunk.transpose(-1, -2))  # (..., C, C)
    strict_lower = torch.tril(gram, diagonal=-1)
    eye = torch.eye(C, dtype=w_chunk.dtype, device=w_chunk.device)
    L = eye + beta_chunk * strict_lower
    rhs = torch.diag_embed(beta_chunk.squeeze(-1))
    return torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)


def path_attention_compact_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact causal PaTH attention using chunked Compact-WY Householder products.

    Mathematically identical (< 1e-13 FP64) to `path_attention_exact` while avoiding
    O(T^3) eager key-history concatenation copies: past keys are updated once per chunk
    via a single batched BLAS matmul K_past <- K_past - (K_past W^T) T_c^T W, and within
    each chunk of size C, exact intra-chunk transport uses the prefix sub-blocks.

    Executes Householder normalization, triangular solves, and key transport in FP32
    (preserving FP64 when inputs are FP64) because `torch.linalg.solve_triangular` does
    not support BF16/FP16 and low-precision Householder products drift over many chunks.
    """
    orig_dtype = q.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        q_w = q.to(dtype=work_dtype)
        k_w = k.to(dtype=work_dtype)
        v_w = v.to(dtype=work_dtype)
        w_w = w.to(dtype=work_dtype)
        beta_w = beta.to(dtype=work_dtype)

        B, H, T, dh = q_w.shape
        scale = 1.0 / math.sqrt(float(dh))
        w_hat = F.normalize(w_w, p=2, dim=-1, eps=1e-12)
        C_max = max(1, int(chunk_size))

        k_past = k_w.new_empty((B, H, 0, dh))
        outs: List[torch.Tensor] = []

        for start in range(0, T, C_max):
            end = min(T, start + C_max)
            C = end - start
            q_c = q_w[:, :, start:end, :]      # (B, H, C, dh)
            k_c = k_w[:, :, start:end, :]      # (B, H, C, dh)
            w_c = w_hat[:, :, start:end, :]    # (B, H, C, dh)
            b_c = beta_w[:, :, start:end, :]   # (B, H, C, 1)

            T_c = _compact_wy_factor(w_c, b_c)  # (B, H, C, C) lower-triangular

            if start > 0:
                wq = torch.matmul(w_c, q_c.transpose(-1, -2))  # (B, H, C, C)
                wq_upper = torch.triu(wq, diagonal=0)
                coeff = torch.matmul(T_c.transpose(-1, -2), wq_upper)
                q_past_eff = q_c - torch.matmul(coeff.transpose(-1, -2), w_c)
                scores_past = torch.matmul(q_past_eff, k_past.transpose(-1, -2)) * scale
            else:
                scores_past = None

            k_local = k_c[:, :, 0:1, :]
            intra_rows: List[torch.Tensor] = []
            s0 = (k_local * q_c[:, :, 0:1, :]).sum(dim=-1) * scale
            if C > 1:
                s0 = F.pad(s0, (0, C - 1), value=float("-inf"))
            intra_rows.append(s0)
            for r in range(1, C):
                w_r = w_c[:, :, r : r + 1, :]
                b_r = b_c[:, :, r : r + 1, :]
                proj = (k_local * w_r).sum(dim=-1, keepdim=True)
                k_local = k_local - (b_r * proj) * w_r
                k_local = torch.cat((k_local, k_c[:, :, r : r + 1, :]), dim=2)
                sr = (k_local * q_c[:, :, r : r + 1, :]).sum(dim=-1) * scale
                if r + 1 < C:
                    sr = F.pad(sr, (0, C - 1 - r), value=float("-inf"))
                intra_rows.append(sr)
            scores_intra = torch.stack(intra_rows, dim=2)

            scores = scores_intra if scores_past is None else torch.cat((scores_past, scores_intra), dim=-1)
            attn = F.softmax(scores, dim=-1)
            v_vis = v_w[:, :, :end, :]
            outs.append(torch.matmul(attn, v_vis))

            if start > 0:
                kw = torch.matmul(k_past, w_c.transpose(-1, -2))
                k_past_rot = k_past - torch.matmul(torch.matmul(kw, T_c.transpose(-1, -2)), w_c)
                k_past = torch.cat((k_past_rot, k_local), dim=2)
            else:
                k_past = k_local

        return torch.cat(outs, dim=2).to(dtype=orig_dtype)


# =============================================================================
# 2. Phase A Models (~29.94M params at full scale, configurable for smoke test)
# =============================================================================
class RoPECodeBlock(nn.Module):
    """Pre-Norm causal RoPE Transformer block matching Spin4TransformerBlock exactly."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, rope_base: float = 10000.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_base = float(rope_base)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = apply_rope_so2(q, k, base=self.rope_base)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = self.out_proj(y.transpose(1, 2).reshape(B, T, D))
        x = x + y
        return x + self.ff(self.ln2(x))


class PaTHCodeBlock(nn.Module):
    """Pre-Norm causal PaTH (no conv) Transformer block using exact Compact-WY transport."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, chunk_size: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = int(chunk_size)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, -2.0)  # near identity at step 0
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        w = self.w_proj(h).reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        beta = 2.0 * torch.sigmoid(self.beta_proj(h)).transpose(1, 2).unsqueeze(-1)
        y = path_attention_compact_wy(q, k, v, w, beta, chunk_size=self.chunk_size)
        y = self.out_proj(y.transpose(1, 2).reshape(B, T, D))
        x = x + y
        return x + self.ff(self.ln2(x))


class FLAPaTHCodeBlock(nn.Module):
    """Pre-Norm causal PaTH (no conv) Transformer block using official FLA Triton PaTHAttention.

    Zero silent fallback: raises RuntimeError if `flash-linear-attention` is not installed.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, layer_idx: int = 0) -> None:
        super().__init__()
        try:
            from fla.layers.path_attn import PaTHAttention  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                f"path_backend='fla' requires official flash-linear-attention installed; zero silent fallback ({exc})"
            ) from exc
        head_dim = d_model // n_heads
        if head_dim not in (16, 32, 64, 128):
            raise ValueError(f"FLA PaTHAttention requires head_dim in {{16,32,64,128}}, got {head_dim}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = PaTHAttention(
            hidden_size=d_model,
            num_heads=n_heads,
            num_kv_heads=n_heads,
            use_forget_gate=False,
            use_qk_norm=False,
            layer_idx=layer_idx,
            use_low_rank_w=False,
            use_w_shortconv=False,
        )
        nn.init.constant_(self.attn.bt_proj.bias, -2.0)  # match PaTHCodeBlock near-identity init
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        out = self.attn(h, attention_mask=None, use_cache=False)
        y = out[0] if isinstance(out, tuple) else out
        x = x + y.to(dtype=x.dtype)
        return x + self.ff(self.ln2(x))


@dataclass(frozen=True)
class CodeLMConfig:
    variant: str
    vocab_size: int = 50257
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1536
    n_spin4_heads: int = 2
    bivector_rank: int = 16
    rope_base: float = 10000.0
    path_chunk_size: int = 64
    path_backend: str = "compact_wy"  # "compact_wy" or "fla" (official FLA after Step A validation)


def phase_a_locked_configs(path_backend: str = "compact_wy") -> Dict[str, CodeLMConfig]:
    """Return the locked Part 4 (~29.94M parameter) model configurations."""
    return {
        "rope_only": CodeLMConfig("rope_only", d_ff=1536),
        "hybrid_exp_spin4": CodeLMConfig("hybrid_exp_spin4", d_ff=1524, n_spin4_heads=2),
        "path_noconv": CodeLMConfig("path_noconv", d_ff=1342, path_backend=path_backend),
        "hybrid_exp_spin4_ema": CodeLMConfig("hybrid_exp_spin4_ema", d_ff=1524, n_spin4_heads=2),
    }


class CodeStructureLM(nn.Module):
    """Tied-embedding causal language model supporting RoPE, Hybrid Exp-Spin(4), PaTH, and Exploratory EMA."""

    def __init__(self, cfg: CodeLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        blocks: List[nn.Module] = []
        for idx in range(cfg.n_layers):
            if cfg.variant == "rope_only":
                blocks.append(RoPECodeBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, rope_base=cfg.rope_base))
            elif cfg.variant == "hybrid_exp_spin4":
                blocks.append(
                    Spin4TransformerBlock(
                        cfg.d_model,
                        cfg.n_heads,
                        cfg.d_ff,
                        causal=True,
                        n_spin4_heads=cfg.n_spin4_heads,
                        bivector_rank=cfg.bivector_rank,
                        rope_base=cfg.rope_base,
                        map_type="exp",
                        interaction_picture=True,
                        recompute_backward=True,
                        dynamics_mode="static",
                    )
                )
            elif cfg.variant == "hybrid_exp_spin4_ema":
                blocks.append(
                    Spin4TransformerBlock(
                        cfg.d_model,
                        cfg.n_heads,
                        cfg.d_ff,
                        causal=True,
                        n_spin4_heads=cfg.n_spin4_heads,
                        bivector_rank=cfg.bivector_rank,
                        rope_base=cfg.rope_base,
                        map_type="exp",
                        interaction_picture=True,
                        recompute_backward=True,
                        dynamics_mode="exp_decay",
                    )
                )
            elif cfg.variant == "path_noconv":
                if cfg.path_backend == "fla":
                    blocks.append(FLAPaTHCodeBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, layer_idx=idx))
                elif cfg.path_backend == "compact_wy":
                    blocks.append(
                        PaTHCodeBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, chunk_size=cfg.path_chunk_size)
                    )
                else:
                    raise ValueError(f"Unknown path_backend: {cfg.path_backend}")
            else:
                raise ValueError(f"Unknown v0.9.0 variant: {cfg.variant}")
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self._init_gpt2_weights()

    def _init_gpt2_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            for name, p in blk.named_parameters():
                # Preserve exact step-0 RoPE warm-start (W_up=0, W_down orthogonal),
                # PaTH beta_proj/bt_proj bias=-2, and LieAlgebraExpDecayFilter physics init.
                if name.endswith("biv_up.weight") or name.endswith("biv_down.weight"):
                    continue
                if "beta_proj.bias" in name or "bt_proj.bias" in name or "dynamics_ctrl." in name:
                    continue
                if p.ndim >= 2:
                    nn.init.normal_(p, mean=0.0, std=0.02)
                elif "ln" not in name and "bias" in name:
                    nn.init.zeros_(p)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return F.linear(x, self.tok_emb.weight)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def hybrid_from_rope_model(cls, rope_model: "CodeStructureLM", n_spin4_heads: int = 2) -> "CodeStructureLM":
        """Exact step-0 warm-start copy of a RoPE model into Hybrid Exp-Spin(4) (identical logits at step 0)."""
        assert rope_model.cfg.variant == "rope_only"
        hyb_cfg = CodeLMConfig(
            variant="hybrid_exp_spin4",
            vocab_size=rope_model.cfg.vocab_size,
            d_model=rope_model.cfg.d_model,
            n_layers=rope_model.cfg.n_layers,
            n_heads=rope_model.cfg.n_heads,
            d_ff=rope_model.cfg.d_ff,
            n_spin4_heads=n_spin4_heads,
            bivector_rank=rope_model.cfg.bivector_rank,
            rope_base=rope_model.cfg.rope_base,
        )
        hyb = cls(hyb_cfg).to(device=rope_model.tok_emb.weight.device, dtype=rope_model.tok_emb.weight.dtype)
        with torch.no_grad():
            hyb.tok_emb.weight.copy_(rope_model.tok_emb.weight)
            hyb.ln_f.load_state_dict(rope_model.ln_f.state_dict())
            for r_blk, h_blk in zip(rope_model.blocks, hyb.blocks):
                h_blk.ln1.load_state_dict(r_blk.ln1.state_dict())
                h_blk.attn.qkv.weight.copy_(r_blk.qkv.weight)
                h_blk.attn.out_proj.weight.copy_(r_blk.out_proj.weight)
                h_blk.attn.biv_up.weight.zero_()
                h_blk.ln2.load_state_dict(r_blk.ln2.state_dict())
                h_blk.ff.load_state_dict(r_blk.ff.state_dict())
        return hyb


# =============================================================================
# 3. Repository-Disjoint Permissive Code Splitter & Deduplicator
# =============================================================================
def assign_repo_split(repo_name: str, train_frac: float = 0.90, val_frac: float = 0.05) -> str:
    """Deterministic SHA-256 repository-level split assignment (zero cross-split repo leakage)."""
    norm = repo_name.strip().lower()
    if not norm:
        raise ValueError("Empty repo_name is not allowed")
    h = int(hashlib.sha256(f"v090_repo_split:{norm}".encode("utf-8")).hexdigest()[:8], 16) / float(1 << 32)
    if h < train_frac:
        return "train"
    if h < train_frac + val_frac:
        return "val"
    return "test"


def filter_dedupe_and_split_records(
    records: Iterable[Dict[str, Any]],
    *,
    allowed_licenses: frozenset[str] = PERMISSIVE_SPDX_LICENSES,
    min_chars: int = 200,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Filter to permissive SPDX licenses, globally SHA-256 dedupe, and split strictly by repository."""
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_hashes: set[str] = set()
    repo_sets: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    license_counts: Dict[str, int] = {}
    dropped = {"license": 0, "empty_repo": 0, "short": 0, "duplicate": 0}

    for rec in records:
        lic = str(rec.get("license") or "").strip().lower()
        if lic not in allowed_licenses:
            dropped["license"] += 1
            continue
        repo = str(rec.get("repo_name") or "").strip().lower()
        if not repo:
            dropped["empty_repo"] += 1
            continue
        content = str(rec.get("content") or "")
        if len(content.strip()) < min_chars:
            dropped["short"] += 1
            continue
        chash = hashlib.sha256(content.strip().encode("utf-8", errors="ignore")).hexdigest()
        if chash in seen_hashes:
            dropped["duplicate"] += 1
            continue
        seen_hashes.add(chash)
        sp = assign_repo_split(repo)
        splits[sp].append({"repo_name": repo, "license": lic, "sha256": chash, "content": content})
        repo_sets[sp].add(repo)
        license_counts[lic] = license_counts.get(lic, 0) + 1

    # Hard zero-leakage assertions
    assert repo_sets["train"].isdisjoint(repo_sets["val"]), "Repo leakage between train and val!"
    assert repo_sets["train"].isdisjoint(repo_sets["test"]), "Repo leakage between train and test!"
    assert repo_sets["val"].isdisjoint(repo_sets["test"]), "Repo leakage between val and test!"

    meta = {
        "allowed_licenses": sorted(allowed_licenses),
        "retained_by_license": dict(sorted(license_counts.items())),
        "retained_files_by_split": {k: len(v) for k, v in splits.items()},
        "retained_repos_by_split": {k: len(v) for k, v in repo_sets.items()},
        "dropped": dropped,
    }
    return splits, meta


# =============================================================================
# 4. Real-Python Structure Probes (Closing Delimiters/Dedents + AST Scope)
# =============================================================================
def _line_start_offsets(code_text: str) -> List[int]:
    starts = [0]
    for idx, ch in enumerate(code_text):
        if ch == "\n":
            starts.append(idx + 1)
    return starts


def _char_offset_to_token_idx(char_pos: int, tok_spans: Sequence[Tuple[int, int]]) -> Optional[int]:
    """Return index of token covering char_pos (binary search on sorted (start, end) spans)."""
    lo, hi = 0, len(tok_spans) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        s, e = tok_spans[mid]
        if s <= char_pos < e:
            return mid
        if char_pos < s:
            hi = mid - 1
        else:
            lo = mid + 1
    return None


def tokenize_with_char_spans(code_text: str, encode_fn) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Obtain token IDs and exact (char_start, char_end) spans for either HF fast tokenizers or byte/char tokenizers."""
    res = encode_fn(code_text)
    if isinstance(res, tuple) and len(res) == 2:
        return res[0], res[1]
    raise TypeError("encode_fn must return (token_ids, [(char_start, char_end), ...])")


def make_byte_tokenizer():
    """Zero-dependency UTF-8 byte tokenizer (V=256) for offline unit tests."""

    def _encode(text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        ids: List[int] = []
        spans: List[Tuple[int, int]] = []
        for idx, ch in enumerate(text):
            bs = ch.encode("utf-8")
            for b in bs:
                ids.append(int(b))
                spans.append((idx, idx + 1))
        return ids, spans

    return _encode, 256


_CODE_TOKEN_RE = re.compile(r"[ \t]*[A-Za-z_]\w*|[ \t]*\d+|\n[ \t]*|[ \t]+|[^\w\s]")


def make_regex_code_tokenizer(texts: Sequence[str], max_vocab: int = 512):
    """Zero-dependency code subword/piece tokenizer (~4-5 chars/token) for offline CPU smoke tests."""
    counts: Dict[str, int] = {}
    for txt in texts:
        for m in _CODE_TOKEN_RE.finditer(txt):
            piece = m.group(0)
            counts[piece] = counts.get(piece, 0) + 1
    top_pieces = sorted(counts.keys(), key=lambda p: (-counts[p], p))[: max_vocab - 1]
    stoi = {p: i + 1 for i, p in enumerate(top_pieces)}  # 0 = <unk>
    vocab_size = len(stoi) + 1

    def _encode(text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        ids: List[int] = []
        spans: List[Tuple[int, int]] = []
        for m in _CODE_TOKEN_RE.finditer(text):
            ids.append(stoi.get(m.group(0), 0))
            spans.append((m.start(), m.end()))
        return ids, spans

    return _encode, vocab_size


def extract_delimiter_dedent_probes(
    code_text: str,
    tok_spans: Sequence[Tuple[int, int]],
) -> List[Dict[str, Any]]:
    """Extract real Python closing-delimiter ()[]{} and DEDENT positions with exact combined nesting depth.

    Depth d = bracket_depth + indent_depth immediately BEFORE the closing token.
    Returns list of dicts: {token_idx, depth, kind} where token_idx is the target token index
    predicted from prefix tokens [0 .. token_idx - 1].
    """
    line_starts = _line_start_offsets(code_text)
    probes: List[Dict[str, Any]] = []
    bracket_depth = 0
    indent_depth = 0
    pending_dedent_depth: Optional[int] = None

    try:
        gen = tokenize.generate_tokens(io.StringIO(code_text).readline)
        for tok in gen:
            ttype, tstr, (srow, scol), _, _ = tok
            if srow < 1 or srow > len(line_starts):
                continue
            char_pos = line_starts[srow - 1] + scol
            if ttype == tokenize.INDENT:
                indent_depth += 1
                continue
            if ttype == tokenize.DEDENT:
                if indent_depth > 0:
                    pending_dedent_depth = max(pending_dedent_depth or 0, bracket_depth + indent_depth)
                    indent_depth -= 1
                continue
            if pending_dedent_depth is not None and ttype not in (
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.COMMENT,
                tokenize.ENDMARKER,
            ):
                t_idx = _char_offset_to_token_idx(char_pos, tok_spans)
                if t_idx is not None and t_idx > 0:
                    probes.append({"token_idx": t_idx, "depth": pending_dedent_depth, "kind": "dedent"})
                pending_dedent_depth = None
            if ttype == tokenize.OP and tstr in ("(", "[", "{"):
                bracket_depth += 1
            elif ttype == tokenize.OP and tstr in (")", "]", "}"):
                cur_depth = bracket_depth + indent_depth
                t_idx = _char_offset_to_token_idx(char_pos, tok_spans)
                if t_idx is not None and t_idx > 0 and cur_depth >= 1:
                    kind = {")": "close_paren", "]": "close_bracket", "}": "close_brace"}[tstr]
                    probes.append({"token_idx": t_idx, "depth": cur_depth, "kind": kind})
                bracket_depth = max(0, bracket_depth - 1)
    except (tokenize.TokenError, IndentationError):
        return []
    # Deduplicate by token_idx (GPT-2 BPE merges adjacent closers like `')]'`, and a dedented
    # line starting with `)` triggers both dedent & close_paren on the same target token).
    dedup: Dict[int, Dict[str, Any]] = {}
    for pr in probes:
        ti = pr["token_idx"]
        if ti not in dedup or pr["depth"] > dedup[ti]["depth"]:
            dedup[ti] = pr
    return [dedup[k] for k in sorted(dedup.keys())]


def extract_scope_resolution_probes(
    code_text: str,
    tok_spans: Sequence[Tuple[int, int]],
    *,
    min_distance_tokens: int = 32,
) -> List[Dict[str, Any]]:
    """Extract AST-verified enclosing-scope variable loads across >=1 inner scope at distance >= min_distance."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code_text)
    except SyntaxError:
        return []

    line_starts = _line_start_offsets(code_text)
    lines_bytes = [ln.encode("utf-8") for ln in code_text.splitlines(keepends=True)]
    probes: List[Dict[str, Any]] = []

    def _to_tok_idx(lineno: int, col_byte: int) -> Optional[int]:
        if lineno < 1 or lineno > len(line_starts):
            return None
        # Python ast.col_offset is a UTF-8 byte offset from line start; convert to Unicode char offset.
        if lineno - 1 < len(lines_bytes):
            char_col = len(lines_bytes[lineno - 1][:col_byte].decode("utf-8", errors="ignore"))
        else:
            char_col = col_byte
        return _char_offset_to_token_idx(line_starts[lineno - 1] + char_col, tok_spans)

    def _bind_args(args: ast.arguments, local_env: Dict[str, int]) -> None:
        for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
            ti = _to_tok_idx(arg.lineno, arg.col_offset)
            if ti is not None:
                local_env[arg.arg] = ti
        if args.vararg is not None:
            ti = _to_tok_idx(args.vararg.lineno, args.vararg.col_offset)
            if ti is not None:
                local_env[args.vararg.arg] = ti
        if args.kwarg is not None:
            ti = _to_tok_idx(args.kwarg.lineno, args.kwarg.col_offset)
            if ti is not None:
                local_env[args.kwarg.arg] = ti

    def _walk(node: ast.AST, env_stack: List[Dict[str, int]], scope_depth: int) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local_env: Dict[str, int] = {}
            _bind_args(node.args, local_env)
            fn_ti = _to_tok_idx(node.lineno, node.col_offset)
            if fn_ti is not None:
                env_stack[-1][node.name] = fn_ti
            env_stack.append(local_env)
            for stmt in node.body:
                _walk(stmt, env_stack, scope_depth + 1)
            env_stack.pop()
            return
        if isinstance(node, ast.Lambda):
            local_env = {}
            _bind_args(node.args, local_env)
            env_stack.append(local_env)
            _walk(node.body, env_stack, scope_depth + 1)
            env_stack.pop()
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            # Comprehension creates its own lexical scope; generators bind targets BEFORE elt/key/value.
            env_stack.append({})
            for comp in node.generators:
                _walk(comp.iter, env_stack, scope_depth + 1)
                _walk(comp.target, env_stack, scope_depth + 1)
                for cond in comp.ifs:
                    _walk(cond, env_stack, scope_depth + 1)
            if isinstance(node, ast.DictComp):
                _walk(node.key, env_stack, scope_depth + 1)
                _walk(node.value, env_stack, scope_depth + 1)
            else:
                _walk(node.elt, env_stack, scope_depth + 1)
            env_stack.pop()
            return
        if isinstance(node, ast.ClassDef):
            cl_ti = _to_tok_idx(node.lineno, node.col_offset)
            if cl_ti is not None:
                env_stack[-1][node.name] = cl_ti
            # Python LEGB rule: methods inside a class do NOT lexically close over class-body bindings.
            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _walk(stmt, env_stack, scope_depth)
                else:
                    env_stack.append({})
                    _walk(stmt, env_stack, scope_depth + 1)
                    env_stack.pop()
            return
        if isinstance(node, ast.Assign):
            # Evaluate RHS before binding LHS targets so `x = x + 1` reads outer `x` first.
            _walk(node.value, env_stack, scope_depth)
            for tgt in node.targets:
                _walk(tgt, env_stack, scope_depth)
            return
        if isinstance(node, ast.Name):
            ti = _to_tok_idx(node.lineno, node.col_offset)
            if ti is not None:
                if isinstance(node.ctx, ast.Store):
                    env_stack[-1][node.id] = ti
                elif isinstance(node.ctx, ast.Load) and scope_depth >= 1 and node.id not in env_stack[-1]:
                    # Search strictly enclosing scopes
                    for s_idx in range(len(env_stack) - 2, -1, -1):
                        if node.id in env_stack[s_idx]:
                            def_ti = env_stack[s_idx][node.id]
                            dist = ti - def_ti
                            if dist >= min_distance_tokens and ti > 0:
                                probes.append(
                                    {
                                        "token_idx": ti,
                                        "def_token_idx": def_ti,
                                        "distance_tokens": dist,
                                        "scope_depth": scope_depth,
                                        "var_name": node.id,
                                    }
                                )
                            break
            return
        for child in ast.iter_child_nodes(node):
            _walk(child, env_stack, scope_depth)

    _walk(tree, [{}], 0)
    return probes


# =============================================================================
# 5. Locked Part 4 Statistical Evaluator & Decision Table
# =============================================================================
def holm_adjust(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_i] = running_max
    return adjusted


def evaluate_phase_a_decision(
    *,
    rope_ce_seeds: Sequence[float],
    hybrid_ce_seeds: Sequence[float],
    rope_struct4x_seeds: Sequence[float],
    hybrid_struct4x_seeds: Sequence[float],
    path_struct4x_seeds: Sequence[float],
) -> Dict[str, Any]:
    """Evaluate locked Part 4 §7.5 statistics: No-Harm non-inferiority + m=2 Holm + Decision Table."""
    from scipy import stats

    n = len(rope_ce_seeds)
    assert len(hybrid_ce_seeds) == n == len(rope_struct4x_seeds) == len(hybrid_struct4x_seeds) == len(path_struct4x_seeds)
    # 1. No-harm one-sided paired t-test: H0: mean(CE_hyb - CE_rope) >= ln(1.01)
    delta_ce = np.asarray(hybrid_ce_seeds, dtype=np.float64) - np.asarray(rope_ce_seeds, dtype=np.float64)
    mean_dce = float(delta_ce.mean())
    std_dce = float(delta_ce.std(ddof=1)) if n > 1 else 0.0
    se_dce = std_dce / math.sqrt(n) if n > 1 else 0.0
    t_crit_one = float(stats.t.ppf(0.95, df=max(n - 1, 1)))
    upper95_dce = mean_dce + t_crit_one * se_dce
    if se_dce > 0:
        t_ni = (mean_dce - NO_HARM_CE_MARGIN) / se_dce
        p_ni = float(stats.t.cdf(t_ni, df=n - 1))
    else:
        t_ni = float("-inf") if mean_dce < NO_HARM_CE_MARGIN else float("inf")
        p_ni = 0.0 if mean_dce < NO_HARM_CE_MARGIN else 1.0
    no_harm_pass = bool(upper95_dce < NO_HARM_CE_MARGIN and p_ni < 0.05)

    # 2. Primary & Secondary confirmatory structure comparisons (m = 2, Holm-adjusted)
    ci_hyb = seed_summary_with_ci(list(hybrid_struct4x_seeds))
    ci_rope = seed_summary_with_ci(list(rope_struct4x_seeds))
    ci_path = seed_summary_with_ci(list(path_struct4x_seeds))

    test_vs_rope = paired_seed_test(list(hybrid_struct4x_seeds), list(rope_struct4x_seeds))
    test_vs_path = paired_seed_test(list(hybrid_struct4x_seeds), list(path_struct4x_seeds))
    p_t_holm = holm_adjust([test_vs_rope["p_paired_t"], test_vs_path["p_paired_t"]])
    p_perm_holm = holm_adjust([test_vs_rope["p_paired_perm_exact"], test_vs_path["p_paired_perm_exact"]])

    ci_non_overlap_rope = bool(ci_hyb["t_ci95_low"] > ci_rope["t_ci95_high"])
    beats_rope = bool(
        test_vs_rope["mean_diff"] > 0.0
        and p_t_holm[0] < 0.05
        and p_perm_holm[0] < 0.05
        and ci_non_overlap_rope
    )
    loses_to_path = bool(
        test_vs_path["mean_diff"] < 0.0
        and (p_t_holm[1] < 0.05 or p_perm_holm[1] < 0.05)
    )

    if beats_rope and no_harm_pass and not loses_to_path:
        decision = "GO-A"
    elif beats_rope and (loses_to_path or not no_harm_pass):
        decision = "PARTIAL"
    else:
        decision = "STOP"

    return {
        "n_seeds": n,
        "no_harm": {
            "margin_ce_nats": NO_HARM_CE_MARGIN,
            "mean_delta_ce": mean_dce,
            "upper95_delta_ce": upper95_dce,
            "t_noninferiority": t_ni,
            "p_noninferiority": p_ni,
            "passed": no_harm_pass,
        },
        "m_confirmatory": 2,
        "hybrid_vs_rope_4x": {
            **test_vs_rope,
            "p_t_holm2": p_t_holm[0],
            "p_perm_holm2": p_perm_holm[0],
            "ci_non_overlap": ci_non_overlap_rope,
            "beats_rope": beats_rope,
        },
        "hybrid_vs_path_4x": {
            **test_vs_path,
            "p_t_holm2": p_t_holm[1],
            "p_perm_holm2": p_perm_holm[1],
            "loses_to_path": loses_to_path,
        },
        "cis": {"hybrid_exp_spin4": ci_hyb, "rope_only": ci_rope, "path_noconv": ci_path},
        "decision": decision,
    }


# =============================================================================
# 6. Local CPU Smoke Test (Tiny Model on Real Repository Python Files)
# =============================================================================
def _eval_probes_on_file(
    model: CodeStructureLM,
    ids: Sequence[int],
    delim_probes: Sequence[Dict[str, Any]],
    scope_probes: Sequence[Dict[str, Any]],
    *,
    max_len: int,
    min_pos: int,
    device: torch.device,
    window_start: int = 0,
) -> Dict[str, Any]:
    seq = list(ids[window_start : window_start + max_len])
    if len(seq) < 8:
        return {"delim_hits": 0, "delim_total": 0, "scope_hits": 0, "scope_total": 0, "ce_sum": 0.0, "ce_n": 0}
    x = torch.tensor(seq[:-1], dtype=torch.long, device=device).unsqueeze(0)
    y = torch.tensor(seq[1:], dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)  # (1, L-1, V)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        preds = logits.argmax(dim=-1)[0].tolist()

    delim_hits = delim_total = 0
    lo_pos = max(1, min_pos)
    for pr in delim_probes:
        rel = pr["token_idx"] - window_start
        if lo_pos <= rel < len(seq) and pr["depth"] >= 3:
            delim_total += 1
            if preds[rel - 1] == seq[rel]:
                delim_hits += 1

    scope_hits = scope_total = 0
    for pr in scope_probes:
        rel = pr["token_idx"] - window_start
        # Require the defining occurrence to lie inside the visible context window.
        if pr["def_token_idx"] >= window_start and lo_pos <= rel < len(seq):
            scope_total += 1
            if preds[rel - 1] == seq[rel]:
                scope_hits += 1

    return {
        "delim_hits": delim_hits,
        "delim_total": delim_total,
        "scope_hits": scope_hits,
        "scope_total": scope_total,
        "ce_sum": float(ce.item()),
        "ce_n": len(seq) - 1,
    }


def run_smoke_test(steps: int = 8, t_train: int = 64) -> Dict[str, Any]:
    """Fast local CPU smoke test proving all 3 confirmatory models + exploratory EMA train,
    match parameter counts within <1%, pass FP64 warm-start parity, and execute real-code probes."""
    t0 = time.perf_counter()
    device = torch.device("cpu")
    torch.manual_seed(42)

    # 1. Verify full Phase A ~30M parameter parity (< 0.02%)
    full_cfgs = phase_a_locked_configs()
    full_params = {k: CodeStructureLM(c).param_count() for k, c in full_cfgs.items()}
    rope_p = full_params["rope_only"]
    for k in ("hybrid_exp_spin4", "path_noconv"):
        rel_pct = abs(full_params[k] - rope_p) / rope_p * 100.0
        assert rel_pct < 1.0, f"Phase A param parity violated for {k}: {rel_pct:.4f}%"

    # 2. Verify FP64 exact step-0 RoPE -> Hybrid Exp-Spin(4) warm-start parity (< 1e-12)
    tiny_rope_fp64 = CodeStructureLM(
        CodeLMConfig("rope_only", vocab_size=256, d_model=48, n_layers=2, n_heads=6, d_ff=96)
    ).double()
    tiny_hyb_fp64 = CodeStructureLM.hybrid_from_rope_model(tiny_rope_fp64, n_spin4_heads=2)
    test_ids = torch.randint(0, 256, (2, 24))
    with torch.no_grad():
        ws_err = float((tiny_rope_fp64(test_ids) - tiny_hyb_fp64(test_ids)).abs().max().item())
    assert ws_err < 1e-12, f"Warm-start FP64 parity failed: {ws_err}"

    # 3. Load real Python files from this repo, verify repo-disjoint split & real-code probes
    py_files = sorted((ROOT / "python" / "spin4_transport").glob("*.py"))
    raw_texts = [p.read_text(encoding="utf-8", errors="ignore") for p in py_files]
    raw_records = [
        {"repo_name": f"smoke_repo_{i}", "license": "mit", "content": txt}
        for i, txt in enumerate(raw_texts)
    ]
    splits, split_meta = filter_dedupe_and_split_records(raw_records, min_chars=100)
    encode_fn, vocab_size = make_regex_code_tokenizer(raw_texts, max_vocab=512)

    train_chunks: List[List[int]] = []
    eval_docs: List[Tuple[List[int], List[Dict[str, Any]], List[Dict[str, Any]], int]] = []
    for txt in raw_texts:
        ids, spans = tokenize_with_char_spans(txt, encode_fn)
        d_probes = extract_delimiter_dedent_probes(txt, spans)
        s_probes = extract_scope_resolution_probes(txt, spans, min_distance_tokens=max(8, t_train // 2))
        # For tiny CPU smoke windows (4*t_train << 2048), align to the first real code region
        # containing a qualifying scope or depth>=3 delimiter probe (full Phase A uses window_start=0).
        w0 = 0
        for sp in s_probes:
            if t_train <= sp["distance_tokens"] < 4 * t_train - 8:
                w0 = max(0, sp["def_token_idx"] - 4)
                break
        if w0 == 0:
            for dp in d_probes:
                if dp["depth"] >= 3 and dp["token_idx"] >= t_train:
                    w0 = max(0, dp["token_idx"] - (2 * t_train))
                    break
        eval_docs.append((ids, d_probes, s_probes, w0))
        for off in range(0, max(0, len(ids) - (t_train + 1)), t_train):
            train_chunks.append(ids[off : off + t_train + 1])

    assert len(train_chunks) >= 8, "Insufficient smoke training chunks"
    total_d_probes = sum(
        sum(
            1
            for pr in dp
            if pr["depth"] >= 3 and t_train <= (pr["token_idx"] - w0) < min(4 * t_train, len(ids) - w0)
        )
        for ids, dp, _, w0 in eval_docs
    )
    total_s_probes = sum(
        sum(
            1
            for pr in sp
            if pr["def_token_idx"] >= w0 and t_train <= (pr["token_idx"] - w0) < min(4 * t_train, len(ids) - w0)
        )
        for ids, _, sp, w0 in eval_docs
    )

    # 4. Train all 3 confirmatory models + optional exploratory EMA for `steps` tiny steps
    smoke_cfgs = {
        "rope_only": CodeLMConfig("rope_only", vocab_size=vocab_size, d_model=48, n_layers=2, n_heads=6, d_ff=96),
        "hybrid_exp_spin4": CodeLMConfig("hybrid_exp_spin4", vocab_size=vocab_size, d_model=48, n_layers=2, n_heads=6, d_ff=88, n_spin4_heads=2, bivector_rank=8),
        "path_noconv": CodeLMConfig("path_noconv", vocab_size=vocab_size, d_model=48, n_layers=2, n_heads=6, d_ff=72, path_chunk_size=16),
        "hybrid_exp_spin4_ema": CodeLMConfig("hybrid_exp_spin4_ema", vocab_size=vocab_size, d_model=48, n_layers=2, n_heads=6, d_ff=88, n_spin4_heads=2, bivector_rank=8),
    }

    smoke_results: Dict[str, Any] = {}
    for name, cfg in smoke_cfgs.items():
        torch.manual_seed(101)
        model = CodeStructureLM(cfg).to(device)
        opt = torch.optim.AdamW(build_zero_wd_param_groups(model, lr=3e-3, weight_decay=0.01))
        losses: List[float] = []
        t_m0 = time.perf_counter()
        for st in range(steps):
            batch = torch.tensor(train_chunks[(st * 4) % (len(train_chunks) - 4) : (st * 4) % (len(train_chunks) - 4) + 4], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), batch[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        wall_s = time.perf_counter() - t_m0

        # Evaluate 1x PPL and 4x real-code probes (t in [t_train, 4*t_train))
        model.eval()
        ce_sum = ce_n = d_hits = d_tot = s_hits = s_tot = 0
        for ids, dp, sp, w0 in eval_docs:
            r1 = _eval_probes_on_file(model, ids, dp, sp, max_len=t_train, min_pos=0, device=device, window_start=w0)
            ce_sum += r1["ce_sum"]
            ce_n += r1["ce_n"]
            r4 = _eval_probes_on_file(
                model, ids, dp, sp, max_len=4 * t_train, min_pos=t_train, device=device, window_start=w0
            )
            d_hits += r4["delim_hits"]
            d_tot += r4["delim_total"]
            s_hits += r4["scope_hits"]
            s_tot += r4["scope_total"]

        smoke_results[name] = {
            "smoke_params": model.param_count(),
            "loss_step0": round(losses[0], 4),
            "loss_final": round(losses[-1], 4),
            "loss_decreased": bool(losses[-1] < losses[0]),
            "eval_1x_ppl": round(math.exp(ce_sum / max(ce_n, 1)), 2),
            "probe_4x_delim_d3_acc_pct": round(100.0 * d_hits / max(d_tot, 1), 2),
            "probe_4x_delim_d3_n": d_tot,
            "probe_4x_scope_acc_pct": round(100.0 * s_hits / max(s_tot, 1), 2),
            "probe_4x_scope_n": s_tot,
            "wall_s": round(wall_s, 3),
        }

    return {
        "mode": "smoke_test_only_not_confirmatory",
        "environment": collect_environment_disclosure(
            repo_root=ROOT,
            require_clean_git=False,
            config={"mode": "smoke", "steps": steps, "t_train": t_train},
        ),
        "phase_a_locked_params": full_params,
        "fp64_rope_to_hybrid_warmstart_max_err": ws_err,
        "repo_split_meta": split_meta,
        "real_code_4x_probe_counts": {"delim_d3": total_d_probes, "scope": total_s_probes},
        "models": smoke_results,
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }


def make_gpt2_bpe_tokenizer():
    """Official GPT-2 BPE tokenizer (V=50,257, EOT=50,256) with exact character offsets via `tokenizers`."""
    from tokenizers import Tokenizer  # type: ignore

    tok = Tokenizer.from_pretrained("gpt2")
    vocab_size = int(tok.get_vocab_size())
    eot_id = int(tok.token_to_id("<|endoftext|>"))
    assert vocab_size == 50257 and eot_id == 50256

    def _encode(text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        enc = tok.encode(text)
        return list(enc.ids), [(int(s), int(e)) for s, e in enc.offsets]

    return _encode, vocab_size, eot_id


# =============================================================================
# 7. Phase A Streaming Dataset Card, Per-Depth 1x/2x/4x Eval & Resumable GPU Runner
# =============================================================================
def _detect_fla_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"installed": False, "version": None}
    try:
        import fla  # type: ignore

        info["installed"] = True
        info["version"] = getattr(fla, "__version__", None)
        if not info["version"]:
            for dist_name in ("flash-linear-attention", "fla-core", "fla"):
                try:
                    info["version"] = importlib.metadata.distribution(dist_name).version
                    break
                except importlib.metadata.PackageNotFoundError:
                    continue
    except Exception:
        pass
    return info


def prepare_codeparrot_phase_a_data(
    out_dir: Path,
    *,
    local_jsonl_gz_files: Optional[Sequence[Path]] = None,
    max_shards: int = 54,
    max_train_tokens: int = 120_000_000,
    max_val_tokens: int = 6_000_000,
    max_test_tokens: int = 6_000_000,
    max_test_long_files: int = 500,
    min_long_file_tokens: int = 2048,
    encode_fn=None,
    eot_id: int = 50256,
) -> Dict[str, Any]:
    """Build permissive-only, globally SHA-256 deduplicated, repository-disjoint Phase A binary shards
    and a verifiable `dataset_card.json` from `codeparrot/codeparrot-clean` (or local `.json.gz` files for tests)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if encode_fn is None:
        encode_fn, _, eot_id = make_gpt2_bpe_tokenizer()

    if local_jsonl_gz_files is not None:
        shard_specs: List[Tuple[str, Optional[Path]]] = [(p.name, Path(p)) for p in local_jsonl_gz_files]
        source_repo = "local_test_shards"
        hf_download = None
    else:
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore

        api = HfApi()
        all_files = sorted(
            f for f in api.list_repo_files("codeparrot/codeparrot-clean", repo_type="dataset") if f.endswith(".json.gz")
        )[:max_shards]
        shard_specs = [(fn, None) for fn in all_files]
        source_repo = "codeparrot/codeparrot-clean"
        hf_download = hf_hub_download

    seen_hashes: set[str] = set()
    repo_sets: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    hash_sets: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    file_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    token_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    license_counts: Dict[str, int] = {}
    dropped = {"license": 0, "empty_repo": 0, "short": 0, "duplicate": 0}
    caps = {"train": max_train_tokens, "val": max_val_tokens, "test": max_test_tokens}
    long_test_files = 0
    shards_processed: List[str] = []

    bin_paths = {sp: out_dir / f"{sp}.bin" for sp in ("train", "val", "test")}
    test_files_path = out_dir / "test_code_files.jsonl"

    with (
        open(bin_paths["train"], "wb") as f_tr,
        open(bin_paths["val"], "wb") as f_va,
        open(bin_paths["test"], "wb") as f_te,
        open(test_files_path, "w", encoding="utf-8") as f_long,
    ):
        writers = {"train": f_tr, "val": f_va, "test": f_te}
        for shard_name, maybe_path in shard_specs:
            if (
                token_counts["train"] >= caps["train"]
                and token_counts["val"] >= caps["val"]
                and token_counts["test"] >= caps["test"]
                and long_test_files >= max_test_long_files
            ):
                break
            shard_path = maybe_path if maybe_path is not None else Path(
                hf_download("codeparrot/codeparrot-clean", shard_name, repo_type="dataset")  # type: ignore[misc]
            )
            shards_processed.append(shard_name)
            with gzip.open(shard_path, "rt", encoding="utf-8", errors="ignore") as gz:
                for line in gz:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    lic = str(rec.get("license") or "").strip().lower()
                    if lic not in PERMISSIVE_SPDX_LICENSES:
                        dropped["license"] += 1
                        continue
                    repo = str(rec.get("repo_name") or "").strip().lower()
                    if not repo:
                        dropped["empty_repo"] += 1
                        continue
                    content = str(rec.get("content") or "")
                    if len(content.strip()) < 200:
                        dropped["short"] += 1
                        continue
                    chash = hashlib.sha256(content.strip().encode("utf-8", errors="ignore")).hexdigest()
                    if chash in seen_hashes:
                        dropped["duplicate"] += 1
                        continue
                    seen_hashes.add(chash)
                    sp = assign_repo_split(repo)
                    need_tokens = token_counts[sp] < caps[sp]
                    need_long = sp == "test" and long_test_files < max_test_long_files
                    if not need_tokens and not need_long:
                        continue
                    ids, _ = encode_fn(content)
                    if not ids:
                        continue
                    write_long = bool(need_long and len(ids) >= min_long_file_tokens)
                    if not need_tokens and not write_long:
                        continue
                    repo_sets[sp].add(repo)
                    hash_sets[sp].add(chash)
                    file_counts[sp] += 1
                    license_counts[lic] = license_counts.get(lic, 0) + 1
                    if need_tokens:
                        arr = np.asarray(ids + [eot_id], dtype=np.uint16)
                        writers[sp].write(arr.tobytes())
                        token_counts[sp] += int(arr.size)
                    if write_long:
                        f_long.write(
                            json.dumps(
                                {
                                    "repo_name": repo,
                                    "license": lic,
                                    "sha256": chash,
                                    "token_count": len(ids),
                                    "content": content,
                                }
                            )
                            + "\n"
                        )
                        long_test_files += 1

    # Hard zero-leakage assertions across all splits
    assert repo_sets["train"].isdisjoint(repo_sets["val"]), "Repository leakage: train vs val"
    assert repo_sets["train"].isdisjoint(repo_sets["test"]), "Repository leakage: train vs test"
    assert repo_sets["val"].isdisjoint(repo_sets["test"]), "Repository leakage: val vs test"
    assert hash_sets["train"].isdisjoint(hash_sets["val"]), "Content hash leakage: train vs val"
    assert hash_sets["train"].isdisjoint(hash_sets["test"]), "Content hash leakage: train vs test"
    assert hash_sets["val"].isdisjoint(hash_sets["test"]), "Content hash leakage: val vs test"

    card = {
        "source_dataset": source_repo,
        "tokenizer": "gpt2_bpe_50257",
        "allowed_permissive_spdx_licenses": sorted(PERMISSIVE_SPDX_LICENSES),
        "shards_processed_count": len(shards_processed),
        "shards_processed": shards_processed,
        "retained_by_license": dict(sorted(license_counts.items())),
        "retained_files_by_split": file_counts,
        "retained_repos_by_split": {k: len(v) for k, v in repo_sets.items()},
        "token_counts_by_split": token_counts,
        "heldout_long_test_files_count": long_test_files,
        "min_long_file_tokens": min_long_file_tokens,
        "dropped": dropped,
        "zero_repo_overlap_verified": True,
        "zero_hash_overlap_verified": True,
        "shard_sha256": {
            sp: hashlib.sha256(bin_paths[sp].read_bytes()).hexdigest() for sp in ("train", "val", "test")
        },
    }
    (out_dir / "dataset_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


def evaluate_model_phase_a(
    model: CodeStructureLM,
    *,
    test_tokens: np.ndarray,
    test_code_records: Sequence[Dict[str, Any]],
    encode_fn,
    t_train: int = 512,
    n_ppl_chunks: int = 2000,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Evaluate held-out test PPL (1x) + per-depth closing-delimiter/dedent & scope probes at 1x, 2x, 4x."""
    model.eval()
    use_amp = bool(device.type == "cuda" and amp_dtype is not None)

    # 1. Held-out test perplexity at T_train (batched for GPU efficiency, mathematically identical)
    stride = t_train + 1
    max_chunks = min(n_ppl_chunks, len(test_tokens) // stride)
    eval_bs = 8
    ce_sum = 0.0
    ce_n = 0
    t_inf0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for start_i in range(0, max_chunks, eval_bs):
            end_i = min(max_chunks, start_i + eval_bs)
            chunks_np = np.stack(
                [test_tokens[i * stride : (i + 1) * stride] for i in range(start_i, end_i)],
                axis=0,
            ).astype(np.int64)
            x = torch.from_numpy(chunks_np[:, :-1]).to(device, non_blocking=True)
            y = torch.from_numpy(chunks_np[:, 1:]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
            ce_sum += float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum").item())
            ce_n += (end_i - start_i) * t_train
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inf_wall = max(time.perf_counter() - t_inf0, 1e-9)
    mean_ce = ce_sum / max(ce_n, 1)
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    # 2. Per-depth closing-delimiter/dedent + AST scope probes at 1x, 2x, 4x
    horizons = [
        ("1x", t_train, 1, max(16, t_train // 8)),
        ("2x", 2 * t_train, t_train, t_train),
        ("4x", 4 * t_train, t_train, t_train),
    ]
    buckets = ("1", "2", "3", "4", "ge5")
    stats_by_h: Dict[str, Any] = {}
    for h_name, max_len, min_pos, min_scope_dist in horizons:
        b_hits = {b: 0 for b in buckets}
        b_tot = {b: 0 for b in buckets}
        d3_hits = d3_tot = sc_hits = sc_tot = 0
        for rec in test_code_records:
            txt = rec["content"]
            ids, spans = tokenize_with_char_spans(txt, encode_fn)
            if len(ids) < min(max_len, t_train + 8):
                continue
            seq = ids[:max_len]
            d_probes = extract_delimiter_dedent_probes(txt, spans)
            s_probes = extract_scope_resolution_probes(txt, spans, min_distance_tokens=min_scope_dist)
            x = torch.tensor(seq[:-1], dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                preds = model(x).argmax(dim=-1)[0].tolist()
            lo_pos = max(1, min_pos)
            for pr in d_probes:
                ti = pr["token_idx"]
                if lo_pos <= ti < len(seq):
                    d = int(pr["depth"])
                    bk = "ge5" if d >= 5 else str(d)
                    b_tot[bk] += 1
                    hit = int(preds[ti - 1] == seq[ti])
                    b_hits[bk] += hit
                    if d >= 3:
                        d3_tot += 1
                        d3_hits += hit
            for pr in s_probes:
                ti = pr["token_idx"]
                if lo_pos <= ti < len(seq):
                    sc_tot += 1
                    sc_hits += int(preds[ti - 1] == seq[ti])

        stats_by_h[h_name] = {
            "max_len": max_len,
            "min_pos": min_pos,
            "delim_d3_acc_pct": round(100.0 * d3_hits / max(d3_tot, 1), 4),
            "delim_d3_n": d3_tot,
            "per_depth_acc_pct": {b: round(100.0 * b_hits[b] / max(b_tot[b], 1), 4) for b in buckets},
            "per_depth_n": b_tot,
            "scope_acc_pct": round(100.0 * sc_hits / max(sc_tot, 1), 4),
            "scope_n": sc_tot,
        }

    return {
        "eval_1x_ce_nats": round(mean_ce, 6),
        "eval_1x_ppl": round(math.exp(min(mean_ce, 50.0)), 4),
        "eval_1x_chunks": max_chunks,
        "inference_tok_per_s": round(ce_n / inf_wall, 1),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "horizons": stats_by_h,
        "primary_struct_4x_d3_acc_pct": stats_by_h["4x"]["delim_d3_acc_pct"],
    }


def train_phase_a_run(
    cfg: CodeLMConfig,
    *,
    train_tokens: np.ndarray,
    lr_max: float,
    seed: int,
    total_tokens: int = 100_000_000,
    t_train: int = 512,
    micro_batch: int = 32,
    grad_accum: int = 2,
    log_every: int = 50,
    device: torch.device,
) -> Tuple[CodeStructureLM, Dict[str, Any]]:
    """Train one Phase A seed with locked Part 4 §7.2-7.3 hyperparameters (effective batch = 64 x 512)."""
    assert micro_batch * grad_accum == 64, (
        f"Locked Part 4 effective batch is 64 sequences (32,768 tok/step); got {micro_batch}*{grad_accum}"
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    use_scaler = bool(use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = CodeStructureLM(cfg).to(device)
    opt = torch.optim.AdamW(
        build_zero_wd_param_groups(model, lr=lr_max, weight_decay=0.1),
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    tokens_per_step = micro_batch * grad_accum * t_train
    total_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    warmup_steps = max(1, int(0.05 * total_steps))
    n_tok = len(train_tokens)
    assert n_tok > t_train + 2, "Insufficient training tokens in shard"

    rng = np.random.default_rng(seed * 100003 + 7)
    offsets = np.arange(t_train + 1, dtype=np.int64)[None, :]
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    last_loss = 0.0
    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            lr = lr_max * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            starts = rng.integers(0, n_tok - (t_train + 1), size=micro_batch, dtype=np.int64)
            batch_np = train_tokens[starts[:, None] + offsets].astype(np.int64)
            batch = torch.from_numpy(batch_np).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), batch[:, 1:].reshape(-1)) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        last_loss = step_loss

        if log_every > 0 and (step == 1 or step % log_every == 0 or step == total_steps):
            elapsed = max(time.perf_counter() - t0, 1e-6)
            tps = (step * tokens_per_step) / elapsed
            eta_min = ((total_steps - step) * tokens_per_step / max(tps, 1.0)) / 60.0
            print(
                f"[{cfg.variant} s={seed} lr={lr_max:.1e}] step {step}/{total_steps} | "
                f"loss={last_loss:.4f} | {tps:,.0f} tok/s | elapsed={elapsed/60:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = max(time.perf_counter() - t0, 1e-9)
    trained_tokens = total_steps * tokens_per_step
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    return model, {
        "seed": seed,
        "lr_max": lr_max,
        "steps": total_steps,
        "trained_tokens": trained_tokens,
        "final_train_loss": round(last_loss, 5),
        "train_wall_s": round(wall_s, 2),
        "train_tok_per_s": round(trained_tokens / wall_s, 1),
        "train_peak_vram_mib": round(peak_vram, 2),
        "amp_dtype": str(amp_dtype) if use_amp else "float32",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="v0.9.0 Phase A real-code hybrid Exp-Spin(4)+RoPE harness")
    ap.add_argument("--smoke", action="store_true", help="Run fast local CPU smoke test (no GPU/network)")
    ap.add_argument("--smoke-steps", type=int, default=8)
    ap.add_argument(
        "--stage",
        type=str,
        default="",
        choices=["", "prepare", "lr-sweep", "train-seed", "aggregate"],
        help="Resumable Phase A stage",
    )
    ap.add_argument("--data-dir", type=str, default="docs_local/v090_data")
    ap.add_argument("--work-dir", type=str, default="docs_local/v090_runs")
    ap.add_argument("--variant", type=str, default="rope_only")
    ap.add_argument("--path-backend", type=str, default="fla", choices=["fla", "compact_wy"])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--micro-batch", type=int, default=0, help="0 = auto (16 on <20GiB GPU like T4, 32 on >=20GiB L4/A100)")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto to keep locked effective batch = 64")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-shards", type=int, default=54)
    ap.add_argument("--confirm-owner-approval", action="store_true", help="Required flag for confirmatory GPU stages")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.smoke:
        out = run_smoke_test(steps=args.smoke_steps)
        print(json.dumps(out, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.stage == "prepare":
        card = prepare_codeparrot_phase_a_data(Path(args.data_dir), max_shards=args.max_shards)
        print(json.dumps(card, indent=2))
        return 0

    if args.stage in ("lr-sweep", "train-seed"):
        if not args.confirm_owner_approval:
            raise SystemExit(
                "Confirmatory GPU execution requires --confirm-owner-approval (see docs/V090_COMPUTE_ESTIMATE.md)."
            )
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        # Verify git/PROVENANCE.json cleanliness UP FRONT before spending GPU minutes
        _ = collect_environment_disclosure(repo_root=ROOT, require_clean_git=True)
        # Auto-select safe micro_batch keeping locked effective batch == 64 (32,768 tok/step)
        if args.micro_batch <= 0 or args.grad_accum <= 0:
            vram_gib = (
                torch.cuda.get_device_properties(dev).total_memory / float(1024 ** 3)
                if dev.type == "cuda"
                else 0.0
            )
            mb = 32 if vram_gib >= 20.0 else 16
            ga = 64 // mb
        else:
            mb, ga = args.micro_batch, args.grad_accum
        print(
            f"[phase-a] device={dev} | amp={amp_dtype} | micro_batch={mb} x grad_accum={ga} (eff=64)",
            flush=True,
        )
        data_dir = Path(args.data_dir)
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        train_tok = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
        val_tok = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
        test_tok = np.memmap(data_dir / "test.bin", dtype=np.uint16, mode="r")
        test_recs = [json.loads(l) for l in (data_dir / "test_code_files.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        enc_fn, _, _ = make_gpt2_bpe_tokenizer()
        cfgs = phase_a_locked_configs(path_backend=args.path_backend)
        cfg = cfgs[args.variant]

        if args.stage == "lr-sweep":
            partial_p = work_dir / f"lr_sweep_{args.variant}_partial.json"
            done_by_lr: Dict[float, Dict[str, Any]] = {}
            if partial_p.exists():
                for prev in json.loads(partial_p.read_text(encoding="utf-8")).get("grid", []):
                    done_by_lr[float(prev["lr"])] = prev
                print(
                    f"[lr-sweep {args.variant}] Resuming with {len(done_by_lr)}/{len(PHASE_A_LR_GRID)} LRs cached",
                    flush=True,
                )
            rows: List[Dict[str, Any]] = []
            for lr in PHASE_A_LR_GRID:
                lr_f = float(lr)
                if lr_f in done_by_lr:
                    rows.append(done_by_lr[lr_f])
                    print(
                        f"[lr-sweep {args.variant}] SKIP cached lr={lr_f:.1e} -> val_ppl={done_by_lr[lr_f]['val_ppl']}",
                        flush=True,
                    )
                    continue
                mdl, tr_meta = train_phase_a_run(
                    cfg,
                    train_tokens=train_tok,
                    lr_max=lr_f,
                    seed=9999,
                    total_tokens=15_000_000,
                    micro_batch=mb,
                    grad_accum=ga,
                    log_every=args.log_every,
                    device=dev,
                )
                ev = evaluate_model_phase_a(mdl, test_tokens=val_tok, test_code_records=[], encode_fn=enc_fn, n_ppl_chunks=500, device=dev, amp_dtype=amp_dtype)
                del mdl
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                row = {"lr": lr_f, "val_ce_nats": ev["eval_1x_ce_nats"], "val_ppl": ev["eval_1x_ppl"], **tr_meta}
                rows.append(row)
                partial_p.write_text(json.dumps({"variant": args.variant, "grid": rows}, indent=2) + "\n", encoding="utf-8")
                print(
                    f"[lr-sweep {args.variant}] DONE lr={lr_f:.1e} -> val_ce={row['val_ce_nats']:.4f} "
                    f"(PPL={row['val_ppl']:.2f}) | {row['train_tok_per_s']:,.0f} tok/s (checkpointed)",
                    flush=True,
                )
            best = min(rows, key=lambda r: r["val_ce_nats"])
            res = {
                "stage": "lr_sweep",
                "variant": args.variant,
                "config": asdict(cfg),
                "fla_status": _detect_fla_info(),
                "environment": collect_environment_disclosure(repo_root=ROOT, require_clean_git=True, config=asdict(cfg)),
                "selected_lr": best["lr"],
                "interior_optimum": best["lr"] not in (PHASE_A_LR_GRID[0], PHASE_A_LR_GRID[-1]),
                "grid": rows,
            }
            out_p = work_dir / f"lr_sweep_{args.variant}.json"
            out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {out_p} | selected_lr={best['lr']} | interior={res['interior_optimum']}", flush=True)
            return 0

        # stage == "train-seed"
        mdl, tr_meta = train_phase_a_run(
            cfg,
            train_tokens=train_tok,
            lr_max=args.lr,
            seed=args.seed,
            total_tokens=100_000_000,
            micro_batch=mb,
            grad_accum=ga,
            log_every=args.log_every,
            device=dev,
        )
        ev = evaluate_model_phase_a(mdl, test_tokens=test_tok, test_code_records=test_recs, encode_fn=enc_fn, n_ppl_chunks=2000, device=dev, amp_dtype=amp_dtype)
        res = {
            "stage": "train_seed",
            "variant": args.variant,
            "config": asdict(cfg),
            "params": mdl.param_count(),
            "fla_status": _detect_fla_info(),
            "environment": collect_environment_disclosure(repo_root=ROOT, require_clean_git=True, config={**asdict(cfg), "seed": args.seed, "lr": args.lr}),
            "train": tr_meta,
            "eval": ev,
        }
        out_p = work_dir / f"seed_{args.variant}_s{args.seed}.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_p} | 1x_PPL={ev['eval_1x_ppl']} | 4x_d3={ev['primary_struct_4x_d3_acc_pct']}%")
        return 0

    if args.stage == "aggregate":
        work_dir = Path(args.work_dir)
        data_dir = Path(args.data_dir)
        per_model = {}
        for v in ("rope_only", "hybrid_exp_spin4", "path_noconv"):
            rows = [json.loads((work_dir / f"seed_{v}_s{s}.json").read_text(encoding="utf-8")) for s in PHASE_A_SEEDS]
            per_model[v] = rows
        decision = evaluate_phase_a_decision(
            rope_ce_seeds=[r["eval"]["eval_1x_ce_nats"] for r in per_model["rope_only"]],
            hybrid_ce_seeds=[r["eval"]["eval_1x_ce_nats"] for r in per_model["hybrid_exp_spin4"]],
            rope_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in per_model["rope_only"]],
            hybrid_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in per_model["hybrid_exp_spin4"]],
            path_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in per_model["path_noconv"]],
        )
        out = {
            "benchmark": "v090_phase_a_real_code_hybrid_exp_spin4",
            "dataset_card": json.loads((data_dir / "dataset_card.json").read_text(encoding="utf-8")),
            "models": per_model,
            "decision_table": decision,
        }
        out_p = Path(args.out) if args.out else ROOT / "benchmarks" / "results" / "v090_phase_a_real_code.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_p} | Decision={decision['decision']}")
        return 0

    print("Specify --smoke (local CPU) or --stage prepare|lr-sweep|train-seed|aggregate (see docs/V090_COMPUTE_ESTIMATE.md).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
