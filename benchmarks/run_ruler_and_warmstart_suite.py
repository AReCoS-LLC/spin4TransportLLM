#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Milestone 5A: RULER-Style Length Extrapolation, Non-Commutative Nested Lexical Scope,
and Zero-Spike RoPE -> Spin(4) Continual-Pretraining Warm-Start Suite.

Evaluates five strictly parameter-matched positional geometries (zero oracle cues, 3 seeds,
torch.set_num_threads(1)):
  - rope_tx         : Standard Abelian SO(2) RoPE (boosted FFN >= Spin(4) params)
  - alibi_tx        : Exact Press et al. (2022) ALiBi (boosted FFN >= Spin(4) params)
  - abelian_so2_tx  : Exact parameter-matched input-dependent Abelian SO(2)xSO(2)
  - spin4_tx        : Non-Commutative Clifford Spin(4) Frame-Transport Attention
  - spin4_taha_curv : Spin(4) + Taha-Hertz discrete geodesic curvature regularization

Tasks:
  R1: RULER-Style Multi-Hop Variable Tracking & 2x / 4x Length Extrapolation
      Train T <= 44 (1-2 hops, short distractors); Test ID, OOD 2x (T ~ 80), OOD 4x (T ~ 145).
  R2: Non-Commutative Nested Lexical Scope Shadowing (Code/Reasoning Stack Benchmark)
      `let x = A ; [ let x = B ; ... ] return x -> A` vs inner `return x -> B`.
      Train depth-0/1 only; Test ID, OOD Depth-2 Nested Shadowing, OOD Long-Inner Distractors.
  R3: Zero-Spike Continual-Pretraining Warm-Start Proof (RoPE -> Spin(4))
      Pretrain a standard RoPE Transformer, clone exact weights via `from_rope_weights()`,
      verify |CE_0(Spin4) - CE_0(RoPE)| < 1e-5, and compare identical-compute continual
      pretraining (Continued RoPE vs Warm-Start Abelian vs Warm-Start Spin(4)+Taha).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport import (
    Spin4FrameTransportAttention,
    Spin4TransformerBlock,
    apply_rope_so2,
    build_alibi_bias,
)

# ---------------------------------------------------------------------------
# Closed symbolic token vocabulary for R1/R2/R3 (zero oracle cue tags!)
# ---------------------------------------------------------------------------
VARS = [f"v{i}" for i in range(6)]
VALS = [f"val{i}" for i in range(8)]
NOISE = [f"tok{i}" for i in range(24)]
SYN = ["<pad>", "let", "=", ";", "[", "]", "return", "copy", "query"]

VOCAB = SYN + VARS + VALS + NOISE
TOK2ID = {w: i for i, w in enumerate(VOCAB)}
PAD_ID = TOK2ID["<pad>"]
VAL_IDS = [TOK2ID[v] for v in VALS]


def _encode_batch(seqs: List[List[str]], labels: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_t), PAD_ID, dtype=torch.long)
    pos = torch.zeros(len(seqs), dtype=torch.long)
    for i, s in enumerate(seqs):
        for j, w in enumerate(s):
            ids[i, j] = TOK2ID[w]
        pos[i] = len(s) - 1
    return ids, pos, torch.tensor(labels, dtype=torch.long)


# ---------------------------------------------------------------------------
# Task R1: RULER-style Variable Tracking + 2x / 4x Length Extrapolation
# ---------------------------------------------------------------------------
def _make_r1_sample(rng: random.Random, *, n_hops: int, n_noise_blocks: int, block_len: int) -> Tuple[List[str], int]:
    chain_vars = rng.sample(VARS, n_hops + 1)
    target_val = rng.randrange(len(VALS))
    other_vars = [v for v in VARS if v not in chain_vars]

    toks: List[str] = []
    # Optional leading distractor binding on an unrelated variable
    if other_vars:
        dv = rng.choice(other_vars)
        dval = rng.randrange(len(VALS))
        toks += ["let", dv, "=", VALS[dval], ";"]
    # Initial target binding
    toks += ["let", chain_vars[0], "=", VALS[target_val], ";"]
    # Interleave distractor filler and multi-hop copies
    for h in range(n_hops):
        for _ in range(n_noise_blocks):
            toks += [rng.choice(NOISE) for _ in range(block_len)]
            if other_vars and rng.random() < 0.5:
                dv = rng.choice(other_vars)
                dval = rng.randrange(len(VALS))
                toks += ["let", dv, "=", VALS[dval], ";"]
        toks += ["copy", chain_vars[h + 1], "=", chain_vars[h], ";"]
    for _ in range(n_noise_blocks):
        toks += [rng.choice(NOISE) for _ in range(block_len)]
    toks += ["query", chain_vars[-1]]
    return toks, target_val


def make_r1_dataset(n: int, seed: int, *, mode: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    seqs, labels = [], []
    for _ in range(n):
        if mode == "train_id":
            hops = rng.choice([1, 2])
            s, y = _make_r1_sample(rng, n_hops=hops, n_noise_blocks=1, block_len=rng.randint(3, 6))
        elif mode == "ood_extrap_2x":
            hops = rng.choice([2, 3])
            s, y = _make_r1_sample(rng, n_hops=hops, n_noise_blocks=3, block_len=rng.randint(6, 9))
        elif mode == "ood_extrap_4x":
            hops = rng.choice([2, 3])
            s, y = _make_r1_sample(rng, n_hops=hops, n_noise_blocks=6, block_len=rng.randint(7, 10))
        else:
            raise ValueError(mode)
        seqs.append(s)
        labels.append(y)
    return _encode_batch(seqs, labels)


# ---------------------------------------------------------------------------
# Task R2: Non-Commutative Nested Lexical Scope Shadowing
# ---------------------------------------------------------------------------
def _make_r2_sample(rng: random.Random, *, depth: int, inner_noise: int, query_outer: bool) -> Tuple[List[str], int]:
    var_x = rng.choice(VARS[:3])
    var_y = rng.choice(VARS[3:])
    vals = rng.sample(range(len(VALS)), depth + 2)
    toks: List[str] = ["let", var_x, "=", VALS[vals[0]], ";", "let", var_y, "=", VALS[vals[-1]], ";"]

    if depth == 0:
        toks += [rng.choice(NOISE) for _ in range(inner_noise)]
        toks += ["return", var_x]
        return toks, vals[0]

    if depth == 1:
        toks += ["[", "let", var_x, "=", VALS[vals[1]], ";"]
        toks += [rng.choice(NOISE) for _ in range(inner_noise)]
        if query_outer:
            toks += ["]"]
            toks += [rng.choice(NOISE) for _ in range(rng.randint(1, 3))]
            toks += ["return", var_x]
            return toks, vals[0]
        else:
            toks += ["return", var_x]
            return toks, vals[1]

    # depth == 2 (OOD double-nested shadowing!)
    toks += ["[", "let", var_x, "=", VALS[vals[1]], ";"]
    toks += [rng.choice(NOISE) for _ in range(max(2, inner_noise // 2))]
    toks += ["[", "let", var_x, "=", VALS[vals[2]], ";"]
    toks += [rng.choice(NOISE) for _ in range(inner_noise)]
    toks += ["]"]
    toks += [rng.choice(NOISE) for _ in range(max(2, inner_noise // 2))]
    if query_outer:
        # Pop BOTH inner frames -> must restore vals[0] despite seeing vals[1] and vals[2] more recently!
        toks += ["]", "return", var_x]
        return toks, vals[0]
    else:
        # Pop ONLY innermost frame -> must restore middle frame vals[1] (neither oldest nor newest!)
        toks += ["return", var_x]
        return toks, vals[1]


def make_r2_dataset(n: int, seed: int, *, mode: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    seqs, labels = [], []
    for _ in range(n):
        if mode == "train_id":
            r = rng.random()
            if r < 0.25:
                s, y = _make_r2_sample(rng, depth=0, inner_noise=rng.randint(2, 5), query_outer=True)
            elif r < 0.65:
                s, y = _make_r2_sample(rng, depth=1, inner_noise=rng.randint(2, 6), query_outer=True)
            else:
                s, y = _make_r2_sample(rng, depth=1, inner_noise=rng.randint(2, 6), query_outer=False)
        elif mode == "ood_depth2_outer":
            s, y = _make_r2_sample(rng, depth=2, inner_noise=rng.randint(3, 6), query_outer=True)
        elif mode == "ood_depth2_middle":
            s, y = _make_r2_sample(rng, depth=2, inner_noise=rng.randint(3, 6), query_outer=False)
        elif mode == "ood_long_inner":
            s, y = _make_r2_sample(rng, depth=1, inner_noise=rng.randint(24, 36), query_outer=True)
        else:
            raise ValueError(mode)
        seqs.append(s)
        labels.append(y)
    return _encode_batch(seqs, labels)


# ---------------------------------------------------------------------------
# Strictly Parameter-Matched 2-Layer Positional Transformer Classifier
# ---------------------------------------------------------------------------
class StandardBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, mode: str = "rope"):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.mode = mode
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
        elif self.mode == "alibi":
            bias = build_alibi_bias(T, self.n_heads, causal=True, dtype=q.dtype, device=q.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)
        else:
            raise ValueError(self.mode)
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x


class PositionalProbeLM(nn.Module):
    def __init__(
        self,
        variant: str,
        *,
        vocab_size: int = len(VOCAB),
        n_classes: int = len(VALS),
        d_model: int = 48,
        n_heads: int = 3,
        n_layers: int = 2,
        d_ff_base: int = 96,
        bivector_rank: int = 8,
    ):
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.bivector_rank = bivector_rank
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)

        # Boost FFN for RoPE/ALiBi so they have >= parameters of Spin(4) (strict fairness)
        n_gen = n_heads * (d_model // n_heads // 4) * 6
        extra_per_block = d_model * bivector_rank + bivector_rank * n_gen + n_gen
        ff_boost = int(math.ceil(extra_per_block / float(2 * d_model + 1)))
        d_ff_std = d_ff_base + ff_boost

        blocks: List[nn.Module] = []
        for _ in range(n_layers):
            if variant == "rope_tx":
                blocks.append(StandardBlock(d_model, n_heads, d_ff_std, mode="rope"))
            elif variant == "alibi_tx":
                blocks.append(StandardBlock(d_model, n_heads, d_ff_std, mode="alibi"))
            elif variant == "abelian_so2_tx":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank, abelian_only=True
                    )
                )
            elif variant in ("spin4_tx", "spin4_taha_curv"):
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank, abelian_only=False
                    )
                )
            else:
                raise ValueError(variant)
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, ids: torch.Tensor, last_pos: torch.Tensor, *, return_curvature: bool = False):
        x = self.tok_emb(ids)
        curv_sum = x.new_tensor(0.0)
        for blk in self.blocks:
            if return_curvature and isinstance(blk, Spin4TransformerBlock):
                x, c_l = blk(x, return_curvature=True)
                curv_sum = curv_sum + c_l
            else:
                x = blk(x)
        h = self.ln_f(x)
        b_idx = torch.arange(ids.shape[0], device=ids.device)
        logits = self.head(h[b_idx, last_pos])
        if return_curvature:
            return logits, curv_sum / float(self.n_layers)
        return logits


def clone_rope_to_spin4(
    rope_model: PositionalProbeLM,
    *,
    abelian_only: bool = False,
    bivector_rank: int = 8,
) -> PositionalProbeLM:
    """Zero-spike RoPE -> Spin(4) weight transfer using `from_rope_weights()`."""
    d_ff_rope = rope_model.blocks[0].ff[0].out_features
    # Build target with identical d_ff as the pretrained RoPE checkpoint
    tgt = PositionalProbeLM(
        "abelian_so2_tx" if abelian_only else "spin4_taha_curv",
        d_model=rope_model.d_model,
        n_heads=rope_model.n_heads,
        n_layers=rope_model.n_layers,
        d_ff_base=d_ff_rope,
        bivector_rank=bivector_rank,
    )
    with torch.no_grad():
        tgt.tok_emb.weight.copy_(rope_model.tok_emb.weight)
        tgt.ln_f.load_state_dict(rope_model.ln_f.state_dict())
        tgt.head.load_state_dict(rope_model.head.state_dict())
        for src_b, dst_b in zip(rope_model.blocks, tgt.blocks):
            dst_b.ln1.load_state_dict(src_b.ln1.state_dict())
            dst_b.ln2.load_state_dict(src_b.ln2.state_dict())
            dst_b.ff.load_state_dict(src_b.ff.state_dict())
            dst_b.attn = Spin4FrameTransportAttention.from_rope_weights(
                src_b.qkv.weight,
                src_b.out_proj.weight,
                n_heads=rope_model.n_heads,
                causal=True,
                bivector_rank=bivector_rank,
                abelian_only=abelian_only,
            )
    return tgt


def _eval_acc_ce(model: nn.Module, data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> Tuple[float, float]:
    ids, pos, y = data
    model.eval()
    with torch.no_grad():
        logits = model(ids, pos)
        ce = float(F.cross_entropy(logits, y).item())
        acc = float((logits.argmax(dim=-1) == y).float().mean().item() * 100.0)
    model.train()
    return acc, ce


def _train_model(
    model: PositionalProbeLM,
    train_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    steps: int,
    batch_size: int = 32,
    lr: float = 3e-3,
    curv_weight: float = 0.0,
    seed: int = 0,
) -> None:
    ids, pos, y = train_data
    n = ids.shape[0]
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    model.train()
    for step in range(steps):
        idx = torch.tensor(rng.integers(0, n, size=batch_size), dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        if curv_weight > 0.0:
            logits, curv = model(ids[idx], pos[idx], return_curvature=True)
            loss = F.cross_entropy(logits, y[idx]) + curv_weight * curv
        else:
            logits = model(ids[idx], pos[idx])
            loss = F.cross_entropy(logits, y[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def run_benchmark() -> Dict:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    variants = ["rope_tx", "alibi_tx", "abelian_so2_tx", "spin4_tx", "spin4_taha_curv"]
    seeds = [11, 22, 33]

    # Inspect parameter parity
    param_counts = {v: sum(p.numel() for p in PositionalProbeLM(v).parameters()) for v in variants}
    print("Parameter parity check:", param_counts, flush=True)

    # ------------------------------------------------------------------
    # R1: RULER Variable Tracking + 2x / 4x Length Extrapolation
    # ------------------------------------------------------------------
    print("\n=== Task R1: RULER Variable Tracking & 2x/4x Length Extrapolation ===", flush=True)
    r1_train = make_r1_dataset(720, seed=100, mode="train_id")
    r1_id = make_r1_dataset(200, seed=101, mode="train_id")
    r1_2x = make_r1_dataset(200, seed=102, mode="ood_extrap_2x")
    r1_4x = make_r1_dataset(200, seed=103, mode="ood_extrap_4x")
    r1_lengths = {
        "train_id_max_T": int(r1_train[0].shape[1]),
        "ood_2x_max_T": int(r1_2x[0].shape[1]),
        "ood_4x_max_T": int(r1_4x[0].shape[1]),
    }
    print("R1 max sequence lengths:", r1_lengths, flush=True)

    r1_res: Dict[str, Dict] = {}
    for v in variants:
        id_s, e2_s, e4_s = [], [], []
        for sd in seeds:
            torch.manual_seed(sd)
            m = PositionalProbeLM(v)
            cw = 0.02 if v == "spin4_taha_curv" else 0.0
            _train_model(m, r1_train, steps=260, batch_size=32, lr=3e-3, curv_weight=cw, seed=sd + 1000)
            id_s.append(_eval_acc_ce(m, r1_id)[0])
            e2_s.append(_eval_acc_ce(m, r1_2x)[0])
            e4_s.append(_eval_acc_ce(m, r1_4x)[0])
        r1_res[v] = {
            "params": param_counts[v],
            "id_acc": round(float(np.mean(id_s)), 2),
            "id_acc_std": round(float(np.std(id_s)), 2),
            "ood_2x_acc": round(float(np.mean(e2_s)), 2),
            "ood_2x_acc_std": round(float(np.std(e2_s)), 2),
            "ood_4x_acc": round(float(np.mean(e4_s)), 2),
            "ood_4x_acc_std": round(float(np.std(e4_s)), 2),
        }
        print(f"  R1 {v:<15} | ID={r1_res[v]['id_acc']:5.1f} | 2x={r1_res[v]['ood_2x_acc']:5.1f}±{r1_res[v]['ood_2x_acc_std']:4.1f} | 4x={r1_res[v]['ood_4x_acc']:5.1f}±{r1_res[v]['ood_4x_acc_std']:4.1f}", flush=True)

    # ------------------------------------------------------------------
    # R2: Non-Commutative Nested Lexical Scope Shadowing
    # ------------------------------------------------------------------
    print("\n=== Task R2: Non-Commutative Nested Lexical Scope Shadowing ===", flush=True)
    r2_train = make_r2_dataset(720, seed=200, mode="train_id")
    r2_id = make_r2_dataset(200, seed=201, mode="train_id")
    r2_d2_out = make_r2_dataset(200, seed=202, mode="ood_depth2_outer")
    r2_d2_mid = make_r2_dataset(200, seed=203, mode="ood_depth2_middle")
    r2_long = make_r2_dataset(200, seed=204, mode="ood_long_inner")

    r2_res: Dict[str, Dict] = {}
    for v in variants:
        id_s, d2o_s, d2m_s, lng_s = [], [], [], []
        for sd in seeds:
            torch.manual_seed(sd)
            m = PositionalProbeLM(v)
            cw = 0.02 if v == "spin4_taha_curv" else 0.0
            _train_model(m, r2_train, steps=260, batch_size=32, lr=3e-3, curv_weight=cw, seed=sd + 2000)
            id_s.append(_eval_acc_ce(m, r2_id)[0])
            d2o_s.append(_eval_acc_ce(m, r2_d2_out)[0])
            d2m_s.append(_eval_acc_ce(m, r2_d2_mid)[0])
            lng_s.append(_eval_acc_ce(m, r2_long)[0])
        r2_res[v] = {
            "params": param_counts[v],
            "id_acc": round(float(np.mean(id_s)), 2),
            "id_acc_std": round(float(np.std(id_s)), 2),
            "ood_depth2_outer_acc": round(float(np.mean(d2o_s)), 2),
            "ood_depth2_outer_std": round(float(np.std(d2o_s)), 2),
            "ood_depth2_middle_acc": round(float(np.mean(d2m_s)), 2),
            "ood_depth2_middle_std": round(float(np.std(d2m_s)), 2),
            "ood_long_inner_acc": round(float(np.mean(lng_s)), 2),
            "ood_long_inner_std": round(float(np.std(lng_s)), 2),
        }
        print(
            f"  R2 {v:<15} | ID={r2_res[v]['id_acc']:5.1f} | D2-Out={r2_res[v]['ood_depth2_outer_acc']:5.1f}±{r2_res[v]['ood_depth2_outer_std']:4.1f} "
            f"| D2-Mid={r2_res[v]['ood_depth2_middle_acc']:5.1f}±{r2_res[v]['ood_depth2_middle_std']:4.1f} | LongIn={r2_res[v]['ood_long_inner_acc']:5.1f}±{r2_res[v]['ood_long_inner_std']:4.1f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # R3: Zero-Spike RoPE -> Spin(4) Continual-Pretraining Warm-Start Proof
    # ------------------------------------------------------------------
    print("\n=== Task R3: Zero-Spike RoPE -> Spin(4) Continual Pretraining Proof ===", flush=True)
    # Stage 1 base corpus: depth-0/1 lexical scopes (RoPE pretraining)
    # Stage 2 continual adaptation corpus: 80% base + 20% few-shot depth-2 outer/middle examples
    r3_base_train = make_r2_dataset(600, seed=300, mode="train_id")
    r3_few_d2_out = make_r2_dataset(75, seed=301, mode="ood_depth2_outer")
    r3_few_d2_mid = make_r2_dataset(75, seed=302, mode="ood_depth2_middle")
    # Build padded mixed Stage-2 continual corpus
    def _concat_padded(batches: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
        max_t = max(b[0].shape[1] for b in batches)
        ids_list, pos_list, y_list = [], [], []
        for bi, bp, by in batches:
            if bi.shape[1] < max_t:
                pad = torch.full((bi.shape[0], max_t - bi.shape[1]), PAD_ID, dtype=torch.long)
                bi = torch.cat((bi, pad), dim=1)
            ids_list.append(bi)
            pos_list.append(bp)
            y_list.append(by)
        return torch.cat(ids_list, dim=0), torch.cat(pos_list, dim=0), torch.cat(y_list, dim=0)

    r3_stage2_train = _concat_padded([r3_base_train, r3_few_d2_out, r3_few_d2_mid])
    r3_eval_base = make_r2_dataset(200, seed=305, mode="train_id")
    r3_eval_d2_out = make_r2_dataset(200, seed=306, mode="ood_depth2_outer")
    r3_eval_d2_mid = make_r2_dataset(200, seed=307, mode="ood_depth2_middle")
    r3_eval_long = make_r2_dataset(200, seed=308, mode="ood_long_inner")

    r3_branches = ["continued_rope", "warmstart_abelian", "warmstart_spin4_taha"]
    r3_accum = {b: {"step0_ce_delta": [], "base_acc": [], "d2_out_acc": [], "d2_mid_acc": [], "long_acc": []} for b in r3_branches}
    pretrain_base_accs = []

    for sd in seeds:
        torch.manual_seed(sd)
        rope_ckpt = PositionalProbeLM("rope_tx")
        _train_model(rope_ckpt, r3_base_train, steps=160, batch_size=32, lr=3e-3, curv_weight=0.0, seed=sd + 3000)
        base_acc0, base_ce0 = _eval_acc_ce(rope_ckpt, r3_eval_base)
        pretrain_base_accs.append(base_acc0)

        # Clone exact pretrained RoPE weights into 3 identical-budget continual branches
        import copy
        m_rope = copy.deepcopy(rope_ckpt)
        m_abel = clone_rope_to_spin4(rope_ckpt, abelian_only=True)
        m_s4 = clone_rope_to_spin4(rope_ckpt, abelian_only=False)

        for name, mdl, cw in [
            ("continued_rope", m_rope, 0.0),
            ("warmstart_abelian", m_abel, 0.0),
            ("warmstart_spin4_taha", m_s4, 0.01),
        ]:
            _, ce_step0 = _eval_acc_ce(mdl, r3_eval_base)
            r3_accum[name]["step0_ce_delta"].append(abs(ce_step0 - base_ce0))
            _train_model(mdl, r3_stage2_train, steps=100, batch_size=32, lr=1.5e-3, curv_weight=cw, seed=sd + 4000)
            r3_accum[name]["base_acc"].append(_eval_acc_ce(mdl, r3_eval_base)[0])
            r3_accum[name]["d2_out_acc"].append(_eval_acc_ce(mdl, r3_eval_d2_out)[0])
            r3_accum[name]["d2_mid_acc"].append(_eval_acc_ce(mdl, r3_eval_d2_mid)[0])
            r3_accum[name]["long_acc"].append(_eval_acc_ce(mdl, r3_eval_long)[0])

    r3_res: Dict[str, Dict] = {
        "stage1_rope_base_acc": round(float(np.mean(pretrain_base_accs)), 2),
        "branches": {},
    }
    for name in r3_branches:
        a = r3_accum[name]
        r3_res["branches"][name] = {
            "max_step0_ce_delta": float(max(a["step0_ce_delta"])),
            "base_retention_acc": round(float(np.mean(a["base_acc"])), 2),
            "base_retention_std": round(float(np.std(a["base_acc"])), 2),
            "d2_outer_acc": round(float(np.mean(a["d2_out_acc"])), 2),
            "d2_outer_std": round(float(np.std(a["d2_out_acc"])), 2),
            "d2_middle_acc": round(float(np.mean(a["d2_mid_acc"])), 2),
            "d2_middle_std": round(float(np.std(a["d2_mid_acc"])), 2),
            "long_inner_acc": round(float(np.mean(a["long_acc"])), 2),
            "long_inner_std": round(float(np.std(a["long_acc"])), 2),
        }
        b = r3_res["branches"][name]
        print(
            f"  R3 {name:<21} | dCE0={b['max_step0_ce_delta']:.2e} | Base={b['base_retention_acc']:5.1f} "
            f"| D2-Out={b['d2_outer_acc']:5.1f}±{b['d2_outer_std']:4.1f} | D2-Mid={b['d2_middle_acc']:5.1f}±{b['d2_middle_std']:4.1f} | Long={b['long_inner_acc']:5.1f}",
            flush=True,
        )

    payload = {
        "benchmark": "v0.5.0 RULER Length Extrapolation, Nested Lexical Scope & Zero-Spike Continual Warm-Start",
        "seeds": seeds,
        "param_counts": param_counts,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "r1_ruler_variable_tracking": {"lengths": r1_lengths, "models": r1_res},
        "r2_nested_lexical_scope": {"models": r2_res},
        "r3_continual_warmstart": r3_res,
    }
    out_path = ROOT / "benchmarks" / "results" / "v050_ruler_warmstart_benchmarks.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved RULER & Warm-Start benchmark results to {out_path} ({payload['wall_seconds']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_benchmark()
