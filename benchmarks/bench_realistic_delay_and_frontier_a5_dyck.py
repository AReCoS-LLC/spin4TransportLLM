#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.7.0 Phase 2 Frontier Benchmarks — Realistic Multi-Token Physical Delays (d=1..128)
and Mathematical Frontier Failures of Transformers & Diagonal SSMs (Mamba-2):

  Part A: Exact FP64 Control-Theory Audits:
    1. Dimensional Scale-Invariant Multi-Timescale Riccati Head Bank (d = 0..128 tokens)
    2. Exact Discrete Smith-Predictor / d-Step Finite-Spectrum Compensation (d = 0..32 + mismatch)

  Bench D1: Realistic Multi-Token Delayed-Cue Non-Commutative Register Override
    - Train on short delays d in {2, 4, 6, 8} tokens (T <= 32).
    - Zero-shot OOD evaluation at realistic delays d in {4, 8, 16, 32, 64} tokens (up to T=142, ~5x OOD).

  Bench F1a: Non-Solvable Simple Group Word Problem A_5 subset SO(4) = Spin(4)/{+-1}
    - Exact NC^1-complete barrier (Barrington 1989; Merrill et al. ICML 2024; PaTH NeurIPS 2025).
    - A_5's standard 4D simplex irrep lives natively inside SO(4) = (SU(2)_L x SU(2)_R)/{+-1},
      provably outside TC^0 (RoPE/ALiBi) and outside Abelian/solvable diagonal SSMs (SO(2)).
    - Train on lengths L in [4, 12]; zero-shot OOD final-state evaluation at L = 24 (2x), 48 (4x), 96 (8x).

  Bench F1b: Deep Nested Dyck-k Pushdown Stack & Outer-Binding Recall
    - Train strictly on shallow depths D in {1, 2} with noisy filler tokens.
    - Zero-shot OOD evaluation at unseen deep nesting D = 4 (2x depth) and D = 6 (3x depth, ~4x length).

Strict scientific discipline:
  - 3 seeds (11, 22, 33), torch.set_num_threads(1) for clean CPU parity.
  - Strict parameter parity: params(RoPE) >= params(ALiBi) >= params(largest Spin(4) variant).
  - Exact zero weight decay on all 1D/norm/bias/controller gains via build_zero_wd_param_groups.
  - Brutal honesty: all variants (including Spin(4) Group vs Multi-Scale OBLTR vs Hybrid) reported cleanly.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    Spin4TransformerBlock,
    apply_rope_so2,
    build_alibi_bias,
    build_zero_wd_param_groups,
    multiscale_realistic_delay_audit,
    smith_predictor_delay_audit,
)
from sys_metrics import PhaseResourceMonitor, collect_environment_disclosure

SEEDS = (11, 22, 33)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ===========================================================================
# Shared Parameter-Matched 2-Layer Causal Transformer Backbone
# ===========================================================================
class _StandardCausalBlock(nn.Module):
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


class FrontierProbeLM(nn.Module):
    """Parameter-matched 2-layer causal model supporting RoPE, ALiBi, Abelian SO(2),
    Pure Lie-Group Spin(4), Single-Scale LQR-OBLTR, Multi-Scale LQR-OBLTR, and Hybrid Group+OBLTR.
    """

    def __init__(
        self,
        variant: str,
        vocab_size: int,
        num_classes: int,
        *,
        pad_id: int = 0,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff_base: int = 128,
        bivector_rank: int = 12,
        spin4_block_fraction: float = 0.5,
    ):
        super().__init__()
        self.variant = variant
        self.pad_id = pad_id
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)

        # Strict parameter parity: boost RoPE/ALiBi FFN so params(RoPE) >= params(largest Spin(4))
        n_blk = max(1, int(round((d_model // n_heads // 4) * spin4_block_fraction)))
        n_gen = n_heads * n_blk * 6
        extra_per_block = d_model * bivector_rank + bivector_rank * n_gen + n_gen + 8 * n_heads + 4
        d_ff_std = d_ff_base + int(math.ceil(extra_per_block / float(2 * d_model + 1)))

        blocks: List[nn.Module] = []
        for li in range(n_layers):
            if variant == "rope_tx":
                blocks.append(_StandardCausalBlock(d_model, n_heads, d_ff_std, mode="rope"))
            elif variant == "alibi_tx":
                blocks.append(_StandardCausalBlock(d_model, n_heads, d_ff_std, mode="alibi"))
            elif variant == "abelian_so2_tx":
                blk = Spin4TransformerBlock(
                    d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                    abelian_only=True, spin4_block_fraction=spin4_block_fraction,
                    dynamics_mode="static", interaction_picture=True,
                )
                nn.init.normal_(blk.attn.biv_up.weight, std=0.05)
                blocks.append(blk)
            elif variant == "spin4_group_ip":
                blk = Spin4TransformerBlock(
                    d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                    spin4_block_fraction=spin4_block_fraction,
                    dynamics_mode="static", interaction_picture=True,
                )
                nn.init.normal_(blk.attn.biv_up.weight, std=0.05)
                blocks.append(blk)
            elif variant == "spin4_single_scale_obltr":
                blk = Spin4TransformerBlock(
                    d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                    spin4_block_fraction=spin4_block_fraction,
                    dynamics_mode="lqr_obltr", interaction_picture=True,
                    multiscale_delay=False,
                )
                nn.init.normal_(blk.attn.biv_up.weight, std=0.05)
                blocks.append(blk)
            elif variant == "spin4_multiscale_obltr":
                blk = Spin4TransformerBlock(
                    d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                    spin4_block_fraction=spin4_block_fraction,
                    dynamics_mode="lqr_obltr", interaction_picture=True,
                    multiscale_delay=True, max_delay_scale=40.0,
                )
                nn.init.normal_(blk.attn.biv_up.weight, std=0.05)
                blocks.append(blk)
            elif variant == "spin4_hybrid_group_obltr":
                # Layer 0: Exact non-commutative Lie-group integrator; Layer 1: Multi-scale LQR-OBLTR control
                dmode = "static" if li == 0 else "lqr_obltr"
                blk = Spin4TransformerBlock(
                    d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                    spin4_block_fraction=spin4_block_fraction,
                    dynamics_mode=dmode, interaction_picture=True,
                    multiscale_delay=(dmode == "lqr_obltr"), max_delay_scale=40.0,
                )
                nn.init.normal_(blk.attn.biv_up.weight, std=0.05)
                blocks.append(blk)
            else:
                raise ValueError(f"Unknown variant: {variant}")

        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes, bias=False)

    def forward(self, ids: torch.Tensor, *, return_curvature: bool = False):
        x = self.tok_emb(ids)
        c_sum = x.new_tensor(0.0)
        n_s4 = 0
        for blk in self.blocks:
            if return_curvature and isinstance(blk, Spin4TransformerBlock):
                x, c = blk(x, return_curvature=True)
                c_sum = c_sum + c
                n_s4 += 1
            else:
                x = blk(x)
        logits = self.head(self.ln_f(x))
        if return_curvature:
            return logits, c_sum / float(max(n_s4, 1))
        return logits


def _verify_param_parity(variants: Sequence[str], vocab_size: int, num_classes: int, **kw) -> Dict[str, int]:
    counts = {v: sum(p.numel() for p in FrontierProbeLM(v, vocab_size, num_classes, **kw).parameters()) for v in variants}
    max_s4 = max(c for v, c in counts.items() if "spin4" in v or "abelian" in v)
    for base_v in ("rope_tx", "alibi_tx"):
        if base_v in counts:
            assert counts[base_v] >= max_s4, f"Param parity violated: {base_v}={counts[base_v]} < {max_s4}"
    return counts


# ===========================================================================
# Bench D1: Realistic Multi-Token Delayed-Cue Structural Override (d = 4..64)
# ===========================================================================
D1_VOCAB = [
    "PAD", "BOS", "REG_A", "REG_B", "REG_C",
    "V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7",
    "HOLD", "SWAP_AB", "SWAP_BC",
    "N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7",
    "Q_A", "Q_B", "Q_C",
]
D1_TOK = {t: i for i, t in enumerate(D1_VOCAB)}
D1_VALS = [D1_TOK[f"V{i}"] for i in range(8)]
D1_NOISE = [D1_TOK[f"N{i}"] for i in range(8)]


def _make_d1_dataset(n: int, delays: Sequence[int], seed: int) -> List[Tuple[List[int], int]]:
    rng = random.Random(seed)
    items: List[Tuple[List[int], int]] = []
    ops = ("HOLD", "SWAP_AB", "SWAP_BC")
    queries = (("Q_A", 0), ("Q_B", 1), ("Q_C", 2))
    for _ in range(n):
        d = rng.choice(delays)
        vals = rng.sample(range(8), 3)
        state = list(vals)
        seq = [
            D1_TOK["BOS"],
            D1_TOK["REG_A"], D1_VALS[vals[0]],
            D1_TOK["REG_B"], D1_VALS[vals[1]],
            D1_TOK["REG_C"], D1_VALS[vals[2]],
        ]
        # Span 1 of noisy distractor tokens (length d)
        for j in range(d):
            seq.append(rng.choice(D1_NOISE) if (j % 3 != 1) else rng.choice(D1_VALS))
        op1 = rng.choice(ops)
        seq.append(D1_TOK[op1])
        if op1 == "SWAP_AB":
            state[0], state[1] = state[1], state[0]
        elif op1 == "SWAP_BC":
            state[1], state[2] = state[2], state[1]

        # Span 2 of noisy distractor tokens (length d)
        for j in range(d):
            seq.append(rng.choice(D1_NOISE) if (j % 3 != 2) else rng.choice(D1_VALS))
        op2 = rng.choice(ops)
        seq.append(D1_TOK[op2])
        if op2 == "SWAP_AB":
            state[0], state[1] = state[1], state[0]
        elif op2 == "SWAP_BC":
            state[1], state[2] = state[2], state[1]

        # Short noisy tail (4 tokens) before query
        for _ in range(4):
            seq.append(rng.choice(D1_NOISE))
        q_tok, q_idx = rng.choice(queries)
        seq.append(D1_TOK[q_tok])
        items.append((seq, state[q_idx]))
    return items


def _collate_last_token(batch: List[Tuple[List[int], int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(len(s) for s, _ in batch)
    x = torch.zeros((len(batch), max_t), dtype=torch.long)
    lens = torch.zeros((len(batch),), dtype=torch.long)
    y = torch.zeros((len(batch),), dtype=torch.long)
    for i, (s, tgt) in enumerate(batch):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        lens[i] = len(s) - 1
        y[i] = tgt
    return x, lens, y


def run_bench_d1_delayed_override() -> Dict[str, Any]:
    print("\n=== [Bench D1] Realistic Multi-Token Delayed-Cue Override (Train d=2..8 -> OOD d=16, 32, 64) ===", flush=True)
    variants = (
        "rope_tx",
        "alibi_tx",
        "abelian_so2_tx",
        "spin4_group_ip",
        "spin4_single_scale_obltr",
        "spin4_multiscale_obltr",
    )
    param_counts = _verify_param_parity(variants, len(D1_VOCAB), 8)
    print(f"  Strict Param Parity (D1): {param_counts}", flush=True)

    eval_delays = (4, 8, 16, 32, 64)
    eval_sets = {d: _make_d1_dataset(160, (d,), seed=7100 + d) for d in eval_delays}
    results: Dict[str, Any] = {"param_counts": param_counts, "eval_delays": list(eval_delays), "variants": {}}

    for v in variants:
        per_seed = []
        for sd in SEEDS:
            _set_seed(sd)
            tr_data = _make_d1_dataset(1200, (2, 4, 6, 8), seed=7000 + sd)
            mdl = FrontierProbeLM(v, len(D1_VOCAB), 8)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.0e-3, weight_decay=0.01))
            n_steps = 280
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
            rng = random.Random(7500 + sd)
            t0 = time.perf_counter()
            mdl.train()
            use_curv = "spin4" in v
            for _ in range(n_steps):
                batch = [tr_data[rng.randrange(len(tr_data))] for _ in range(48)]
                x, lens, y = _collate_last_token(batch)
                opt.zero_grad(set_to_none=True)
                if use_curv:
                    logits, curv = mdl(x, return_curvature=True)
                    loss = F.cross_entropy(logits[torch.arange(len(batch)), lens], y) + 0.005 * curv
                else:
                    logits = mdl(x)
                    loss = F.cross_entropy(logits[torch.arange(len(batch)), lens], y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()

            mdl.eval()
            d_accs: Dict[str, float] = {}
            with torch.no_grad():
                for d in eval_delays:
                    x, lens, y = _collate_last_token(eval_sets[d])
                    pred = mdl(x)[torch.arange(len(y)), lens].argmax(dim=-1)
                    d_accs[str(d)] = round(100.0 * float((pred == y).float().mean().item()), 2)
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - t0, 2), "acc_by_delay": d_accs})

        summary: Dict[str, Any] = {"params": param_counts[v], "per_seed": per_seed}
        for d in eval_delays:
            vals = [r["acc_by_delay"][str(d)] for r in per_seed]
            summary[f"d{d}_mean"] = round(float(np.mean(vals)), 2)
            summary[f"d{d}_std"] = round(float(np.std(vals)), 2)
        ood_vals = [float(np.mean([r["acc_by_delay"][str(d)] for d in (16, 32, 64)])) for r in per_seed]
        summary["ood_16_32_64_mean"] = round(float(np.mean(ood_vals)), 2)
        summary["ood_16_32_64_std"] = round(float(np.std(ood_vals)), 2)
        results["variants"][v] = summary
        print(
            f"  D1 [{v:<25} | p={param_counts[v]:,}] "
            f"d4={summary['d4_mean']:5.1f}% | d8={summary['d8_mean']:5.1f}% | "
            f"OOD d16={summary['d16_mean']:5.1f}% | d32={summary['d32_mean']:5.1f}% | d64={summary['d64_mean']:5.1f}% "
            f"(OOD mean={summary['ood_16_32_64_mean']:5.1f}±{summary['ood_16_32_64_std']:4.1f}%)",
            flush=True,
        )
    return results


# ===========================================================================
# Bench F1a: Non-Solvable Simple Group Word Problem A_5 subset SO(4)
# ===========================================================================
# Exact even permutations of {0, 1, 2, 3, 4} generating ALL 60 elements of A_5:
A5_GENERATORS: List[Tuple[str, Tuple[int, int, int, int, int]]] = [
    ("ID", (0, 1, 2, 3, 4)),
    ("CYC5", (1, 2, 3, 4, 0)),
    ("CYC5_INV", (4, 0, 1, 2, 3)),
    ("DT_01_23", (1, 0, 3, 2, 4)),
    ("DT_12_34", (0, 2, 1, 4, 3)),
    ("CYC3", (2, 0, 1, 3, 4)),
]
A5_VOCAB = ["PAD", "SLOT_0", "SLOT_1", "SLOT_2", "SLOT_3", "SLOT_4"] + [name for name, _ in A5_GENERATORS]
A5_TOK = {t: i for i, t in enumerate(A5_VOCAB)}
A5_PREFIX = [A5_TOK[f"SLOT_{i}"] for i in range(5)]


def _compose_perm(p_new: Tuple[int, ...], p_old: Tuple[int, ...]) -> Tuple[int, ...]:
    """Group product (p_new o p_old)(i) = p_new[p_old[i]]."""
    return tuple(p_new[p_old[i]] for i in range(len(p_old)))


def _verify_a5_closure() -> int:
    seen = {(0, 1, 2, 3, 4)}
    frontier = [(0, 1, 2, 3, 4)]
    gens = [g for _, g in A5_GENERATORS]
    while frontier:
        cur = frontier.pop()
        for g in gens:
            nxt = _compose_perm(g, cur)
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    assert len(seen) == 60, f"Expected |A_5|=60, got {len(seen)}"
    return len(seen)


def _make_a5_dataset(n: int, lengths: Sequence[int], seed: int) -> List[Tuple[List[int], List[int]]]:
    """Generate exact A_5 word-composition sequences with 5-slot prefix + dense per-step state labels."""
    rng = random.Random(seed)
    items: List[Tuple[List[int], List[int]]] = []
    # Sample predominantly non-trivial generators so state evolves continuously
    non_id = list(range(1, len(A5_GENERATORS)))
    for _ in range(n):
        L = rng.choice(lengths)
        seq = list(A5_PREFIX)
        targets = [-100] * 5  # ignore loss on 5 anchor slots
        perm = (0, 1, 2, 3, 4)
        for _ in range(L):
            g_idx = 0 if rng.random() < 0.08 else rng.choice(non_id)
            g_name, g_perm = A5_GENERATORS[g_idx]
            perm = _compose_perm(g_perm, perm)
            seq.append(A5_TOK[g_name])
            targets.append(perm[0])  # exact NC^1-complete Barrington coordinate pi_t(0) in {0..4}
        items.append((seq, targets))
    return items


def _collate_dense(batch: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(len(s) for s, _ in batch)
    x = torch.zeros((len(batch), max_t), dtype=torch.long)
    y = torch.full((len(batch), max_t), -100, dtype=torch.long)
    last_pos = torch.zeros((len(batch),), dtype=torch.long)
    for i, (s, tgt) in enumerate(batch):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        y[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)
        last_pos[i] = len(s) - 1
    return x, y, last_pos


def run_bench_f1a_a5_word_problem() -> Dict[str, Any]:
    order_a5 = _verify_a5_closure()
    print(f"\n=== [Bench F1a] Non-Solvable Simple Group A_5 (|A_5|={order_a5}) Word Problem: Train L=4..12 -> OOD 2x/4x/8x ===", flush=True)
    variants = (
        "rope_tx",
        "alibi_tx",
        "abelian_so2_tx",
        "spin4_group_ip",
        "spin4_multiscale_obltr",
        "spin4_hybrid_group_obltr",
    )
    param_counts = _verify_param_parity(variants, len(A5_VOCAB), 5)
    print(f"  Strict Param Parity (F1a A_5): {param_counts}", flush=True)

    eval_lens = (12, 24, 48, 96)
    eval_sets = {L: _make_a5_dataset(180, (L,), seed=8100 + L) for L in eval_lens}
    results: Dict[str, Any] = {
        "group_order_verified": order_a5,
        "random_chance_pct": 20.0,
        "param_counts": param_counts,
        "eval_lengths": list(eval_lens),
        "variants": {},
    }

    for v in variants:
        per_seed = []
        for sd in SEEDS:
            _set_seed(sd)
            tr_data = _make_a5_dataset(2000, tuple(range(4, 13)), seed=8000 + sd)
            mdl = FrontierProbeLM(v, len(A5_VOCAB), 5)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.5e-3, weight_decay=0.01))
            n_steps = 380
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
            rng = random.Random(8500 + sd)
            t0 = time.perf_counter()
            mdl.train()
            use_curv = "spin4" in v
            for _ in range(n_steps):
                batch = [tr_data[rng.randrange(len(tr_data))] for _ in range(64)]
                x, y, _ = _collate_dense(batch)
                opt.zero_grad(set_to_none=True)
                if use_curv:
                    logits, curv = mdl(x, return_curvature=True)
                    loss = F.cross_entropy(logits.reshape(-1, 5), y.reshape(-1), ignore_index=-100) + 0.002 * curv
                else:
                    logits = mdl(x)
                    loss = F.cross_entropy(logits.reshape(-1, 5), y.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()

            mdl.eval()
            len_metrics: Dict[str, Dict[str, float]] = {}
            with torch.no_grad():
                for L in eval_lens:
                    x, y, last_pos = _collate_dense(eval_sets[L])
                    preds = mdl(x).argmax(dim=-1)
                    # Final-position accuracy at exact OOD length L (uninflated by easy prefix!)
                    idx = torch.arange(len(last_pos))
                    final_acc = 100.0 * float((preds[idx, last_pos] == y[idx, last_pos]).float().mean().item())
                    # All-step accuracy across all positions t = 1..L
                    mask = y != -100
                    all_acc = 100.0 * float((preds[mask] == y[mask]).float().mean().item())
                    len_metrics[str(L)] = {"final_acc": round(final_acc, 2), "all_step_acc": round(all_acc, 2)}
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - t0, 2), "by_length": len_metrics})

        summary: Dict[str, Any] = {"params": param_counts[v], "per_seed": per_seed}
        for L in eval_lens:
            fvals = [r["by_length"][str(L)]["final_acc"] for r in per_seed]
            avals = [r["by_length"][str(L)]["all_step_acc"] for r in per_seed]
            summary[f"L{L}_final_mean"] = round(float(np.mean(fvals)), 2)
            summary[f"L{L}_final_std"] = round(float(np.std(fvals)), 2)
            summary[f"L{L}_all_mean"] = round(float(np.mean(avals)), 2)
        results["variants"][v] = summary
        print(
            f"  F1a A_5 [{v:<25} | p={param_counts[v]:,}] "
            f"ID L12={summary['L12_final_mean']:5.1f}% | "
            f"2x L24={summary['L24_final_mean']:5.1f}±{summary['L24_final_std']:4.1f}% | "
            f"4x L48={summary['L48_final_mean']:5.1f}±{summary['L48_final_std']:4.1f}% | "
            f"8x L96={summary['L96_final_mean']:5.1f}±{summary['L96_final_std']:4.1f}%",
            flush=True,
        )
    return results


# ===========================================================================
# Bench F1b: Deep Nested Dyck-k Pushdown Stack & Outer-Binding Recall (OOD D=4, 6)
# ===========================================================================
DYCK_VOCAB = [
    "PAD", "BOS",
    "OPEN_0", "CLOSE_0", "OPEN_1", "CLOSE_1", "OPEN_2", "CLOSE_2",
    "V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7",
    "F0", "F1", "F2", "F3", "F4", "F5",
    "QUERY_ACTIVE",
]
DYCK_TOK = {t: i for i, t in enumerate(DYCK_VOCAB)}
DYCK_VALS = [DYCK_TOK[f"V{i}"] for i in range(8)]
DYCK_FILL = [DYCK_TOK[f"F{i}"] for i in range(6)]


def _make_dyck_dataset(n: int, depths: Sequence[int], seed: int) -> List[Tuple[List[int], int]]:
    """Build nested Dyck-3 pushdown scope traces with bound values + inner noisy fillers.
    Pushes D nested frames (with distinct values), then pops down to a surviving outer frame
    (depth 0 or depth 1) and queries the restored outer value!
    """
    rng = random.Random(seed)
    items: List[Tuple[List[int], int]] = []
    for _ in range(n):
        D = rng.choice(depths)
        # Choose target surviving depth: 0 (outermost) or 1 (if D >= 2)
        target_depth = 0 if (D == 1 or rng.random() < 0.65) else 1
        vals = rng.sample(range(8), min(8, D + 1))
        if len(vals) < D + 1:
            vals.extend(rng.choices(range(8), k=(D + 1 - len(vals))))
        btypes = [rng.randrange(3) for _ in range(D + 1)]

        seq = [DYCK_TOK["BOS"]]
        # Push outer + D nested inner scopes
        for lv in range(D + 1):
            seq.append(DYCK_TOK[f"OPEN_{btypes[lv]}"])
            seq.append(DYCK_VALS[vals[lv]])
            n_fill = rng.randint(2, 3)
            for _ in range(n_fill):
                seq.append(rng.choice(DYCK_FILL))
        # Pop nested inner scopes back down to target_depth (strict LIFO order)
        for lv in range(D, target_depth, -1):
            seq.append(DYCK_TOK[f"CLOSE_{btypes[lv]}"])
            for _ in range(rng.randint(1, 2)):
                seq.append(rng.choice(DYCK_FILL))
        seq.append(DYCK_TOK["QUERY_ACTIVE"])
        items.append((seq, vals[target_depth]))
    return items


def run_bench_f1b_deep_dyck() -> Dict[str, Any]:
    print("\n=== [Bench F1b] Deep Nested Dyck-3 Stack & Outer-Binding Recall (Train D=1..2 -> OOD D=4, 6) ===", flush=True)
    variants = (
        "rope_tx",
        "alibi_tx",
        "abelian_so2_tx",
        "spin4_group_ip",
        "spin4_multiscale_obltr",
        "spin4_hybrid_group_obltr",
    )
    param_counts = _verify_param_parity(variants, len(DYCK_VOCAB), 8)
    print(f"  Strict Param Parity (F1b Dyck): {param_counts}", flush=True)

    eval_depths = (2, 4, 6)
    eval_sets = {D: _make_dyck_dataset(180, (D,), seed=9100 + D) for D in eval_depths}
    results: Dict[str, Any] = {
        "random_chance_pct": 12.5,
        "param_counts": param_counts,
        "eval_depths": list(eval_depths),
        "variants": {},
    }

    for v in variants:
        per_seed = []
        for sd in SEEDS:
            _set_seed(sd)
            tr_data = _make_dyck_dataset(1400, (1, 2), seed=9000 + sd)
            mdl = FrontierProbeLM(v, len(DYCK_VOCAB), 8)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.0e-3, weight_decay=0.01))
            n_steps = 300
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
            rng = random.Random(9500 + sd)
            t0 = time.perf_counter()
            mdl.train()
            use_curv = "spin4" in v
            for _ in range(n_steps):
                batch = [tr_data[rng.randrange(len(tr_data))] for _ in range(48)]
                x, lens, y = _collate_last_token(batch)
                opt.zero_grad(set_to_none=True)
                if use_curv:
                    logits, curv = mdl(x, return_curvature=True)
                    loss = F.cross_entropy(logits[torch.arange(len(batch)), lens], y) + 0.005 * curv
                else:
                    logits = mdl(x)
                    loss = F.cross_entropy(logits[torch.arange(len(batch)), lens], y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()

            mdl.eval()
            d_accs: Dict[str, float] = {}
            with torch.no_grad():
                for D in eval_depths:
                    x, lens, y = _collate_last_token(eval_sets[D])
                    pred = mdl(x)[torch.arange(len(y)), lens].argmax(dim=-1)
                    d_accs[str(D)] = round(100.0 * float((pred == y).float().mean().item()), 2)
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - t0, 2), "acc_by_depth": d_accs})

        summary: Dict[str, Any] = {"params": param_counts[v], "per_seed": per_seed}
        for D in eval_depths:
            vals = [r["acc_by_depth"][str(D)] for r in per_seed]
            summary[f"D{D}_mean"] = round(float(np.mean(vals)), 2)
            summary[f"D{D}_std"] = round(float(np.std(vals)), 2)
        ood_vals = [0.5 * (r["acc_by_depth"]["4"] + r["acc_by_depth"]["6"]) for r in per_seed]
        summary["ood_D4_D6_mean"] = round(float(np.mean(ood_vals)), 2)
        summary["ood_D4_D6_std"] = round(float(np.std(ood_vals)), 2)
        results["variants"][v] = summary
        print(
            f"  F1b Dyck [{v:<25} | p={param_counts[v]:,}] "
            f"ID D2={summary['D2_mean']:5.1f}% | "
            f"OOD D4={summary['D4_mean']:5.1f}±{summary['D4_std']:4.1f}% | "
            f"OOD D6={summary['D6_mean']:5.1f}±{summary['D6_std']:4.1f}% "
            f"(OOD mean={summary['ood_D4_D6_mean']:5.1f}±{summary['ood_D4_D6_std']:4.1f}%)",
            flush=True,
        )
    return results


def main() -> int:
    t0 = time.perf_counter()
    with PhaseResourceMonitor("phase2_delay_a5_dyck") as mon:
        print("=== [Part A] Exact FP64 Realistic Multi-Token Delay & Smith-Predictor Audits ===", flush=True)
        ms_audit = multiscale_realistic_delay_audit(
            delay_scales=(1.0, 4.0, 16.0, 40.0),
            delay_steps=(0, 1, 2, 3, 4, 8, 16, 32, 64, 128),
        )
        for h in ms_audit["heads"]:
            print(
                f"  Head {h['head_index']} (S={h['delay_scale']:4.1f}) | wc={h['omega_c_rad_per_tok']:.5f} | "
                f"PM(0)={h['delay_free_phase_margin_deg']:.2f} deg | DM={h['continuous_delay_margin_tokens']:6.2f} tok | "
                f"max_stable_d={h['max_audited_stable_delay_tokens']} tok",
                flush=True,
            )
        smith_audit = smith_predictor_delay_audit(
            nominal_delays=(0, 4, 8, 16, 32),
            mismatch_deltas=(-2, -1, 0, 1, 2),
        )
        for r in smith_audit["per_delay"]:
            mm = r["mismatch_sensitivity"]
            print(
                f"  Smith d_nom={r['nominal_delay_tokens']:2d} | uncomp rho={r['uncompensated_schur_radius']:.4f} "
                f"({'STAB' if r['uncompensated_stable'] else 'UNST'}) -> Smith rho={r['smith_nominal_schur_radius']:.4f} "
                f"(err={r['finite_spectrum_err']:.1e}) | d-1={mm['-1']['schur_radius']:.4f}, d+1={mm['1']['schur_radius']:.4f}, "
                f"d+2={mm['2']['schur_radius']:.4f}",
                flush=True,
            )

        bench_d1 = run_bench_d1_delayed_override()
        bench_f1a = run_bench_f1a_a5_word_problem()
        bench_f1b = run_bench_f1b_deep_dyck()

    payload = {
        "benchmark": "v0.7.0 Phase 2: Realistic Multi-Token Delays (d=1..128), Smith Predictor, Bench D1, A_5 Word Problem & Deep Dyck-3",
        "environment": collect_environment_disclosure(ROOT),
        "multiscale_realistic_delay_audit": ms_audit,
        "smith_predictor_delay_audit": smith_audit,
        "bench_d1_delayed_override": bench_d1,
        "bench_f1a_a5_non_solvable_word_problem": bench_f1a,
        "bench_f1b_deep_nested_dyck3_stack": bench_f1b,
        "resource_monitor": mon.summary(),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out = ROOT / "benchmarks" / "results" / "v070_phase2_delay_a5_dyck_benchmarks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 Delay + A_5 + Dyck Benchmarks to {out} ({payload['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
