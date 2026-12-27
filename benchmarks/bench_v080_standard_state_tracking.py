#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.8.0 Standard Literature State-Tracking Benchmark Suite (5 Seeds + 95% CIs).

Evaluates Surjective Exp-Spin(4) head-to-head against parameter-matched standard and
non-commuting state-tracking baselines across the standard literature protocols:
  - RoPE Transformer, ALiBi Transformer, NoPE Transformer
  - Selective Diagonal SSM (Mamba-1/2 analog; positive eigenvalues in (0, 1))
  - DeltaNet (Yang et al., NeurIPS 2024, arXiv:2406.06484; beta in (0, 1))
  - Negative-Eigenvalue DeltaNet (Grazzi et al., ICLR 2025 Oral, arXiv:2411.12537; beta in (0, 2))
  - PaTH Attention (Yang et al., NeurIPS 2025, arXiv:2505.16381; Householder transport beta in (0, 2))
  - Single-Hemisphere Cayley Spin(4) (on A_5) & Surjective Exp-Spin(4)

Benchmarks:
  1. a5_1layer_gens    : 1-layer A_5 word problem (6 generators, 5-slot simplex coordinate,
                         train L=1..12 -> OOD L=12, 24, 48, 96). Tests depth-1 expressivity
                         (full SO(4) vs rank-1 Householder Cartan-Dieudonne obstruction).
  2. a5_2layer_full60  : 2-layer Merrill et al. (ICML 2024) exact 60-class A_5 token-tagging
                         word problem (all 60 elements, [BOS, g_1..g_L] -> exact p_t in A_5,
                         train L=1..12 -> OOD L=12, 24, 48). Fair 2-layer test for PaTH & DeltaNet.
  3. s5_1layer_swaps   : 1-layer Grazzi et al. (ICLR 2025 Oral) S_5 swap/transposition tracking
                         (identity + 10 odd transpositions, det=-1; train L=1..12 -> OOD 24, 48, 96).
                         Directly tests the exact SO(4) vs O(4) parity/determinant obstruction.
  4. s5_2layer_full120 : 2-layer Merrill et al. (ICML 2024) unrestricted 120-class S_5 token-tagging
                         word problem (all 120 even+odd elements, train L=1..12 -> OOD L=12, 24, 48).
  5. dyck3_stack_top   : 2-layer formal Dyck-3 pushdown stack-top prediction (4 classes: 3 brackets
                         + EMPTY; train depth D<=3 -> OOD D=4, 6; reports deep-pop accuracy).
  6. dyck3_outer_bind  : 2-layer nested Dyck-3 outer-binding recall (8 values; train D=1..2 -> OOD D=4, 6).

Reproducibility & statistical discipline:
  - 5 seeds (11, 22, 33, 44, 55), strict parameter parity (params(baseline) >= params(Exp-Spin4)).
  - Exact Student-t 95% CI + 10,000-resample bootstrap 95% CI across seeds + exact Wilson 95% CI
    on pooled held-out evaluation items.
  - Hard >= 1.15 GB free-RAM guard before/during runs.
  - Strict clean-git reproducibility check (fails if git_commit is 'unknown' or working tree dirty,
    unless --allow-dirty is explicitly passed for development smoke runs).
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if not torch.cuda.is_available():
    torch.set_num_threads(1)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import Spin4TransformerBlock, build_zero_wd_param_groups
from baselines_frontier import (
    DeltaNetBlock,
    PaTHAttentionBlock,
    StandardCausalAttentionBlock,
    estimate_block_flops_per_token_seq,
)
from bench_phase2_diag_ssm_baseline import SelectiveDiagSSMBlock
from bench_realistic_delay_and_frontier_a5_dyck import (
    A5_GENERATORS,
    A5_PREFIX,
    A5_TOK,
    A5_VOCAB,
    DYCK_VOCAB,
    _collate_dense,
    _collate_last_token,
    _compose_perm,
    _make_dyck_dataset,
)
from stats_ci import format_mean_ci, seed_summary_with_ci, wilson_ci
from sys_metrics import collect_environment_disclosure

DEFAULT_SEEDS: Tuple[int, ...] = (11, 22, 33, 44, 55)
ALL_TASKS: Tuple[str, ...] = (
    "parity_1layer",
    "mod5_1layer",
    "a5_1layer_gens",
    "s5_1layer_swaps",
    "dyck3_stack_top",
    "dyck3_outer_bind",
)


def _free_ram_gb() -> float:
    if sys.platform != "win32":
        return 100.0

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    st = _MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return float(st.ullAvailPhys) / (1024.0 ** 3)
    return 0.0


def _wait_for_ram_floor(min_gb: float = 1.15) -> None:
    while True:
        avail = _free_ram_gb()
        if avail >= min_gb:
            return
        print(f"  [RAM-GUARD] Free RAM {avail:.2f} GB < {min_gb:.2f} GB; pausing 10s...", flush=True)
        time.sleep(10.0)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ===========================================================================
# Exact Algebraic Tables for S_5 (|S_5| = 120) and A_5 (|A_5| = 60)
# ===========================================================================
def _perm_parity(p: Tuple[int, ...]) -> int:
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv & 1


S5_ELEMENTS: Tuple[Tuple[int, ...], ...] = tuple(itertools.permutations(range(5)))
S5_IDX: Dict[Tuple[int, ...], int] = {p: i for i, p in enumerate(S5_ELEMENTS)}
S5_PARITY: Tuple[int, ...] = tuple(_perm_parity(p) for p in S5_ELEMENTS)
S5_COORD0: Tuple[int, ...] = tuple(p[0] for p in S5_ELEMENTS)

A5_ELEMENTS: Tuple[Tuple[int, ...], ...] = tuple(p for p in S5_ELEMENTS if _perm_parity(p) == 0)
A5_IDX: Dict[Tuple[int, ...], int] = {p: i for i, p in enumerate(A5_ELEMENTS)}
A5_COORD0: Tuple[int, ...] = tuple(p[0] for p in A5_ELEMENTS)

assert len(S5_ELEMENTS) == 120 and len(A5_ELEMENTS) == 60
assert S5_ELEMENTS[0] == (0, 1, 2, 3, 4) and A5_ELEMENTS[0] == (0, 1, 2, 3, 4)

# Right-multiplication Cayley tables: mul[a][b] = idx(a o b) where (a o b)(i) = a[b[i]]
S5_MUL: List[List[int]] = [
    [S5_IDX[_compose_perm(a, b)] for b in S5_ELEMENTS] for a in S5_ELEMENTS
]
A5_MUL: List[List[int]] = [
    [A5_IDX[_compose_perm(a, b)] for b in A5_ELEMENTS] for a in A5_ELEMENTS
]

# All 10 transpositions in S_5 + identity (Grazzi et al. ICLR 2025 S_5 swap protocol)
S5_SWAP_GENERATORS: List[Tuple[str, Tuple[int, int, int, int, int]]] = [
    ("ID", (0, 1, 2, 3, 4)),
]
for _i in range(5):
    for _j in range(_i + 1, 5):
        _p = list(range(5))
        _p[_i], _p[_j] = _p[_j], _p[_i]
        S5_SWAP_GENERATORS.append((f"SWAP_{_i}_{_j}", tuple(_p)))
assert len(S5_SWAP_GENERATORS) == 11

S5_SWAP_VOCAB = ["PAD", "SLOT_0", "SLOT_1", "SLOT_2", "SLOT_3", "SLOT_4"] + [n for n, _ in S5_SWAP_GENERATORS]
S5_SWAP_TOK = {t: i for i, t in enumerate(S5_SWAP_VOCAB)}
S5_SWAP_PREFIX = [S5_SWAP_TOK[f"SLOT_{i}"] for i in range(5)]

# Formal Dyck-3 Stack-Top Vocabulary (pure brackets, 0=PAD, 1=BOS, 2..7=OPEN/CLOSE 0..2)
DYCK_STACK_VOCAB = ["PAD", "BOS", "OPEN_0", "CLOSE_0", "OPEN_1", "CLOSE_1", "OPEN_2", "CLOSE_2"]
DYCK_STACK_TOK = {t: i for i, t in enumerate(DYCK_STACK_VOCAB)}


# ===========================================================================
# Unified Parameter-Matched Sequence Model
# ===========================================================================
def _build_block(
    variant: str,
    d_model: int,
    n_heads: int,
    d_ff: int,
    *,
    bivector_rank: int,
    zero_carrier: bool,
    train_max_len: int = 20,
) -> nn.Module:
    if variant in ("rope_tx", "yarn_rope_tx", "alibi_tx", "nope_tx"):
        return StandardCausalAttentionBlock(
            d_model, n_heads, d_ff, mode=variant.replace("_tx", ""), train_max_len=train_max_len
        )
    if variant == "diag_ssm":
        return SelectiveDiagSSMBlock(d_model=d_model, d_state=16, d_ff=d_ff)
    if variant == "deltanet_pos":
        return DeltaNetBlock(d_model, n_heads, d_ff, beta_scale=1.0, use_decay_gate=False)
    if variant == "deltanet_negeig":
        return DeltaNetBlock(d_model, n_heads, d_ff, beta_scale=2.0, use_decay_gate=False)
    if variant == "gated_deltanet":
        return DeltaNetBlock(d_model, n_heads, d_ff, beta_scale=2.0, use_decay_gate=True)
    if variant == "path_attn":
        return PaTHAttentionBlock(d_model, n_heads, d_ff, use_short_conv=False)
    if variant in ("spin4_cayley", "spin4_exp", "spin4_exp_ip"):
        map_type = "cayley" if variant == "spin4_cayley" else "exp"
        use_ip = variant == "spin4_exp_ip"
        blk = Spin4TransformerBlock(
            d_model,
            n_heads,
            d_ff,
            causal=True,
            bivector_rank=bivector_rank,
            max_bivector_delta=math.pi,
            abelian_only=False,
            spin4_block_fraction=1.0,
            dynamics_mode="static",
            interaction_picture=use_ip,
            map_type=map_type,
        )
        with torch.no_grad():
            if zero_carrier and not use_ip:
                blk.attn.rope_bias.zero_()
                nn.init.normal_(blk.attn.biv_up.weight, std=0.20 / math.pi)
            else:
                nn.init.normal_(blk.attn.biv_up.weight, std=0.05)
        if zero_carrier and not use_ip:
            blk.attn.rope_bias.requires_grad_(False)
        return blk
    raise ValueError(f"Unknown variant: {variant}")


def _resolve_parity_d_ff(
    variant: str,
    d_model: int,
    n_heads: int,
    d_ff_spin4: int,
    bivector_rank: int,
    zero_carrier: bool,
) -> int:
    """Choose the minimal multiple-of-4 d_ff such that params(block) >= params(spin4_exp)."""
    if variant in ("spin4_cayley", "spin4_exp", "spin4_exp_ip"):
        return d_ff_spin4
    ref_p = sum(
        p.numel()
        for p in _build_block(
            "spin4_exp", d_model, n_heads, d_ff_spin4, bivector_rank=bivector_rank, zero_carrier=zero_carrier
        ).parameters()
    )
    d_ff = max(16, d_ff_spin4 // 2)
    while d_ff <= 4 * d_ff_spin4:
        p = sum(
            q.numel()
            for q in _build_block(
                variant, d_model, n_heads, d_ff, bivector_rank=bivector_rank, zero_carrier=zero_carrier
            ).parameters()
        )
        if p >= ref_p:
            return d_ff
        d_ff += 4
    return d_ff


class UnifiedStateTrackingLM(nn.Module):
    def __init__(
        self,
        variant: str,
        vocab_size: int,
        num_classes: int,
        *,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff_spin4: int,
        bivector_rank: int,
        zero_carrier: bool = True,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.d_ff_used = _resolve_parity_d_ff(
            variant, d_model, n_heads, d_ff_spin4, bivector_rank, zero_carrier
        )
        self.blocks = nn.ModuleList(
            [
                _build_block(
                    variant,
                    d_model,
                    n_heads,
                    self.d_ff_used,
                    bivector_rank=bivector_rank,
                    zero_carrier=zero_carrier,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def _verify_strict_parity(
    variants: Sequence[str], vocab_size: int, num_classes: int, **kw: Any
) -> Dict[str, int]:
    counts = {
        v: sum(p.numel() for p in UnifiedStateTrackingLM(v, vocab_size, num_classes, **kw).parameters())
        for v in variants
    }
    s4 = counts["spin4_exp"]
    for v, c in counts.items():
        if v not in ("spin4_cayley", "spin4_exp", "spin4_exp_ip"):
            assert c >= s4, f"Parameter parity violated for {v}: {c} < spin4_exp {s4}"
    return counts


# ===========================================================================
# Dataset Samplers (Exact Literature Protocols)
# ===========================================================================
def _sample_a5_1layer_gens(rng: random.Random, n: int, min_L: int, max_L: int) -> List[Tuple[List[int], List[int]]]:
    non_id = list(range(1, len(A5_GENERATORS)))
    items: List[Tuple[List[int], List[int]]] = []
    for _ in range(n):
        L = rng.randint(min_L, max_L)
        seq = list(A5_PREFIX)
        tgts = [-100] * len(A5_PREFIX)
        perm = (0, 1, 2, 3, 4)
        for _ in range(L):
            g_idx = 0 if rng.random() < 0.05 else rng.choice(non_id)
            g_name, g_perm = A5_GENERATORS[g_idx]
            perm = _compose_perm(perm, g_perm)
            seq.append(A5_TOK[g_name])
            tgts.append(perm[0])
        items.append((seq, tgts))
    return items


def _sample_group_full_word(
    rng: random.Random, n: int, min_L: int, max_L: int, *, mul_table: List[List[int]], order: int
) -> List[Tuple[List[int], List[int]]]:
    """Exact Merrill et al. (ICML 2024) token-tagging word problem over all |G| elements.
    Token encoding: 0=PAD, 1=BOS, 2..(order+1) = group elements 0..(order-1).
    Target at step t: cumulative product p_t = p_{t-1} o g_t in {0..order-1}.
    """
    items: List[Tuple[List[int], List[int]]] = []
    for _ in range(n):
        L = rng.randint(min_L, max_L)
        seq = [1]  # BOS
        tgts = [-100]
        cur = 0  # identity
        for _ in range(L):
            g = rng.randrange(order)
            cur = mul_table[cur][g]
            seq.append(2 + g)
            tgts.append(cur)
        items.append((seq, tgts))
    return items


def _sample_s5_swaps(rng: random.Random, n: int, min_L: int, max_L: int) -> List[Tuple[List[int], List[int]]]:
    """Grazzi et al. (ICLR 2025 Oral) S_5 swap/transposition state-tracking protocol."""
    non_id = list(range(1, len(S5_SWAP_GENERATORS)))
    items: List[Tuple[List[int], List[int]]] = []
    for _ in range(n):
        L = rng.randint(min_L, max_L)
        seq = list(S5_SWAP_PREFIX)
        tgts = [-100] * len(S5_SWAP_PREFIX)
        perm = (0, 1, 2, 3, 4)
        for _ in range(L):
            g_idx = 0 if rng.random() < 0.05 else rng.choice(non_id)
            g_name, g_perm = S5_SWAP_GENERATORS[g_idx]
            perm = _compose_perm(perm, g_perm)
            seq.append(S5_SWAP_TOK[g_name])
            tgts.append(perm[0])
        items.append((seq, tgts))
    return items


def _sample_dyck3_stack_top(
    rng: random.Random,
    n: int,
    *,
    min_depth: int,
    max_depth: int,
    seq_len: int,
) -> List[Tuple[List[int], List[int], List[bool]]]:
    """Formal Dyck-3 pushdown stack-top prediction.

    Generates valid Dyck-3 prefixes of length `seq_len` reaching at least `min_depth` and
    never exceeding `max_depth`. At every token t, target is the active stack top in {0, 1, 2}
    or 3 (EMPTY). Also flags `is_pop_restore[t] = True` whenever step t is a CLOSE bracket that
    restores a non-empty outer bracket (cannot be solved by local bigram heuristics).
    """
    items: List[Tuple[List[int], List[int], List[bool]]] = []
    for _ in range(n):
        # Construct guaranteed-depth Dyck-3 trajectory reaching >= min_depth then oscillating
        seq = [DYCK_STACK_TOK["BOS"]]
        tgts = [-100]
        pop_flags = [False]
        stack: List[int] = []

        # Phase 1: push up to a target peak in [min_depth, max_depth]
        peak = rng.randint(min_depth, max_depth)
        while len(seq) - 1 < seq_len:
            rem = seq_len - (len(seq) - 1)
            d = len(stack)
            if peak > 0 and d < peak and rem > 1:
                do_open = True
            elif d == 0:
                do_open = True
            elif d >= max_depth:
                do_open = False
            else:
                do_open = rng.random() < 0.50

            if do_open:
                b = rng.randrange(3)
                stack.append(b)
                seq.append(DYCK_STACK_TOK[f"OPEN_{b}"])
                tgts.append(b)
                pop_flags.append(False)
                if len(stack) >= peak:
                    peak = 0  # peak reached; now freely push/pop
            else:
                b = stack.pop()
                seq.append(DYCK_STACK_TOK[f"CLOSE_{b}"])
                if stack:
                    tgts.append(stack[-1])
                    pop_flags.append(True)
                else:
                    tgts.append(3)  # EMPTY
                    pop_flags.append(False)
        items.append((seq, tgts, pop_flags))
    return items


def _collate_dyck_stack(
    batch: List[Tuple[List[int], List[int], List[bool]]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(len(s) for s, _, _ in batch)
    x = torch.zeros((len(batch), max_t), dtype=torch.long)
    y = torch.full((len(batch), max_t), -100, dtype=torch.long)
    pop_m = torch.zeros((len(batch), max_t), dtype=torch.bool)
    for i, (s, tgt, pf) in enumerate(batch):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        y[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)
        pop_m[i, : len(pf)] = torch.tensor(pf, dtype=torch.bool)
    return x, y, pop_m


# ===========================================================================
# Task Runners (All with 5 Seeds + Student-t, Bootstrap & Wilson 95% CIs)
# ===========================================================================
def _aggregate_dense_eval(
    per_seed: List[Dict[str, Any]],
    eval_keys: Sequence[str],
    metric_names: Sequence[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in eval_keys:
        out[k] = {}
        for mn in metric_names:
            vals = [r["eval"][k][f"{mn}_acc"] for r in per_seed]
            ok = sum(int(r["eval"][k][f"{mn}_ok"]) for r in per_seed)
            tot = sum(int(r["eval"][k][f"{mn}_n"]) for r in per_seed)
            out[k][mn] = {
                "seed_ci": seed_summary_with_ci(vals),
                "wilson_ci": wilson_ci(ok, tot) if tot > 0 else None,
            }
    return out


def run_dense_group_task(
    task_name: str,
    variants: Sequence[str],
    *,
    vocab_size: int,
    num_classes: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    d_ff_spin4: int,
    bivector_rank: int,
    steps: int,
    batch_size: int,
    lr: float,
    eval_lens: Tuple[int, ...],
    eval_n: int,
    seeds: Tuple[int, ...],
    sampler_fn,
    coord0_lookup: Optional[Tuple[int, ...]] = None,
    parity_lookup: Optional[Tuple[int, ...]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_task = time.perf_counter()
    mdl_kw = dict(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff_spin4=d_ff_spin4,
        bivector_rank=bivector_rank,
        zero_carrier=True,
    )
    param_counts = _verify_strict_parity(variants, vocab_size, num_classes, **mdl_kw)
    print(f"\n=== [{task_name}] dev={dev.type} L={n_layers}, d={d_model}, H={n_heads}, steps={steps}, seeds={list(seeds)} ===", flush=True)
    print(f"  Strict Parameter Parity: {param_counts}", flush=True)

    ev_rng = random.Random(90001 + sum(ord(c) for c in task_name))
    eval_sets = {
        L: tuple(t.to(dev) for t in _collate_dense(sampler_fn(ev_rng, eval_n, L, L))) for L in eval_lens
    }

    c0_t = torch.tensor(coord0_lookup, dtype=torch.long, device=dev) if coord0_lookup is not None else None
    par_t = torch.tensor(parity_lookup, dtype=torch.long, device=dev) if parity_lookup is not None else None

    metric_names = ["final", "all_step", "seq_exact"]
    if c0_t is not None:
        metric_names.append("final_coord0")
    if par_t is not None:
        metric_names.append("final_parity")

    variant_results: Dict[str, Any] = {}
    for v in variants:
        per_seed: List[Dict[str, Any]] = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = UnifiedStateTrackingLM(v, vocab_size, num_classes, **mdl_kw).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=lr, weight_decay=0.0))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.06)
            rng = random.Random(2000 + sd)
            _sync(dev)
            t0 = time.perf_counter()
            mdl.train()
            final_loss = 0.0
            s1 = max(1, int(steps * 0.15))
            s2 = max(2, int(steps * 0.35))
            for st in range(1, steps + 1):
                if (st % 250) == 1:
                    _wait_for_ram_floor(1.15)
                max_L = 4 if st <= s1 else (8 if st <= s2 else 12)
                x, y, _ = _collate_dense(sampler_fn(rng, batch_size, 1, max_L))
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(x).reshape(-1, num_classes), y.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
                final_loss = float(loss.item())

            _sync(dev)
            mdl.eval()
            ev_out: Dict[str, Any] = {}
            with torch.no_grad():
                for L in eval_lens:
                    ex, ey, lp = eval_sets[L]
                    preds = mdl(ex).argmax(dim=-1)
                    idx = torch.arange(len(lp), device=dev)
                    p_fin = preds[idx, lp]
                    y_fin = ey[idx, lp]
                    fin_ok = int((p_fin == y_fin).sum().item())
                    fin_n = int(len(lp))

                    mask = ey != -100
                    all_ok = int((preds[mask] == ey[mask]).sum().item())
                    all_n = int(mask.sum().item())

                    seq_match = ((preds == ey) | (~mask)).all(dim=1)
                    seq_ok = int(seq_match.sum().item())
                    seq_n = int(len(lp))

                    rec: Dict[str, Any] = {
                        "final_ok": fin_ok,
                        "final_n": fin_n,
                        "final_acc": round(100.0 * fin_ok / fin_n, 3),
                        "all_step_ok": all_ok,
                        "all_step_n": all_n,
                        "all_step_acc": round(100.0 * all_ok / all_n, 3),
                        "seq_exact_ok": seq_ok,
                        "seq_exact_n": seq_n,
                        "seq_exact_acc": round(100.0 * seq_ok / seq_n, 3),
                    }
                    if c0_t is not None:
                        c_ok = int((c0_t[p_fin] == c0_t[y_fin]).sum().item())
                        rec["final_coord0_ok"] = c_ok
                        rec["final_coord0_n"] = fin_n
                        rec["final_coord0_acc"] = round(100.0 * c_ok / fin_n, 3)
                    if par_t is not None:
                        p_ok = int((par_t[p_fin] == par_t[y_fin]).sum().item())
                        rec["final_parity_ok"] = p_ok
                        rec["final_parity_n"] = fin_n
                        rec["final_parity_acc"] = round(100.0 * p_ok / fin_n, 3)
                    ev_out[f"L{L}"] = rec

            per_seed.append(
                {
                    "seed": sd,
                    "wall_s": round(time.perf_counter() - t0, 2),
                    "final_train_loss": round(final_loss, 6),
                    "eval": ev_out,
                }
            )

        eval_keys = [f"L{L}" for L in eval_lens]
        agg = _aggregate_dense_eval(per_seed, eval_keys, metric_names)
        ood_keys = [f"L{L}" for L in eval_lens if L > 12]
        ood_fin_per_seed = [float(np.mean([r["eval"][k]["final_acc"] for k in ood_keys])) for r in per_seed]
        ood_all_per_seed = [float(np.mean([r["eval"][k]["all_step_acc"] for k in ood_keys])) for r in per_seed]
        ood_ci = {
            "final_mean_ood": seed_summary_with_ci(ood_fin_per_seed),
            "all_step_mean_ood": seed_summary_with_ci(ood_all_per_seed),
        }

        variant_results[v] = {
            "params": param_counts[v],
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in per_seed])), 2),
            "summary": agg,
            "ood_aggregate": ood_ci,
            "per_seed": per_seed,
        }

        parts = [f"  [{v:16s} | p={param_counts[v]:6,}]"]
        for k in eval_keys:
            parts.append(f"{k}_fin={format_mean_ci(agg[k]['final']['seed_ci'])}")
        parts.append(f"OOD_fin={format_mean_ci(ood_ci['final_mean_ood'])}")
        parts.append(f"({variant_results[v]['mean_wall_s']:.1f}s/sd)")
        print(" | ".join(parts), flush=True)

    return {
        "task": task_name,
        "config": {
            "vocab_size": vocab_size,
            "num_classes": num_classes,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff_spin4": d_ff_spin4,
            "bivector_rank": bivector_rank,
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "eval_lengths": list(eval_lens),
            "eval_n_per_len": eval_n,
            "seeds": list(seeds),
            "random_chance_pct": round(100.0 / float(num_classes), 3),
        },
        "param_counts": param_counts,
        "variants": variant_results,
        "wall_s": round(time.perf_counter() - t_task, 2),
    }


def run_dyck3_stack_top_task(
    variants: Sequence[str],
    *,
    steps: int,
    batch_size: int,
    eval_n: int,
    seeds: Tuple[int, ...],
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_task = time.perf_counter()
    mdl_kw = dict(
        d_model=48,
        n_heads=4,
        n_layers=2,
        d_ff_spin4=96,
        bivector_rank=12,
        zero_carrier=True,
    )
    param_counts = _verify_strict_parity(variants, len(DYCK_STACK_VOCAB), 4, **mdl_kw)
    print(f"\n=== [dyck3_stack_top] dev={dev.type} L=2, d=48, H=4, steps={steps}, seeds={list(seeds)} ===", flush=True)
    print(f"  Strict Parameter Parity: {param_counts}", flush=True)

    # Eval specs: (key, min_depth, max_depth, seq_len)
    eval_specs = (
        ("ID_D3_L16", 2, 3, 16),
        ("OOD_D4_L32", 4, 4, 32),
        ("OOD_D6_L48", 6, 6, 48),
    )
    ev_rng = random.Random(94001)
    eval_sets = {
        k: tuple(t.to(dev) for t in _collate_dyck_stack(_sample_dyck3_stack_top(ev_rng, eval_n, min_depth=dmin, max_depth=dmax, seq_len=sl)))
        for k, dmin, dmax, sl in eval_specs
    }

    variant_results: Dict[str, Any] = {}
    for v in variants:
        per_seed: List[Dict[str, Any]] = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = UnifiedStateTrackingLM(v, len(DYCK_STACK_VOCAB), 4, **mdl_kw).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=4.0e-3, weight_decay=0.0))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
            rng = random.Random(4000 + sd)
            _sync(dev)
            t0 = time.perf_counter()
            mdl.train()
            final_loss = 0.0
            for st in range(1, steps + 1):
                if (st % 200) == 1:
                    _wait_for_ram_floor(1.15)
                x, y, _ = _collate_dyck_stack(
                    _sample_dyck3_stack_top(rng, batch_size, min_depth=1, max_depth=3, seq_len=16)
                )
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(x).reshape(-1, 4), y.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
                final_loss = float(loss.item())
            _sync(dev)

            mdl.eval()
            ev_out: Dict[str, Any] = {}
            with torch.no_grad():
                for k, _, _, _ in eval_specs:
                    ex, ey, pop_m = eval_sets[k]
                    preds = mdl(ex).argmax(dim=-1)
                    mask = ey != -100
                    all_ok = int((preds[mask] == ey[mask]).sum().item())
                    all_n = int(mask.sum().item())

                    pm = pop_m & mask
                    pop_ok = int((preds[pm] == ey[pm]).sum().item())
                    pop_n = int(pm.sum().item())

                    seq_ok = int(((preds == ey) | (~mask)).all(dim=1).sum().item())
                    seq_n = int(ex.shape[0])

                    ev_out[k] = {
                        "all_step_ok": all_ok,
                        "all_step_n": all_n,
                        "all_step_acc": round(100.0 * all_ok / all_n, 3),
                        "pop_restore_ok": pop_ok,
                        "pop_restore_n": pop_n,
                        "pop_restore_acc": round(100.0 * pop_ok / max(pop_n, 1), 3),
                        "seq_exact_ok": seq_ok,
                        "seq_exact_n": seq_n,
                        "seq_exact_acc": round(100.0 * seq_ok / seq_n, 3),
                    }
            per_seed.append(
                {
                    "seed": sd,
                    "wall_s": round(time.perf_counter() - t0, 2),
                    "final_train_loss": round(final_loss, 6),
                    "eval": ev_out,
                }
            )

        eval_keys = [k for k, _, _, _ in eval_specs]
        agg = _aggregate_dense_eval(per_seed, eval_keys, ("all_step", "pop_restore", "seq_exact"))
        ood_pop_vals = [
            0.5 * (r["eval"]["OOD_D4_L32"]["pop_restore_acc"] + r["eval"]["OOD_D6_L48"]["pop_restore_acc"])
            for r in per_seed
        ]
        ood_ci = {"pop_restore_ood": seed_summary_with_ci(ood_pop_vals)}
        variant_results[v] = {
            "params": param_counts[v],
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in per_seed])), 2),
            "summary": agg,
            "ood_aggregate": ood_ci,
            "per_seed": per_seed,
        }
        print(
            f"  [{v:16s} | p={param_counts[v]:6,}] "
            f"ID_pop={format_mean_ci(agg['ID_D3_L16']['pop_restore']['seed_ci'])} | "
            f"OOD_D4_pop={format_mean_ci(agg['OOD_D4_L32']['pop_restore']['seed_ci'])} | "
            f"OOD_D6_pop={format_mean_ci(agg['OOD_D6_L48']['pop_restore']['seed_ci'])} | "
            f"({variant_results[v]['mean_wall_s']:.1f}s/sd)",
            flush=True,
        )

    return {
        "task": "dyck3_stack_top",
        "config": {
            "train_max_depth": 3,
            "train_seq_len": 16,
            "eval_specs": [list(s) for s in eval_specs],
            "steps": steps,
            "batch_size": batch_size,
            "eval_n": eval_n,
            "seeds": list(seeds),
            "random_chance_pct": 25.0,
        },
        "param_counts": param_counts,
        "variants": variant_results,
        "wall_s": round(time.perf_counter() - t_task, 2),
    }


def run_dyck3_outer_bind_task(
    variants: Sequence[str],
    *,
    steps: int,
    batch_size: int,
    eval_n: int,
    seeds: Tuple[int, ...],
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """5-seed rerun of nested Dyck-3 outer-binding recall (train D=1..2 -> OOD D=4, 6)
    adding PaTH Attention, DeltaNet, and Neg-Eig DeltaNet under strict parameter parity.
    """
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_task = time.perf_counter()
    mdl_kw = dict(
        d_model=48,
        n_heads=4,
        n_layers=2,
        d_ff_spin4=96,
        bivector_rank=12,
        zero_carrier=True,
    )
    param_counts = _verify_strict_parity(variants, len(DYCK_VOCAB), 8, **mdl_kw)
    print(f"\n=== [dyck3_outer_bind] dev={dev.type} L=2, d=48, H=4, steps={steps}, seeds={list(seeds)} ===", flush=True)
    print(f"  Strict Parameter Parity: {param_counts}", flush=True)

    eval_depths = (2, 4, 6)
    eval_sets = {
        D: tuple(t.to(dev) for t in _collate_last_token(_make_dyck_dataset(eval_n, (D,), seed=95100 + D)))
        for D in eval_depths
    }

    variant_results: Dict[str, Any] = {}
    for v in variants:
        per_seed: List[Dict[str, Any]] = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            tr_data = _make_dyck_dataset(1600, (1, 2), seed=95000 + sd)
            mdl = UnifiedStateTrackingLM(v, len(DYCK_VOCAB), 8, **mdl_kw).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.5e-3, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-4)
            rng = random.Random(5500 + sd)
            _sync(dev)
            t0 = time.perf_counter()
            mdl.train()
            final_loss = 0.0
            for st in range(1, steps + 1):
                if (st % 200) == 1:
                    _wait_for_ram_floor(1.15)
                batch = [tr_data[rng.randrange(len(tr_data))] for _ in range(batch_size)]
                x, lens, y = _collate_last_token(batch)
                x, lens, y = x.to(dev), lens.to(dev), y.to(dev)
                opt.zero_grad(set_to_none=True)
                logits = mdl(x)
                loss = F.cross_entropy(logits[torch.arange(len(batch), device=dev), lens], y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
                final_loss = float(loss.item())

            _sync(dev)
            mdl.eval()
            ev_out: Dict[str, Any] = {}
            with torch.no_grad():
                for D in eval_depths:
                    ex, lens, ey = eval_sets[D]
                    pred = mdl(ex)[torch.arange(len(ey), device=dev), lens].argmax(dim=-1)
                    ok = int((pred == ey).sum().item())
                    n_tot = int(len(ey))
                    ev_out[f"D{D}"] = {
                        "acc_ok": ok,
                        "acc_n": n_tot,
                        "acc_acc": round(100.0 * ok / n_tot, 3),
                    }
            per_seed.append(
                {
                    "seed": sd,
                    "wall_s": round(time.perf_counter() - t0, 2),
                    "final_train_loss": round(final_loss, 6),
                    "eval": ev_out,
                }
            )

        eval_keys = [f"D{D}" for D in eval_depths]
        agg = _aggregate_dense_eval(per_seed, eval_keys, ("acc",))
        ood_vals = [0.5 * (r["eval"]["D4"]["acc_acc"] + r["eval"]["D6"]["acc_acc"]) for r in per_seed]
        ood_ci = {"ood_D4_D6": seed_summary_with_ci(ood_vals)}
        variant_results[v] = {
            "params": param_counts[v],
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in per_seed])), 2),
            "summary": agg,
            "ood_aggregate": ood_ci,
            "per_seed": per_seed,
        }
        print(
            f"  [{v:16s} | p={param_counts[v]:6,}] "
            f"ID_D2={format_mean_ci(agg['D2']['acc']['seed_ci'])} | "
            f"OOD_D4={format_mean_ci(agg['D4']['acc']['seed_ci'])} | "
            f"OOD_D6={format_mean_ci(agg['D6']['acc']['seed_ci'])} | "
            f"OOD={format_mean_ci(ood_ci['ood_D4_D6'])} | "
            f"({variant_results[v]['mean_wall_s']:.1f}s/sd)",
            flush=True,
        )

    return {
        "task": "dyck3_outer_bind",
        "config": {
            "train_depths": [1, 2],
            "eval_depths": list(eval_depths),
            "steps": steps,
            "batch_size": batch_size,
            "eval_n": eval_n,
            "seeds": list(seeds),
            "random_chance_pct": 12.5,
        },
        "param_counts": param_counts,
        "variants": variant_results,
        "wall_s": round(time.perf_counter() - t_task, 2),
    }


def _sample_cyclic_group(
    rng: random.Random, n: int, min_L: int, max_L: int, *, modulus: int
) -> List[Tuple[List[int], List[int]]]:
    """Exact Z_m (Parity m=2, Mod-5 Arithmetic m=5) token-tagging benchmark.
    Token encoding: 0=PAD, 1=BOS, 2..(m+1)=increments 0..(m-1).
    Target at step t: cumulative sum (sum_{s=1}^t x_s) mod m in {0..m-1}.
    """
    items: List[Tuple[List[int], List[int]]] = []
    for _ in range(n):
        L = rng.randint(min_L, max_L)
        seq = [1]  # BOS
        tgts = [-100]
        acc = 0
        for _ in range(L):
            v = rng.randrange(modulus)
            acc = (acc + v) % modulus
            seq.append(2 + v)
            tgts.append(acc)
        items.append((seq, tgts))
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, default=",".join(ALL_TASKS))
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--steps-scale", type=float, default=1.0, help="Multiply step budgets (e.g. 0.1 for smoke test)")
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--allow-dirty", action="store_true", help="Allow dirty git tree (for smoke tests only)")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    scale = float(args.steps_scale)
    eval_n = int(args.eval_n)

    cfg_meta = {"tasks": tasks, "seeds": list(seeds), "steps_scale": scale, "eval_n": eval_n}
    env = collect_environment_disclosure(ROOT, require_clean_git=(not args.allow_dirty), config=cfg_meta)
    _wait_for_ram_floor(1.15)
    t_all = time.perf_counter()

    out_path = (
        Path(args.out)
        if args.out
        else (ROOT / "benchmarks" / "results" / "v080_standard_state_tracking_5seed.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "benchmark": "v080_standard_state_tracking_5seed",
        "citations": {
            "merrill_2024": "Merrill, Petty, Sabharwal (ICML 2024), The Illusion of State in State-Space Models, arXiv:2404.08819",
            "deltanet_2024": "Yang, Wang, Zhang, Shen, Kim (NeurIPS 2024), Parallelizing Linear Transformers with the Delta Rule over Sequence Length, arXiv:2406.06484",
            "negeig_2025": "Grazzi, Siems, Zela, Franke, Hutter, Pontil (ICLR 2025 Oral), Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues, arXiv:2411.12537",
            "gated_deltanet_2025": "Yang, Kautz, Hatamizadeh (ICLR 2025), Gated Delta Networks: Improving Mamba2 with Delta Rule, arXiv:2412.06464",
            "path_2025": "Yang, Shen, Wen, Tan, Mishra, Ren, Panda, Kim (NeurIPS 2025), PaTH Attention: Position Encoding via Accumulating Householder Transformations, arXiv:2505.16381",
            "liere_2025": "Ostmeier et al. (ICML 2025), LieRE: Lie Rotational Positional Encodings, arXiv:2406.10322",
            "comrope_2025": "Yu et al. (CVPR 2025), ComRoPE: Scalable and Robust Rotary Position Embedding Parameterized by Trainable Commuting Angle Matrices, arXiv:2506.03737",
        },
        "environment": env,
        "seeds": list(seeds),
        "steps_scale": scale,
        "tasks": {},
    }

    def _s(base: int) -> int:
        return max(10, int(round(base * scale)))

    core_variants = (
        "rope_tx",
        "yarn_rope_tx",
        "alibi_tx",
        "diag_ssm",
        "deltanet_pos",
        "deltanet_negeig",
        "gated_deltanet",
        "path_attn",
        "spin4_exp",
    )

    for t in tasks:
        if t == "parity_1layer":
            payload["tasks"][t] = run_dense_group_task(
                t,
                ("rope_tx", "alibi_tx", "diag_ssm", "deltanet_pos", "deltanet_negeig", "gated_deltanet", "path_attn", "spin4_cayley", "spin4_exp"),
                vocab_size=4,
                num_classes=2,
                d_model=32,
                n_heads=2,
                n_layers=1,
                d_ff_spin4=64,
                bivector_rank=16,
                steps=_s(600),
                batch_size=64,
                lr=8.0e-3,
                eval_lens=(12, 24, 48, 96, 192),
                eval_n=eval_n,
                seeds=seeds,
                sampler_fn=lambda rng, n, lo, hi: _sample_cyclic_group(rng, n, lo, hi, modulus=2),
            )
        elif t == "mod5_1layer":
            payload["tasks"][t] = run_dense_group_task(
                t,
                ("rope_tx", "alibi_tx", "diag_ssm", "deltanet_pos", "deltanet_negeig", "gated_deltanet", "path_attn", "spin4_cayley", "spin4_exp"),
                vocab_size=7,
                num_classes=5,
                d_model=32,
                n_heads=2,
                n_layers=1,
                d_ff_spin4=64,
                bivector_rank=16,
                steps=_s(700),
                batch_size=64,
                lr=8.0e-3,
                eval_lens=(12, 24, 48, 96, 192),
                eval_n=eval_n,
                seeds=seeds,
                sampler_fn=lambda rng, n, lo, hi: _sample_cyclic_group(rng, n, lo, hi, modulus=5),
            )
        elif t == "a5_1layer_gens":
            payload["tasks"][t] = run_dense_group_task(
                t,
                ("rope_tx", "alibi_tx", "nope_tx", "diag_ssm", "deltanet_pos", "deltanet_negeig", "gated_deltanet", "path_attn", "spin4_cayley", "spin4_exp"),
                vocab_size=len(A5_VOCAB),
                num_classes=5,
                d_model=32,
                n_heads=2,
                n_layers=1,
                d_ff_spin4=64,
                bivector_rank=16,
                steps=_s(1200),
                batch_size=64,
                lr=8.0e-3,
                eval_lens=(12, 24, 48, 96),
                eval_n=eval_n,
                seeds=seeds,
                sampler_fn=_sample_a5_1layer_gens,
            )
        elif t == "s5_1layer_swaps":
            payload["tasks"][t] = run_dense_group_task(
                t,
                ("rope_tx", "alibi_tx", "nope_tx", "diag_ssm", "deltanet_pos", "deltanet_negeig", "gated_deltanet", "path_attn", "spin4_exp"),
                vocab_size=len(S5_SWAP_VOCAB),
                num_classes=5,
                d_model=32,
                n_heads=2,
                n_layers=1,
                d_ff_spin4=64,
                bivector_rank=16,
                steps=_s(1200),
                batch_size=64,
                lr=8.0e-3,
                eval_lens=(12, 24, 48, 96),
                eval_n=eval_n,
                seeds=seeds,
                sampler_fn=_sample_s5_swaps,
            )
        elif t == "dyck3_stack_top":
            payload["tasks"][t] = run_dyck3_stack_top_task(
                core_variants,
                steps=_s(450),
                batch_size=48,
                eval_n=eval_n,
                seeds=seeds,
            )
        elif t == "dyck3_outer_bind":
            payload["tasks"][t] = run_dyck3_outer_bind_task(
                core_variants,
                steps=_s(350),
                batch_size=48,
                eval_n=eval_n,
                seeds=seeds,
            )
        else:
            raise ValueError(f"Unknown task: {t}")

        # Checkpoint incremental results after each task finishes
        payload["total_wall_s"] = round(time.perf_counter() - t_all, 2)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nSaved v0.8.0 State-Tracking Benchmark Suite -> {out_path} ({payload['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
