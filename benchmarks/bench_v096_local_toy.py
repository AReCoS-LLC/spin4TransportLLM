#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Fast ~2-3 min local CPU diagnostic for v0.9.6:
Compares 4 parameter-matched 2-layer models (d_model=64, n_heads=2, d_h=32, n=3 seeds):
  1. so4_base         : 1-stage 4x4 Exp-Spin(4) (gen_conv k=4, boundary_gate)
  2. butterfly64_so4  : 2-stage Butterfly cross-block SO(32) (rank 8/stage = 16 total)
  3. so4_forget_gate  : 1-stage Exp-Spin(4) + per-head FP32 scalar forget gate
  4. path_ref         : PyTorch PaTH Householder reference (full 32x32 mixing + conv)

On 2 targeted diagnostic tasks directly testing cross-block capacity & stale-subject erasure:
  - Task 1: Multi-Reset + Nested-Aside Entity Tracking
      "E0 ( E1 ) . E2 ( E3 ) . ... . E_k ? -> E_k" across 16 entities, tested at:
        * 1x (8 sequential resets + nested asides, len ~52)
        * 2x (16 sequential resets + nested asides, len ~104)
  - Task 2: Nested Dyck-3 Extrapolation (1x len 32 -> 2x len 64, depth >= 2 closing accuracy)
"""

from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from baselines_frontier import PaTHAttentionBlock
from spin4_transport import Spin4TransformerBlock
from stats_ci import seed_summary_with_ci

# ---------------------------------------------------------------------------
# Task 1: Multi-Reset + Nested-Aside Entity Tracking (16 entities, 8->16 resets)
# Vocab: 0=PAD, 1..16=ENT_0..ENT_15, 17='(', 18=')', 19='.', 20='?', 21..24=FILLER_0..3
# ---------------------------------------------------------------------------
N_ENT = 16
T_PAD = 0
T_OPEN = 17
T_CLOSE = 18
T_RESET = 19
T_QUERY = 20
T_FILL_START = 21
TASK1_VOCAB = 25


def _gen_multi_reset_aside_sample(rng: random.Random, *, n_resets: int, target_len: int) -> Tuple[List[int], List[int]]:
    """Generate a sequence with `n_resets` sequential subject resets AND nested parenthetical
    asides, supervising exact active-subject prediction at every `?` query (both after `)` pop
    AND after `.` reset AND inside `(` aside, plus the final query after all `n_resets` resets!).
    """
    toks: List[int] = []
    targets: List[int] = []

    def _push(tok: int, tgt: int = -100) -> None:
        toks.append(tok)
        targets.append(tgt)

    for seg in range(n_resets):
        subj = rng.randint(1, N_ENT)
        _push(subj)
        # Optional nested aside (depth 1 or 2) with filler tokens
        if rng.random() < 0.75:
            aside1 = rng.randint(1, N_ENT)
            while aside1 == subj:
                aside1 = rng.randint(1, N_ENT)
            _push(T_OPEN)
            _push(aside1)
            _push(rng.randint(T_FILL_START, TASK1_VOCAB - 1))
            if rng.random() < 0.35:
                aside2 = rng.randint(1, N_ENT)
                _push(T_OPEN)
                _push(aside2)
                _push(T_CLOSE)
            _push(T_CLOSE)
            _push(rng.randint(T_FILL_START, TASK1_VOCAB - 1))
        else:
            _push(rng.randint(T_FILL_START, TASK1_VOCAB - 1))

        # Mid-sequence query occasionally on early segments, ALWAYS on final segment!
        if seg == n_resets - 1:
            # Final segment: 50% query after closing aside (tests pop back to subj after many resets),
            # 50% open a fresh aside and query inside it!
            if rng.random() < 0.35:
                inner = rng.randint(1, N_ENT)
                _push(T_OPEN)
                _push(inner)
                _push(rng.randint(T_FILL_START, TASK1_VOCAB - 1))
                _push(T_QUERY, inner)
            else:
                _push(T_QUERY, subj)
        else:
            if rng.random() < 0.25:
                _push(T_QUERY, subj)
            _push(T_RESET)

    # Pad or trim cleanly to fixed target_len (keeping the final supervised query!)
    if len(toks) > target_len:
        # Keep the suffix ending at the final query so target is never lost
        toks = toks[-target_len:]
        targets = targets[-target_len:]
    while len(toks) < target_len:
        toks.append(T_PAD)
        targets.append(-100)
    return toks, targets


def make_task1_batch(n: int, *, n_resets: int, target_len: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    xs, ys = [], []
    for _ in range(n):
        t, y = _gen_multi_reset_aside_sample(rng, n_resets=n_resets, target_len=target_len)
        xs.append(t)
        ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


# ---------------------------------------------------------------------------
# Task 2: Nested Dyck-3 Extrapolation (1x len 32 -> 2x len 64, depth >= 2)
# Vocab: 0=PAD, 1='(', 2='[', 3='{', 4=')', 5=']', 6='}', 7..10=FILLER
# ---------------------------------------------------------------------------
DYCK_VOCAB = 11
OPEN_TO_CLOSE = {1: 4, 2: 5, 3: 6}


def make_dyck3_batch(n: int, *, seq_len: int, max_depth: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate Dyck-3 sequences with filler tokens; returns (x, y, depth_mask_d2) where y predicts
    exact next token and depth_mask_d2 marks closing-bracket positions at stack depth >= 2.
    """
    rng = random.Random(seed)
    xs, ys, masks = [], [], []
    for _ in range(n):
        stack: List[int] = []
        seq: List[int] = []
        depths: List[int] = []
        while len(seq) < seq_len + 1:
            rem = (seq_len + 1) - len(seq)
            if len(stack) >= rem:
                op = stack.pop()
                depths.append(len(stack) + 1)
                seq.append(OPEN_TO_CLOSE[op])
            elif not stack:
                op = rng.randint(1, 3)
                stack.append(op)
                depths.append(len(stack))
                seq.append(op)
            else:
                r = rng.random()
                if r < 0.42 and len(stack) < max_depth and len(stack) + 2 <= rem:
                    op = rng.randint(1, 3)
                    stack.append(op)
                    depths.append(len(stack))
                    seq.append(op)
                elif r < 0.72:
                    op = stack.pop()
                    depths.append(len(stack) + 1)
                    seq.append(OPEN_TO_CLOSE[op])
                else:
                    depths.append(0)
                    seq.append(rng.randint(7, DYCK_VOCAB - 1))
        x = seq[:-1]
        y = seq[1:]
        # Supervise all closing brackets; track depth >= 2 mask specifically for eval
        m_d2 = [1 if (y[t] in (4, 5, 6) and depths[t + 1] >= 2) else 0 for t in range(seq_len)]
        y_sup = [y[t] if y[t] in (4, 5, 6) else -100 for t in range(seq_len)]
        xs.append(x)
        ys.append(y_sup)
        masks.append(m_d2)
    return (
        torch.tensor(xs, dtype=torch.long),
        torch.tensor(ys, dtype=torch.long),
        torch.tensor(masks, dtype=torch.bool),
    )


# ---------------------------------------------------------------------------
# 4 Parameter-Matched 2-Layer Models (d_model=64, n_heads=2, d_h=32)
# ---------------------------------------------------------------------------
class TinyToyLM(nn.Module):
    def __init__(self, arm: str, *, vocab_size: int, d_model: int = 64, n_heads: int = 2, n_layers: int = 2) -> None:
        super().__init__()
        self.arm = arm
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        # Parameter-matched d_ff so all 4 arms sit within <= 0.3% total params (~75.5K params)
        d_ff_map = {
            "so4_base": 128,
            "butterfly64_so4": 127,
            "so4_forget_gate": 127,
            "path_ref": 116,
        }
        d_ff = d_ff_map[arm]
        blocks: List[nn.Module] = []
        for _ in range(n_layers):
            if arm == "so4_base":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff,
                        causal=True, bivector_rank=16, max_bivector_delta=math.pi,
                        gen_conv_kernel_size=4, boundary_gate=True, boundary_gate_bias=2.0,
                        map_type="exp", interaction_picture=True, zero_carrier_structural=True,
                        butterfly_stages=1, use_forget_gate=False,
                    )
                )
            elif arm == "butterfly64_so4":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff,
                        causal=True, bivector_rank=8, max_bivector_delta=math.pi,
                        gen_conv_kernel_size=4, boundary_gate=True, boundary_gate_bias=2.0,
                        map_type="exp", interaction_picture=True, zero_carrier_structural=True,
                        butterfly_stages=2, use_forget_gate=False,
                    )
                )
            elif arm == "so4_forget_gate":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff,
                        causal=True, bivector_rank=16, max_bivector_delta=math.pi,
                        gen_conv_kernel_size=4, boundary_gate=True, boundary_gate_bias=2.0,
                        map_type="exp", interaction_picture=True, zero_carrier_structural=True,
                        butterfly_stages=1, use_forget_gate=True, forget_gate_bias=-4.0,
                    )
                )
            elif arm == "path_ref":
                blocks.append(PaTHAttentionBlock(d_model, n_heads, d_ff, use_short_conv=True, conv_size=3))
            else:
                raise ValueError(f"Unknown arm {arm!r}")
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _train_and_eval_task1(
    arm: str, *, seed: int, steps: int = 120, batch_size: int = 24, lr: float = 6e-3
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    random.seed(seed)
    model = TinyToyLM(arm, vocab_size=TASK1_VOCAB)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)

    ev1_x, ev1_y = make_task1_batch(160, n_resets=8, target_len=48, seed=9001)
    ev2_x, ev2_y = make_task1_batch(160, n_resets=16, target_len=96, seed=9002)

    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        bx, by = make_task1_batch(batch_size, n_resets=8, target_len=48, seed=seed * 10000 + step)
        opt.zero_grad(set_to_none=True)
        logits = model(bx)
        loss = F.cross_entropy(logits.reshape(-1, TASK1_VOCAB), by.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        def _acc(ex: torch.Tensor, ey: torch.Tensor) -> float:
            pred = model(ex).argmax(dim=-1)
            mask = ey != -100
            # Specifically measure BOTH all queries AND final query accuracy
            return round(100.0 * float((pred[mask] == ey[mask]).float().mean().item()), 2)

        def _final_acc(ex: torch.Tensor, ey: torch.Tensor) -> float:
            pred = model(ex).argmax(dim=-1)
            ok = 0
            for i in range(ex.shape[0]):
                nz = (ey[i] != -100).nonzero(as_tuple=False)
                j = int(nz[-1].item())
                if int(pred[i, j].item()) == int(ey[i, j].item()):
                    ok += 1
            return round(100.0 * ok / float(ex.shape[0]), 2)

        acc_1x = _acc(ev1_x, ev1_y)
        final_1x = _final_acc(ev1_x, ev1_y)
        acc_2x = _acc(ev2_x, ev2_y)
        final_2x = _final_acc(ev2_x, ev2_y)

    return {
        "params": model.param_count(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "all_q_1x": acc_1x,
        "final_q_1x": final_1x,
        "all_q_2x": acc_2x,
        "final_q_2x": final_2x,
    }


def _train_and_eval_task2(
    arm: str, *, seed: int, steps: int = 120, batch_size: int = 24, lr: float = 6e-3
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    random.seed(seed)
    model = TinyToyLM(arm, vocab_size=DYCK_VOCAB)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)

    ev1_x, ev1_y, ev1_m = make_dyck3_batch(160, seq_len=24, max_depth=4, seed=9101)
    ev2_x, ev2_y, ev2_m = make_dyck3_batch(160, seq_len=48, max_depth=6, seed=9102)

    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        bx, by, _ = make_dyck3_batch(batch_size, seq_len=24, max_depth=4, seed=seed * 20000 + step)
        opt.zero_grad(set_to_none=True)
        logits = model(bx)
        loss = F.cross_entropy(logits.reshape(-1, DYCK_VOCAB), by.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        def _d2_acc(ex: torch.Tensor, ey: torch.Tensor, em: torch.Tensor) -> float:
            pred = model(ex).argmax(dim=-1)
            return round(100.0 * float((pred[em] == ey[em]).float().mean().item()), 2)

        d2_1x = _d2_acc(ev1_x, ev1_y, ev1_m)
        d2_2x = _d2_acc(ev2_x, ev2_y, ev2_m)

    return {
        "params": model.param_count(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "dyck3_d2_1x": d2_1x,
        "dyck3_d2_2x": d2_2x,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="v0.9.6 Fast Local CPU Diagnostic")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    ap.add_argument("--task1-steps", type=int, default=120)
    ap.add_argument("--task2-steps", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "docs_local" / "v096_local_toy_results.json")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    arms = ("so4_base", "butterfly64_so4", "so4_forget_gate", "path_ref")
    results: Dict[str, Any] = {"seeds": list(args.seeds), "task1_multi_reset_aside": {}, "task2_dyck3_extrap": {}}

    t_all = time.perf_counter()
    for arm in arms:
        t1_rows = []
        t2_rows = []
        for s in args.seeds:
            r1 = _train_and_eval_task1(arm, seed=s, steps=args.task1_steps, batch_size=args.batch_size)
            r2 = _train_and_eval_task2(arm, seed=s, steps=args.task2_steps, batch_size=args.batch_size)
            t1_rows.append(r1)
            t2_rows.append(r2)
            print(
                f"  [{arm:15s} s={s}] T1(1x/2x)={r1['final_q_1x']:5.1f}%/{r1['final_q_2x']:5.1f}% "
                f"| T2(1x/2x)={r2['dyck3_d2_1x']:5.1f}%/{r2['dyck3_d2_2x']:5.1f}% ({r1['wall_s']+r2['wall_s']:.1f}s)",
                flush=True,
            )
        results["task1_multi_reset_aside"][arm] = {
            "params": t1_rows[0]["params"],
            "per_seed": t1_rows,
            "final_q_1x": seed_summary_with_ci([r["final_q_1x"] for r in t1_rows]),
            "final_q_2x": seed_summary_with_ci([r["final_q_2x"] for r in t1_rows]),
            "all_q_2x": seed_summary_with_ci([r["all_q_2x"] for r in t1_rows]),
        }
        results["task2_dyck3_extrap"][arm] = {
            "params": t2_rows[0]["params"],
            "per_seed": t2_rows,
            "dyck3_d2_1x": seed_summary_with_ci([r["dyck3_d2_1x"] for r in t2_rows]),
            "dyck3_d2_2x": seed_summary_with_ci([r["dyck3_d2_2x"] for r in t2_rows]),
        }
        print(
            f"[{arm:15s} | {t1_rows[0]['params']:,}p] "
            f"Reset+Aside 1x={results['task1_multi_reset_aside'][arm]['final_q_1x']['mean']:5.2f}% "
            f"2x={results['task1_multi_reset_aside'][arm]['final_q_2x']['mean']:5.2f}% | "
            f"Dyck3 d>=2 1x={results['task2_dyck3_extrap'][arm]['dyck3_d2_1x']['mean']:5.2f}% "
            f"2x={results['task2_dyck3_extrap'][arm]['dyck3_d2_2x']['mean']:5.2f}%",
            flush=True,
        )

    results["total_wall_s"] = round(time.perf_counter() - t_all, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out} in {results['total_wall_s']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
