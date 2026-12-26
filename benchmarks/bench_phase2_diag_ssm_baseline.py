#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Equal-Parameter Selective Diagonal Linear-Recurrence SSM (Mamba-1/2 Mathematical Analog)
evaluated on the EXACT same Bench D1 (Delayed-Cue Override d=4..64), Bench F1a (Non-Solvable
Simple Group A_5 Word Problem 2x/4x/8x OOD), and Bench F1b (Deep Nested Dyck-3 Stack OOD D=4,6)
with identical 3 seeds (11, 22, 33), identical datasets, identical optimizer/schedule, and
strict parameter parity (>= Spin(4) Multi-Scale LQR-OBLTR).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import build_zero_wd_param_groups
from bench_realistic_delay_and_frontier_a5_dyck import (
    A5_VOCAB,
    D1_VOCAB,
    DYCK_VOCAB,
    SEEDS,
    _collate_dense,
    _collate_last_token,
    _make_a5_dataset,
    _make_d1_dataset,
    _make_dyck_dataset,
    _set_seed,
)
from sys_metrics import collect_environment_disclosure


def _diag_associative_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) parallel prefix scan for scalar/diagonal affine recurrence:
        s_t = a_t * s_{t-1} + b_t,   s_{-1} = 0.
    Shapes: a, b of (B, T, D, N) -> returns s of (B, T, D, N).
    """
    T = a.shape[1]
    A_cur = a.clone()
    B_cur = b.clone()
    step = 1
    while step < T:
        A_prev = A_cur[:, :-step]
        B_prev = B_cur[:, :-step]
        A_hi = A_cur[:, step:]
        B_hi = B_cur[:, step:]
        A_new = torch.cat((A_cur[:, :step], A_hi * A_prev), dim=1)
        B_new = torch.cat((B_cur[:, :step], A_hi * B_prev + B_hi), dim=1)
        A_cur, B_cur = A_new, B_new
        step <<= 1
    return B_cur


class SelectiveDiagSSMBlock(nn.Module):
    """Exact Mamba-style Selective Diagonal Linear-Recurrence SSM Block (Gu & Dao 2023/2024):
    - Causal depthwise Conv1D (k=4) + SiLU
    - Input-dependent selective step Delta_t > 0, selective B_t, C_t
    - Strict diagonal Hurwitz state matrix A = -exp(a_log) in R^{D x N}_{<0}
    - Exact ZOH diagonal recurrence s_t = exp(Delta_t * A) * s_{t-1} + Delta_t * B_t * u_t
    - Output SiLU gate + skip D + Pre-Norm GELU FFN (strict parameter parity with Spin(4) block).
    """

    def __init__(self, d_model: int = 64, d_state: int = 16, d_ff: int = 160):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.ln1 = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3)
        self.dt_proj = nn.Linear(d_model, d_model, bias=True)
        self.b_proj = nn.Linear(d_model, d_state, bias=False)
        self.c_proj = nn.Linear(d_model, d_state, bias=False)
        # S4D-Real diagonal log-decay initialization A = -exp(a_log)
        a_init = torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).unsqueeze(0).repeat(d_model, 1)
        self.a_log = nn.Parameter(a_init)
        self.d_skip = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        u, z = self.in_proj(h).chunk(2, dim=-1)
        # Strictly causal Conv1D
        u_c = self.conv1d(u.transpose(1, 2))[..., :T].transpose(1, 2)
        u_c = F.silu(u_c)

        dt = F.softplus(self.dt_proj(u_c)).clamp(min=1e-4, max=2.0)  # (B, T, D)
        B_t = self.b_proj(u_c)  # (B, T, N)
        C_t = self.c_proj(u_c)  # (B, T, N)
        A_neg = -torch.exp(self.a_log.clamp(min=-4.0, max=4.0))  # (D, N) < 0

        # Exact diagonal ZOH transition: a_bar = exp(dt * A_neg) in (0, 1)
        a_bar = torch.exp(dt.unsqueeze(-1) * A_neg[None, None, :, :])  # (B, T, D, N)
        b_bar = (dt * u_c).unsqueeze(-1) * B_t.unsqueeze(2)            # (B, T, D, N)
        s = _diag_associative_scan(a_bar, b_bar)                       # (B, T, D, N)
        y = torch.einsum("btdn,btn->btd", s, C_t) + self.d_skip * u_c
        y = y * F.silu(z)
        x = x + self.out_proj(y)
        x = x + self.ff(self.ln2(x))
        return x


class DiagSSMLM(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, *, d_model: int = 64, d_state: int = 16, n_layers: int = 2, d_ff: int = 168):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.blocks = nn.ModuleList([SelectiveDiagSSMBlock(d_model, d_state, d_ff) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def run_diag_ssm_all_three() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Verify strict parameter parity >= Spin(4) Multi-Scale LQR-OBLTR (~71,552 / 70,592 / 71,296)
    p_d1 = sum(p.numel() for p in DiagSSMLM(len(D1_VOCAB), 8).parameters())
    p_a5 = sum(p.numel() for p in DiagSSMLM(len(A5_VOCAB), 5).parameters())
    p_dy = sum(p.numel() for p in DiagSSMLM(len(DYCK_VOCAB), 8).parameters())
    print(f"=== Selective Diagonal Linear-Recurrence SSM (Mamba Analog) | params D1={p_d1:,}, A5={p_a5:,}, Dyck={p_dy:,} ===", flush=True)
    assert p_d1 >= 71552, f"D1 param parity failed: {p_d1}"

    # 1. Bench D1
    eval_delays = (4, 8, 16, 32, 64)
    d1_eval = {d: _make_d1_dataset(160, (d,), seed=7100 + d) for d in eval_delays}
    d1_seeds = []
    for sd in SEEDS:
        _set_seed(sd)
        tr = _make_d1_dataset(1200, (2, 4, 6, 8), seed=7000 + sd)
        mdl = DiagSSMLM(len(D1_VOCAB), 8)
        opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.0e-3, weight_decay=0.01))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=280)
        rng = random.Random(7500 + sd)
        ts = time.perf_counter()
        mdl.train()
        for _ in range(280):
            batch = [tr[rng.randrange(len(tr))] for _ in range(48)]
            x, lens, y = _collate_last_token(batch)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(mdl(x)[torch.arange(len(batch)), lens], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
        mdl.eval()
        d_accs = {}
        with torch.no_grad():
            for d in eval_delays:
                x, lens, y = _collate_last_token(d1_eval[d])
                pred = mdl(x)[torch.arange(len(y)), lens].argmax(dim=-1)
                d_accs[str(d)] = round(100.0 * float((pred == y).float().mean().item()), 2)
        d1_seeds.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "acc_by_delay": d_accs})

    d1_sum: Dict[str, Any] = {"params": p_d1, "per_seed": d1_seeds}
    for d in eval_delays:
        vals = [r["acc_by_delay"][str(d)] for r in d1_seeds]
        d1_sum[f"d{d}_mean"] = round(float(np.mean(vals)), 2)
        d1_sum[f"d{d}_std"] = round(float(np.std(vals)), 2)
    ood_vals = [float(np.mean([r["acc_by_delay"][str(d)] for d in (16, 32, 64)])) for r in d1_seeds]
    d1_sum["ood_16_32_64_mean"] = round(float(np.mean(ood_vals)), 2)
    d1_sum["ood_16_32_64_std"] = round(float(np.std(ood_vals)), 2)
    print(
        f"  D1  [diag_ssm_mamba_analog | p={p_d1:,}] d4={d1_sum['d4_mean']:5.1f}% | d8={d1_sum['d8_mean']:5.1f}% | "
        f"OOD d16={d1_sum['d16_mean']:5.1f}% | d32={d1_sum['d32_mean']:5.1f}% | d64={d1_sum['d64_mean']:5.1f}% "
        f"(OOD mean={d1_sum['ood_16_32_64_mean']:5.1f}±{d1_sum['ood_16_32_64_std']:4.1f}%)",
        flush=True,
    )

    # 2. Bench F1a (A_5)
    eval_lens = (12, 24, 48, 96)
    a5_eval = {L: _make_a5_dataset(180, (L,), seed=8100 + L) for L in eval_lens}
    a5_seeds = []
    for sd in SEEDS:
        _set_seed(sd)
        tr = _make_a5_dataset(2000, tuple(range(4, 13)), seed=8000 + sd)
        mdl = DiagSSMLM(len(A5_VOCAB), 5)
        opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.5e-3, weight_decay=0.01))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=380)
        rng = random.Random(8500 + sd)
        ts = time.perf_counter()
        mdl.train()
        for _ in range(380):
            batch = [tr[rng.randrange(len(tr))] for _ in range(64)]
            x, y, _ = _collate_dense(batch)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(mdl(x).reshape(-1, 5), y.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
        mdl.eval()
        lm = {}
        with torch.no_grad():
            for L in eval_lens:
                x, y, lp = _collate_dense(a5_eval[L])
                preds = mdl(x).argmax(dim=-1)
                idx = torch.arange(len(lp))
                fa = 100.0 * float((preds[idx, lp] == y[idx, lp]).float().mean().item())
                m = y != -100
                aa = 100.0 * float((preds[m] == y[m]).float().mean().item())
                lm[str(L)] = {"final_acc": round(fa, 2), "all_step_acc": round(aa, 2)}
        a5_seeds.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "by_length": lm})

    a5_sum: Dict[str, Any] = {"params": p_a5, "per_seed": a5_seeds}
    for L in eval_lens:
        fv = [r["by_length"][str(L)]["final_acc"] for r in a5_seeds]
        av = [r["by_length"][str(L)]["all_step_acc"] for r in a5_seeds]
        a5_sum[f"L{L}_final_mean"] = round(float(np.mean(fv)), 2)
        a5_sum[f"L{L}_final_std"] = round(float(np.std(fv)), 2)
        a5_sum[f"L{L}_all_mean"] = round(float(np.mean(av)), 2)
    print(
        f"  F1a [diag_ssm_mamba_analog | p={p_a5:,}] ID L12={a5_sum['L12_final_mean']:5.1f}% | "
        f"2x L24={a5_sum['L24_final_mean']:5.1f}±{a5_sum['L24_final_std']:4.1f}% | "
        f"4x L48={a5_sum['L48_final_mean']:5.1f}±{a5_sum['L48_final_std']:4.1f}% | "
        f"8x L96={a5_sum['L96_final_mean']:5.1f}±{a5_sum['L96_final_std']:4.1f}%",
        flush=True,
    )

    # 3. Bench F1b (Deep Dyck-3)
    eval_depths = (2, 4, 6)
    dy_eval = {D: _make_dyck_dataset(180, (D,), seed=9100 + D) for D in eval_depths}
    dy_seeds = []
    for sd in SEEDS:
        _set_seed(sd)
        tr = _make_dyck_dataset(1400, (1, 2), seed=9000 + sd)
        mdl = DiagSSMLM(len(DYCK_VOCAB), 8)
        opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.0e-3, weight_decay=0.01))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300)
        rng = random.Random(9500 + sd)
        ts = time.perf_counter()
        mdl.train()
        for _ in range(300):
            batch = [tr[rng.randrange(len(tr))] for _ in range(48)]
            x, lens, y = _collate_last_token(batch)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(mdl(x)[torch.arange(len(batch)), lens], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
        mdl.eval()
        da = {}
        with torch.no_grad():
            for D in eval_depths:
                x, lens, y = _collate_last_token(dy_eval[D])
                pred = mdl(x)[torch.arange(len(y)), lens].argmax(dim=-1)
                da[str(D)] = round(100.0 * float((pred == y).float().mean().item()), 2)
        dy_seeds.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "acc_by_depth": da})

    dy_sum: Dict[str, Any] = {"params": p_dy, "per_seed": dy_seeds}
    for D in eval_depths:
        vals = [r["acc_by_depth"][str(D)] for r in dy_seeds]
        dy_sum[f"D{D}_mean"] = round(float(np.mean(vals)), 2)
        dy_sum[f"D{D}_std"] = round(float(np.std(vals)), 2)
    ood_dy = [0.5 * (r["acc_by_depth"]["4"] + r["acc_by_depth"]["6"]) for r in dy_seeds]
    dy_sum["ood_D4_D6_mean"] = round(float(np.mean(ood_dy)), 2)
    dy_sum["ood_D4_D6_std"] = round(float(np.std(ood_dy)), 2)
    print(
        f"  F1b [diag_ssm_mamba_analog | p={p_dy:,}] ID D2={dy_sum['D2_mean']:5.1f}% | "
        f"OOD D4={dy_sum['D4_mean']:5.1f}±{dy_sum['D4_std']:4.1f}% | "
        f"OOD D6={dy_sum['D6_mean']:5.1f}±{dy_sum['D6_std']:4.1f}% "
        f"(OOD mean={dy_sum['ood_D4_D6_mean']:5.1f}±{dy_sum['ood_D4_D6_std']:4.1f}%)",
        flush=True,
    )

    payload = {
        "benchmark": "v0.7.0 Phase 2 Companion: Selective Diagonal Linear-Recurrence SSM (Mamba Analog) on Bench D1, F1a (A_5), and F1b (Deep Dyck-3)",
        "environment": collect_environment_disclosure(ROOT),
        "bench_d1_diag_ssm": d1_sum,
        "bench_f1a_a5_diag_ssm": a5_sum,
        "bench_f1b_dyck_diag_ssm": dy_sum,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out = ROOT / "benchmarks" / "results" / "v070_phase2_diag_ssm_baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Selective Diagonal SSM Baseline to {out} ({payload['total_wall_s']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_diag_ssm_all_three()
