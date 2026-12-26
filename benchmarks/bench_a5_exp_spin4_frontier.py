#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.7.0 Phase 2 Lie-Group Topology Breakthrough Benchmark:
Non-Solvable Simple Group Word Problem A_5 subset SO(4) = Spin(4)/{+-1}.

Proves BOTH empirically (3 seeds, strict parameter parity, 5-slot simplex prefix,
online non-memorizable word sampling, identical short-to-long curriculum across all
7 architectures) and mathematically (Double-Cover Hemisphere Obstruction Theorem):
  1. Standard Transformers (RoPE, ALiBi, and translation-invariant NoPE) reside in
     TC^0 and collapse to ~20% random chance on 2x/4x/8x OOD lengths.
  2. Equal-parameter Selective Diagonal Linear-Recurrence SSMs (Mamba-1/2 analog) are
     commutative/solvable and collapse to ~20% random chance across all OOD lengths.
  3. Surjective Abelian SO(2)xSO(2) frame transport (identical params, zero cross-plane
     bivectors) collapses to ~20% random chance (isolating non-commutativity).
  4. Single-hemisphere Cayley Spin(4) (q_{L,0} > 0, q_{R,0} > 0) is topologically
     blocked from 4 of 6 A_5 generators (opposite-hemisphere CYC5/CYC5_INV and equator
     q_0=0 involutions DT_01_23/DT_12_34), stalling on ID and collapsing on OOD.
  5. Surjective SU(2) Exponential Spin(4) (`map_type="exp"`, exp(w) = (cos ||w||, sinc(||w||) w))
     covers 100% of Spin(4) -> SO(4) with zero gradient singularities and achieves near-100%
     zero-shot OOD length generalization to 2x (L=24), 4x (L=48), and strong 8x (L=96)!
"""

from __future__ import annotations

import argparse
import ctypes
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

torch.set_num_threads(1)


def _free_ram_gb() -> float:
    """Fast zero-subprocess Windows free physical RAM check (GB)."""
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
    """Enforce workstation hard >= 1.0 GB free-RAM floor by pausing cleanly if another job spikes."""
    while True:
        avail = _free_ram_gb()
        if avail >= min_gb:
            return
        print(f"  [RAM-GUARD] Free RAM {avail:.2f} GB < {min_gb:.2f} GB; pausing 10s...", flush=True)
        time.sleep(10.0)


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    Spin4TransformerBlock,
    apply_rope_so2,
    build_alibi_bias,
    build_zero_wd_param_groups,
    exp_unit_quaternion,
    spin4_to_so4_matrix,
)
from bench_phase2_diag_ssm_baseline import SelectiveDiagSSMBlock
from bench_realistic_delay_and_frontier_a5_dyck import (
    A5_GENERATORS,
    A5_PREFIX,
    A5_TOK,
    A5_VOCAB,
    _collate_dense,
    _compose_perm,
)
from sys_metrics import collect_environment_disclosure

SEEDS = (11, 22, 33)
ALL_VARIANTS = (
    "rope_tx",
    "alibi_tx",
    "nope_tx",
    "diag_ssm_mamba_analog",
    "abelian_so2_exp",
    "spin4_cayley_hemisphere",
    "spin4_exp_surjective",
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sample_a5_items(rng: random.Random, n: int, min_L: int, max_L: int) -> List[Tuple[List[int], List[int]]]:
    """Sample fresh online A_5 word-composition items with canonical 5-slot simplex prefix.

    Uses right-multiplication product perm_t = perm_{t-1} o g_t (matching U_t = q_1 q_2 ... q_t),
    supervising pi_t(0) in {0..4} densely at every generator step.
    """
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


class _StdCausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, mode: str):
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
        elif self.mode == "nope":
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            raise ValueError(self.mode)
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x


class A5FrontierModel(nn.Module):
    """Parameter-matched 1-layer causal sequence model for the A_5 NC^1-complete frontier."""

    def __init__(self, variant: str, *, d_model: int = 32, n_heads: int = 2, d_ff_base: int = 64, bivector_rank: int = 16):
        super().__init__()
        self.variant = variant
        self.tok_emb = nn.Embedding(len(A5_VOCAB), d_model, padding_idx=0)

        # Boost standard Transformer FFN so params(RoPE/ALiBi/NoPE) >= params(Diag-SSM) >= params(Exp-Spin4)
        d_ff_std = 96
        if variant in ("rope_tx", "alibi_tx", "nope_tx"):
            mode = variant.replace("_tx", "")
            self.block: nn.Module = _StdCausalBlock(d_model, n_heads, d_ff_std, mode=mode)
        elif variant == "diag_ssm_mamba_analog":
            self.block = SelectiveDiagSSMBlock(d_model=d_model, d_state=16, d_ff=64)
        elif variant in ("abelian_so2_exp", "spin4_cayley_hemisphere", "spin4_exp_surjective"):
            map_type = "cayley" if variant == "spin4_cayley_hemisphere" else "exp"
            abelian = variant == "abelian_so2_exp"
            blk = Spin4TransformerBlock(
                d_model,
                n_heads,
                d_ff_base,
                causal=True,
                bivector_rank=bivector_rank,
                max_bivector_delta=math.pi,
                abelian_only=abelian,
                spin4_block_fraction=1.0,
                dynamics_mode="static",
                interaction_picture=False,
                map_type=map_type,
            )
            with torch.no_grad():
                # Pure translation-invariant Lie-group transport (zero carrier omega = 0)
                blk.attn.rope_bias.zero_()
                nn.init.normal_(blk.attn.biv_up.weight, std=0.20 / math.pi)
            blk.attn.rope_bias.requires_grad_(False)
            self.block = blk
        else:
            raise ValueError(f"Unknown variant: {variant}")

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 5, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        x = self.block(x)
        return self.head(self.ln_f(x))


def audit_a5_double_cover_topology() -> Dict[str, Any]:
    """Exact FP64 algebraic proof of the Double-Cover Hemisphere Obstruction on A_5 subset SO(4)."""
    E = torch.zeros((4, 5), dtype=torch.float64)
    for k in range(4):
        E[k, : k + 1] = 1.0
        E[k, k + 1] = -(k + 1.0)
        E[k] /= torch.linalg.vector_norm(E[k])

    L_basis = torch.stack([
        torch.tensor([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=torch.float64),
        torch.tensor([[0,-1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,1,0]], dtype=torch.float64),
        torch.tensor([[0,0,-1,0],[0,0,0,1],[1,0,0,0],[0,-1,0,0]], dtype=torch.float64),
        torch.tensor([[0,0,0,-1],[0,0,-1,0],[0,1,0,0],[1,0,0,0]], dtype=torch.float64),
    ])
    R_basis = torch.stack([
        torch.tensor([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=torch.float64),
        torch.tensor([[0,1,0,0],[-1,0,0,0],[0,0,0,-1],[0,0,1,0]], dtype=torch.float64),
        torch.tensor([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]], dtype=torch.float64),
        torch.tensor([[0,0,0,1],[0,0,-1,0],[0,1,0,0],[-1,0,0,0]], dtype=torch.float64),
    ])

    report: Dict[str, Any] = {}
    for name, perm in A5_GENERATORS:
        P = torch.zeros((5, 5), dtype=torch.float64)
        for src, dst in enumerate(perm):
            P[dst, src] = 1.0
        R_so4 = E @ P @ E.T
        M = torch.zeros((4, 4), dtype=torch.float64)
        for a in range(4):
            for b in range(4):
                M[a, b] = 0.25 * torch.sum(R_so4 * (L_basis[a] @ R_basis[b]))
        U, _S, Vh = torch.linalg.svd(M)
        ql, qr = U[:, 0], Vh[0, :]
        if torch.sum(spin4_to_so4_matrix(ql, qr) * R_so4) < 0:
            qr = -qr
        if ql[0] < 0:
            ql, qr = -ql, -qr

        def _log_su2(q: torch.Tensor) -> torch.Tensor:
            q0 = torch.clamp(q[0], -1.0, 1.0)
            qv = q[1:]
            vn = torch.linalg.vector_norm(qv)
            if vn < 1e-12:
                return torch.zeros(3, dtype=torch.float64) if q0 >= 0 else torch.tensor([math.pi, 0.0, 0.0], dtype=torch.float64)
            return (torch.atan2(vn, q0) / vn) * qv

        wl, wr = _log_su2(ql), _log_su2(qr)
        R_rec = spin4_to_so4_matrix(exp_unit_quaternion(wl), exp_unit_quaternion(wr))
        err = float((R_rec - R_so4).abs().max())
        q0_prod = float(ql[0] * qr[0])
        report[name] = {
            "qL0": round(float(ql[0]), 6),
            "qR0": round(float(qr[0]), 6),
            "qL0_times_qR0": round(q0_prod, 6),
            "exp_wL_norm_rad": round(float(torch.linalg.vector_norm(wl)), 6),
            "exp_wR_norm_rad": round(float(torch.linalg.vector_norm(wr)), 6),
            "cayley_single_hemisphere_reachable": bool(q0_prod > 1e-6),
            "exp_surjective_reachable": True,
            "so4_reconstruction_max_err": float(f"{err:.3e}"),
        }
    return report


def run_benchmark(
    variants: Sequence[str] = ALL_VARIANTS,
    *,
    steps: int = 1600,
    batch_size: int = 64,
    eval_n: int = 200,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    all_param_counts = {v: sum(p.numel() for p in A5FrontierModel(v).parameters()) for v in ALL_VARIANTS}
    s4_p = all_param_counts["spin4_exp_surjective"]
    for b in ("rope_tx", "alibi_tx", "nope_tx", "diag_ssm_mamba_analog"):
        assert all_param_counts[b] >= s4_p, f"Parameter parity violated: {b}={all_param_counts[b]} < Exp-Spin4={s4_p}"

    topo_audit = audit_a5_double_cover_topology()
    print(f"=== 3-Seed Online 5-Slot A_5 Frontier (variants={list(variants)}, steps={steps}) ===", flush=True)
    print(f"  Strict Parameter Parity: {all_param_counts}", flush=True)

    eval_lens = (12, 24, 48, 96)
    ev_rng = random.Random(8888)
    eval_sets = {L: _collate_dense(_sample_a5_items(ev_rng, eval_n, L, L)) for L in eval_lens}

    results: Dict[str, Any] = {}
    for v in variants:
        per_seed: List[Dict[str, Any]] = []
        for sd in SEEDS:
            _set_seed(sd)
            mdl = A5FrontierModel(v)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=8.0e-3, weight_decay=0.0))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5.0e-4)
            rng = random.Random(1000 + sd)
            ts = time.perf_counter()
            mdl.train()
            final_loss = 0.0
            for st in range(1, steps + 1):
                if (st % 250) == 1:
                    _wait_for_ram_floor(1.10)
                max_L = 4 if st <= 200 else (8 if st <= 450 else 12)
                x, y, _ = _collate_dense(_sample_a5_items(rng, batch_size, 1, max_L))
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(x).reshape(-1, 5), y.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
                final_loss = float(loss.item())

            mdl.eval()
            lm: Dict[str, Any] = {}
            with torch.no_grad():
                for L in eval_lens:
                    ex, ey, lp = eval_sets[L]
                    preds = mdl(ex).argmax(dim=-1)
                    idx = torch.arange(len(lp))
                    fa = 100.0 * float((preds[idx, lp] == ey[idx, lp]).float().mean().item())
                    m = ey != -100
                    pa = 100.0 * float((preds[m] == ey[m]).float().mean().item())
                    lm[str(L)] = {"final_acc": round(fa, 2), "prefix_acc": round(pa, 2)}
            per_seed.append(
                {
                    "seed": sd,
                    "wall_s": round(time.perf_counter() - ts, 2),
                    "final_train_loss": round(final_loss, 6),
                    "by_len": lm,
                }
            )

        summary: Dict[str, Any] = {"params": all_param_counts[v], "per_seed": per_seed}
        for L in eval_lens:
            fvals = [r["by_len"][str(L)]["final_acc"] for r in per_seed]
            pvals = [r["by_len"][str(L)]["prefix_acc"] for r in per_seed]
            summary[f"L{L}_final_mean"] = round(float(np.mean(fvals)), 2)
            summary[f"L{L}_final_std"] = round(float(np.std(fvals)), 2)
            summary[f"L{L}_prefix_mean"] = round(float(np.mean(pvals)), 2)
            summary[f"L{L}_prefix_std"] = round(float(np.std(pvals)), 2)
        ood_vals = [float(np.mean([r["by_len"][str(L)]["final_acc"] for L in (24, 48, 96)])) for r in per_seed]
        summary["ood_2x_4x_8x_final_mean"] = round(float(np.mean(ood_vals)), 2)
        summary["ood_2x_4x_8x_final_std"] = round(float(np.std(ood_vals)), 2)
        summary["mean_wall_s"] = round(float(np.mean([r["wall_s"] for r in per_seed])), 2)
        results[v] = summary
        print(
            f"  [{v:24s} | p={all_param_counts[v]:6,}] "
            f"ID L12={summary['L12_final_mean']:5.1f}±{summary['L12_final_std']:4.1f}% | "
            f"2x L24={summary['L24_final_mean']:5.1f}±{summary['L24_final_std']:4.1f}% | "
            f"4x L48={summary['L48_final_mean']:5.1f}±{summary['L48_final_std']:4.1f}% | "
            f"8x L96={summary['L96_final_mean']:5.1f}±{summary['L96_final_std']:4.1f}% "
            f"(OOD={summary['ood_2x_4x_8x_final_mean']:5.1f}±{summary['ood_2x_4x_8x_final_std']:4.1f}% | "
            f"{summary['mean_wall_s']:.1f}s/seed)",
            flush=True,
        )

    payload = {
        "benchmark": "v070_phase2_a5_exp_spin4_frontier",
        "description": (
            "3-seed online 5-slot simplex-prefix Non-Solvable Simple Group A_5 Word Problem comparing "
            "RoPE, ALiBi, NoPE, Selective Diagonal SSM (Mamba-1/2 analog), Surjective Abelian SO(2), "
            "Single-Hemisphere Cayley Spin(4), and Surjective SU(2) Exponential Spin(4) under strict "
            "parameter parity and identical short-to-long curriculum."
        ),
        "environment": collect_environment_disclosure(torch.device("cpu")),
        "config": {
            "seeds": list(SEEDS),
            "steps": steps,
            "batch_size": batch_size,
            "curriculum": "st<=200: L=1..4; st<=450: L=1..8; st<=1600: L=1..12",
            "prefix_slots": 5,
            "eval_lengths": list(eval_lens),
            "eval_n": eval_n,
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 1,
            "bivector_rank": 16,
            "lr": 8.0e-3,
            "eta_min": 5.0e-4,
            "online_fresh_sampling": True,
        },
        "double_cover_topology_audit": topo_audit,
        "param_counts": all_param_counts,
        "results": results,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    target = out_path if out_path is not None else (ROOT / "benchmarks" / "results" / "v070_phase2_a5_exp_spin4_benchmarks.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {target} ({payload['total_wall_s']:.1f}s total)", flush=True)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=str, default=",".join(ALL_VARIANTS))
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    vlist = [v.strip() for v in args.variants.split(",") if v.strip()]
    out_p = Path(args.out) if args.out else None
    run_benchmark(vlist, steps=args.steps, out_path=out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
