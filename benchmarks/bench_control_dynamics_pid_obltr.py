#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Control-Theory State-Space Dynamics Benchmark on Spin(4) Lie Algebra (dx/dt = Ax + Bu):
PID (Tested First) vs. LQR-OBLTR (Tested Second) vs. Static Open-Loop Spin(4) vs. RoPE.

Bench C1 (Control-Theory & Exact 4D Non-Commutative Holonomy Audit):
  - Exact 2x2 CARE & FARE algebraic residuals and Doyle-Stein OBLTR phase-margin /
    loop-transfer recovery across q_LTR in {1, 10, 100, 1000, 10000}.
  - Exact 4D non-commutative SU(2) x SU(2) quaternion alignment error across
    T = 32, 128, 300, 1000 noisy filler tokens + nested clause push/pop:
    Static open-loop Spin(4) vs. Lie-Algebra PID vs. Lie-Algebra LQR-OBLTR.

Bench C2 (End-to-End 3-Seed Transformer Training on R1 RULER 6.8x, R2 Nested Scope & R3 Warm-Start):
  - Strict parameter parity (rope_tx boosted FFN >= all Spin(4) models), torch.set_num_threads(1).
  - Step 1: Test PID (`spin4_pid`, `hybrid_spin4_pid`) vs. `rope_tx` & `spin4_static`.
  - Step 2: Test LQR-OBLTR (`spin4_lqr_obltr`, `hybrid_spin4_lqr_obltr`) directly after PID.
  - Step 3: Zero-Spike Continual Warm-Start (R3): `continued_rope` vs. `warmstart_spin4_static`
    vs. `warmstart_spin4_pid` vs. `warmstart_spin4_lqr_obltr`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    LieAlgebraLQROBLTRController,
    LieAlgebraPIDController,
    Spin4FrameTransportAttention,
    Spin4TransformerBlock,
    cayley_unit_quaternion,
    quat_conj,
    quat_mul,
    quat_parallel_prefix,
    spin4_apply,
    verify_obltr_margins,
)
from run_ruler_and_warmstart_suite import (
    PAD_ID,
    VALS,
    VOCAB,
    StandardBlock,
    make_r1_dataset,
    make_r2_dataset,
)
from sys_metrics import PhaseResourceMonitor, collect_environment_disclosure


def run_c1_control_and_4d_holonomy_audit() -> Dict[str, Any]:
    print("\n=== [Bench C1] Control-Theory Margins (OBLTR) & Exact 4D Non-Commutative Holonomy Audit ===", flush=True)

    # 1. Doyle-Stein OBLTR loop-transfer recovery sweep
    obltr_sweep = []
    for q_ltr in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        m = verify_obltr_margins(q_ltr=q_ltr)
        m["q_ltr"] = q_ltr
        obltr_sweep.append(m)
        print(
            f"  OBLTR q_LTR={q_ltr:7.1f} | CARE={m['care_residual']:.1e} FARE={m['fare_residual']:.1e} | "
            f"LQR PM={m['lqr_phase_margin_deg']:5.2f} deg -> OBLTR PM={m['obltr_phase_margin_deg']:5.2f} deg | "
            f"LTR err={m['ltr_crossover_rel_err']:.5f}",
            flush=True,
        )

    # 2. Real 4D non-commutative SU(2)xSU(2) quaternion holonomy drift under noisy filler + clause push/pop!
    torch.manual_seed(2026)
    pid = LieAlgebraPIDController(n_heads=1).double()
    obltr = LieAlgebraLQROBLTRController(n_heads=1).double()

    omega = 0.04
    base_u = torch.tensor([math.tan(omega * 0.5), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    e0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)

    def _eval_4d_holonomy(du: torch.Tensor, in_clause_mask: torch.Tensor) -> Dict[str, float]:
        # du: (1, 1, 1, T, 6)
        T = du.shape[-2]
        gen = base_u.view(1, 1, 1, 1, 6) + du
        qL = cayley_unit_quaternion(gen[..., :3])
        qR = cayley_unit_quaternion(gen[..., 3:])
        UL = quat_parallel_prefix(qL, dim=-2)
        UR = quat_parallel_prefix(qR, dim=-2)

        # Ideal reference: pure RoPE clock (no non-commutative holonomy error at end after clause exits!)
        gen_ref = base_u.view(1, 1, 1, 1, 6).expand_as(gen)
        UL_ref = quat_parallel_prefix(cayley_unit_quaternion(gen_ref[..., :3]), dim=-2)
        UR_ref = quat_parallel_prefix(cayley_unit_quaternion(gen_ref[..., 3:]), dim=-2)

        relL = quat_mul(quat_conj(UL_ref), UL)
        relR = quat_mul(quat_conj(UR_ref), UR)
        v_end = spin4_apply(relL[0, 0, 0, -1], relR[0, 0, 0, -1], e0)
        align_err_end = float(abs(1.0 - float(v_end[0].item())))
        tangent_drift = float(du.cumsum(dim=-2)[0, 0, 0, -1].norm().item())

        # Mid-clause orthogonal separation (inside clause vs outer reference: smaller |v0| = better isolation!)
        mid_idx = int(torch.nonzero(in_clause_mask, as_tuple=False).flatten()[len(torch.nonzero(in_clause_mask)) // 2].item())
        v_mid = spin4_apply(relL[0, 0, 0, mid_idx], relR[0, 0, 0, mid_idx], e0)
        clause_orth_shift = float(torch.linalg.vector_norm(v_mid[1:]).item())
        return {
            "end_4d_align_err": round(align_err_end, 6),
            "end_tangent_drift_l2": round(tangent_drift, 6),
            "mid_clause_orth_shift": round(clause_orth_shift, 4),
        }

    holonomy_rows: Dict[str, Any] = {}
    for T in (32, 128, 300, 1000):
        # 20 trials of 6D zero-mean filler noise (std=0.12) + 1 nested clause push (+0.9) and pop (back to 0)
        stats: Dict[str, List[Dict[str, float]]] = {"static_open_loop": [], "pid_closed_loop": [], "lqr_obltr_closed_loop": []}
        c_start = T // 3
        c_end = min(T - 8, c_start + max(8, T // 8))
        clause_mask = torch.zeros(T, dtype=torch.bool)
        clause_mask[c_start:c_end] = True
        for trial in range(20):
            r = torch.randn(1, 1, 1, T, 6, dtype=torch.float64) * 0.12
            # Step structural command: push cross-planes (1, 5) to +0.9 during clause, return to 0 after!
            r[..., c_start:c_end, 1] += 0.9
            r[..., c_start:c_end, 5] += 0.9

            # Static open-loop Spin(4): feeds raw noise directly into integrator + ideal push/pop impulse
            du_static = r.clone()
            du_static[..., c_start:c_end, 1] -= 0.9
            du_static[..., c_start:c_end, 5] -= 0.9
            du_static[..., c_start, 1] += 0.9
            du_static[..., c_start, 5] += 0.9
            du_static[..., c_end, 1] -= 0.9
            du_static[..., c_end, 5] -= 0.9

            du_pid, _ = pid(r)
            du_ob, _ = obltr(r)

            stats["static_open_loop"].append(_eval_4d_holonomy(du_static, clause_mask))
            stats["pid_closed_loop"].append(_eval_4d_holonomy(du_pid, clause_mask))
            stats["lqr_obltr_closed_loop"].append(_eval_4d_holonomy(du_ob, clause_mask))

        row = {}
        for k, vals in stats.items():
            row[k] = {
                "mean_end_4d_align_err": round(float(np.mean([v["end_4d_align_err"] for v in vals])), 5),
                "mean_end_tangent_drift_l2": round(float(np.mean([v["end_tangent_drift_l2"] for v in vals])), 4),
                "mean_mid_clause_orth_shift": round(float(np.mean([v["mid_clause_orth_shift"] for v in vals])), 4),
            }
        holonomy_rows[str(T)] = row
        print(
            f"  4D Holonomy T={T:4d} (20 trials) | End 4D Align Err: "
            f"Static={row['static_open_loop']['mean_end_4d_align_err']:.4f} | "
            f"PID={row['pid_closed_loop']['mean_end_4d_align_err']:.4f} | "
            f"LQR-OBLTR={row['lqr_obltr_closed_loop']['mean_end_4d_align_err']:.4f} | "
            f"Clause Orth Shift: PID={row['pid_closed_loop']['mean_mid_clause_orth_shift']:.3f}, "
            f"OBLTR={row['lqr_obltr_closed_loop']['mean_mid_clause_orth_shift']:.3f}",
            flush=True,
        )

    return {"obltr_doyle_stein_sweep": obltr_sweep, "noncomm_4d_holonomy_drift": holonomy_rows}


class ControlProbeLM(nn.Module):
    def __init__(
        self,
        variant: str,
        *,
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
        self.tok_emb = nn.Embedding(len(VOCAB), d_model, padding_idx=PAD_ID)

        # Strict parameter matching: boost RoPE FFN so RoPE >= largest Spin(4)+control variant
        n_gen_full = n_heads * (d_model // n_heads // 4) * 6
        extra_per_block = d_model * bivector_rank + bivector_rank * n_gen_full + n_gen_full + 8 * n_heads
        d_ff_std = d_ff_base + int(math.ceil(extra_per_block / float(2 * d_model + 1)))

        blocks: List[nn.Module] = []
        for _ in range(n_layers):
            if variant == "rope_tx":
                blocks.append(StandardBlock(d_model, n_heads, d_ff_std, mode="rope"))
            elif variant == "spin4_static":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank, dynamics_mode="static"
                    )
                )
            elif variant == "spin4_pid":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank, dynamics_mode="pid"
                    )
                )
            elif variant == "hybrid_spin4_pid":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                        n_spin4_heads=1, spin4_block_fraction=0.5, dynamics_mode="pid"
                    )
                )
            elif variant == "spin4_lqr_obltr":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank, dynamics_mode="lqr_obltr"
                    )
                )
            elif variant == "hybrid_spin4_lqr_obltr":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                        n_spin4_heads=1, spin4_block_fraction=0.5, dynamics_mode="lqr_obltr"
                    )
                )
            else:
                raise ValueError(variant)
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, len(VALS))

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


def clone_rope_to_ctrl_spin4(rope_model: ControlProbeLM, *, dynamics_mode: str, hybrid: bool = False) -> ControlProbeLM:
    d_ff_rope = rope_model.blocks[0].ff[0].out_features
    vname = f"{'hybrid_' if hybrid else ''}spin4_{dynamics_mode}" if dynamics_mode != "static" else "spin4_static"
    tgt = ControlProbeLM(
        vname,
        d_model=rope_model.d_model,
        n_heads=rope_model.n_heads,
        n_layers=rope_model.n_layers,
        d_ff_base=d_ff_rope,
        bivector_rank=rope_model.bivector_rank,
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
                bivector_rank=rope_model.bivector_rank,
                n_spin4_heads=(1 if hybrid else None),
                spin4_block_fraction=(0.5 if hybrid else 1.0),
                dynamics_mode=dynamics_mode,
            )
    return tgt


@torch.no_grad()
def _eval_acc(mdl: nn.Module, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> float:
    mdl.eval()
    ids, pos, y = batch
    preds = mdl(ids, pos).argmax(dim=-1)
    mdl.train()
    return float((preds == y).float().mean().item() * 100.0)


def _train_model(
    mdl: nn.Module,
    train_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    curv_weight: float = 0.0,
) -> Dict[str, float]:
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.01)
    ids_tr, pos_tr, y_tr = train_data
    n_tr = ids_tr.shape[0]
    rng = np.random.default_rng(seed + 777)
    t0 = time.perf_counter()
    for _ in range(steps):
        idx = torch.tensor(rng.integers(0, n_tr, size=batch_size), dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        if curv_weight > 0.0:
            logits, curv = mdl(ids_tr[idx], pos_tr[idx], return_curvature=True)
            loss = F.cross_entropy(logits, y_tr[idx]) + curv_weight * curv
        else:
            logits = mdl(ids_tr[idx], pos_tr[idx])
            loss = F.cross_entropy(logits, y_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
    wall_s = time.perf_counter() - t0
    return {"train_s": round(wall_s, 3), "ms_per_step": round((wall_s / max(steps, 1)) * 1000.0, 2)}


def run_c2_pid_then_obltr_benchmarks() -> Dict[str, Any]:
    seeds = [11, 22, 33]
    # Order matches Ahmed's exact request: baselines -> PID FIRST -> LQR-OBLTR SECOND!
    variants = [
        "rope_tx",
        "spin4_static",
        "spin4_pid",
        "hybrid_spin4_pid",
        "spin4_lqr_obltr",
        "hybrid_spin4_lqr_obltr",
    ]

    # ---- Task R1: RULER Variable Tracking & 3.4x / 6.8x Extrapolation ----
    print("\n=== [Bench C2-R1] RULER 3.4x & 6.8x Extrapolation: PID First, Then LQR-OBLTR (3 Seeds) ===", flush=True)
    r1_tr = make_r1_dataset(640, 1001, mode="train_id")
    r1_id = make_r1_dataset(200, 1002, mode="train_id")
    r1_2x = make_r1_dataset(200, 1003, mode="ood_extrap_2x")
    r1_4x = make_r1_dataset(200, 1004, mode="ood_extrap_4x")

    r1_out: Dict[str, Any] = {}
    for v in variants:
        rows = []
        with PhaseResourceMonitor(f"r1_{v}") as mon:
            for sd in seeds:
                torch.manual_seed(sd)
                mdl = ControlProbeLM(v)
                cw = 0.015 if v != "rope_tx" else 0.0
                tm = _train_model(mdl, r1_tr, steps=260, batch_size=32, lr=3e-3, seed=sd, curv_weight=cw)
                rows.append({
                    "seed": sd,
                    "params": sum(p.numel() for p in mdl.parameters()),
                    "id_acc": round(_eval_acc(mdl, r1_id), 2),
                    "ood_2x_acc": round(_eval_acc(mdl, r1_2x), 2),
                    "ood_4x_acc": round(_eval_acc(mdl, r1_4x), 2),
                    **tm,
                })
        r1_out[v] = {
            "params": rows[0]["params"],
            "id_acc": round(float(np.mean([r["id_acc"] for r in rows])), 2),
            "id_acc_std": round(float(np.std([r["id_acc"] for r in rows])), 2),
            "ood_2x_acc": round(float(np.mean([r["ood_2x_acc"] for r in rows])), 2),
            "ood_2x_acc_std": round(float(np.std([r["ood_2x_acc"] for r in rows])), 2),
            "ood_4x_acc": round(float(np.mean([r["ood_4x_acc"] for r in rows])), 2),
            "ood_4x_acc_std": round(float(np.std([r["ood_4x_acc"] for r in rows])), 2),
            "ms_per_step": round(float(np.mean([r["ms_per_step"] for r in rows])), 2),
            "peak_rss_mib": mon.summary()["phase_peak_tree_rss_mib"],
            "per_seed": rows,
        }
        print(
            f"  R1 [{v:<22} | p={r1_out[v]['params']:,} | {r1_out[v]['ms_per_step']:5.1f} ms/st] "
            f"ID={r1_out[v]['id_acc']:5.1f}±{r1_out[v]['id_acc_std']:4.1f}% | "
            f"2x={r1_out[v]['ood_2x_acc']:5.1f}±{r1_out[v]['ood_2x_acc_std']:4.1f}% | "
            f"4x={r1_out[v]['ood_4x_acc']:5.1f}±{r1_out[v]['ood_4x_acc_std']:4.1f}%",
            flush=True,
        )

    # ---- Task R2: Zero-Shot OOD Nested Lexical Scope Shadowing ----
    print("\n=== [Bench C2-R2] Zero-Shot OOD Nested Lexical Scope: PID First, Then LQR-OBLTR (3 Seeds) ===", flush=True)
    r2_tr = make_r2_dataset(640, 2001, mode="train_id")
    r2_id = make_r2_dataset(200, 2002, mode="train_id")
    r2_d2o = make_r2_dataset(200, 2003, mode="ood_depth2_outer")
    r2_d2m = make_r2_dataset(200, 2004, mode="ood_depth2_middle")
    r2_lng = make_r2_dataset(200, 2005, mode="ood_long_inner")

    r2_out: Dict[str, Any] = {}
    for v in variants:
        rows = []
        with PhaseResourceMonitor(f"r2_{v}") as mon:
            for sd in seeds:
                torch.manual_seed(sd)
                mdl = ControlProbeLM(v)
                cw = 0.015 if v != "rope_tx" else 0.0
                tm = _train_model(mdl, r2_tr, steps=260, batch_size=32, lr=3e-3, seed=sd, curv_weight=cw)
                rows.append({
                    "seed": sd,
                    "params": sum(p.numel() for p in mdl.parameters()),
                    "id_acc": round(_eval_acc(mdl, r2_id), 2),
                    "d2_outer_acc": round(_eval_acc(mdl, r2_d2o), 2),
                    "d2_middle_acc": round(_eval_acc(mdl, r2_d2m), 2),
                    "long_inner_acc": round(_eval_acc(mdl, r2_lng), 2),
                    **tm,
                })
        r2_out[v] = {
            "params": rows[0]["params"],
            "id_acc": round(float(np.mean([r["id_acc"] for r in rows])), 2),
            "d2_outer_acc": round(float(np.mean([r["d2_outer_acc"] for r in rows])), 2),
            "d2_outer_std": round(float(np.std([r["d2_outer_acc"] for r in rows])), 2),
            "d2_middle_acc": round(float(np.mean([r["d2_middle_acc"] for r in rows])), 2),
            "d2_middle_std": round(float(np.std([r["d2_middle_acc"] for r in rows])), 2),
            "long_inner_acc": round(float(np.mean([r["long_inner_acc"] for r in rows])), 2),
            "long_inner_std": round(float(np.std([r["long_inner_acc"] for r in rows])), 2),
            "ms_per_step": round(float(np.mean([r["ms_per_step"] for r in rows])), 2),
            "peak_rss_mib": mon.summary()["phase_peak_tree_rss_mib"],
            "per_seed": rows,
        }
        print(
            f"  R2 [{v:<22} | {r2_out[v]['ms_per_step']:5.1f} ms/st] "
            f"ID={r2_out[v]['id_acc']:5.1f}% | "
            f"D2-Out={r2_out[v]['d2_outer_acc']:5.1f}±{r2_out[v]['d2_outer_std']:4.1f}% | "
            f"D2-Mid={r2_out[v]['d2_middle_acc']:5.1f}±{r2_out[v]['d2_middle_std']:4.1f}% | "
            f"Long-In={r2_out[v]['long_inner_acc']:5.1f}±{r2_out[v]['long_inner_std']:4.1f}%",
            flush=True,
        )

    # ---- Task R3: Zero-Spike RoPE -> Spin(4)-PID vs Spin(4)-LQR-OBLTR Continual Warm-Start ----
    print("\n=== [Bench C2-R3] Zero-Spike RoPE Warm-Start: Continued RoPE vs Static vs PID vs LQR-OBLTR ===", flush=True)
    # 80% base + 20% few-shot depth-2 continual pretraining mix (identical to v0.5.0 R3!)
    d2_few_o = make_r2_dataset(80, 3001, mode="ood_depth2_outer")
    d2_few_m = make_r2_dataset(80, 3002, mode="ood_depth2_middle")
    max_t = max(r2_tr[0].shape[1], d2_few_o[0].shape[1], d2_few_m[0].shape[1])

    def _pad_t(batch, T_max):
        ids, pos, y = batch
        if ids.shape[1] < T_max:
            pad = torch.full((ids.shape[0], T_max - ids.shape[1]), PAD_ID, dtype=ids.dtype)
            ids = torch.cat((ids, pad), dim=1)
        return ids, pos, y

    b_base, b_o, b_m = _pad_t(r2_tr, max_t), _pad_t(d2_few_o, max_t), _pad_t(d2_few_m, max_t)
    mix_data = (
        torch.cat((b_base[0], b_o[0], b_m[0]), dim=0),
        torch.cat((b_base[1], b_o[1], b_m[1]), dim=0),
        torch.cat((b_base[2], b_o[2], b_m[2]), dim=0),
    )

    branch_specs = [
        ("continued_rope", None, False),
        ("warmstart_spin4_static", "static", False),
        ("warmstart_spin4_pid", "pid", False),
        ("warmstart_spin4_lqr_obltr", "lqr_obltr", False),
        ("warmstart_hybrid_lqr_obltr", "lqr_obltr", True),
    ]
    r3_branches: Dict[str, List[Dict[str, Any]]] = {b[0]: [] for b in branch_specs}
    for sd in seeds:
        torch.manual_seed(sd)
        base_rope = ControlProbeLM("rope_tx")
        _train_model(base_rope, r2_tr, steps=220, batch_size=32, lr=3e-3, seed=sd)
        base_rope.eval()
        with torch.no_grad():
            ce_ref = float(F.cross_entropy(base_rope(r2_id[0], r2_id[1]), r2_id[2]).item())

        for bname, dmode, is_hyb in branch_specs:
            if dmode is None:
                mdl = ControlProbeLM("rope_tx")
                mdl.load_state_dict(base_rope.state_dict())
            else:
                mdl = clone_rope_to_ctrl_spin4(base_rope, dynamics_mode=dmode, hybrid=is_hyb)
            mdl.eval()
            with torch.no_grad():
                ce0 = float(F.cross_entropy(mdl(r2_id[0], r2_id[1]), r2_id[2]).item())
            delta_ce0 = abs(ce0 - ce_ref)
            mdl.train()
            tm = _train_model(mdl, mix_data, steps=100, batch_size=32, lr=1.5e-3, seed=sd + 90, curv_weight=(0.015 if dmode else 0.0))
            r3_branches[bname].append({
                "seed": sd,
                "step0_ce_delta": delta_ce0,
                "base_retention_acc": round(_eval_acc(mdl, r2_id), 2),
                "d2_outer_acc": round(_eval_acc(mdl, r2_d2o), 2),
                "d2_middle_acc": round(_eval_acc(mdl, r2_d2m), 2),
                "long_inner_acc": round(_eval_acc(mdl, r2_lng), 2),
                **tm,
            })

    r3_out: Dict[str, Any] = {}
    for bname, rows in r3_branches.items():
        d2o = float(np.mean([r["d2_outer_acc"] for r in rows]))
        d2m = float(np.mean([r["d2_middle_acc"] for r in rows]))
        r3_out[bname] = {
            "max_step0_ce_delta": max(r["step0_ce_delta"] for r in rows),
            "base_retention_acc": round(float(np.mean([r["base_retention_acc"] for r in rows])), 2),
            "base_retention_std": round(float(np.std([r["base_retention_acc"] for r in rows])), 2),
            "d2_outer_acc": round(d2o, 2),
            "d2_outer_std": round(float(np.std([r["d2_outer_acc"] for r in rows])), 2),
            "d2_middle_acc": round(d2m, 2),
            "d2_middle_std": round(float(np.std([r["d2_middle_acc"] for r in rows])), 2),
            "mean_d2_acc": round(0.5 * (d2o + d2m), 2),
            "long_inner_acc": round(float(np.mean([r["long_inner_acc"] for r in rows])), 2),
            "ms_per_step": round(float(np.mean([r["ms_per_step"] for r in rows])), 2),
            "per_seed": rows,
        }
        print(
            f"  R3 [{bname:<26} | |dCE0|={r3_out[bname]['max_step0_ce_delta']:.2e} | {r3_out[bname]['ms_per_step']:4.1f} ms/st] "
            f"Base={r3_out[bname]['base_retention_acc']:5.1f}% | "
            f"D2-Out={r3_out[bname]['d2_outer_acc']:5.1f}±{r3_out[bname]['d2_outer_std']:4.1f}% | "
            f"D2-Mid={r3_out[bname]['d2_middle_acc']:5.1f}±{r3_out[bname]['d2_middle_std']:4.1f}% | "
            f"MeanD2={r3_out[bname]['mean_d2_acc']:5.1f}% | LongIn={r3_out[bname]['long_inner_acc']:5.1f}%",
            flush=True,
        )

    return {"r1_ruler_extrapolation": r1_out, "r2_nested_lexical_scope": r2_out, "r3_continual_warmstart": r3_out}


def main() -> int:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    c1 = run_c1_control_and_4d_holonomy_audit()
    c2 = run_c2_pid_then_obltr_benchmarks()
    payload = {
        "benchmark": "Control-Theory State-Space Lie-Algebra Dynamics (dx/dt = Ax + Bu): PID vs LQR-OBLTR vs Static Spin(4) vs RoPE",
        "environment": collect_environment_disclosure(ROOT),
        "bench_c1_control_and_holonomy": c1,
        "bench_c2_pid_and_obltr_transformers": c2,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out = ROOT / "benchmarks" / "results" / "v070_control_pid_obltr_benchmarks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved PID & LQR-OBLTR Control Dynamics benchmark to {out} ({payload['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
