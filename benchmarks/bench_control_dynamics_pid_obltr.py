#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Control-Theory State-Space Dynamics Benchmark on Spin(4) Lie Algebra (dx/dt = Ax + Bu):
PID (Tested First) vs. LQR-OBLTR (Tested Second) vs. Static Open-Loop Spin(4) vs. RoPE.

Upgraded with First-Principles Lie-Group Physics (v0.7.0):
  - P0-1: Exact Dirac Interaction-Picture Gauge Factorization U_t = V_t * R_RoPE(t),
          eliminating the RoPE carrier commutator [omega e_1, delta_u] at ALL sequence lengths T!
          Audits BOTH V_t = prod cayley(delta_u_s) (non-commutative group scan) AND
          V_t = cayley(theta_t) (direct smooth rotor, literally 0.0 O(sqrt(T)) Levy area).
  - P0-2: Nyquist-calibrated LQR-OBLTR waterbed Pareto curve (phase margin vs white-noise RMS).
  - P0-3: Exact zero weight decay (weight_decay=0.0) on all controller gains, biases, norms,
          and non-trainable RoPE frequencies via build_zero_wd_param_groups.

Bench C1 (Control-Theory Waterbed Pareto & 4D Non-Commutative Holonomy Audit, T=32..4096).
Bench C2 (End-to-End 3-Seed Transformer Training on R1 RULER 6.8x, R2 Nested Scope & R3 Warm-Start).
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
    build_zero_wd_param_groups,
    cayley_unit_quaternion,
    discrete_delayed_closed_loop_audit,
    obltr_waterbed_pareto,
    quat_conj,
    quat_mul,
    quat_parallel_prefix,
    spin4_apply,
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
    print("\n=== [Bench C1] LQR-OBLTR Bode Waterbed Pareto & 4D Non-Commutative Holonomy (T=32..4096) ===", flush=True)

    # 1. Exact Kalman-OBLTR Bode Waterbed Pareto sweep (phase margin vs white-noise RMS)
    pareto_rows = obltr_waterbed_pareto(
        q_ltr_values=(0.25, 1.0, 1.5, 10.0, 100.0, 1e4, 1e6, 1e8),
    )
    for m in pareto_rows:
        print(
            f"  OBLTR q_LTR={m['q_ltr']:11.2f} | CARE_rel={m['care_rel_residual']:.1e} FARE_rel={m['fare_rel_residual']:.1e} | "
            f"LQR PM={m['lqr_phase_margin_deg']:5.2f} deg -> OBLTR PM={m['obltr_phase_margin_deg']:5.2f} deg | "
            f"DM={m['obltr_delay_margin_tokens']:4.2f} tok | LTR err={m['ltr_crossover_rel_err']:.5f} | noise_du_RMS={m['du_white_noise_rms']:.4f}",
            flush=True,
        )

    # 1b. Physical Pure Time-Delay Margin Erosion (e^{-s theta} / discrete z^{-d}, high-bandwidth vs Nyquist-calibrated)
    print("\n=== [Bench C1b] Physical Time-Delay Margin Erosion (e^{-s*theta} & Exact Discrete z^{-d}) ===", flush=True)
    delay_audit = discrete_delayed_closed_loop_audit(delay_steps=(0, 1, 2, 3))
    for grp_name, rows in delay_audit.items():
        for r in rows:
            pm = r.get("obltr_phase_margin_deg", r.get("phase_margin_deg"))
            gm = r.get("obltr_gain_margin_db", r.get("gain_margin_db"))
            dm = r.get("obltr_delay_margin_tokens", r.get("delay_margin_tokens"))
            ms = r.get("obltr_peak_sensitivity_ms", r.get("peak_sensitivity_ms"))
            wc = r.get("obltr_omega_c", r.get("omega_c"))
            st = "STABLE" if r["discrete_schur_stable"] else "UNSTABLE"
            print(
                f"  Delay [{grp_name:<31} | d={r['delay_tokens']} tok] wc={wc:5.3f} | "
                f"PM={pm:6.2f} deg | GM={gm:6.2f} dB | DM={dm:5.2f} tok | Ms={ms:5.2f} | "
                f"Schur rho={r['discrete_schur_radius']:.4f} ({st})",
                flush=True,
            )

    # 2. Real 4D non-commutative SU(2)xSU(2) quaternion holonomy drift across T = 32..4096!
    # Compares OLD coupled (b_RoPE + delta_u) vs NEW Interaction-Picture U_t = V_t * R_RoPE(t)!
    torch.manual_seed(2026)
    pid = LieAlgebraPIDController(n_heads=1).double()
    obltr = LieAlgebraLQROBLTRController(n_heads=1).double()

    omega = 0.04
    base_u = torch.tensor([math.tan(omega * 0.5), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    e0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)

    def _eval_coupled(du: torch.Tensor, in_clause_mask: torch.Tensor) -> Dict[str, float]:
        """Legacy coupled transport U_t = prod cayley(b_RoPE + du_t) (suffers carrier commutator!)."""
        gen = base_u.view(1, 1, 1, 1, 6) + du
        UL = quat_parallel_prefix(cayley_unit_quaternion(gen[..., :3]), dim=-2)
        UR = quat_parallel_prefix(cayley_unit_quaternion(gen[..., 3:]), dim=-2)
        gen_ref = base_u.view(1, 1, 1, 1, 6).expand_as(gen)
        UL_ref = quat_parallel_prefix(cayley_unit_quaternion(gen_ref[..., :3]), dim=-2)
        UR_ref = quat_parallel_prefix(cayley_unit_quaternion(gen_ref[..., 3:]), dim=-2)
        relL = quat_mul(quat_conj(UL_ref), UL)
        relR = quat_mul(quat_conj(UR_ref), UR)
        v_end = spin4_apply(relL[0, 0, 0, -1], relR[0, 0, 0, -1], e0)
        mid_idx = int(torch.nonzero(in_clause_mask, as_tuple=False).flatten()[len(torch.nonzero(in_clause_mask)) // 2].item())
        v_mid = spin4_apply(relL[0, 0, 0, mid_idx], relR[0, 0, 0, mid_idx], e0)
        return {
            "end_4d_align_err": round(float(abs(1.0 - float(v_end[0].item()))), 6),
            "mid_clause_orth_shift": round(float(torch.linalg.vector_norm(v_mid[1:]).item()), 4),
        }

    def _eval_interaction_group_scan(du: torch.Tensor, in_clause_mask: torch.Tensor) -> Dict[str, float]:
        """Exact Dirac Interaction-Picture U_t = V_t * R_RoPE(t) with V_t = prod cayley(du_s):
        ZERO carrier commutator [omega e_1, du_s] at ALL sequence lengths T!
        Relative error vs pure RoPE R_RoPE(t) is strictly V_t itself!
        """
        VL = quat_parallel_prefix(cayley_unit_quaternion(du[..., :3]), dim=-2)
        VR = quat_parallel_prefix(cayley_unit_quaternion(du[..., 3:]), dim=-2)
        v_end = spin4_apply(VL[0, 0, 0, -1], VR[0, 0, 0, -1], e0)
        mid_idx = int(torch.nonzero(in_clause_mask, as_tuple=False).flatten()[len(torch.nonzero(in_clause_mask)) // 2].item())
        v_mid = spin4_apply(VL[0, 0, 0, mid_idx], VR[0, 0, 0, mid_idx], e0)
        return {
            "end_4d_align_err": round(float(abs(1.0 - float(v_end[0].item()))), 6),
            "mid_clause_orth_shift": round(float(torch.linalg.vector_norm(v_mid[1:]).item()), 4),
        }

    def _eval_interaction_direct_rotor(theta: torch.Tensor, in_clause_mask: torch.Tensor) -> Dict[str, float]:
        """Exact Interaction-Picture with Direct Smooth Rotor V_t = cayley(theta_t):
        ZERO carrier commutator AND literally ZERO O(sqrt(T)) Levy area for all T -> inf!
        """
        VL = cayley_unit_quaternion(theta[..., :3])
        VR = cayley_unit_quaternion(theta[..., 3:])
        v_end = spin4_apply(VL[0, 0, 0, -1], VR[0, 0, 0, -1], e0)
        mid_idx = int(torch.nonzero(in_clause_mask, as_tuple=False).flatten()[len(torch.nonzero(in_clause_mask)) // 2].item())
        v_mid = spin4_apply(VL[0, 0, 0, mid_idx], VR[0, 0, 0, mid_idx], e0)
        return {
            "end_4d_align_err": round(float(abs(1.0 - float(v_end[0].item()))), 6),
            "mid_clause_orth_shift": round(float(torch.linalg.vector_norm(v_mid[1:]).item()), 4),
        }

    holonomy_rows: Dict[str, Any] = {}
    methods = (
        "static_coupled",
        "pid_coupled_legacy",
        "pid_interaction_scan",
        "lqr_obltr_interaction_scan",
        "lqr_obltr_interaction_direct",
    )
    for T in (32, 128, 300, 1000, 4096):
        stats: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
        c_start = T // 3
        c_end = min(T - 12, c_start + max(10, T // 8))
        clause_mask = torch.zeros(T, dtype=torch.bool)
        clause_mask[c_start:c_end] = True
        n_trials = 16 if T <= 1000 else 8
        for _ in range(n_trials):
            r = torch.randn(1, 1, 1, T, 6, dtype=torch.float64) * 0.12
            r[..., c_start:c_end, 1] += 0.9
            r[..., c_start:c_end, 5] += 0.9

            du_static = r.clone()
            du_static[..., c_start:c_end, 1] -= 0.9
            du_static[..., c_start:c_end, 5] -= 0.9
            du_static[..., c_start, 1] += 0.9
            du_static[..., c_start, 5] += 0.9
            du_static[..., c_end, 1] -= 0.9
            du_static[..., c_end, 5] -= 0.9

            du_pid, _, th_pid = pid(r, return_theta=True)
            du_ob, _, th_ob = obltr(r, return_theta=True)

            stats["static_coupled"].append(_eval_coupled(du_static, clause_mask))
            stats["pid_coupled_legacy"].append(_eval_coupled(du_pid, clause_mask))
            stats["pid_interaction_scan"].append(_eval_interaction_group_scan(du_pid, clause_mask))
            stats["lqr_obltr_interaction_scan"].append(_eval_interaction_group_scan(du_ob, clause_mask))
            stats["lqr_obltr_interaction_direct"].append(_eval_interaction_direct_rotor(th_ob, clause_mask))

        row = {}
        for k, vals in stats.items():
            row[k] = {
                "mean_end_4d_align_err": round(float(np.mean([v["end_4d_align_err"] for v in vals])), 5),
                "mean_mid_clause_orth_shift": round(float(np.mean([v["mid_clause_orth_shift"] for v in vals])), 4),
            }
        holonomy_rows[str(T)] = row
        print(
            f"  4D Holonomy T={T:4d} | Static={row['static_coupled']['mean_end_4d_align_err']:.4f} | "
            f"PID-legacy={row['pid_coupled_legacy']['mean_end_4d_align_err']:.4f} | "
            f"PID-IP-scan={row['pid_interaction_scan']['mean_end_4d_align_err']:.4f} | "
            f"OBLTR-IP-scan={row['lqr_obltr_interaction_scan']['mean_end_4d_align_err']:.4f} | "
            f"OBLTR-IP-direct={row['lqr_obltr_interaction_direct']['mean_end_4d_align_err']:.4f} "
            f"(clause orth={row['lqr_obltr_interaction_scan']['mean_mid_clause_orth_shift']:.3f})",
            flush=True,
        )

    return {
        "obltr_waterbed_pareto": pareto_rows,
        "physical_time_delay_audit": delay_audit,
        "noncomm_4d_holonomy_drift": holonomy_rows,
    }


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
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                        dynamics_mode="static", interaction_picture=False,
                    )
                )
            elif variant == "spin4_pid":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                        dynamics_mode="pid", interaction_picture=True, structural_map="group_scan",
                    )
                )
            elif variant == "hybrid_spin4_pid":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                        n_spin4_heads=1, spin4_block_fraction=0.5, dynamics_mode="pid",
                        interaction_picture=True, structural_map="group_scan",
                    )
                )
            elif variant == "spin4_lqr_obltr":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                        dynamics_mode="lqr_obltr", interaction_picture=True, structural_map="group_scan",
                    )
                )
            elif variant == "hybrid_spin4_lqr_obltr":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                        n_spin4_heads=1, spin4_block_fraction=0.5, dynamics_mode="lqr_obltr",
                        interaction_picture=True, structural_map="group_scan",
                    )
                )
            elif variant == "spin4_lqr_obltr_direct":
                blocks.append(
                    Spin4TransformerBlock(
                        d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank,
                        dynamics_mode="lqr_obltr", interaction_picture=True, structural_map="direct_rotor",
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


def clone_rope_to_ctrl_spin4(
    rope_model: ControlProbeLM, *, dynamics_mode: str, hybrid: bool = False, structural_map: str = "group_scan"
) -> ControlProbeLM:
    d_ff_rope = rope_model.blocks[0].ff[0].out_features
    if dynamics_mode == "static":
        vname = "spin4_static"
    elif structural_map == "direct_rotor":
        vname = "spin4_lqr_obltr_direct"
    else:
        vname = f"{'hybrid_' if hybrid else ''}spin4_{dynamics_mode}"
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
                interaction_picture=(dynamics_mode != "static"),
                structural_map=structural_map,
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
    # P0-3 fix: zero weight decay on all controller gains, biases, norms, and RoPE frequencies!
    opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=lr, weight_decay=0.01))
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
    # Exact order requested by Ahmed: baselines -> PID FIRST -> LQR-OBLTR SECOND!
    variants = [
        "rope_tx",
        "spin4_static",
        "spin4_pid",
        "hybrid_spin4_pid",
        "spin4_lqr_obltr",
        "hybrid_spin4_lqr_obltr",
        "spin4_lqr_obltr_direct",
    ]

    # ---- Task R1: RULER Variable Tracking & 3.4x / 6.8x Extrapolation ----
    print("\n=== [Bench C2-R1] RULER 3.4x & 6.8x Extrapolation (Interaction Picture): PID First, Then LQR-OBLTR ===", flush=True)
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
            f"  R1 [{v:<24} | p={r1_out[v]['params']:,} | {r1_out[v]['ms_per_step']:5.1f} ms/st] "
            f"ID={r1_out[v]['id_acc']:5.1f}±{r1_out[v]['id_acc_std']:4.1f}% | "
            f"2x={r1_out[v]['ood_2x_acc']:5.1f}±{r1_out[v]['ood_2x_acc_std']:4.1f}% | "
            f"4x={r1_out[v]['ood_4x_acc']:5.1f}±{r1_out[v]['ood_4x_acc_std']:4.1f}%",
            flush=True,
        )

    # ---- Task R2: Zero-Shot OOD Nested Lexical Scope Shadowing ----
    print("\n=== [Bench C2-R2] Zero-Shot OOD Nested Lexical Scope (Interaction Picture): PID First, Then LQR-OBLTR ===", flush=True)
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
            f"  R2 [{v:<24} | {r2_out[v]['ms_per_step']:5.1f} ms/st] "
            f"ID={r2_out[v]['id_acc']:5.1f}% | "
            f"D2-Out={r2_out[v]['d2_outer_acc']:5.1f}±{r2_out[v]['d2_outer_std']:4.1f}% | "
            f"D2-Mid={r2_out[v]['d2_middle_acc']:5.1f}±{r2_out[v]['d2_middle_std']:4.1f}% | "
            f"Long-In={r2_out[v]['long_inner_acc']:5.1f}±{r2_out[v]['long_inner_std']:4.1f}%",
            flush=True,
        )

    # ---- Task R3: Zero-Spike RoPE -> Spin(4)-PID vs Spin(4)-LQR-OBLTR Continual Warm-Start ----
    print("\n=== [Bench C2-R3] Zero-Spike RoPE Warm-Start (Interaction Picture): RoPE vs Static vs PID vs LQR-OBLTR ===", flush=True)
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
        ("continued_rope", None, False, "group_scan"),
        ("warmstart_spin4_static", "static", False, "group_scan"),
        ("warmstart_spin4_pid", "pid", False, "group_scan"),
        ("warmstart_spin4_lqr_obltr", "lqr_obltr", False, "group_scan"),
        ("warmstart_hybrid_lqr_obltr", "lqr_obltr", True, "group_scan"),
        ("warmstart_lqr_obltr_direct", "lqr_obltr", False, "direct_rotor"),
    ]
    r3_branches: Dict[str, List[Dict[str, Any]]] = {b[0]: [] for b in branch_specs}
    for sd in seeds:
        torch.manual_seed(sd)
        base_rope = ControlProbeLM("rope_tx")
        _train_model(base_rope, r2_tr, steps=220, batch_size=32, lr=3e-3, seed=sd)
        base_rope.eval()
        with torch.no_grad():
            ce_ref = float(F.cross_entropy(base_rope(r2_id[0], r2_id[1]), r2_id[2]).item())

        for bname, dmode, is_hyb, smap in branch_specs:
            if dmode is None:
                mdl = ControlProbeLM("rope_tx")
                mdl.load_state_dict(base_rope.state_dict())
            else:
                mdl = clone_rope_to_ctrl_spin4(base_rope, dynamics_mode=dmode, hybrid=is_hyb, structural_map=smap)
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
        "benchmark": "Control-Theory State-Space Lie-Algebra Dynamics (dx/dt = Ax + Bu, Interaction Picture): PID vs LQR-OBLTR vs Static Spin(4) vs RoPE",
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
