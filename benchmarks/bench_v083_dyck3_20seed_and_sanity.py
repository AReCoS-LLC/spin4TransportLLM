#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.8.3 Decisive 20-Seed Dyck-3 Tiebreaker + Mandatory A5/S5 Sanity Reproduction.

Pre-registered in docs/PREREGISTRATION.md (Part 3, Section 6) BEFORE execution:

  Task 1 (D20 — Single Primary Confirmatory Comparison, m = 1, zero family inflation):
    - Models: ONLY `spin4_exp` (41,232 p) vs. `path_attn_noconv` (41,656 p, strict parity).
    - Wider LR grid re-swept for BOTH on disjoint held-out ID validation split (seed=9999):
        {1e-3, 2e-3, 4e-3, 8e-3, 1.2e-2, 1.6e-2} at full 450 steps.
    - 20 brand-new disjoint confirmatory seeds: 101..120.
    - Evaluation: 500 sequences per length (ID_D3_L16, OOD_D4_L32, OOD_D6_L48).
    - Statistical tests: Clipped [0, 100] Student-t 95% CIs (df=19), bootstrap 95% CIs,
      two-sided paired Student-t test, AND exact 2^20 = 1,048,576 paired sign-flip
      permutation test.
    - Locked decision rule:
        ROW_2_DYCK3_GEOMETRY_CONFIRMED iff Spin4 > PaTH with non-overlapping 95% CIs,
        paired t p < 0.05, AND exact sign-flip permutation p < 0.05;
        otherwise ROW_3_STANDS_PERMANENTLY.

  Task 2 (S0 — Mandatory A5 / S5 Sanity Reproduction & Root-Cause Isolation):
    - S0-1: Controlled 2x2 factorial on 1-layer Neg-Eig DeltaNet S_5 using Part2LM:
        use_short_conv in {False, True} x steps in {500, 1200} (3 seeds: 11, 22, 33).
        Checks whether (no_conv, 1200) re-fits S_5 ID and descriptively isolates the Part 2 drop.
    - S0-2a: Faithful Siems et al. (NeurIPS 2025, arXiv:2502.10297v2 Sec. 5.1 / App. C.1)
        DeltaProduct (n_h=2, allow_neg_eigval=True, use_forget_gate=False, use_short_conv=False,
        1 layer, 12 heads x head_dim=32 -> d_model=384, wd=1e-6, lr=1e-3, bs=128, 2000 steps)
        on A_5 to verify our DeltaProductBlock learns A_5 in-distribution.
    - S0-2b (Exploratory): Longer-step compact d=32 diagnostic on A_5 (2000 steps, fixed lr=4e-3
        for all four models, no_conv, no_forget_gate, 3 seeds: 11, 22, 33) comparing DeltaProduct
        (n_h=2, 3), 2L PaTH (no_conv), and Exp-Spin(4) to report honestly whether baselines fit
        ID at 2000 steps without conv/forget-gate.
"""

from __future__ import annotations

import argparse
import json
import os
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

from spin4_transport import build_zero_wd_param_groups
from baselines_frontier import DeltaNetBlock, DeltaProductBlock, PaTHAttentionBlock
from bench_v080_standard_state_tracking import (
    A5_VOCAB,
    DYCK_STACK_VOCAB,
    S5_SWAP_VOCAB,
    _collate_dense,
    _collate_dyck_stack,
    _sample_a5_1layer_gens,
    _sample_dyck3_stack_top,
    _sample_s5_swaps,
    _set_seed,
    _wait_for_ram_floor,
)
from bench_v081_part2_fair_baselines import Part2LM, _select_best_lr_on_val, _sync
from sys_metrics import collect_environment_disclosure
from stats_ci import format_mean_ci, paired_seed_test, seed_summary_with_ci

LR_GRID_D20: Tuple[float, ...] = (1e-3, 2e-3, 4e-3, 8e-3, 1.2e-2, 1.6e-2)
SEEDS_D20: Tuple[int, ...] = tuple(range(101, 121))


class _CustomGroupLM(nn.Module):
    """Lightweight wrapper for exact sanity-reproduction blocks (custom conv/fg/heads)."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int,
        n_layers: int,
        blk_fn,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.blocks = nn.ModuleList([blk_fn() for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def _eval_group_sets(mdl: nn.Module, eval_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, Any]:
    mdl.eval()
    out: Dict[str, Any] = {}
    with torch.no_grad():
        for k, (ex, ey) in eval_sets.items():
            preds = mdl(ex).argmax(dim=-1)
            mask = ey != -100
            all_acc = 100.0 * float(((preds == ey) & mask).sum().item()) / float(mask.sum().item())
            fin_acc = 100.0 * float((preds[:, -1] == ey[:, -1]).sum().item()) / float(ex.shape[0])
            out[k] = {"all_step_acc": round(all_acc, 3), "final_acc": round(fin_acc, 3)}
    return out


# ===========================================================================
# Task 1 (D20): Decisive 20-Seed Dyck-3 Tiebreaker (Exp-Spin4 vs PaTH no-conv)
# ===========================================================================
def run_d20_dyck3_tiebreaker(
    seeds: Tuple[int, ...],
    *,
    steps: int = 450,
    batch_size: int = 64,
    eval_n: int = 500,
    lr_grid: Sequence[float] = LR_GRID_D20,
    dev: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    variants = ("spin4_exp", "path_attn_noconv")
    mdl_kw = dict(
        vocab_size=len(DYCK_STACK_VOCAB),
        num_classes=4,
        d_model=48,
        n_heads=4,
        n_layers=2,
        d_ff_spin4=96,
        bivector_rank=12,
        ref_spin4_variant="spin4_exp",
        zero_carrier=True,
        train_max_len=16,
    )
    param_counts = {v: sum(p.numel() for p in Part2LM(v, **mdl_kw).parameters()) for v in variants}
    flops_per_step = {v: Part2LM(v, **mdl_kw).estimate_step_flops(batch_size, 16) for v in variants}
    assert param_counts["path_attn_noconv"] >= param_counts["spin4_exp"], "Parameter parity violated"

    # Disjoint held-out validation split (ID D3 L16 ONLY, fresh seed 9999)
    val_rng = random.Random(999901)
    vx, vy, vp = _collate_dyck_stack(_sample_dyck3_stack_top(val_rng, min(300, eval_n), min_depth=2, max_depth=3, seq_len=16))
    vx, vy, vp = vx.to(dev), vy.to(dev), vp.to(dev)

    # Disjoint confirmatory test sets (fresh seed 888801, eval_n=500 per length)
    ev_rng = random.Random(888801)
    eval_sets = {}
    for name, min_d, max_d, L in [
        ("ID_D3_L16", 2, 3, 16),
        ("OOD_D4_L32", 4, 4, 32),
        ("OOD_D6_L48", 5, 6, 48),
    ]:
        ex, ey, ep = _collate_dyck_stack(_sample_dyck3_stack_top(ev_rng, eval_n, min_depth=min_d, max_depth=max_d, seq_len=L))
        eval_sets[name] = (ex.to(dev), ey.to(dev), ep.to(dev))

    def _sample_train(rng: random.Random, st: int) -> Tuple[torch.Tensor, torch.Tensor]:
        max_d = 2 if st <= int(0.30 * steps) else 3
        bx, by, _ = _collate_dyck_stack(_sample_dyck3_stack_top(rng, batch_size, min_depth=1, max_depth=max_d, seq_len=16))
        return bx, by

    def _eval_val(mdl: nn.Module) -> Tuple[float, float]:
        mdl.eval()
        with torch.no_grad():
            logits = mdl(vx)
            loss = float(F.cross_entropy(logits.reshape(-1, 4), vy.reshape(-1), ignore_index=-100).item())
            preds = logits.argmax(dim=-1)
            pop_ok = int(((preds == vy) & vp).sum().item())
            pop_tot = max(1, int(vp.sum().item()))
        return 100.0 * pop_ok / float(pop_tot), loss

    def _eval_test(mdl: nn.Module) -> Dict[str, Any]:
        mdl.eval()
        out: Dict[str, Any] = {}
        with torch.no_grad():
            for k, (ex, ey, ep) in eval_sets.items():
                logits = mdl(ex)
                loss = float(F.cross_entropy(logits.reshape(-1, 4), ey.reshape(-1), ignore_index=-100).item())
                preds = logits.argmax(dim=-1)
                mask = ey != -100
                all_acc = 100.0 * float(((preds == ey) & mask).sum().item()) / float(mask.sum().item())
                pop_acc = 100.0 * float(((preds == ey) & ep).sum().item()) / float(max(1, int(ep.sum().item())))
                out[k] = {"all_acc": round(all_acc, 3), "pop_restore_acc": round(pop_acc, 3), "loss": round(loss, 5)}
        return out

    print(
        f"\n=== [D20 Decisive Dyck-3 Tiebreaker] seeds={len(seeds)} ({seeds[0]}..{seeds[-1]}) "
        f"eval_n={eval_n} steps={steps} params={param_counts} ===",
        flush=True,
    )

    lr_selections: Dict[str, Any] = {}
    results: Dict[str, Any] = {}

    for v in variants:
        sel = _select_best_lr_on_val(
            v,
            lambda vv=v: Part2LM(vv, **mdl_kw),
            _sample_train,
            _eval_val,
            sweep_steps=steps,
            lr_grid=lr_grid,
            dev=dev,
        )
        lr_selections[v] = sel
        best_lr = sel["selected_lr"]
        print(f"  [LR Sweep | {v:18s}] selected_lr={best_lr:.1e} | summary={sel}", flush=True)

        per_seed = []
        for idx, sd in enumerate(seeds, 1):
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = Part2LM(v, **mdl_kw).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=best_lr, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=best_lr * 0.05)
            rng = random.Random(50000 + sd)
            _sync(dev)
            ts = time.perf_counter()
            mdl.train()
            last_loss = 0.0
            for st in range(1, steps + 1):
                bx, by = _sample_train(rng, st)
                bx, by = bx.to(dev), by.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(bx).reshape(-1, 4), by.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
                last_loss = float(loss.item())
            _sync(dev)
            ev = _eval_test(mdl)
            ood_m = 0.5 * (ev["OOD_D4_L32"]["pop_restore_acc"] + ev["OOD_D6_L48"]["pop_restore_acc"])
            per_seed.append(
                {
                    "seed": sd,
                    "wall_s": round(time.perf_counter() - ts, 2),
                    "final_train_loss": round(last_loss, 5),
                    "ood_pop_mean": round(ood_m, 3),
                    "eval": ev,
                }
            )
            if idx % 5 == 0 or idx == len(seeds):
                print(
                    f"    [{v:18s} | {idx:2d}/{len(seeds)} | seed={sd}] "
                    f"ID={ev['ID_D3_L16']['pop_restore_acc']:.1f}% | "
                    f"D4={ev['OOD_D4_L32']['pop_restore_acc']:.1f}% | "
                    f"D6={ev['OOD_D6_L48']['pop_restore_acc']:.1f}% | OOD={ood_m:.1f}%",
                    flush=True,
                )

        id_vals = [r["eval"]["ID_D3_L16"]["pop_restore_acc"] for r in per_seed]
        d4_vals = [r["eval"]["OOD_D4_L32"]["pop_restore_acc"] for r in per_seed]
        d6_vals = [r["eval"]["OOD_D6_L48"]["pop_restore_acc"] for r in per_seed]
        ood_vals = [r["ood_pop_mean"] for r in per_seed]
        results[v] = {
            "params": param_counts[v],
            "flops_per_step": flops_per_step[v],
            "selected_lr": best_lr,
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in per_seed])), 2),
            "ID_pop_ci": seed_summary_with_ci(id_vals),
            "OOD_D4_ci": seed_summary_with_ci(d4_vals),
            "OOD_D6_ci": seed_summary_with_ci(d6_vals),
            "OOD_pop_ci": seed_summary_with_ci(ood_vals),
            "per_seed": per_seed,
        }
        print(
            f"  ==> [{v:18s} | lr={best_lr:.1e}] ID={format_mean_ci(results[v]['ID_pop_ci'])} | "
            f"OOD={format_mean_ci(results[v]['OOD_pop_ci'])} | D6={format_mean_ci(results[v]['OOD_D6_ci'])}",
            flush=True,
        )

    s4_ood = [r["ood_pop_mean"] for r in results["spin4_exp"]["per_seed"]]
    pt_ood = [r["ood_pop_mean"] for r in results["path_attn_noconv"]["per_seed"]]
    s4_d6 = [r["eval"]["OOD_D6_L48"]["pop_restore_acc"] for r in results["spin4_exp"]["per_seed"]]
    pt_d6 = [r["eval"]["OOD_D6_L48"]["pop_restore_acc"] for r in results["path_attn_noconv"]["per_seed"]]

    test_ood = paired_seed_test(s4_ood, pt_ood)
    test_d6 = paired_seed_test(s4_d6, pt_d6)

    s4_ci = results["spin4_exp"]["OOD_pop_ci"]
    pt_ci = results["path_attn_noconv"]["OOD_pop_ci"]
    ci_non_overlap = bool(s4_ci["t_ci95_low"] > pt_ci["t_ci95_high"])
    confirmed = bool(
        s4_ci["mean"] > pt_ci["mean"]
        and ci_non_overlap
        and test_ood["p_paired_t"] < 0.05
        and test_ood["p_paired_perm_exact"] < 0.05
    )
    decision = "ROW_2_DYCK3_GEOMETRY_CONFIRMED" if confirmed else "ROW_3_STANDS_PERMANENTLY"

    print(
        f"\n  *** D20 VERDICT: {decision} ***\n"
        f"      Spin4 = {format_mean_ci(s4_ci)} vs PaTH(no-conv) = {format_mean_ci(pt_ci)}\n"
        f"      mean_diff = {test_ood['mean_diff']:+.3f} pp | wins = {test_ood['wins_a_gt_b']}/{len(seeds)} | "
        f"CI_non_overlap = {ci_non_overlap} | p_t = {test_ood['p_paired_t']:.6f} | "
        f"p_perm_exact = {test_ood['p_paired_perm_exact']:.6f}",
        flush=True,
    )

    return {
        "task": "d20_dyck3_tiebreaker",
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "eval_n": eval_n,
        "steps": steps,
        "lr_grid": list(lr_grid),
        "lr_selections": lr_selections,
        "variants": results,
        "paired_test_ood": test_ood,
        "paired_test_d6": test_d6,
        "ci_non_overlap": ci_non_overlap,
        "decision": decision,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# Task 2 (S0): Mandatory A5 / S5 Sanity Reproduction & Root-Cause Isolation
# ===========================================================================
def run_s0_sanity_reproduction(
    *,
    seeds_3: Tuple[int, ...] = (11, 22, 33),
    eval_n: int = 200,
    s0_steps_short: int = 500,
    s0_steps_long: int = 1200,
    siems_steps: int = 2000,
    fair_a5_steps: int = 2000,
    dev: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    def _build_eval(sampler, seed_rng: int) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        rng = random.Random(seed_rng)
        sets = {}
        for L in (12, 24, 48, 96):
            ex, ey, _ = _collate_dense(sampler(rng, eval_n, L, L))
            sets[f"L{L}"] = (ex.to(dev), ey.to(dev))
        return sets

    s5_eval = _build_eval(_sample_s5_swaps, 91200)
    a5_eval = _build_eval(_sample_a5_1layer_gens, 91100)

    def _train_group(
        mdl_fn,
        sampler,
        *,
        steps: int,
        lr: float,
        bs: int,
        wd: float,
        seed: int,
        use_curriculum: bool,
        eval_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    ) -> Dict[str, Any]:
        _wait_for_ram_floor(1.15)
        _set_seed(seed)
        mdl = mdl_fn().to(dev)
        opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=lr, weight_decay=wd))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
        rng = random.Random(7000 + seed)
        _sync(dev)
        ts = time.perf_counter()
        mdl.train()
        last_loss = 0.0
        for st in range(1, steps + 1):
            if use_curriculum:
                mx = 4 if st <= int(0.25 * steps) else (8 if st <= int(0.55 * steps) else 12)
                mn = 1
            else:
                mn, mx = 1, 12
            bx, by, _ = _collate_dense(sampler(rng, bs, mn, mx))
            bx, by = bx.to(dev), by.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(mdl(bx).reshape(-1, 5), by.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            last_loss = float(loss.item())
        _sync(dev)
        ev = _eval_group_sets(mdl, eval_sets)
        ood = float(np.mean([ev[f"L{L}"]["final_acc"] for L in (24, 48, 96)]))
        return {
            "seed": seed,
            "params": sum(p.numel() for p in mdl.parameters()),
            "wall_s": round(time.perf_counter() - ts, 2),
            "final_train_loss": round(last_loss, 5),
            "ID_L12": ev["L12"]["final_acc"],
            "OOD_final": round(ood, 3),
            "eval": ev,
        }

    # --- S0-1: 2x2 Factorial on 1-layer Neg-Eig DeltaNet S_5 ---
    print("\n=== [S0-1 Sanity] 1-Layer Neg-Eig DeltaNet S5 2x2 Factorial (conv x steps) ===", flush=True)
    s0_1: Dict[str, Any] = {}
    for use_conv in (False, True):
        for steps in (s0_steps_long, s0_steps_short):
            key = f"conv{int(use_conv)}_st{steps}"
            runs = []
            for sd in seeds_3:
                runs.append(
                    _train_group(
                        lambda uc=use_conv: _CustomGroupLM(
                            len(S5_SWAP_VOCAB),
                            5,
                            32,
                            1,
                            lambda: DeltaNetBlock(
                                32, 2, 64, beta_scale=2.0, use_decay_gate=False, use_short_conv=uc, conv_size=4
                            ),
                        ),
                        _sample_s5_swaps,
                        steps=steps,
                        lr=4e-3,
                        bs=48,
                        wd=0.01,
                        seed=sd,
                        use_curriculum=True,
                        eval_sets=s5_eval,
                    )
                )
            id_ci = seed_summary_with_ci([r["ID_L12"] for r in runs])
            ood_ci = seed_summary_with_ci([r["OOD_final"] for r in runs])
            s0_1[key] = {"use_short_conv": use_conv, "steps": steps, "ID_L12_ci": id_ci, "OOD_final_ci": ood_ci, "per_seed": runs}
            print(f"  [S0-1 | {key:15s}] ID={format_mean_ci(id_ci)} | OOD={format_mean_ci(ood_ci)}", flush=True)

    # --- S0-2a: Faithful Siems et al. (arXiv:2502.10297v2 Sec 5.1 / App C.1) DeltaProduct n_h=2 on A_5 ---
    print(f"\n=== [S0-2a Sanity] Siems et al. DeltaProduct (n_h=2, 1L, 12H x dh=32, no_fg, no_conv, {siems_steps}st) on A5 ===", flush=True)
    siems_a5 = _train_group(
        lambda: _CustomGroupLM(
            len(A5_VOCAB),
            5,
            384,
            1,
            lambda: DeltaProductBlock(
                384,
                12,
                384,
                num_householder=2,
                allow_neg_eigval=True,
                use_forget_gate=False,
                use_short_conv=False,
            ),
        ),
        _sample_a5_1layer_gens,
        steps=siems_steps,
        lr=1e-3,
        bs=128,
        wd=1e-6,
        seed=11,
        use_curriculum=False,
        eval_sets=a5_eval,
    )
    print(
        f"  [S0-2a | Siems DeltaProd h2 (12H, d=384)] params={siems_a5['params']:,} | "
        f"ID_L12={siems_a5['ID_L12']:.1f}% | OOD={siems_a5['OOD_final']:.1f}% | "
        f"L24={siems_a5['eval']['L24']['final_acc']:.1f}% L48={siems_a5['eval']['L48']['final_acc']:.1f}% "
        f"L96={siems_a5['eval']['L96']['final_acc']:.1f}% | {siems_a5['wall_s']:.1f}s",
        flush=True,
    )

    # --- S0-2b: Fair Longer-Step d=32 Diagnostic on A5 (no_conv, no_forget_gate, 2000 steps) ---
    print(f"\n=== [S0-2b Sanity] Longer-Step ({fair_a5_steps}st) A5 Diagnostic (d=32, no_conv, no_fg, 3 seeds) ===", flush=True)
    s0_2b_specs = {
        "deltaproduct_h2_1L_clean": (
            lambda: _CustomGroupLM(
                len(A5_VOCAB),
                5,
                32,
                1,
                lambda: DeltaProductBlock(
                    32, 2, 64, num_householder=2, allow_neg_eigval=True, use_forget_gate=False, use_short_conv=False
                ),
            ),
            4e-3,
        ),
        "deltaproduct_h3_1L_clean": (
            lambda: _CustomGroupLM(
                len(A5_VOCAB),
                5,
                32,
                1,
                lambda: DeltaProductBlock(
                    32, 2, 64, num_householder=3, allow_neg_eigval=True, use_forget_gate=False, use_short_conv=False
                ),
            ),
            4e-3,
        ),
        "path_2L_noconv": (
            lambda: _CustomGroupLM(
                len(A5_VOCAB), 5, 32, 2, lambda: PaTHAttentionBlock(32, 2, 64, use_short_conv=False)
            ),
            4e-3,
        ),
        "spin4_exp_1L": (
            lambda: Part2LM(
                "spin4_exp",
                len(A5_VOCAB),
                5,
                d_model=32,
                n_heads=2,
                n_layers=1,
                d_ff_spin4=64,
                bivector_rank=12,
                zero_carrier=True,
                train_max_len=17,
            ),
            4e-3,
        ),
    }
    s0_2b: Dict[str, Any] = {}
    for name, (mfn, lr) in s0_2b_specs.items():
        runs = [
            _train_group(
                mfn,
                _sample_a5_1layer_gens,
                steps=fair_a5_steps,
                lr=lr,
                bs=48,
                wd=0.01,
                seed=sd,
                use_curriculum=True,
                eval_sets=a5_eval,
            )
            for sd in seeds_3
        ]
        id_ci = seed_summary_with_ci([r["ID_L12"] for r in runs])
        ood_ci = seed_summary_with_ci([r["OOD_final"] for r in runs])
        s0_2b[name] = {"lr": lr, "steps": fair_a5_steps, "ID_L12_ci": id_ci, "OOD_final_ci": ood_ci, "per_seed": runs}
        print(f"  [S0-2b | {name:26s}] ID={format_mean_ci(id_ci)} | OOD={format_mean_ci(ood_ci)}", flush=True)

    return {
        "task": "s0_a5_s5_sanity_reproduction",
        "s0_1_s5_negeig_factorial": s0_1,
        "s0_2a_siems_deltaproduct_a5": siems_a5,
        "s0_2b_longer_step_a5_d32": s0_2b,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="v0.8.3 Decisive 20-Seed Dyck-3 Tiebreaker + A5/S5 Sanity Reproduction")
    ap.add_argument("--out", type=str, default=str(ROOT / "benchmarks" / "results" / "v083_dyck3_20seed_and_sanity.json"))
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu"))
    seeds_d20 = (101, 102) if args.smoke else SEEDS_D20
    steps_d20 = 4 if args.smoke else 450
    eval_n_d20 = 24 if args.smoke else 500
    lr_grid = (4e-3, 8e-3) if args.smoke else LR_GRID_D20

    seeds_s0 = (11, 22) if args.smoke else (11, 22, 33)
    s0_short = 4 if args.smoke else 500
    s0_long = 6 if args.smoke else 1200
    siems_st = 4 if args.smoke else 2000
    fair_a5_st = 4 if args.smoke else 2000
    eval_n_s0 = 24 if args.smoke else 200

    cfg = {
        "suite": "v083_dyck3_20seed_and_sanity",
        "seeds_d20": list(seeds_d20),
        "steps_d20": steps_d20,
        "eval_n_d20": eval_n_d20,
        "lr_grid_d20": list(lr_grid),
        "seeds_s0": list(seeds_s0),
        "s0_steps": [s0_short, s0_long, siems_st, fair_a5_st],
        "smoke": bool(args.smoke),
    }
    env = collect_environment_disclosure(ROOT, require_clean_git=(not args.allow_dirty), config=cfg)
    print(f"=== v0.8.3 Suite | device={dev} | git={env['git_commit'][:10]} | dirty={env['git_dirty']} ===", flush=True)

    t0 = time.perf_counter()
    d20 = run_d20_dyck3_tiebreaker(seeds_d20, steps=steps_d20, eval_n=eval_n_d20, lr_grid=lr_grid, dev=dev)
    s0 = run_s0_sanity_reproduction(
        seeds_3=seeds_s0,
        eval_n=eval_n_s0,
        s0_steps_short=s0_short,
        s0_steps_long=s0_long,
        siems_steps=siems_st,
        fair_a5_steps=fair_a5_st,
        dev=dev,
    )

    payload = {
        "suite": "v083_dyck3_20seed_and_sanity",
        "environment": env,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "d20_dyck3_tiebreaker": d20,
        "s0_sanity_reproduction": s0,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} ({out_p.stat().st_size/1024:.1f} KiB) in {payload['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
