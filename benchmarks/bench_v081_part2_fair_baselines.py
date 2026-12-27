#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.8.1 Part 2 Confirmatory Fair-Baseline Rerun (Pre-Registered in docs/PREREGISTRATION.md).

Decisive fair-baseline & control-ablation suite addressing every audit item:
  P2.1 dyck3_stack_top_fair       : 2L Dyck-3 stack-top (equal steps + FLOP-matched equal compute)
                                    vs tuned DeltaProduct (n_h=2,3), PaTH (conv=3 & no-conv),
                                    faithful paper Gated DeltaNet (beta in (0,1), Mamba2 alpha, conv=4),
                                    Neg-Eig DeltaNet (conv=4), YaRN (train_max_len=16), ALiBi, RoPE.
  P2.2 a5_fair                    : 1L DeltaProduct (n_h=2,3) vs 1L Exp-Spin(4), PLUS
                                    2L param-matched PaTH/NegEig-DN/Gated-DN/DeltaProduct(2,3) vs 2L Exp-Spin(4)
                                    (both equal steps AND FLOP-matched equal compute).
  P2.3 s5_fair                    : 1L DeltaProduct (n_h=2,3) vs 1L Exp-Spin(4), PLUS
                                    2L param-matched baselines vs 2L Exp-Spin(4) (reporting losses honestly).
  P2.4 mqar_controller_ablation   : 5-variant matched-parameter Spin(4) ablation:
                                      1. spin4_exp_zc (static)
                                      2. spin4_lqr_obltr_zc (single-scale LQR-OBLTR, +64p)
                                      3. spin4_pid_zc (PID)
                                      4. spin4_ms_obltr_zc (multi-scale LQR-OBLTR, +64p)
                                      5. spin4_exp_decay_zc (NON-control learned EMA, exact +64p!)
                                    PLUS tuned DeltaProduct(2,3), PaTH(conv=3), faithful Gated-DN,
                                    NegEig-DN(conv=4), YaRN(train_max_len=35), ALiBi, RoPE.
  P2.5 h3_retest_mqar_noisy_dyck  : H3 control-margin correlation across 8 fixed-Riccati LQR-OBLTR configs
                                    on TWO tasks NOT blocked by det=-1:
                                      (a) MQAR (F32, F64, F128 OOD)
                                      (b) Noisy-Filler Dyck-3 Stack-Top (train 0..2 noise/gap -> OOD 4,8,16/gap)
                                    compared against static & non-control +64p decay baselines.
  P2.6 holm_and_decision_table    : Paired per-seed tests (Spin4 vs every baseline) with Holm-Bonferroni
                                    adjustment across ALL task x baseline comparisons, plus automated
                                    evaluation of the locked 3-row Part 4 Decision Table.

Every model (including Spin(4)) runs a per-model LR sweep {1e-3, 2e-3, 4e-3, 8e-3} on a dedicated
held-out in-distribution validation split (seed=999, strictly disjoint from OOD test sets) before
evaluating 5 confirmatory seeds (11, 22, 33, 44, 55).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if not torch.cuda.is_available():
    torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    Spin4TransformerBlock,
    build_zero_wd_param_groups,
    multiscale_realistic_delay_audit,
    verify_obltr_margins,
)
from baselines_frontier import (
    DeltaNetBlock,
    DeltaProductBlock,
    PaTHAttentionBlock,
    StandardCausalAttentionBlock,
    estimate_block_flops_per_token_seq,
)
from bench_v080_standard_state_tracking import (
    A5_VOCAB,
    DEFAULT_SEEDS,
    DYCK_STACK_TOK,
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
from bench_v080_gate1_control_and_extrap import (
    MQAR_VOCAB_SIZE,
    _sample_mqar_batch,
)
from stats_ci import (
    format_mean_ci,
    holm_bonferroni_adjust,
    paired_seed_test,
    seed_summary_with_ci,
)
from sys_metrics import collect_environment_disclosure

LR_GRID: Tuple[float, ...] = (1.0e-3, 2.0e-3, 4.0e-3, 8.0e-3)
VAL_SEED: int = 999

# Noisy-filler Dyck-3 vocabulary: DYCK_STACK_VOCAB (0..7) + 8 noise tokens (8..15)
NOISY_DYCK_VOCAB_SIZE = len(DYCK_STACK_VOCAB) + 8
NOISY_DYCK_NOISE0 = len(DYCK_STACK_VOCAB)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _probe_fla_availability() -> Dict[str, Any]:
    """Check whether official flash-linear-attention (fla) kernels are installed."""
    info: Dict[str, Any] = {"installed": False, "version": None, "note": "using exact FLOP-matched budgets"}
    try:
        import fla  # type: ignore

        info["installed"] = True
        info["version"] = getattr(fla, "__version__", "unknown")
        info["note"] = "fla installed; exact FLOP-matched budgets also reported for hardware-independent parity"
    except Exception:
        pass
    return info


# ===========================================================================
# Noisy-Filler Dyck-3 Stack-Top Dataset (Pre-Registered H3 Noisy-Filler Test)
# ===========================================================================
def _sample_noisy_dyck3_stack_top(
    rng: random.Random,
    n: int,
    *,
    min_depth: int,
    max_depth: int,
    n_brackets: int,
    min_noise_gap: int,
    max_noise_gap: int,
) -> List[Tuple[List[int], List[int], List[bool]]]:
    """Formal Dyck-3 stack-top tracking with random irrelevant filler tokens inserted
    between brackets (testing whether LQR-OBLTR delay/noise filtering prevents drift
    across multi-token distractor gaps without det=-1 obstruction!).
    """
    base_items = _sample_dyck3_stack_top(
        rng, n, min_depth=min_depth, max_depth=max_depth, seq_len=n_brackets
    )
    noisy_items: List[Tuple[List[int], List[int], List[bool]]] = []
    for seq, tgts, pflags in base_items:
        nseq = [seq[0]]  # BOS
        ntgt = [tgts[0]]
        npf = [pflags[0]]
        for tok, tg, pf in zip(seq[1:], tgts[1:], pflags[1:]):
            gap = rng.randint(min_noise_gap, max_noise_gap)
            for _ in range(gap):
                nseq.append(NOISY_DYCK_NOISE0 + rng.randrange(8))
                ntgt.append(-100)
                npf.append(False)
            nseq.append(tok)
            ntgt.append(tg)
            npf.append(pf)
        noisy_items.append((nseq, ntgt, npf))
    return noisy_items


# ===========================================================================
# Unified Fair-Baseline Model Builder (Short Conv, DeltaProduct, Faithful GDN,
# Exact YaRN train_max_len, and Non-Control +64p Exponential Decay)
# ===========================================================================
def _build_part2_block(
    variant: str,
    d_model: int,
    n_heads: int,
    d_ff: int,
    *,
    bivector_rank: int = 12,
    zero_carrier: bool = True,
    spin4_block_fraction: float = 1.0,
    interaction_picture: bool = False,
    zero_carrier_structural: bool = False,
    train_max_len: int = 16,
    custom_obltr_cfg: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    if variant in ("rope_tx", "yarn_rope_tx", "alibi_tx", "nope_tx"):
        return StandardCausalAttentionBlock(
            d_model, n_heads, d_ff, mode=variant.replace("_tx", ""), train_max_len=train_max_len
        )
    if variant == "path_attn_noconv":
        return PaTHAttentionBlock(d_model, n_heads, d_ff, use_short_conv=False)
    if variant == "path_attn_conv":
        # Matches fla/layers/path_attn.py: use_w_shortconv=True, conv_size=3, conv_bias=False
        return PaTHAttentionBlock(d_model, n_heads, d_ff, use_short_conv=True, conv_size=3)
    if variant == "deltanet_negeig_conv":
        return DeltaNetBlock(
            d_model, n_heads, d_ff, beta_scale=2.0, use_decay_gate=False, use_short_conv=True, conv_size=4
        )
    if variant == "gated_deltanet_paper":
        # Exact Yang, Kautz, Hatamizadeh (ICLR 2025) / fla/layers/gated_deltanet.py:
        # beta in (0, 1), Mamba2-style alpha = exp(-exp(A_log) * softplus(a_proj + dt_bias)), conv_size=4
        return DeltaNetBlock(
            d_model,
            n_heads,
            d_ff,
            beta_scale=1.0,
            use_decay_gate=True,
            decay_mode="mamba2",
            use_short_conv=True,
            conv_size=4,
        )
    if variant == "deltaproduct_h2":
        # Siems et al. (NeurIPS 2025, arXiv:2502.10297): n_h=2, allow_neg_eigval=True, short_conv=4
        return DeltaProductBlock(
            d_model,
            n_heads,
            d_ff,
            num_householder=2,
            allow_neg_eigval=True,
            use_forget_gate=True,
            use_short_conv=True,
            conv_size=4,
        )
    if variant == "deltaproduct_h3":
        return DeltaProductBlock(
            d_model,
            n_heads,
            d_ff,
            num_householder=3,
            allow_neg_eigval=True,
            use_forget_gate=True,
            use_short_conv=True,
            conv_size=4,
        )

    # Spin(4) variants
    dmode = "static"
    ms = False
    max_scale = 40.0
    if variant == "spin4_exp":
        dmode, ms = "static", False
    elif variant == "spin4_exp_zc":
        dmode, ms = "static", False
        interaction_picture, zero_carrier_structural = True, True
    elif variant == "spin4_pid_zc":
        dmode, ms = "pid", False
        interaction_picture, zero_carrier_structural = True, True
    elif variant == "spin4_lqr_obltr_zc":
        dmode, ms = "lqr_obltr", False
        interaction_picture, zero_carrier_structural = True, True
    elif variant == "spin4_ms_obltr_zc":
        dmode, ms = "lqr_obltr", True
        interaction_picture, zero_carrier_structural = True, True
    elif variant == "spin4_exp_decay_zc":
        dmode, ms = "exp_decay", True
        interaction_picture, zero_carrier_structural = True, True
    elif variant == "spin4_custom_obltr":
        assert custom_obltr_cfg is not None
        dmode = "lqr_obltr"
        ms = bool(custom_obltr_cfg.get("multiscale_delay", False))
        max_scale = float(custom_obltr_cfg.get("max_delay_scale", 1.0))
        interaction_picture, zero_carrier_structural = True, True
    else:
        raise ValueError(f"Unknown Part 2 variant: {variant}")

    blk = Spin4TransformerBlock(
        d_model,
        n_heads,
        d_ff,
        causal=True,
        bivector_rank=bivector_rank,
        max_bivector_delta=math.pi,
        spin4_block_fraction=spin4_block_fraction,
        dynamics_mode=dmode,
        interaction_picture=interaction_picture,
        zero_carrier_structural=zero_carrier_structural,
        map_type="exp",
        multiscale_delay=ms,
        max_delay_scale=max_scale,
    )
    with torch.no_grad():
        if zero_carrier and not interaction_picture:
            blk.attn.rope_bias.zero_()
            nn.init.normal_(blk.attn.biv_up.weight, std=0.20 / math.pi)
        else:
            nn.init.normal_(blk.attn.biv_up.weight, std=0.05)
    if zero_carrier and not interaction_picture:
        blk.attn.rope_bias.requires_grad_(False)

    if custom_obltr_cfg is not None and blk.attn.dynamics_ctrl is not None:
        ctrl = blk.attn.dynamics_ctrl

        def _inv_sp(val: float, floor: float) -> float:
            y = max(val - floor, 1e-6)
            return math.log(math.expm1(y)) if y < 20.0 else y

        with torch.no_grad():
            if "q1" in custom_obltr_cfg:
                ctrl.raw_q1.fill_(_inv_sp(float(custom_obltr_cfg["q1"]), 0.02))
            if "q2" in custom_obltr_cfg:
                ctrl.raw_q2.fill_(_inv_sp(float(custom_obltr_cfg["q2"]), 0.01))
            if "zeta" in custom_obltr_cfg:
                ctrl.raw_zeta.fill_(_inv_sp(float(custom_obltr_cfg["zeta"]), 1e-3))
            if "q_ltr" in custom_obltr_cfg:
                ctrl.raw_q_ltr.fill_(_inv_sp(float(custom_obltr_cfg["q_ltr"]), 0.05))
            if "v_noise" in custom_obltr_cfg:
                ctrl.raw_v_noise.fill_(_inv_sp(float(custom_obltr_cfg["v_noise"]), 0.05))
            ctrl.raw_r_cost.fill_(_inv_sp(1.0, 0.05))
            ctrl.raw_w1.fill_(_inv_sp(0.02, 1e-3))
            ctrl.raw_w2.fill_(_inv_sp(0.05, 1e-3))
        if bool(custom_obltr_cfg.get("freeze_gains", True)):
            for p in ctrl.parameters():
                p.requires_grad_(False)
    return blk


def _flops_key_and_conv(variant: str) -> Tuple[str, bool, int]:
    if variant == "path_attn_noconv":
        return "path_attn", False, 1
    if variant == "path_attn_conv":
        return "path_attn", True, 1
    if variant == "deltanet_negeig_conv":
        return "deltanet_negeig", True, 1
    if variant == "gated_deltanet_paper":
        return "gated_deltanet_paper", True, 1
    if variant == "deltaproduct_h2":
        return "deltaproduct_h2", True, 2
    if variant == "deltaproduct_h3":
        return "deltaproduct_h3", True, 3
    return variant, False, 1


class Part2LM(nn.Module):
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
        ref_spin4_variant: str = "spin4_exp",
        zero_carrier: bool = True,
        spin4_block_fraction: float = 1.0,
        interaction_picture: bool = False,
        zero_carrier_structural: bool = False,
        train_max_len: int = 16,
        custom_obltr_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.bivector_rank = bivector_rank
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)

        if variant.startswith("spin4"):
            d_ff_use = d_ff_spin4
        else:
            ref_p = sum(
                p.numel()
                for p in _build_part2_block(
                    ref_spin4_variant,
                    d_model,
                    n_heads,
                    d_ff_spin4,
                    bivector_rank=bivector_rank,
                    zero_carrier=zero_carrier,
                    spin4_block_fraction=spin4_block_fraction,
                    interaction_picture=interaction_picture,
                    zero_carrier_structural=zero_carrier_structural,
                    train_max_len=train_max_len,
                ).parameters()
            )
            # Match parameters cleanly (allow smaller d_ff for wider models like DeltaProduct n_h=3
            # down to d_model//2 so we don't accidentally give baselines 3x parameters, while still
            # guaranteeing params(baseline) >= params(ref_spin4)!)
            d_ff_use = max(16, d_model // 2)
            while d_ff_use <= 4 * d_ff_spin4:
                p = sum(
                    q.numel()
                    for q in _build_part2_block(
                        variant, d_model, n_heads, d_ff_use, train_max_len=train_max_len
                    ).parameters()
                )
                if p >= ref_p:
                    break
                d_ff_use += 4
        self.d_ff_used = d_ff_use
        self.blocks = nn.ModuleList(
            [
                _build_part2_block(
                    variant,
                    d_model,
                    n_heads,
                    d_ff_use,
                    bivector_rank=bivector_rank,
                    zero_carrier=zero_carrier,
                    spin4_block_fraction=spin4_block_fraction,
                    interaction_picture=interaction_picture,
                    zero_carrier_structural=zero_carrier_structural,
                    train_max_len=train_max_len,
                    custom_obltr_cfg=custom_obltr_cfg,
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

    def estimate_step_flops(self, batch_size: int, seq_len: int) -> int:
        v_key, use_conv, nh = _flops_key_and_conv(self.variant)
        per_blk = estimate_block_flops_per_token_seq(
            v_key,
            self.d_model,
            self.n_heads,
            self.d_ff_used,
            seq_len,
            bivector_rank=self.bivector_rank,
            use_short_conv=use_conv,
            num_householder=nh,
        )
        # Forward + backward (~3x forward FLOPs) across n_layers and batch_size
        return int(3 * batch_size * self.n_layers * per_blk)


# ===========================================================================
# Shared Per-Model LR Selection on Held-Out In-Distribution Validation Split
# ===========================================================================
def _select_best_lr_on_val(
    variant: str,
    make_model_fn: Callable[[], nn.Module],
    sample_train_batch_fn: Callable[[random.Random, int], Tuple[torch.Tensor, torch.Tensor]],
    eval_val_fn: Callable[[nn.Module], Tuple[float, float]],
    *,
    sweep_steps: int,
    lr_grid: Sequence[float],
    dev: torch.device,
) -> Dict[str, Any]:
    """Sweep LR on a single dedicated validation seed (VAL_SEED=999) and evaluate ONLY
    on the held-out in-distribution validation split (strictly zero OOD test leakage!).
    """
    trials: List[Dict[str, Any]] = []
    best_lr = float(lr_grid[0])
    best_key = (-1.0, float("-inf"))
    for lr in lr_grid:
        _wait_for_ram_floor(1.15)
        _set_seed(VAL_SEED)
        mdl = make_model_fn().to(dev)
        opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=float(lr), weight_decay=0.01))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sweep_steps, eta_min=float(lr) * 0.05)
        rng = random.Random(55000 + VAL_SEED)
        mdl.train()
        for st in range(1, sweep_steps + 1):
            bx, by = sample_train_batch_fn(rng, st)
            bx, by = bx.to(dev), by.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(mdl(bx).reshape(-1, mdl.head.out_features), by.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
        val_acc, val_loss = eval_val_fn(mdl)
        trials.append({"lr": float(lr), "val_acc": round(val_acc, 3), "val_loss": round(val_loss, 5)})
        # Select highest validation accuracy, breaking ties (within 0.1 pp) by lowest val loss
        key = (round(val_acc, 1), -val_loss)
        if key > best_key:
            best_key = key
            best_lr = float(lr)
    return {"selected_lr": best_lr, "val_trials": trials}


# ===========================================================================
# Task P2.1: 2-Layer Dyck-3 Stack-Top (Equal Steps + FLOP-Matched Equal Compute)
# ===========================================================================
def run_p2_dyck3_fair(
    seeds: Tuple[int, ...],
    *,
    steps: int = 450,
    batch_size: int = 48,
    eval_n: int = 200,
    lr_grid: Sequence[float] = LR_GRID,
    dev: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    variants = (
        "rope_tx",
        "yarn_rope_tx",
        "alibi_tx",
        "deltanet_negeig_conv",
        "gated_deltanet_paper",
        "path_attn_noconv",
        "path_attn_conv",
        "deltaproduct_h2",
        "deltaproduct_h3",
        "spin4_exp",
    )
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
        train_max_len=16,  # Exact Dyck-3 training length!
    )
    param_counts = {v: sum(p.numel() for p in Part2LM(v, **mdl_kw).parameters()) for v in variants}
    flops_per_step = {v: Part2LM(v, **mdl_kw).estimate_step_flops(batch_size, 17) for v in variants}
    s4_p = param_counts["spin4_exp"]
    for v, c in param_counts.items():
        if not v.startswith("spin4"):
            assert c >= s4_p, f"Dyck-3 parity violated: {v}={c} < {s4_p}"

    # Held-out in-distribution validation split (for LR selection ONLY)
    val_rng = random.Random(77001)
    vx, vy, vpop = _collate_dyck_stack(_sample_dyck3_stack_top(val_rng, 160, min_depth=1, max_depth=3, seq_len=16))
    vx, vy, vpop = vx.to(dev), vy.to(dev), vpop.to(dev)

    # Disjoint confirmatory test sets
    eval_specs = (
        ("ID_D3_L16", 1, 3, 16),
        ("OOD_D4_L32", 4, 4, 32),
        ("OOD_D6_L48", 6, 6, 48),
    )
    ev_rng = random.Random(91005)
    eval_sets = {
        k: tuple(t.to(dev) for t in _collate_dyck_stack(_sample_dyck3_stack_top(ev_rng, eval_n, min_depth=mn, max_depth=mx, seq_len=sl)))
        for k, mn, mx, sl in eval_specs
    }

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
            ok = int(((preds == vy) & vpop).sum().item())
            tot = int(vpop.sum().item())
        return 100.0 * ok / max(tot, 1), loss

    def _eval_test(mdl: nn.Module) -> Dict[str, Any]:
        mdl.eval()
        ev_out: Dict[str, Any] = {}
        with torch.no_grad():
            for k, (ex, ey, epop) in eval_sets.items():
                preds = mdl(ex).argmax(dim=-1)
                mask = ey != -100
                all_acc = 100.0 * float(((preds == ey) & mask).sum().item()) / float(mask.sum().item())
                pop_acc = 100.0 * float(((preds == ey) & epop).sum().item()) / float(max(int(epop.sum().item()), 1))
                ev_out[k] = {"all_step_acc": round(all_acc, 3), "pop_restore_acc": round(pop_acc, 3)}
        return ev_out

    print(f"\n=== [P2.1 Dyck-3 Stack-Top Fair] dev={dev.type} steps={steps} seeds={list(seeds)} ===", flush=True)
    print(f"  Params: {param_counts}", flush=True)

    # FLOP-matched step budgets relative to Spin(4) @ steps
    ref_total_flops = flops_per_step["spin4_exp"] * steps
    min_f_steps = 2 if steps < 50 else 60
    eq_flop_steps = {
        v: max(min_f_steps, min(steps * 3, int(round(ref_total_flops / float(flops_per_step[v])))))
        for v in variants
    }
    print(f"  FLOP-matched steps (ref={steps} for spin4_exp): {eq_flop_steps}", flush=True)

    eq_step_res: Dict[str, Any] = {}
    eq_flop_res: Dict[str, Any] = {}
    lr_selections: Dict[str, Any] = {}
    sweep_steps = max(2, int(round(0.45 * steps)))

    for v in variants:
        sel = _select_best_lr_on_val(
            v,
            lambda vv=v: Part2LM(vv, **mdl_kw),
            _sample_train,
            _eval_val,
            sweep_steps=sweep_steps,
            lr_grid=lr_grid,
            dev=dev,
        )
        lr_selections[v] = sel
        best_lr = sel["selected_lr"]

        # 1) Equal-step 5-seed run
        per_seed = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = Part2LM(v, **mdl_kw).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=best_lr, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=best_lr * 0.05)
            rng = random.Random(3000 + sd)
            _sync(dev)
            ts = time.perf_counter()
            mdl.train()
            for st in range(1, steps + 1):
                bx, by = _sample_train(rng, st)
                bx, by = bx.to(dev), by.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(bx).reshape(-1, 4), by.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
            _sync(dev)
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "eval": _eval_test(mdl)})

        ood_vals = [0.5 * (r["eval"]["OOD_D4_L32"]["pop_restore_acc"] + r["eval"]["OOD_D6_L48"]["pop_restore_acc"]) for r in per_seed]
        id_vals = [r["eval"]["ID_D3_L16"]["pop_restore_acc"] for r in per_seed]
        d6_vals = [r["eval"]["OOD_D6_L48"]["pop_restore_acc"] for r in per_seed]
        eq_step_res[v] = {
            "params": param_counts[v],
            "flops_per_step": flops_per_step[v],
            "selected_lr": best_lr,
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in per_seed])), 2),
            "ID_pop_ci": seed_summary_with_ci(id_vals),
            "OOD_D6_ci": seed_summary_with_ci(d6_vals),
            "OOD_pop_ci": seed_summary_with_ci(ood_vals),
            "per_seed": per_seed,
        }
        print(
            f"  [EqStep | {v:22s} | lr={best_lr:.0e} | p={param_counts[v]:6,}] "
            f"ID={format_mean_ci(eq_step_res[v]['ID_pop_ci'])} | "
            f"OOD={format_mean_ci(eq_step_res[v]['OOD_pop_ci'])} | D6={format_mean_ci(eq_step_res[v]['OOD_D6_ci'])}",
            flush=True,
        )

        # 2) FLOP-matched equal-compute 5-seed run (reuse if eq_flop_steps == steps)
        f_steps = eq_flop_steps[v]
        if f_steps == steps:
            eq_flop_res[v] = dict(eq_step_res[v], steps=f_steps, total_flops=flops_per_step[v] * f_steps)
        else:
            per_seed_f = []
            for sd in seeds:
                _wait_for_ram_floor(1.15)
                _set_seed(sd)
                mdl = Part2LM(v, **mdl_kw).to(dev)
                opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=best_lr, weight_decay=0.01))
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=f_steps, eta_min=best_lr * 0.05)
                rng = random.Random(3000 + sd)
                _sync(dev)
                ts = time.perf_counter()
                mdl.train()
                for st in range(1, f_steps + 1):
                    max_d = 2 if st <= int(0.30 * f_steps) else 3
                    bx, by, _ = _collate_dyck_stack(
                        _sample_dyck3_stack_top(rng, batch_size, min_depth=1, max_depth=max_d, seq_len=16)
                    )
                    bx, by = bx.to(dev), by.to(dev)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(mdl(bx).reshape(-1, 4), by.reshape(-1), ignore_index=-100)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                    sched.step()
                _sync(dev)
                per_seed_f.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "eval": _eval_test(mdl)})
            ood_f = [0.5 * (r["eval"]["OOD_D4_L32"]["pop_restore_acc"] + r["eval"]["OOD_D6_L48"]["pop_restore_acc"]) for r in per_seed_f]
            d6_f = [r["eval"]["OOD_D6_L48"]["pop_restore_acc"] for r in per_seed_f]
            eq_flop_res[v] = {
                "params": param_counts[v],
                "steps": f_steps,
                "flops_per_step": flops_per_step[v],
                "total_flops": flops_per_step[v] * f_steps,
                "selected_lr": best_lr,
                "mean_wall_s": round(float(np.mean([r["wall_s"] for r in per_seed_f])), 2),
                "OOD_D6_ci": seed_summary_with_ci(d6_f),
                "OOD_pop_ci": seed_summary_with_ci(ood_f),
                "per_seed": per_seed_f,
            }
            print(
                f"  [EqFLOP | {v:22s} | st={f_steps:4d} | lr={best_lr:.0e}] "
                f"OOD={format_mean_ci(eq_flop_res[v]['OOD_pop_ci'])} | D6={format_mean_ci(eq_flop_res[v]['OOD_D6_ci'])}",
                flush=True,
            )

    return {
        "task": "dyck3_stack_top_fair",
        "train_max_len": 16,
        "lr_grid": list(lr_grid),
        "lr_selections": lr_selections,
        "param_counts": param_counts,
        "flops_per_step": flops_per_step,
        "equal_step": eq_step_res,
        "equal_flop": eq_flop_res,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# Tasks P2.2 & P2.3: Fair 1-Layer DeltaProduct + 2-Layer A_5 & S_5
# ===========================================================================
def run_p2_group_fair(
    group_name: str,
    *,
    vocab_size: int,
    sampler_fn,
    seeds: Tuple[int, ...],
    steps_1l: int = 600,
    steps_2l: int = 550,
    batch_size: int = 48,
    eval_n: int = 200,
    run_eq_flop_2l: bool = True,
    lr_grid: Sequence[float] = LR_GRID,
    dev: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    eval_lens = (12, 24, 48, 96)
    seed_off = 100 if group_name == "a5" else 200

    # Held-out validation split (ID L=12 ONLY)
    val_rng = random.Random(77000 + seed_off)
    vx, vy, _ = _collate_dense(sampler_fn(val_rng, min(160, eval_n), 12, 12))
    vx, vy = vx.to(dev), vy.to(dev)

    # Disjoint confirmatory test sets
    ev_rng = random.Random(91000 + seed_off)
    eval_sets = {}
    for L in eval_lens:
        ex, ey, _ = _collate_dense(sampler_fn(ev_rng, eval_n, L, L))
        eval_sets[f"L{L}"] = (ex.to(dev), ey.to(dev))

    def _make_train_sampler(total_steps: int):
        def _fn(rng: random.Random, st: int) -> Tuple[torch.Tensor, torch.Tensor]:
            if st <= int(0.25 * total_steps):
                mx = 4
            elif st <= int(0.55 * total_steps):
                mx = 8
            else:
                mx = 12
            bx, by, _ = _collate_dense(sampler_fn(rng, batch_size, 1, mx))
            return bx, by
        return _fn

    def _eval_val(mdl: nn.Module) -> Tuple[float, float]:
        mdl.eval()
        with torch.no_grad():
            logits = mdl(vx)
            loss = float(F.cross_entropy(logits.reshape(-1, 5), vy.reshape(-1), ignore_index=-100).item())
            preds = logits.argmax(dim=-1)
            fin_ok = int((preds[:, -1] == vy[:, -1]).sum().item())
        return 100.0 * fin_ok / float(vx.shape[0]), loss

    def _eval_test(mdl: nn.Module) -> Dict[str, Any]:
        mdl.eval()
        ev_out: Dict[str, Any] = {}
        with torch.no_grad():
            for k, (ex, ey) in eval_sets.items():
                preds = mdl(ex).argmax(dim=-1)
                mask = ey != -100
                all_acc = 100.0 * float(((preds == ey) & mask).sum().item()) / float(mask.sum().item())
                fin_acc = 100.0 * float((preds[:, -1] == ey[:, -1]).sum().item()) / float(ex.shape[0])
                ev_out[k] = {"all_step_acc": round(all_acc, 3), "final_acc": round(fin_acc, 3)}
        return ev_out

    def _run_depth(n_layers: int, variants: Sequence[str], steps: int, do_eq_flop: bool) -> Dict[str, Any]:
        mdl_kw = dict(
            vocab_size=vocab_size,
            num_classes=5,
            d_model=32,
            n_heads=2,
            n_layers=n_layers,
            d_ff_spin4=64,
            bivector_rank=12,
            ref_spin4_variant="spin4_exp",
            zero_carrier=True,
            train_max_len=17,  # 5 prefix slots + 12 generators
        )
        pcounts = {v: sum(p.numel() for p in Part2LM(v, **mdl_kw).parameters()) for v in variants}
        fstep = {v: Part2LM(v, **mdl_kw).estimate_step_flops(batch_size, 17) for v in variants}
        s4_p = pcounts["spin4_exp"]
        for v, c in pcounts.items():
            if not v.startswith("spin4"):
                assert c >= s4_p, f"{group_name} {n_layers}L parity violated: {v}={c} < {s4_p}"

        ref_flops = fstep["spin4_exp"] * steps
        min_f_st = 2 if steps < 50 else 80
        eq_f_steps = {v: max(min_f_st, min(steps * 3, int(round(ref_flops / float(fstep[v]))))) for v in variants}
        train_fn = _make_train_sampler(steps)
        sweep_steps = max(2, int(round(0.45 * steps)))

        print(f"\n=== [P2 {group_name.upper()} {n_layers}-Layer Fair] steps={steps} params={pcounts} ===", flush=True)
        eq_step_out: Dict[str, Any] = {}
        eq_flop_out: Dict[str, Any] = {}
        lr_sels: Dict[str, Any] = {}

        for v in variants:
            sel = _select_best_lr_on_val(
                v,
                lambda vv=v: Part2LM(vv, **mdl_kw),
                train_fn,
                _eval_val,
                sweep_steps=sweep_steps,
                lr_grid=lr_grid,
                dev=dev,
            )
            lr_sels[v] = sel
            best_lr = sel["selected_lr"]

            per_seed = []
            for sd in seeds:
                _wait_for_ram_floor(1.15)
                _set_seed(sd)
                mdl = Part2LM(v, **mdl_kw).to(dev)
                opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=best_lr, weight_decay=0.01))
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=best_lr * 0.05)
                rng = random.Random(1000 * n_layers + seed_off + sd)
                _sync(dev)
                ts = time.perf_counter()
                mdl.train()
                for st in range(1, steps + 1):
                    bx, by = train_fn(rng, st)
                    bx, by = bx.to(dev), by.to(dev)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(mdl(bx).reshape(-1, 5), by.reshape(-1), ignore_index=-100)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                    sched.step()
                _sync(dev)
                per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "eval": _eval_test(mdl)})

            id_vals = [r["eval"]["L12"]["final_acc"] for r in per_seed]
            ood_vals = [float(np.mean([r["eval"][f"L{L}"]["final_acc"] for L in (24, 48, 96)])) for r in per_seed]
            eq_step_out[v] = {
                "params": pcounts[v],
                "flops_per_step": fstep[v],
                "selected_lr": best_lr,
                "mean_wall_s": round(float(np.mean([r["wall_s"] for r in per_seed])), 2),
                "ID_L12_ci": seed_summary_with_ci(id_vals),
                "OOD_final_ci": seed_summary_with_ci(ood_vals),
                "per_seed": per_seed,
            }
            print(
                f"  [EqStep {n_layers}L | {v:22s} | lr={best_lr:.0e} | p={pcounts[v]:6,}] "
                f"ID={format_mean_ci(eq_step_out[v]['ID_L12_ci'])} | OOD={format_mean_ci(eq_step_out[v]['OOD_final_ci'])}",
                flush=True,
            )

            if do_eq_flop:
                fs = eq_f_steps[v]
                if fs == steps:
                    eq_flop_out[v] = dict(eq_step_out[v], steps=fs, total_flops=fstep[v] * fs)
                else:
                    tf_f = _make_train_sampler(fs)
                    per_seed_f = []
                    for sd in seeds:
                        _wait_for_ram_floor(1.15)
                        _set_seed(sd)
                        mdl = Part2LM(v, **mdl_kw).to(dev)
                        opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=best_lr, weight_decay=0.01))
                        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=fs, eta_min=best_lr * 0.05)
                        rng = random.Random(1000 * n_layers + seed_off + sd)
                        _sync(dev)
                        ts = time.perf_counter()
                        mdl.train()
                        for st in range(1, fs + 1):
                            bx, by = tf_f(rng, st)
                            bx, by = bx.to(dev), by.to(dev)
                            opt.zero_grad(set_to_none=True)
                            loss = F.cross_entropy(mdl(bx).reshape(-1, 5), by.reshape(-1), ignore_index=-100)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                            opt.step()
                            sched.step()
                        _sync(dev)
                        per_seed_f.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "eval": _eval_test(mdl)})
                    ood_f = [float(np.mean([r["eval"][f"L{L}"]["final_acc"] for L in (24, 48, 96)])) for r in per_seed_f]
                    eq_flop_out[v] = {
                        "params": pcounts[v],
                        "steps": fs,
                        "flops_per_step": fstep[v],
                        "total_flops": fstep[v] * fs,
                        "selected_lr": best_lr,
                        "mean_wall_s": round(float(np.mean([r["wall_s"] for r in per_seed_f])), 2),
                        "OOD_final_ci": seed_summary_with_ci(ood_f),
                        "per_seed": per_seed_f,
                    }
                    print(
                        f"  [EqFLOP {n_layers}L | {v:22s} | st={fs:4d}] OOD={format_mean_ci(eq_flop_out[v]['OOD_final_ci'])}",
                        flush=True,
                    )

        return {
            "n_layers": n_layers,
            "steps": steps,
            "lr_selections": lr_sels,
            "param_counts": pcounts,
            "flops_per_step": fstep,
            "equal_step": eq_step_out,
            "equal_flop": eq_flop_out if do_eq_flop else None,
        }

    # 1-layer multi-reflection fair comparison: DeltaProduct (n_h=2, 3) vs Exp-Spin(4)
    res_1l = _run_depth(1, ("deltaproduct_h2", "deltaproduct_h3", "spin4_exp"), steps_1l, do_eq_flop=False)
    # 2-layer full fair comparison
    vars_2l = (
        ("rope_tx", "alibi_tx", "deltanet_negeig_conv", "gated_deltanet_paper", "path_attn_conv", "deltaproduct_h2", "deltaproduct_h3", "spin4_exp")
        if group_name == "a5"
        else ("deltanet_negeig_conv", "gated_deltanet_paper", "path_attn_conv", "deltaproduct_h2", "deltaproduct_h3", "spin4_exp")
    )
    res_2l = _run_depth(2, vars_2l, steps_2l, do_eq_flop=run_eq_flop_2l)
    return {
        "task": f"{group_name}_fair",
        "train_max_len": 17,
        "layer_1": res_1l,
        "layer_2": res_2l,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# Task P2.4: MQAR 5-Variant Matched-Parameter Controller Ablation + Baselines
# ===========================================================================
def run_p2_mqar_ablation(
    seeds: Tuple[int, ...],
    *,
    steps: int = 360,
    batch_size: int = 48,
    eval_n: int = 200,
    lr_grid: Sequence[float] = LR_GRID,
    dev: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    spin4_ablation = (
        "spin4_exp_zc",
        "spin4_lqr_obltr_zc",
        "spin4_pid_zc",
        "spin4_ms_obltr_zc",
        "spin4_exp_decay_zc",
    )
    ext_baselines = (
        "rope_tx",
        "yarn_rope_tx",
        "alibi_tx",
        "deltanet_negeig_conv",
        "gated_deltanet_paper",
        "path_attn_conv",
        "deltaproduct_h2",
        "deltaproduct_h3",
    )
    variants = spin4_ablation + ext_baselines
    mdl_kw = dict(
        vocab_size=MQAR_VOCAB_SIZE,
        num_classes=8,
        d_model=48,
        n_heads=4,
        n_layers=2,
        d_ff_spin4=96,
        bivector_rank=12,
        ref_spin4_variant="spin4_ms_obltr_zc",
        spin4_block_fraction=0.5,
        interaction_picture=True,
        zero_carrier_structural=True,
        train_max_len=35,  # Exact max train len: 1 + 12 + 16 + 6 = 35
    )
    param_counts = {v: sum(p.numel() for p in Part2LM(v, **mdl_kw).parameters()) for v in variants}
    # Verify EXACT parameter match between Multi-Scale LQR-OBLTR and non-control learned EMA decay!
    assert param_counts["spin4_exp_decay_zc"] == param_counts["spin4_ms_obltr_zc"], (
        f"Non-control decay params ({param_counts['spin4_exp_decay_zc']}) != "
        f"MS-OBLTR params ({param_counts['spin4_ms_obltr_zc']})"
    )
    assert param_counts["spin4_ms_obltr_zc"] - param_counts["spin4_exp_zc"] == 64
    for v in ext_baselines:
        assert param_counts[v] >= param_counts["spin4_ms_obltr_zc"], f"MQAR parity violated for {v}"

    # Held-out in-distribution validation split (F12 ONLY)
    val_rng = random.Random(77401)
    vx, vy = tuple(t.to(dev) for t in _sample_mqar_batch(val_rng, 160, min_filler=12, max_filler=12))

    eval_spans = (12, 32, 64, 128)
    ev_rng = random.Random(96001)
    eval_sets = {
        sp: tuple(t.to(dev) for t in _sample_mqar_batch(ev_rng, eval_n, min_filler=sp, max_filler=sp))
        for sp in eval_spans
    }

    def _sample_train(rng: random.Random, st: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return _sample_mqar_batch(rng, batch_size, min_filler=8, max_filler=16)

    def _eval_val(mdl: nn.Module) -> Tuple[float, float]:
        mdl.eval()
        with torch.no_grad():
            logits = mdl(vx)
            loss = float(F.cross_entropy(logits.reshape(-1, 8), vy.reshape(-1), ignore_index=-100).item())
            preds = logits.argmax(dim=-1)
            mask = vy != -100
            acc = 100.0 * float(((preds == vy) & mask).sum().item()) / float(mask.sum().item())
        return acc, loss

    def _eval_test(mdl: nn.Module) -> Dict[str, Any]:
        mdl.eval()
        ev_out: Dict[str, Any] = {}
        with torch.no_grad():
            for sp, (ex, ey) in eval_sets.items():
                preds = mdl(ex).argmax(dim=-1)
                mask = ey != -100
                acc = 100.0 * float(((preds == ey) & mask).sum().item()) / float(mask.sum().item())
                ev_out[f"F{sp}"] = {"acc": round(acc, 3)}
        return ev_out

    print(f"\n=== [P2.4 MQAR 5-Variant Controller Ablation + Fair Baselines] steps={steps} ===", flush=True)
    print(f"  Exact +64p Match: spin4_ms_obltr_zc={param_counts['spin4_ms_obltr_zc']} == spin4_exp_decay_zc={param_counts['spin4_exp_decay_zc']}", flush=True)
    sweep_steps = max(2, int(round(0.50 * steps)))
    out_vars: Dict[str, Any] = {}
    lr_sels: Dict[str, Any] = {}

    for v in variants:
        sel = _select_best_lr_on_val(
            v,
            lambda vv=v: Part2LM(vv, **mdl_kw),
            _sample_train,
            _eval_val,
            sweep_steps=sweep_steps,
            lr_grid=lr_grid,
            dev=dev,
        )
        lr_sels[v] = sel
        best_lr = sel["selected_lr"]

        per_seed = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = Part2LM(v, **mdl_kw).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=best_lr, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=best_lr * 0.05)
            rng = random.Random(6000 + sd)
            _sync(dev)
            ts = time.perf_counter()
            mdl.train()
            for st in range(1, steps + 1):
                bx, by = _sample_train(rng, st)
                bx, by = bx.to(dev), by.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(bx).reshape(-1, 8), by.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
            _sync(dev)
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "eval": _eval_test(mdl)})

        id_vals = [r["eval"]["F12"]["acc"] for r in per_seed]
        ood_vals = [float(np.mean([r["eval"][f"F{sp}"]["acc"] for sp in (32, 64, 128)])) for r in per_seed]
        out_vars[v] = {
            "params": param_counts[v],
            "selected_lr": best_lr,
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in per_seed])), 2),
            "ID_F12_ci": seed_summary_with_ci(id_vals),
            "OOD_ci": seed_summary_with_ci(ood_vals),
            "per_seed": per_seed,
        }
        print(
            f"  [MQAR | {v:22s} | lr={best_lr:.0e} | p={param_counts[v]:6,}] "
            f"ID={format_mean_ci(out_vars[v]['ID_F12_ci'])} | OOD={format_mean_ci(out_vars[v]['OOD_ci'])}",
            flush=True,
        )

    return {
        "task": "mqar_controller_ablation",
        "train_max_len": 35,
        "param_counts": param_counts,
        "lr_selections": lr_sels,
        "variants": out_vars,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# Task P2.5: H3 Retest on MQAR & Noisy-Filler Dyck-3 (8 Fixed Riccati Configs)
# ===========================================================================
def _rank_corr_exact_perm(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    # Average ranks (handles ties properly)
    def _avg_ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        ranks = np.empty_like(a, dtype=np.float64)
        i = 0
        n = len(a)
        while i < n:
            j = i
            while j + 1 < n and abs(a[order[j + 1]] - a[order[i]]) < 1e-12:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        return ranks

    rx, ry = _avg_ranks(x), _avg_ranks(y)
    rho = float(np.corrcoef(rx, ry)[0, 1]) if np.std(ry) > 1e-12 else 0.0
    r_lin = float(np.corrcoef(np.log10(np.maximum(x, 1e-6)), y)[0, 1]) if np.std(y) > 1e-12 else 0.0
    n = len(xs)
    # Exact permutation test (8! = 40,320 -> exact in < 0.15s!)
    obs = abs(rho)
    ge = 0
    tot = 0
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
    if denom <= 1e-12:
        p_perm = 1.0
    else:
        for perm in itertools.permutations(ry_c):
            c = abs(float(np.dot(rx_c, perm)) / denom)
            if c >= obs - 1e-12:
                ge += 1
            tot += 1
        p_perm = float(ge) / float(tot)
    return {
        "spearman_rho": round(rho, 4),
        "spearman_perm_p_two_sided": round(p_perm, 6),
        "pearson_r_log_dm": round(r_lin, 4),
        "n_configs": n,
    }


def run_p2_h3_retest(
    seeds: Tuple[int, ...],
    *,
    mqar_steps: int = 320,
    noisy_dyck_steps: int = 360,
    batch_size: int = 48,
    eval_n: int = 200,
    mqar_lr: float = 4.0e-3,
    dyck_lr: float = 4.0e-3,
    dev: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # 8 identical-parameter fixed-Riccati LQR-OBLTR configs spanning DM_max in [0.89, 144.2] tokens
    sweep_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("c1_agg_dm0p89", {"q1": 0.80, "q2": 0.10, "zeta": 0.25, "v_noise": 0.5, "q_ltr": 10.0, "multiscale_delay": False, "max_delay_scale": 1.0, "freeze_gains": True}),
        ("c2_fast_dm1p85", {"q1": 0.45, "q2": 0.15, "zeta": 0.40, "v_noise": 1.0, "q_ltr": 4.0, "multiscale_delay": False, "max_delay_scale": 1.0, "freeze_gains": True}),
        ("c3_cal_s1_dm3p6", {"q1": 0.16, "q2": 0.20, "zeta": 0.60, "v_noise": 2.0, "q_ltr": 1.5, "multiscale_delay": False, "max_delay_scale": 1.0, "freeze_gains": True}),
        ("c4_ms_s2_dm7p2", {"q1": 0.16, "q2": 0.20, "zeta": 0.60, "v_noise": 2.0, "q_ltr": 1.5, "multiscale_delay": True, "max_delay_scale": 2.0, "freeze_gains": True}),
        ("c5_ms_s4_dm14p4", {"q1": 0.16, "q2": 0.20, "zeta": 0.60, "v_noise": 2.0, "q_ltr": 1.5, "multiscale_delay": True, "max_delay_scale": 4.0, "freeze_gains": True}),
        ("c6_ms_s10_dm36", {"q1": 0.16, "q2": 0.20, "zeta": 0.60, "v_noise": 2.0, "q_ltr": 1.5, "multiscale_delay": True, "max_delay_scale": 10.0, "freeze_gains": True}),
        ("c7_ms_s20_dm72", {"q1": 0.16, "q2": 0.20, "zeta": 0.60, "v_noise": 2.0, "q_ltr": 1.5, "multiscale_delay": True, "max_delay_scale": 20.0, "freeze_gains": True}),
        ("c8_ms_s40_dm144", {"q1": 0.16, "q2": 0.20, "zeta": 0.60, "v_noise": 2.0, "q_ltr": 1.5, "multiscale_delay": True, "max_delay_scale": 40.0, "freeze_gains": True}),
    ]

    # Compute exact theoretical DM_max for each of the 8 configs
    dms: List[float] = []
    th_info: List[Dict[str, float]] = []
    for _, cfg in sweep_specs:
        bm = verify_obltr_margins(
            q1=cfg["q1"], q2=cfg["q2"], r_cost=1.0, zeta=cfg["zeta"],
            w1=0.02, w2=0.05, v_noise=cfg["v_noise"], q_ltr=cfg["q_ltr"],
        )
        dm_base = float(bm["obltr_delay_margin_tokens"])
        dm_max = dm_base * (float(cfg["max_delay_scale"]) if cfg["multiscale_delay"] else 1.0)
        dms.append(dm_max)
        th_info.append({"pm_deg": float(bm["obltr_phase_margin_deg"]), "dm_base": round(dm_base, 3), "dm_max": round(dm_max, 3)})

    # --- (a) H3 on MQAR (no det=-1 obstruction) ---
    print(f"\n=== [P2.5a H3 Retest on MQAR (8 Fixed-Riccati Configs, lr={mqar_lr:.0e})] ===", flush=True)
    ev_rng_m = random.Random(96001)
    mqar_eval = {
        sp: tuple(t.to(dev) for t in _sample_mqar_batch(ev_rng_m, eval_n, min_filler=sp, max_filler=sp))
        for sp in (12, 32, 64, 128)
    }
    mqar_rows: List[Dict[str, Any]] = []
    for (cname, cfg), ti in zip(sweep_specs, th_info):
        per_seed = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = Part2LM(
                "spin4_custom_obltr", MQAR_VOCAB_SIZE, 8,
                d_model=48, n_heads=4, n_layers=2, d_ff_spin4=96, bivector_rank=12,
                spin4_block_fraction=0.5, interaction_picture=True, zero_carrier_structural=True,
                train_max_len=35, custom_obltr_cfg=cfg,
            ).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=mqar_lr, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=mqar_steps, eta_min=mqar_lr * 0.05)
            rng = random.Random(8100 + sd)
            mdl.train()
            for _ in range(mqar_steps):
                bx, by = _sample_mqar_batch(rng, batch_size, min_filler=8, max_filler=16)
                bx, by = bx.to(dev), by.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(bx).reshape(-1, 8), by.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
            mdl.eval()
            ev_s: Dict[str, float] = {}
            with torch.no_grad():
                for sp, (ex, ey) in mqar_eval.items():
                    preds = mdl(ex).argmax(dim=-1)
                    mask = ey != -100
                    ev_s[f"F{sp}"] = round(100.0 * float(((preds == ey) & mask).sum().item()) / float(mask.sum().item()), 3)
            per_seed.append({"seed": sd, "eval": ev_s})
        ood_vals = [float(np.mean([r["eval"][f"F{sp}"] for sp in (32, 64, 128)])) for r in per_seed]
        row = {
            "config_name": cname,
            "theoretical": ti,
            "OOD_ci": seed_summary_with_ci(ood_vals),
            "per_seed": per_seed,
        }
        mqar_rows.append(row)
        print(f"  [H3-MQAR | {cname:16s} | DM={ti['dm_max']:6.2f}] OOD={format_mean_ci(row['OOD_ci'])}", flush=True)

    mqar_corr = _rank_corr_exact_perm(dms, [r["OOD_ci"]["mean"] for r in mqar_rows])
    print(f"  => H3-MQAR Correlation: Spearman rho={mqar_corr['spearman_rho']:+.4f} (exact p={mqar_corr['spearman_perm_p_two_sided']:.4f}), Pearson r={mqar_corr['pearson_r_log_dm']:+.4f}", flush=True)

    # --- (b) H3 on Noisy-Filler Dyck-3 Stack-Top (Pre-Registered Noisy-Filler Test!) ---
    print(f"\n=== [P2.5b H3 Retest on Noisy-Filler Dyck-3 (8 Fixed-Riccati + Static + Non-Control Decay, lr={dyck_lr:.0e})] ===", flush=True)
    ev_rng_nd = random.Random(97001)
    nd_eval = {
        "ID_g1_D3": tuple(t.to(dev) for t in _collate_dyck_stack(_sample_noisy_dyck3_stack_top(ev_rng_nd, eval_n, min_depth=1, max_depth=3, n_brackets=12, min_noise_gap=0, max_noise_gap=2))),
        "OOD_g4_D4": tuple(t.to(dev) for t in _collate_dyck_stack(_sample_noisy_dyck3_stack_top(ev_rng_nd, eval_n, min_depth=4, max_depth=4, n_brackets=16, min_noise_gap=4, max_noise_gap=4))),
        "OOD_g8_D4": tuple(t.to(dev) for t in _collate_dyck_stack(_sample_noisy_dyck3_stack_top(ev_rng_nd, eval_n, min_depth=4, max_depth=4, n_brackets=16, min_noise_gap=8, max_noise_gap=8))),
        "OOD_g12_D6": tuple(t.to(dev) for t in _collate_dyck_stack(_sample_noisy_dyck3_stack_top(ev_rng_nd, eval_n, min_depth=6, max_depth=6, n_brackets=16, min_noise_gap=12, max_noise_gap=12))),
    }

    def _run_noisy_dyck_one(variant: str, cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        per_seed = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = Part2LM(
                variant, NOISY_DYCK_VOCAB_SIZE, 4,
                d_model=48, n_heads=4, n_layers=2, d_ff_spin4=96, bivector_rank=12,
                spin4_block_fraction=1.0, interaction_picture=True, zero_carrier_structural=True,
                train_max_len=36, custom_obltr_cfg=cfg,
            ).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=dyck_lr, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=noisy_dyck_steps, eta_min=dyck_lr * 0.05)
            rng = random.Random(8200 + sd)
            mdl.train()
            for st in range(1, noisy_dyck_steps + 1):
                max_d = 2 if st <= int(0.30 * noisy_dyck_steps) else 3
                bx, by, _ = _collate_dyck_stack(
                    _sample_noisy_dyck3_stack_top(rng, batch_size, min_depth=1, max_depth=max_d, n_brackets=12, min_noise_gap=0, max_noise_gap=2)
                )
                bx, by = bx.to(dev), by.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(bx).reshape(-1, 4), by.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
            mdl.eval()
            ev_s: Dict[str, float] = {}
            with torch.no_grad():
                for k, (ex, ey, epop) in nd_eval.items():
                    preds = mdl(ex).argmax(dim=-1)
                    pop_acc = 100.0 * float(((preds == ey) & epop).sum().item()) / float(max(int(epop.sum().item()), 1))
                    ev_s[k] = round(pop_acc, 3)
            per_seed.append({"seed": sd, "eval": ev_s})
        ood_vals = [float(np.mean([r["eval"][k] for k in ("OOD_g4_D4", "OOD_g8_D4", "OOD_g12_D6")])) for r in per_seed]
        return {"OOD_ci": seed_summary_with_ci(ood_vals), "per_seed": per_seed}

    nd_refs: Dict[str, Any] = {}
    for ref_v in ("spin4_exp_zc", "spin4_exp_decay_zc"):
        nd_refs[ref_v] = _run_noisy_dyck_one(ref_v, None)
        print(f"  [H3-NoisyDyck | {ref_v:18s}] OOD={format_mean_ci(nd_refs[ref_v]['OOD_ci'])}", flush=True)

    nd_rows: List[Dict[str, Any]] = []
    for (cname, cfg), ti in zip(sweep_specs, th_info):
        res_c = _run_noisy_dyck_one("spin4_custom_obltr", cfg)
        row = {"config_name": cname, "theoretical": ti, **res_c}
        nd_rows.append(row)
        print(f"  [H3-NoisyDyck | {cname:16s} | DM={ti['dm_max']:6.2f}] OOD={format_mean_ci(row['OOD_ci'])}", flush=True)

    nd_corr = _rank_corr_exact_perm(dms, [r["OOD_ci"]["mean"] for r in nd_rows])
    print(f"  => H3-NoisyDyck Correlation: Spearman rho={nd_corr['spearman_rho']:+.4f} (exact p={nd_corr['spearman_perm_p_two_sided']:.4f}), Pearson r={nd_corr['pearson_r_log_dm']:+.4f}", flush=True)

    return {
        "task": "h3_retest_mqar_and_noisy_dyck",
        "mqar": {"configs": mqar_rows, "correlation": mqar_corr},
        "noisy_dyck3": {"references": nd_refs, "configs": nd_rows, "correlation": nd_corr},
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# Task P2.6: Paired Per-Seed Tests + Holm-Bonferroni + Part 4 Decision Table
# ===========================================================================
def compute_holm_and_decision_table(results: Dict[str, Any]) -> Dict[str, Any]:
    """Compute paired per-seed tests (Spin4 vs every baseline) with Holm-Bonferroni
    correction across ALL task x baseline comparisons, and evaluate the locked Part 4
    Decision Table transparently.
    """
    comparisons: List[Dict[str, Any]] = []

    def _add_block(task_label: str, spin4_vals: Sequence[float], table: Dict[str, Any], ci_key: str, exclude: Sequence[str]):
        for bname, bval in table.items():
            if bname in exclude:
                continue
            b_vals = bval[ci_key]["values"]
            pt = paired_seed_test(spin4_vals, b_vals)
            s4_ci = seed_summary_with_ci(spin4_vals)
            b_ci = bval[ci_key]
            non_overlap_win = s4_ci["t_ci95_low"] > b_ci["t_ci95_high"]
            comparisons.append(
                {
                    "task": task_label,
                    "baseline": bname,
                    "spin4_mean": s4_ci["mean"],
                    "baseline_mean": b_ci["mean"],
                    "non_overlap_ci_win": bool(non_overlap_win),
                    **pt,
                }
            )

    if "dyck3_stack_top_fair" in results:
        dy = results["dyck3_stack_top_fair"]
        _add_block("dyck3_eq_step", dy["equal_step"]["spin4_exp"]["OOD_pop_ci"]["values"], dy["equal_step"], "OOD_pop_ci", ("spin4_exp",))
        _add_block("dyck3_eq_flop", dy["equal_flop"]["spin4_exp"]["OOD_pop_ci"]["values"], dy["equal_flop"], "OOD_pop_ci", ("spin4_exp",))

    if "a5_fair" in results:
        a5 = results["a5_fair"]
        _add_block("a5_1l_eq_step", a5["layer_1"]["equal_step"]["spin4_exp"]["OOD_final_ci"]["values"], a5["layer_1"]["equal_step"], "OOD_final_ci", ("spin4_exp",))
        _add_block("a5_2l_eq_step", a5["layer_2"]["equal_step"]["spin4_exp"]["OOD_final_ci"]["values"], a5["layer_2"]["equal_step"], "OOD_final_ci", ("spin4_exp",))
        if a5["layer_2"]["equal_flop"]:
            _add_block("a5_2l_eq_flop", a5["layer_2"]["equal_flop"]["spin4_exp"]["OOD_final_ci"]["values"], a5["layer_2"]["equal_flop"], "OOD_final_ci", ("spin4_exp",))

    if "s5_fair" in results:
        s5 = results["s5_fair"]
        _add_block("s5_1l_eq_step", s5["layer_1"]["equal_step"]["spin4_exp"]["OOD_final_ci"]["values"], s5["layer_1"]["equal_step"], "OOD_final_ci", ("spin4_exp",))
        _add_block("s5_2l_eq_step", s5["layer_2"]["equal_step"]["spin4_exp"]["OOD_final_ci"]["values"], s5["layer_2"]["equal_step"], "OOD_final_ci", ("spin4_exp",))

    if "mqar_controller_ablation" in results:
        mq = results["mqar_controller_ablation"]["variants"]
        _add_block("mqar_ms_obltr", mq["spin4_ms_obltr_zc"]["OOD_ci"]["values"], mq, "OOD_ci", ("spin4_ms_obltr_zc",))

    p_raw_t = [c["p_paired_t"] for c in comparisons]
    p_raw_perm = [c["p_paired_perm_exact"] for c in comparisons]
    p_holm_t = holm_bonferroni_adjust(p_raw_t)
    p_holm_perm = holm_bonferroni_adjust(p_raw_perm)
    for c, pt_adj, pp_adj in zip(comparisons, p_holm_t, p_holm_perm):
        c["p_holm_paired_t"] = pt_adj
        c["p_holm_perm_exact"] = pp_adj

    # Evaluate locked Part 4 Decision Table honestly!
    dyck_key_baselines = ("deltaproduct_h2", "deltaproduct_h3", "path_attn_conv", "path_attn_noconv")
    dyck_checks = [c for c in comparisons if c["task"] == "dyck3_eq_step" and c["baseline"] in dyck_key_baselines]
    dyck_holds = bool(dyck_checks) and all(
        c["non_overlap_ci_win"] and c["mean_diff"] > 0.0 and c["p_holm_paired_t"] < 0.05
        for c in dyck_checks
    )

    mqar_decay_chk = [c for c in comparisons if c["task"] == "mqar_ms_obltr" and c["baseline"] == "spin4_exp_decay_zc"]
    mqar_control_survives = bool(mqar_decay_chk) and (
        mqar_decay_chk[0]["non_overlap_ci_win"]
        and mqar_decay_chk[0]["mean_diff"] > 0.0
        and mqar_decay_chk[0]["p_holm_paired_t"] < 0.05
    )

    if dyck_holds and mqar_control_survives:
        row = "ROW_1_GEOMETRY_AND_CONTROL"
        verdict = "Dyck-3 holds vs tuned DeltaProduct/PaTH (non-overlapping CIs & Holm-significant) AND MQAR beats non-control +64p decay."
    elif dyck_holds and not mqar_control_survives:
        row = "ROW_2_GEOMETRY_ONLY"
        verdict = "Dyck-3 holds vs tuned DeltaProduct/PaTH, but MQAR gain does NOT beat the +64p non-control exponential decay baseline."
    else:
        row = "ROW_3_NO_ADVANTAGE_STOP"
        verdict = "Dyck-3 advantage disappears against tuned baselines (DeltaProduct/PaTH); STOP scaling and zero non-provisional patent spend."

    return {
        "n_comparisons": len(comparisons),
        "comparisons": comparisons,
        "decision_table": {
            "dyck3_holds_vs_tuned_deltaproduct_path": dyck_holds,
            "mqar_beats_non_control_decay": mqar_control_survives,
            "landed_row": row,
            "summary": verdict,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="v0.8.1 Part 2 Fair-Baseline & Control-Ablation Suite")
    ap.add_argument("--seeds", type=str, default="11,22,33,44,55")
    ap.add_argument("--smoke", action="store_true", help="Fast local CPU smoke verification (2 seeds, tiny steps)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out", type=str, default=str(ROOT / "benchmarks" / "results" / "v081_part2_fair_baselines_5seed.json"))
    args = ap.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = {"seeds": list(seeds), "lr_grid": list(LR_GRID), "smoke": bool(args.smoke), "device": dev.type}
    env = collect_environment_disclosure(ROOT, require_clean_git=(not args.allow_dirty), config=cfg)
    fla_info = _probe_fla_availability()

    if args.smoke:
        seeds = (11, 22)
        lr_grid: Sequence[float] = (4.0e-3,)
        bs = 8
        dyck_steps, a5_1l, a5_2l, s5_1l, s5_2l, mqar_steps, h3_m, h3_nd, eval_n = 3, 3, 3, 3, 3, 3, 2, 2, 8
    else:
        lr_grid = LR_GRID
        bs = 48
        dyck_steps, a5_1l, a5_2l, s5_1l, s5_2l, mqar_steps, h3_m, h3_nd, eval_n = 450, 600, 550, 500, 500, 360, 320, 360, 200

    t_all = time.perf_counter()
    print(f"=== v0.8.1 Part 2 Fair-Baseline Suite | dev={dev.type} | commit={env['git_commit'][:10]} | dirty={env['git_dirty']} ===", flush=True)
    print(f"  FLA kernel status: {fla_info}", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def _checkpoint(cur_tasks: Dict[str, Any], holm: Optional[Dict[str, Any]] = None) -> None:
        payload_tmp = {
            "benchmark": "v081_part2_fair_baselines_5seed",
            "environment": env,
            "fla_status": fla_info,
            "config": cfg,
            "tasks": cur_tasks,
            "holm_and_decision": holm,
            "total_wall_s": round(time.perf_counter() - t_all, 2),
        }
        out_p.write_text(json.dumps(payload_tmp, indent=2), encoding="utf-8")

    tasks: Dict[str, Any] = {}
    tasks["dyck3_stack_top_fair"] = run_p2_dyck3_fair(seeds, steps=dyck_steps, batch_size=bs, eval_n=eval_n, lr_grid=lr_grid, dev=dev)
    _checkpoint(tasks)
    tasks["a5_fair"] = run_p2_group_fair(
        "a5", vocab_size=len(A5_VOCAB), sampler_fn=_sample_a5_1layer_gens,
        seeds=seeds, steps_1l=a5_1l, steps_2l=a5_2l, batch_size=bs, eval_n=eval_n, run_eq_flop_2l=True, lr_grid=lr_grid, dev=dev,
    )
    _checkpoint(tasks)
    tasks["s5_fair"] = run_p2_group_fair(
        "s5", vocab_size=len(S5_SWAP_VOCAB), sampler_fn=_sample_s5_swaps,
        seeds=seeds, steps_1l=s5_1l, steps_2l=s5_2l, batch_size=bs, eval_n=eval_n, run_eq_flop_2l=False, lr_grid=lr_grid, dev=dev,
    )
    _checkpoint(tasks)
    tasks["mqar_controller_ablation"] = run_p2_mqar_ablation(seeds, steps=mqar_steps, batch_size=bs, eval_n=eval_n, lr_grid=lr_grid, dev=dev)
    _checkpoint(tasks)

    best_mqar_lr = float(tasks["mqar_controller_ablation"]["variants"]["spin4_ms_obltr_zc"]["selected_lr"])
    best_dyck_lr = float(tasks["dyck3_stack_top_fair"]["equal_step"]["spin4_exp"]["selected_lr"])
    tasks["h3_retest_mqar_and_noisy_dyck"] = run_p2_h3_retest(
        seeds, mqar_steps=h3_m, noisy_dyck_steps=h3_nd, batch_size=bs, eval_n=eval_n,
        mqar_lr=best_mqar_lr, dyck_lr=best_dyck_lr, dev=dev,
    )

    holm_decision = compute_holm_and_decision_table(tasks)
    print("\n=== LOCKED PART 4 DECISION TABLE RESULT ===", flush=True)
    print(json.dumps(holm_decision["decision_table"], indent=2), flush=True)

    _checkpoint(tasks, holm_decision)
    print(f"\nSaved {out_p} ({out_p.stat().st_size / 1024:.1f} KiB, {time.perf_counter() - t_all:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
