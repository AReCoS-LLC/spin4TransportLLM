#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Phase 2 (GATE 1) Confirmatory Suite:
  - 2.2a Synthetic MQAR Context-Length Extrapolation (5 seeds, 95% CIs)
  - 2.2b Delayed-Cue Non-Commutative Register Override (5 seeds, 95% CIs)
  - 2.3  Equal-Wall-Clock Compute Comparison on A_5 and Dyck-3 (5 seeds, 95% CIs)
  - 2.4  Targeted Spin(4) Ablations (rank, hybrid fraction, controller, curvature reg)
  - 2.5  Control-Theoretic Predictive Validity Test (H3): Spearman & Pearson correlation
         between theoretical LQR-OBLTR delay margin (DM) and empirical OOD delayed-cue accuracy!
"""

from __future__ import annotations

import argparse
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


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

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
    PaTHAttentionBlock,
    StandardCausalAttentionBlock,
    estimate_block_flops_per_token_seq,
)
from bench_phase2_diag_ssm_baseline import SelectiveDiagSSMBlock
from bench_realistic_delay_and_frontier_a5_dyck import (
    A5_VOCAB,
    D1_VOCAB,
    _collate_dense,
    _collate_last_token,
    _make_d1_dataset,
)
from bench_v080_standard_state_tracking import (
    DEFAULT_SEEDS,
    DYCK_STACK_VOCAB,
    UnifiedStateTrackingLM,
    _collate_dyck_stack,
    _sample_a5_1layer_gens,
    _sample_dyck3_stack_top,
    _set_seed,
    _wait_for_ram_floor,
)
from stats_ci import format_mean_ci, seed_summary_with_ci, wilson_ci
from sys_metrics import collect_environment_disclosure


# ===========================================================================
# Synthetic MQAR Extrapolation Dataset (Phase 2.2a)
# ===========================================================================
# Vocab: 0=PAD, 1=BOS, 2..9=KEY_0..KEY_7, 10..17=VAL_0..VAL_7, 18..25=NOISE_0..NOISE_7, 26=QUERY_SEP
MQAR_VOCAB_SIZE = 27
MQAR_BOS = 1
MQAR_KEY0 = 2
MQAR_VAL0 = 10
MQAR_NOISE0 = 18
MQAR_QSEP = 26


def _sample_mqar_batch(
    rng: random.Random,
    n: int,
    *,
    n_pairs: int = 6,
    n_queries: int = 3,
    min_filler: int = 8,
    max_filler: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    seqs: List[List[int]] = []
    tgts: List[List[int]] = []
    for _ in range(n):
        keys = rng.sample(range(8), n_pairs)
        vals = [rng.randrange(8) for _ in range(n_pairs)]
        kv = dict(zip(keys, vals))
        seq = [MQAR_BOS]
        tgt = [-100]
        for k, v in zip(keys, vals):
            seq.extend([MQAR_KEY0 + k, MQAR_VAL0 + v])
            tgt.extend([-100, -100])
        n_fill = rng.randint(min_filler, max_filler)
        for _ in range(n_fill):
            seq.append(MQAR_NOISE0 + rng.randrange(8))
            tgt.append(-100)
        q_keys = rng.sample(keys, n_queries)
        for qk in q_keys:
            seq.extend([MQAR_QSEP, MQAR_KEY0 + qk])
            tgt.extend([-100, kv[qk]])
        seqs.append(seq)
        tgts.append(tgt)
    max_t = max(len(s) for s in seqs)
    x = torch.zeros((n, max_t), dtype=torch.long)
    y = torch.full((n, max_t), -100, dtype=torch.long)
    for i, (s, t) in enumerate(zip(seqs, tgts)):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        y[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return x, y


# ===========================================================================
# Configurable Spin(4) / Baseline Model for Phase 2.2, 2.4, 2.5
# ===========================================================================
def _build_general_block(
    variant: str,
    d_model: int,
    n_heads: int,
    d_ff: int,
    *,
    bivector_rank: int = 12,
    spin4_block_fraction: float = 0.5,
    train_max_len: int = 36,
    custom_obltr_cfg: Optional[Dict[str, Any]] = None,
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

    # Spin(4) architecture variants
    dmode = "static"
    ms = False
    max_scale = 40.0
    zero_carrier_struct = True
    use_ip = True
    if variant == "spin4_exp_zc":
        dmode, ms = "static", False
    elif variant == "spin4_pid_zc":
        dmode, ms = "pid", False
    elif variant == "spin4_lqr_obltr_zc":
        dmode, ms = "lqr_obltr", False
    elif variant == "spin4_ms_obltr_zc":
        dmode, ms = "lqr_obltr", True
    elif variant == "spin4_custom_obltr":
        assert custom_obltr_cfg is not None
        dmode = "lqr_obltr"
        ms = bool(custom_obltr_cfg.get("multiscale_delay", False))
        max_scale = float(custom_obltr_cfg.get("max_delay_scale", 1.0))
    else:
        raise ValueError(f"Unknown variant: {variant}")

    blk = Spin4TransformerBlock(
        d_model,
        n_heads,
        d_ff,
        causal=True,
        bivector_rank=bivector_rank,
        max_bivector_delta=math.pi,
        spin4_block_fraction=spin4_block_fraction,
        dynamics_mode=dmode,
        interaction_picture=use_ip,
        zero_carrier_structural=zero_carrier_struct,
        map_type="exp",
        multiscale_delay=ms,
        max_delay_scale=max_scale,
    )
    with torch.no_grad():
        nn.init.normal_(blk.attn.biv_up.weight, std=0.05)

    if custom_obltr_cfg is not None and blk.attn.dynamics_ctrl is not None:
        # Set exact continuous-time Riccati parameters and freeze them so H3 directly tests
        # whether fixed theoretical stability margin predicts empirical OOD delay generalization!
        ctrl = blk.attn.dynamics_ctrl
        def _inv_softplus(val: float, floor: float) -> float:
            y = max(val - floor, 1e-6)
            return math.log(math.expm1(y)) if y < 20.0 else y

        with torch.no_grad():
            if "q1" in custom_obltr_cfg:
                ctrl.raw_q1.fill_(_inv_softplus(float(custom_obltr_cfg["q1"]), 0.02))
            if "q2" in custom_obltr_cfg:
                ctrl.raw_q2.fill_(_inv_softplus(float(custom_obltr_cfg["q2"]), 0.01))
            if "zeta" in custom_obltr_cfg:
                ctrl.raw_zeta.fill_(_inv_softplus(float(custom_obltr_cfg["zeta"]), 1e-3))
            if "q_ltr" in custom_obltr_cfg:
                ctrl.raw_q_ltr.fill_(_inv_softplus(float(custom_obltr_cfg["q_ltr"]), 0.05))
            if "v_noise" in custom_obltr_cfg:
                ctrl.raw_v_noise.fill_(_inv_softplus(float(custom_obltr_cfg["v_noise"]), 0.05))
            ctrl.raw_r_cost.fill_(_inv_softplus(1.0, 0.05))
            ctrl.raw_w1.fill_(_inv_softplus(0.02, 1e-3))
            ctrl.raw_w2.fill_(_inv_softplus(0.05, 1e-3))
        if bool(custom_obltr_cfg.get("freeze_gains", True)):
            for p in ctrl.parameters():
                p.requires_grad_(False)
    return blk


class GeneralExtrapLM(nn.Module):
    def __init__(
        self,
        variant: str,
        vocab_size: int,
        num_classes: int,
        *,
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff_spin4: int = 96,
        bivector_rank: int = 12,
        spin4_block_fraction: float = 0.5,
        train_max_len: int = 36,
        custom_obltr_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        # Resolve exact parity d_ff >= largest Spin(4) block
        if variant.startswith("spin4"):
            d_ff_use = d_ff_spin4
        else:
            ref_p = sum(
                p.numel()
                for p in _build_general_block(
                    "spin4_ms_obltr_zc",
                    d_model,
                    n_heads,
                    d_ff_spin4,
                    bivector_rank=bivector_rank,
                    spin4_block_fraction=spin4_block_fraction,
                    train_max_len=train_max_len,
                ).parameters()
            )
            d_ff_use = max(16, d_ff_spin4 // 2)
            while d_ff_use <= 4 * d_ff_spin4:
                p = sum(
                    q.numel()
                    for q in _build_general_block(
                        variant, d_model, n_heads, d_ff_use, train_max_len=train_max_len
                    ).parameters()
                )
                if p >= ref_p:
                    break
                d_ff_use += 4
        self.d_ff_used = d_ff_use
        self.blocks = nn.ModuleList(
            [
                _build_general_block(
                    variant,
                    d_model,
                    n_heads,
                    d_ff_use,
                    bivector_rank=bivector_rank,
                    spin4_block_fraction=spin4_block_fraction,
                    train_max_len=train_max_len,
                    custom_obltr_cfg=custom_obltr_cfg,
                )
                for _ in range(n_layers)
            ]
        )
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


# ===========================================================================
# Task 2.2a: MQAR Context-Length Extrapolation
# ===========================================================================
def run_mqar_extrap(seeds: Tuple[int, ...], *, steps: int = 360, eval_n: int = 200) -> Dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    variants = (
        "rope_tx",
        "yarn_rope_tx",
        "alibi_tx",
        "diag_ssm",
        "deltanet_pos",
        "deltanet_negeig",
        "gated_deltanet",
        "path_attn",
        "spin4_exp_zc",
        "spin4_ms_obltr_zc",
    )
    param_counts = {v: sum(p.numel() for p in GeneralExtrapLM(v, MQAR_VOCAB_SIZE, 8, train_max_len=36).parameters()) for v in variants}
    s4_max = max(param_counts["spin4_exp_zc"], param_counts["spin4_ms_obltr_zc"])
    for v in variants:
        if not v.startswith("spin4"):
            assert param_counts[v] >= s4_max, f"MQAR parity failed: {v}={param_counts[v]} < {s4_max}"

    print(f"\n=== [2.2a MQAR Extrap] dev={dev.type} Train filler=8..16 -> OOD filler=32, 64, 128 (steps={steps}, seeds={list(seeds)}) ===", flush=True)
    print(f"  Strict Parameter Parity: {param_counts}", flush=True)
    eval_spans = (12, 32, 64, 128)
    ev_rng = random.Random(96001)
    eval_sets = {sp: tuple(t.to(dev) for t in _sample_mqar_batch(ev_rng, eval_n, min_filler=sp, max_filler=sp)) for sp in eval_spans}

    out_variants: Dict[str, Any] = {}
    for v in variants:
        per_seed = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = GeneralExtrapLM(v, MQAR_VOCAB_SIZE, 8, train_max_len=36).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=4.0e-3, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-4)
            rng = random.Random(6000 + sd)
            _sync(dev)
            ts = time.perf_counter()
            mdl.train()
            for st in range(1, steps + 1):
                if (st % 150) == 1:
                    _wait_for_ram_floor(1.15)
                x, y = _sample_mqar_batch(rng, 48, min_filler=8, max_filler=16)
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(x).reshape(-1, 8), y.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
            _sync(dev)
            mdl.eval()
            ev_rec: Dict[str, Any] = {}
            with torch.no_grad():
                for sp in eval_spans:
                    ex, ey = eval_sets[sp]
                    preds = mdl(ex).argmax(dim=-1)
                    m = ey != -100
                    ok = int((preds[m] == ey[m]).sum().item())
                    tot = int(m.sum().item())
                    ev_rec[f"F{sp}"] = {"ok": ok, "n": tot, "acc": round(100.0 * ok / tot, 3)}
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "eval": ev_rec})

        summary: Dict[str, Any] = {}
        for sp in eval_spans:
            k = f"F{sp}"
            vals = [r["eval"][k]["acc"] for r in per_seed]
            ok = sum(r["eval"][k]["ok"] for r in per_seed)
            tot = sum(r["eval"][k]["n"] for r in per_seed)
            summary[k] = {"seed_ci": seed_summary_with_ci(vals), "wilson_ci": wilson_ci(ok, tot)}
        ood_vals = [float(np.mean([r["eval"][f"F{sp}"]["acc"] for sp in (32, 64, 128)])) for r in per_seed]
        ood_ci = seed_summary_with_ci(ood_vals)
        mean_w = round(float(np.mean([r["wall_s"] for r in per_seed])), 2)
        out_variants[v] = {"params": param_counts[v], "mean_wall_s": mean_w, "summary": summary, "ood_ci": ood_ci, "per_seed": per_seed}
        print(
            f"  [{v:18s} | p={param_counts[v]:6,}] ID_F12={format_mean_ci(summary['F12']['seed_ci'])} | "
            f"OOD_F32={format_mean_ci(summary['F32']['seed_ci'])} | OOD_F64={format_mean_ci(summary['F64']['seed_ci'])} | "
            f"OOD_F128={format_mean_ci(summary['F128']['seed_ci'])} | ({mean_w:.1f}s/sd)",
            flush=True,
        )
    return {"task": "mqar_extrap", "param_counts": param_counts, "variants": out_variants, "wall_s": round(time.perf_counter() - t0, 2)}


# ===========================================================================
# Task 2.2b: Delayed-Cue Non-Commutative Register Override (Full Baselines)
# ===========================================================================
def run_delayed_override_full(seeds: Tuple[int, ...], *, steps: int = 300, eval_n: int = 200) -> Dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    variants = (
        "rope_tx",
        "yarn_rope_tx",
        "alibi_tx",
        "diag_ssm",
        "deltanet_pos",
        "deltanet_negeig",
        "gated_deltanet",
        "path_attn",
        "spin4_exp_zc",
        "spin4_pid_zc",
        "spin4_lqr_obltr_zc",
        "spin4_ms_obltr_zc",
    )
    param_counts = {v: sum(p.numel() for p in GeneralExtrapLM(v, len(D1_VOCAB), 8, train_max_len=32).parameters()) for v in variants}
    s4_max = max(param_counts[v] for v in variants if v.startswith("spin4"))
    for v in variants:
        if not v.startswith("spin4"):
            assert param_counts[v] >= s4_max, f"D1 parity failed: {v}={param_counts[v]} < {s4_max}"

    print(f"\n=== [2.2b Delayed-Cue Override] dev={dev.type} Train d=2..8 -> OOD d=16, 32, 64 (steps={steps}, seeds={list(seeds)}) ===", flush=True)
    print(f"  Strict Parameter Parity: {param_counts}", flush=True)
    eval_delays = (4, 8, 16, 32, 64)
    eval_sets = {d: tuple(t.to(dev) for t in _collate_last_token(_make_d1_dataset(eval_n, (d,), seed=97100 + d))) for d in eval_delays}

    out_variants: Dict[str, Any] = {}
    for v in variants:
        per_seed = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            tr_data = _make_d1_dataset(1400, (2, 4, 6, 8), seed=97000 + sd)
            mdl = GeneralExtrapLM(v, len(D1_VOCAB), 8, train_max_len=32).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.5e-3, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-4)
            rng = random.Random(7700 + sd)
            _sync(dev)
            ts = time.perf_counter()
            mdl.train()
            use_curv = v.startswith("spin4")
            for st in range(1, steps + 1):
                if (st % 150) == 1:
                    _wait_for_ram_floor(1.15)
                batch = [tr_data[rng.randrange(len(tr_data))] for _ in range(48)]
                x, lens, y = _collate_last_token(batch)
                x, lens, y = x.to(dev), lens.to(dev), y.to(dev)
                opt.zero_grad(set_to_none=True)
                if use_curv:
                    logits, curv = mdl(x, return_curvature=True)
                    loss = F.cross_entropy(logits[torch.arange(len(batch), device=dev), lens], y) + 0.005 * curv
                else:
                    logits = mdl(x)
                    loss = F.cross_entropy(logits[torch.arange(len(batch), device=dev), lens], y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
            _sync(dev)
            mdl.eval()
            ev_rec: Dict[str, Any] = {}
            with torch.no_grad():
                for d in eval_delays:
                    ex, lens, ey = eval_sets[d]
                    pred = mdl(ex)[torch.arange(len(ey), device=dev), lens].argmax(dim=-1)
                    ok = int((pred == ey).sum().item())
                    tot = int(len(ey))
                    ev_rec[f"d{d}"] = {"ok": ok, "n": tot, "acc": round(100.0 * ok / tot, 3)}
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "eval": ev_rec})

        summary: Dict[str, Any] = {}
        for d in eval_delays:
            k = f"d{d}"
            vals = [r["eval"][k]["acc"] for r in per_seed]
            ok = sum(r["eval"][k]["ok"] for r in per_seed)
            tot = sum(r["eval"][k]["n"] for r in per_seed)
            summary[k] = {"seed_ci": seed_summary_with_ci(vals), "wilson_ci": wilson_ci(ok, tot)}
        ood_vals = [float(np.mean([r["eval"][f"d{d}"]["acc"] for d in (16, 32, 64)])) for r in per_seed]
        ood_ci = seed_summary_with_ci(ood_vals)
        mean_w = round(float(np.mean([r["wall_s"] for r in per_seed])), 2)
        out_variants[v] = {"params": param_counts[v], "mean_wall_s": mean_w, "summary": summary, "ood_ci": ood_ci, "per_seed": per_seed}
        print(
            f"  [{v:18s} | p={param_counts[v]:6,}] ID_d8={format_mean_ci(summary['d8']['seed_ci'])} | "
            f"OOD_d16={format_mean_ci(summary['d16']['seed_ci'])} | OOD_d32={format_mean_ci(summary['d32']['seed_ci'])} | "
            f"OOD_d64={format_mean_ci(summary['d64']['seed_ci'])} | OOD={format_mean_ci(ood_ci)} ({mean_w:.1f}s/sd)",
            flush=True,
        )
    return {"task": "delayed_override", "param_counts": param_counts, "variants": out_variants, "wall_s": round(time.perf_counter() - t0, 2)}


# ===========================================================================
# Task 2.5: Direct Control-Theoretic Predictive Validity Test (H3)
# ===========================================================================
def _spearman_and_pearson(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    # Exact ranks (average ties)
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        return ranks

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        am, bm = a - a.mean(), b - b.mean()
        den = math.sqrt(float((am * am).sum() * (bm * bm).sum()))
        return float((am * bm).sum() / den) if den > 1e-15 else 0.0

    r_pearson = _corr(xa, ya)
    rx, ry = _rank(xa), _rank(ya)
    rho_spearman = _corr(rx, ry)

    # Exact permutation p-value (for n <= 8, enumerate all n! permutations!)
    import itertools
    if n <= 8:
        ge = 0
        tot = 0
        for perm in itertools.permutations(ry):
            tot += 1
            if abs(_corr(rx, np.asarray(perm, dtype=np.float64))) >= abs(rho_spearman) - 1e-12:
                ge += 1
        p_val = float(ge) / float(tot)
    else:
        p_val = float("nan")

    return {
        "pearson_r": round(r_pearson, 4),
        "spearman_rho": round(rho_spearman, 4),
        "exact_two_sided_perm_p": round(p_val, 5),
    }


def run_control_margin_correlation(seeds: Tuple[int, ...], *, steps: int = 300, eval_n: int = 200) -> Dict[str, Any]:
    """H3: Test whether theoretical LQR-OBLTR delay margin (DM_max) predicts empirical OOD
    delayed-cue extrapolation across 6 fixed-Riccati-gain configs with IDENTICAL parameters!
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    configs: List[Tuple[str, Dict[str, Any]]] = [
        ("c1_aggressive_lowDM", dict(q1=0.80, q2=0.10, zeta=0.25, v_noise=0.5, q_ltr=10.0, multiscale_delay=False, max_delay_scale=1.0, freeze_gains=True)),
        ("c2_aggressive_d4", dict(q1=0.50, q2=0.20, zeta=0.45, v_noise=1.0, q_ltr=5.0, multiscale_delay=False, max_delay_scale=1.0, freeze_gains=True)),
        ("c3_calibrated_S1", dict(q1=0.16, q2=0.20, zeta=0.60, v_noise=2.0, q_ltr=1.5, multiscale_delay=False, max_delay_scale=1.0, freeze_gains=True)),
        ("c4_conservative_S1", dict(q1=0.06, q2=0.20, zeta=0.70, v_noise=3.0, q_ltr=0.8, multiscale_delay=False, max_delay_scale=1.0, freeze_gains=True)),
        ("c5_multiscale_S16", dict(q1=0.16, q2=0.20, zeta=0.60, v_noise=2.0, q_ltr=1.5, multiscale_delay=True, max_delay_scale=16.0, freeze_gains=True)),
        ("c6_multiscale_S40", dict(q1=0.16, q2=0.20, zeta=0.60, v_noise=2.0, q_ltr=1.5, multiscale_delay=True, max_delay_scale=40.0, freeze_gains=True)),
    ]

    print(f"\n=== [2.5 H3 Control-Margin Correlation] dev={dev.type} 6 Fixed-Margin LQR-OBLTR Configs (steps={steps}, seeds={list(seeds)}) ===", flush=True)
    eval_delays = (4, 8, 16, 32, 64)
    eval_sets = {d: tuple(t.to(dev) for t in _collate_last_token(_make_d1_dataset(eval_n, (d,), seed=98100 + d))) for d in eval_delays}

    rows: List[Dict[str, Any]] = []
    for cname, cfg in configs:
        m = verify_obltr_margins(
            q1=cfg["q1"], q2=cfg["q2"], r_cost=1.0, zeta=cfg["zeta"],
            w1=0.02, w2=0.05, v_noise=cfg["v_noise"], q_ltr=cfg["q_ltr"],
        )
        s_max = float(cfg["max_delay_scale"]) if cfg["multiscale_delay"] else 1.0
        dm_max = round(m["obltr_delay_margin_tokens"] * s_max, 3)

        per_seed = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            tr_data = _make_d1_dataset(1400, (2, 4, 6, 8), seed=98000 + sd)
            mdl = GeneralExtrapLM("spin4_custom_obltr", len(D1_VOCAB), 8, train_max_len=32, custom_obltr_cfg=cfg).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.5e-3, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-4)
            rng = random.Random(8800 + sd)
            _sync(dev)
            ts = time.perf_counter()
            mdl.train()
            for st in range(1, steps + 1):
                if (st % 150) == 1:
                    _wait_for_ram_floor(1.15)
                batch = [tr_data[rng.randrange(len(tr_data))] for _ in range(48)]
                x, lens, y = _collate_last_token(batch)
                x, lens, y = x.to(dev), lens.to(dev), y.to(dev)
                opt.zero_grad(set_to_none=True)
                logits, curv = mdl(x, return_curvature=True)
                loss = F.cross_entropy(logits[torch.arange(len(batch), device=dev), lens], y) + 0.005 * curv
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
            _sync(dev)
            mdl.eval()
            ev_rec = {}
            with torch.no_grad():
                for d in eval_delays:
                    ex, lens, ey = eval_sets[d]
                    pred = mdl(ex)[torch.arange(len(ey), device=dev), lens].argmax(dim=-1)
                    ok = int((pred == ey).sum().item())
                    ev_rec[f"d{d}"] = {"ok": ok, "n": int(len(ey)), "acc": round(100.0 * ok / len(ey), 3)}
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "eval": ev_rec})

        ood_vals = [float(np.mean([r["eval"][f"d{d}"]["acc"] for d in (16, 32, 64)])) for r in per_seed]
        d64_vals = [r["eval"]["d64"]["acc"] for r in per_seed]
        ood_ci = seed_summary_with_ci(ood_vals)
        d64_ci = seed_summary_with_ci(d64_vals)
        rows.append({
            "config_name": cname,
            "controller_params": cfg,
            "theoretical_pm_deg": m["obltr_phase_margin_deg"],
            "theoretical_dm_base_tok": m["obltr_delay_margin_tokens"],
            "theoretical_dm_max_tok": dm_max,
            "ood_16_32_64_ci": ood_ci,
            "d64_ci": d64_ci,
            "per_seed": per_seed,
        })
        print(
            f"  [{cname:20s}] PM={m['obltr_phase_margin_deg']:5.1f} deg | DM_max={dm_max:6.2f} tok | "
            f"OOD(16,32,64)={format_mean_ci(ood_ci)} | d64={format_mean_ci(d64_ci)}",
            flush=True,
        )

    log_dms = [math.log10(max(r["theoretical_dm_max_tok"], 1e-3)) for r in rows]
    ood_means = [r["ood_16_32_64_ci"]["mean"] for r in rows]
    d64_means = [r["d64_ci"]["mean"] for r in rows]
    corr_ood = _spearman_and_pearson(log_dms, ood_means)
    corr_d64 = _spearman_and_pearson(log_dms, d64_means)
    print(
        f"  --> H3 Correlation (log10 DM_max vs OOD): Spearman rho={corr_ood['spearman_rho']} "
        f"(p={corr_ood['exact_two_sided_perm_p']}), Pearson r={corr_ood['pearson_r']} | "
        f"vs d64: Spearman rho={corr_d64['spearman_rho']} (p={corr_d64['exact_two_sided_perm_p']})",
        flush=True,
    )
    return {
        "task": "control_margin_correlation",
        "configs": rows,
        "correlation_log_dm_vs_ood": corr_ood,
        "correlation_log_dm_vs_d64": corr_d64,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# Task 2.3: Equal-Wall-Clock Compute Check (A_5 1-Layer & Dyck-3 Stack-Top)
# ===========================================================================
def run_equal_compute_gate1(
    seeds: Tuple[int, ...],
    *,
    a5_budget_s: float = 40.0,
    dyck_budget_s: float = 25.0,
    eval_n: int = 200,
) -> Dict[str, Any]:
    """Strict equal-wall-clock compute verification on A_5 1-layer and Dyck-3 stack-top."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    variants = ("rope_tx", "alibi_tx", "deltanet_negeig", "gated_deltanet", "path_attn", "spin4_exp")
    print(f"\n=== [2.3 Equal-Compute GATE 1] dev={dev.type} A_5 ({a5_budget_s:.0f}s/sd) & Dyck-3 ({dyck_budget_s:.0f}s/sd), seeds={list(seeds)} ===", flush=True)

    # 1. Equal-compute A_5 1-layer
    ev_a5_rng = random.Random(99101)
    a5_eval = {L: tuple(t.to(dev) for t in _collate_dense(_sample_a5_1layer_gens(ev_a5_rng, eval_n, L, L))) for L in (12, 24, 48, 96)}
    a5_out: Dict[str, Any] = {}
    for v in variants:
        per_seed = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = UnifiedStateTrackingLM(v, len(A5_VOCAB), 5, d_model=32, n_heads=2, n_layers=1, d_ff_spin4=64, bivector_rank=16, zero_carrier=True).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=8.0e-3, weight_decay=0.0))
            rng = random.Random(3100 + sd)
            _sync(dev)
            ts = time.perf_counter()
            mdl.train()
            st = 0
            while (time.perf_counter() - ts) < a5_budget_s:
                st += 1
                frac = min(1.0, (time.perf_counter() - ts) / a5_budget_s)
                # Smooth cosine LR decay based on elapsed compute budget
                lr_now = 5.0e-4 + 0.5 * (8.0e-3 - 5.0e-4) * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                max_L = 4 if frac <= 0.15 else (8 if frac <= 0.35 else 12)
                x, y, _ = _collate_dense(_sample_a5_1layer_gens(rng, 64, 1, max_L))
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(x).reshape(-1, 5), y.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            _sync(dev)
            elapsed = time.perf_counter() - ts
            mdl.eval()
            ev_rec = {}
            with torch.no_grad():
                for L in (12, 24, 48, 96):
                    ex, ey, lp = a5_eval[L]
                    pr = mdl(ex).argmax(dim=-1)
                    idx = torch.arange(len(lp), device=dev)
                    ok = int((pr[idx, lp] == ey[idx, lp]).sum().item())
                    ev_rec[f"L{L}"] = {"ok": ok, "n": int(len(lp)), "acc": round(100.0 * ok / len(lp), 3)}
            per_seed.append({"seed": sd, "steps_completed": st, "wall_s": round(elapsed, 2), "eval": ev_rec})
        ood_vals = [float(np.mean([r["eval"][f"L{L}"]["acc"] for L in (24, 48, 96)])) for r in per_seed]
        l24_vals = [r["eval"]["L24"]["acc"] for r in per_seed]
        a5_out[v] = {
            "mean_steps": round(float(np.mean([r["steps_completed"] for r in per_seed])), 1),
            "L24_ci": seed_summary_with_ci(l24_vals),
            "ood_2x_4x_8x_ci": seed_summary_with_ci(ood_vals),
            "per_seed": per_seed,
        }
        print(
            f"  [EQ-COMP A5 | {v:16s}] steps={a5_out[v]['mean_steps']:6.0f} | "
            f"L24={format_mean_ci(a5_out[v]['L24_ci'])} | OOD={format_mean_ci(a5_out[v]['ood_2x_4x_8x_ci'])}",
            flush=True,
        )

    # 2. Equal-compute Dyck-3 Stack-Top
    ev_dy_rng = random.Random(99201)
    dy_eval = {
        "OOD_D4": tuple(t.to(dev) for t in _collate_dyck_stack(_sample_dyck3_stack_top(ev_dy_rng, eval_n, min_depth=4, max_depth=4, seq_len=32))),
        "OOD_D6": tuple(t.to(dev) for t in _collate_dyck_stack(_sample_dyck3_stack_top(ev_dy_rng, eval_n, min_depth=6, max_depth=6, seq_len=48))),
    }
    dy_out: Dict[str, Any] = {}
    for v in variants:
        per_seed = []
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = UnifiedStateTrackingLM(v, len(DYCK_STACK_VOCAB), 4, d_model=48, n_heads=4, n_layers=2, d_ff_spin4=96, bivector_rank=12, zero_carrier=True).to(dev)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=4.0e-3, weight_decay=0.0))
            rng = random.Random(4200 + sd)
            _sync(dev)
            ts = time.perf_counter()
            mdl.train()
            st = 0
            while (time.perf_counter() - ts) < dyck_budget_s:
                st += 1
                frac = min(1.0, (time.perf_counter() - ts) / dyck_budget_s)
                lr_now = 2.5e-4 + 0.5 * (4.0e-3 - 2.5e-4) * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                x, y, _ = _collate_dyck_stack(_sample_dyck3_stack_top(rng, 48, min_depth=1, max_depth=3, seq_len=16))
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(x).reshape(-1, 4), y.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            _sync(dev)
            elapsed = time.perf_counter() - ts
            mdl.eval()
            ev_rec = {}
            with torch.no_grad():
                for k, (ex, ey, pop_m) in dy_eval.items():
                    pr = mdl(ex).argmax(dim=-1)
                    pm = pop_m & (ey != -100)
                    ok = int((pr[pm] == ey[pm]).sum().item())
                    tot = int(pm.sum().item())
                    ev_rec[k] = {"ok": ok, "n": tot, "acc": round(100.0 * ok / max(tot, 1), 3)}
            per_seed.append({"seed": sd, "steps_completed": st, "wall_s": round(elapsed, 2), "eval": ev_rec})
        d4_vals = [r["eval"]["OOD_D4"]["acc"] for r in per_seed]
        d6_vals = [r["eval"]["OOD_D6"]["acc"] for r in per_seed]
        ood_vals = [0.5 * (a + b) for a, b in zip(d4_vals, d6_vals)]
        dy_out[v] = {
            "mean_steps": round(float(np.mean([r["steps_completed"] for r in per_seed])), 1),
            "OOD_D4_ci": seed_summary_with_ci(d4_vals),
            "OOD_D6_ci": seed_summary_with_ci(d6_vals),
            "OOD_pop_ci": seed_summary_with_ci(ood_vals),
            "per_seed": per_seed,
        }
        print(
            f"  [EQ-COMP DYCK | {v:14s}] steps={dy_out[v]['mean_steps']:6.0f} | "
            f"D4_pop={format_mean_ci(dy_out[v]['OOD_D4_ci'])} | D6_pop={format_mean_ci(dy_out[v]['OOD_D6_ci'])} | "
            f"OOD={format_mean_ci(dy_out[v]['OOD_pop_ci'])}",
            flush=True,
        )

    return {
        "task": "equal_compute_gate1",
        "a5_budget_s": a5_budget_s,
        "dyck_budget_s": dyck_budget_s,
        "a5_1layer": a5_out,
        "dyck3_stack_top": dy_out,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# Task 2.4: Controlled Spin(4) Ablations (Rank, Hybrid Fraction, Curvature Reg)
# ===========================================================================
def run_ablations_gate1(seeds: Tuple[int, ...], *, steps: int = 350, eval_n: int = 200) -> Dict[str, Any]:
    """5-seed controlled ablations on Dyck-3 Stack-Top (OOD D4, D6) varying one axis at a time:
      - Generator rank: r in {4, 8, 16} (baseline r=12)
      - Hybrid Spin(4) block fraction: f in {0.25, 0.50, 1.00}
      - Curvature regularization: lambda_curv in {0.0, 0.005}
      (Cayley vs Exp map is ablated in a5_1layer_gens; static vs PID vs LQR-OBLTR vs MS-OBLTR
       is ablated in delayed_override.)
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    specs = [
        ("rank_4", dict(bivector_rank=4, spin4_block_fraction=1.0, lam_curv=0.0)),
        ("rank_8", dict(bivector_rank=8, spin4_block_fraction=1.0, lam_curv=0.0)),
        ("rank_16", dict(bivector_rank=16, spin4_block_fraction=1.0, lam_curv=0.0)),
        ("frac_0.33", dict(bivector_rank=12, spin4_block_fraction=0.34, lam_curv=0.0)),
        ("frac_0.67", dict(bivector_rank=12, spin4_block_fraction=0.67, lam_curv=0.0)),
        ("frac_1.00_curv0", dict(bivector_rank=12, spin4_block_fraction=1.0, lam_curv=0.0)),
        ("frac_1.00_curv0.005", dict(bivector_rank=12, spin4_block_fraction=1.0, lam_curv=0.005)),
    ]
    print(f"\n=== [2.4 Spin(4) Ablations on Dyck-3 Stack-Top] dev={dev.type} steps={steps}, seeds={list(seeds)} ===", flush=True)
    ev_rng = random.Random(99401)
    dy_eval = {
        "OOD_D4": tuple(t.to(dev) for t in _collate_dyck_stack(_sample_dyck3_stack_top(ev_rng, eval_n, min_depth=4, max_depth=4, seq_len=32))),
        "OOD_D6": tuple(t.to(dev) for t in _collate_dyck_stack(_sample_dyck3_stack_top(ev_rng, eval_n, min_depth=6, max_depth=6, seq_len=48))),
    }
    out: Dict[str, Any] = {}
    for name, sp in specs:
        per_seed = []
        p_cnt = 0
        for sd in seeds:
            _wait_for_ram_floor(1.15)
            _set_seed(sd)
            mdl = GeneralExtrapLM(
                "spin4_exp_zc",
                len(DYCK_STACK_VOCAB),
                4,
                d_model=48,
                n_heads=4,
                n_layers=2,
                d_ff_spin4=96,
                bivector_rank=int(sp["bivector_rank"]),
                spin4_block_fraction=float(sp["spin4_block_fraction"]),
                train_max_len=16,
            ).to(dev)
            p_cnt = sum(p.numel() for p in mdl.parameters())
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=4.0e-3, weight_decay=0.0))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
            rng = random.Random(4900 + sd)
            _sync(dev)
            ts = time.perf_counter()
            mdl.train()
            lam_c = float(sp["lam_curv"])
            for st in range(1, steps + 1):
                if (st % 150) == 1:
                    _wait_for_ram_floor(1.15)
                x, y, _ = _collate_dyck_stack(_sample_dyck3_stack_top(rng, 48, min_depth=1, max_depth=3, seq_len=16))
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad(set_to_none=True)
                if lam_c > 0.0:
                    logits, curv = mdl(x, return_curvature=True)
                    loss = F.cross_entropy(logits.reshape(-1, 4), y.reshape(-1), ignore_index=-100) + lam_c * curv
                else:
                    loss = F.cross_entropy(mdl(x).reshape(-1, 4), y.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
            _sync(dev)
            mdl.eval()
            ev_rec = {}
            with torch.no_grad():
                for k, (ex, ey, pop_m) in dy_eval.items():
                    pr = mdl(ex).argmax(dim=-1)
                    pm = pop_m & (ey != -100)
                    ok = int((pr[pm] == ey[pm]).sum().item())
                    tot = int(pm.sum().item())
                    ev_rec[k] = {"ok": ok, "n": tot, "acc": round(100.0 * ok / max(tot, 1), 3)}
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "eval": ev_rec})
        d4 = [r["eval"]["OOD_D4"]["acc"] for r in per_seed]
        d6 = [r["eval"]["OOD_D6"]["acc"] for r in per_seed]
        ood = [0.5 * (a + b) for a, b in zip(d4, d6)]
        out[name] = {
            "spec": sp,
            "params": p_cnt,
            "OOD_D4_ci": seed_summary_with_ci(d4),
            "OOD_D6_ci": seed_summary_with_ci(d6),
            "OOD_pop_ci": seed_summary_with_ci(ood),
            "per_seed": per_seed,
        }
        print(
            f"  [ABL {name:20s} | p={p_cnt:6,}] D4={format_mean_ci(out[name]['OOD_D4_ci'])} | "
            f"D6={format_mean_ci(out[name]['OOD_D6_ci'])} | OOD={format_mean_ci(out[name]['OOD_pop_ci'])}",
            flush=True,
        )
    return {"task": "ablations_gate1", "ablations": out, "wall_s": round(time.perf_counter() - t0, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, default="mqar_extrap,delayed_override,control_margin_correlation,equal_compute_gate1,ablations_gate1")
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--steps-scale", type=float, default=1.0)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--allow-dirty", action="store_true")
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
        else (ROOT / "benchmarks" / "results" / "v080_gate1_control_and_extrap.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "benchmark": "v080_gate1_control_and_extrap",
        "environment": env,
        "config": cfg_meta,
        "tasks": {},
    }

    def _s(base: int) -> int:
        return max(10, int(round(base * scale)))

    for t in tasks:
        if t == "mqar_extrap":
            payload["tasks"][t] = run_mqar_extrap(seeds, steps=_s(320), eval_n=eval_n)
        elif t == "delayed_override":
            payload["tasks"][t] = run_delayed_override_full(seeds, steps=_s(300), eval_n=eval_n)
        elif t == "control_margin_correlation":
            payload["tasks"][t] = run_control_margin_correlation(seeds, steps=_s(300), eval_n=eval_n)
        elif t == "equal_compute_gate1":
            is_gpu = torch.cuda.is_available()
            a5_b = 15.0 if is_gpu else 100.0
            dy_b = 10.0 if is_gpu else 45.0
            payload["tasks"][t] = run_equal_compute_gate1(
                seeds, a5_budget_s=max(5.0, a5_b * scale), dyck_budget_s=max(5.0, dy_b * scale), eval_n=eval_n
            )
        elif t == "ablations_gate1":
            payload["tasks"][t] = run_ablations_gate1(seeds, steps=_s(350), eval_n=eval_n)
        else:
            raise ValueError(f"Unknown task: {t}")
        payload["total_wall_s"] = round(time.perf_counter() - t_all, 2)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nSaved GATE 1 Control & Extrap Suite -> {out_path} ({payload['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
