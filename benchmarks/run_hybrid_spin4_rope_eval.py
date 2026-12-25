#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Evaluate Hybrid Spin(4) + RoPE direct-sum head partitioning (`n_spin4_heads=1` of 3 + Taha)
on the exact same R1/R2/R3 datasets and seeds as `v050_ruler_warmstart_benchmarks.json` and merge it in.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import Spin4FrameTransportAttention, Spin4TransformerBlock
from run_ruler_and_warmstart_suite import (
    PAD_ID,
    PositionalProbeLM,
    _eval_acc_ce,
    _train_model,
    make_r1_dataset,
    make_r2_dataset,
)


def make_hybrid_model(d_model: int = 48, n_heads: int = 3, n_layers: int = 2, d_ff_base: int = 96, bivector_rank: int = 8) -> PositionalProbeLM:
    m = PositionalProbeLM("spin4_taha_curv", d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff_base=d_ff_base, bivector_rank=bivector_rank)
    m.variant = "hybrid_spin4_rope"
    m.blocks = torch.nn.ModuleList([
        Spin4TransformerBlock(
            d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank, abelian_only=False, n_spin4_heads=1
        )
        for _ in range(n_layers)
    ])
    return m


def clone_rope_to_hybrid(rope_model: PositionalProbeLM, *, bivector_rank: int = 8) -> PositionalProbeLM:
    d_ff_rope = rope_model.blocks[0].ff[0].out_features
    tgt = make_hybrid_model(
        d_model=rope_model.d_model,
        n_heads=rope_model.n_heads,
        n_layers=rope_model.n_layers,
        d_ff_base=d_ff_rope,
        bivector_rank=bivector_rank,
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
                bivector_rank=bivector_rank,
                abelian_only=False,
                n_spin4_heads=1,
            )
    return tgt


def main() -> int:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    res_path = ROOT / "benchmarks" / "results" / "v050_ruler_warmstart_benchmarks.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    seeds = data["seeds"]
    n_params = sum(p.numel() for p in make_hybrid_model().parameters())
    print(f"Hybrid Spin(4)+RoPE (1 Spin4 + 2 RoPE heads): params={n_params} (<= RoPE {data['param_counts']['rope_tx']})", flush=True)

    # R1
    r1_train = make_r1_dataset(720, seed=100, mode="train_id")
    r1_id = make_r1_dataset(200, seed=101, mode="train_id")
    r1_2x = make_r1_dataset(200, seed=102, mode="ood_extrap_2x")
    r1_4x = make_r1_dataset(200, seed=103, mode="ood_extrap_4x")
    id_s, e2_s, e4_s = [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        m = make_hybrid_model()
        _train_model(m, r1_train, steps=260, batch_size=32, lr=3e-3, curv_weight=0.02, seed=sd + 1000)
        id_s.append(_eval_acc_ce(m, r1_id)[0])
        e2_s.append(_eval_acc_ce(m, r1_2x)[0])
        e4_s.append(_eval_acc_ce(m, r1_4x)[0])
    r1_h = {
        "params": n_params,
        "id_acc": round(float(np.mean(id_s)), 2),
        "id_acc_std": round(float(np.std(id_s)), 2),
        "ood_2x_acc": round(float(np.mean(e2_s)), 2),
        "ood_2x_acc_std": round(float(np.std(e2_s)), 2),
        "ood_4x_acc": round(float(np.mean(e4_s)), 2),
        "ood_4x_acc_std": round(float(np.std(e4_s)), 2),
    }
    print(f"  R1 hybrid_spin4_rope | ID={r1_h['id_acc']:5.1f} | 2x={r1_h['ood_2x_acc']:5.1f}±{r1_h['ood_2x_acc_std']:4.1f} | 4x={r1_h['ood_4x_acc']:5.1f}±{r1_h['ood_4x_acc_std']:4.1f}", flush=True)

    # R2
    r2_train = make_r2_dataset(720, seed=200, mode="train_id")
    r2_id = make_r2_dataset(200, seed=201, mode="train_id")
    r2_d2_out = make_r2_dataset(200, seed=202, mode="ood_depth2_outer")
    r2_d2_mid = make_r2_dataset(200, seed=203, mode="ood_depth2_middle")
    r2_long = make_r2_dataset(200, seed=204, mode="ood_long_inner")
    id_s, d2o_s, d2m_s, lng_s = [], [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        m = make_hybrid_model()
        _train_model(m, r2_train, steps=260, batch_size=32, lr=3e-3, curv_weight=0.02, seed=sd + 2000)
        id_s.append(_eval_acc_ce(m, r2_id)[0])
        d2o_s.append(_eval_acc_ce(m, r2_d2_out)[0])
        d2m_s.append(_eval_acc_ce(m, r2_d2_mid)[0])
        lng_s.append(_eval_acc_ce(m, r2_long)[0])
    r2_h = {
        "params": n_params,
        "id_acc": round(float(np.mean(id_s)), 2),
        "id_acc_std": round(float(np.std(id_s)), 2),
        "ood_depth2_outer_acc": round(float(np.mean(d2o_s)), 2),
        "ood_depth2_outer_std": round(float(np.std(d2o_s)), 2),
        "ood_depth2_middle_acc": round(float(np.mean(d2m_s)), 2),
        "ood_depth2_middle_std": round(float(np.std(d2m_s)), 2),
        "ood_long_inner_acc": round(float(np.mean(lng_s)), 2),
        "ood_long_inner_std": round(float(np.std(lng_s)), 2),
    }
    print(f"  R2 hybrid_spin4_rope | ID={r2_h['id_acc']:5.1f} | D2-Out={r2_h['ood_depth2_outer_acc']:5.1f}±{r2_h['ood_depth2_outer_std']:4.1f} | D2-Mid={r2_h['ood_depth2_middle_acc']:5.1f}±{r2_h['ood_depth2_middle_std']:4.1f} | LongIn={r2_h['ood_long_inner_acc']:5.1f}", flush=True)

    # R3 warm-start hybrid
    r3_base_train = make_r2_dataset(600, seed=300, mode="train_id")
    r3_few_d2_out = make_r2_dataset(75, seed=301, mode="ood_depth2_outer")
    r3_few_d2_mid = make_r2_dataset(75, seed=302, mode="ood_depth2_middle")
    max_t = max(b[0].shape[1] for b in [r3_base_train, r3_few_d2_out, r3_few_d2_mid])
    def _pad(b):
        bi, bp, by = b
        if bi.shape[1] < max_t:
            bi = torch.cat((bi, torch.full((bi.shape[0], max_t - bi.shape[1]), PAD_ID, dtype=torch.long)), dim=1)
        return bi, bp, by
    p_batches = [_pad(b) for b in [r3_base_train, r3_few_d2_out, r3_few_d2_mid]]
    r3_stage2 = (torch.cat([b[0] for b in p_batches]), torch.cat([b[1] for b in p_batches]), torch.cat([b[2] for b in p_batches]))
    r3_eval_base = make_r2_dataset(200, seed=305, mode="train_id")
    r3_eval_d2_out = make_r2_dataset(200, seed=306, mode="ood_depth2_outer")
    r3_eval_d2_mid = make_r2_dataset(200, seed=307, mode="ood_depth2_middle")
    r3_eval_long = make_r2_dataset(200, seed=308, mode="ood_long_inner")

    dces, bs, d2os, d2ms, lngs = [], [], [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        rope_ckpt = PositionalProbeLM("rope_tx")
        _train_model(rope_ckpt, r3_base_train, steps=160, batch_size=32, lr=3e-3, curv_weight=0.0, seed=sd + 3000)
        _, base_ce0 = _eval_acc_ce(rope_ckpt, r3_eval_base)
        m_hyb = clone_rope_to_hybrid(rope_ckpt)
        _, ce0 = _eval_acc_ce(m_hyb, r3_eval_base)
        dces.append(abs(ce0 - base_ce0))
        _train_model(m_hyb, r3_stage2, steps=100, batch_size=32, lr=1.5e-3, curv_weight=0.01, seed=sd + 4000)
        bs.append(_eval_acc_ce(m_hyb, r3_eval_base)[0])
        d2os.append(_eval_acc_ce(m_hyb, r3_eval_d2_out)[0])
        d2ms.append(_eval_acc_ce(m_hyb, r3_eval_d2_mid)[0])
        lngs.append(_eval_acc_ce(m_hyb, r3_eval_long)[0])

    r3_h = {
        "max_step0_ce_delta": float(max(dces)),
        "base_retention_acc": round(float(np.mean(bs)), 2),
        "base_retention_std": round(float(np.std(bs)), 2),
        "d2_outer_acc": round(float(np.mean(d2os)), 2),
        "d2_outer_std": round(float(np.std(d2os)), 2),
        "d2_middle_acc": round(float(np.mean(d2ms)), 2),
        "d2_middle_std": round(float(np.std(d2ms)), 2),
        "long_inner_acc": round(float(np.mean(lngs)), 2),
        "long_inner_std": round(float(np.std(lngs)), 2),
    }
    print(f"  R3 warmstart_hybrid  | dCE0={r3_h['max_step0_ce_delta']:.2e} | Base={r3_h['base_retention_acc']:5.1f} | D2-Out={r3_h['d2_outer_acc']:5.1f}±{r3_h['d2_outer_std']:4.1f} | D2-Mid={r3_h['d2_middle_acc']:5.1f}±{r3_h['d2_middle_std']:4.1f} | Long={r3_h['long_inner_acc']:5.1f}", flush=True)

    data["param_counts"]["hybrid_spin4_rope"] = n_params
    data["r1_ruler_variable_tracking"]["models"]["hybrid_spin4_rope"] = r1_h
    data["r2_nested_lexical_scope"]["models"]["hybrid_spin4_rope"] = r2_h
    data["r3_continual_warmstart"]["branches"]["warmstart_hybrid_spin4_rope"] = r3_h
    res_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Merged hybrid_spin4_rope into {res_path} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
