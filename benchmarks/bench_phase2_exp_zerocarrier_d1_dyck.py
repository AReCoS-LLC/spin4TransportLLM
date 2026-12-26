#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Companion 3-seed Phase-2 Frontier Evaluation of Block-Decoupled Zero-Carrier
Surjective-Exp Spin(4) (`map_type="exp"`, `zero_carrier_structural=True`) on:
  - Bench D1 (Delayed-Cue Non-Commutative Register Override d=4..64, 180-deg SWAP_AB/BC involutions)
  - Bench F1b (Deep Nested Dyck-3 Pushdown Stack Recall, Train D=1..2 -> OOD D=4, 6)

Exact bit-for-bit parity with `bench_realistic_delay_and_frontier_a5_dyck.py`:
  - Identical 3 seeds (11, 22, 33), identical train/eval dataset seeds, identical steps, lr, batch size,
    and strict parameter parity (<= RoPE/ALiBi 71,896 / 71,640 params).
  - Isolates BOTH first-principles fixes simultaneously:
      (1) Surjective SU(2) exponential map (`map_type="exp"`) unlocking 180-deg involutions (q_0 = 0),
      (2) Block-decoupled zero-carrier structural sub-blocks (`zero_carrier_structural=True`) eliminating
          unseen OOD RoPE phase decay across d = 32..64 filler spans and D = 4..6 nested scopes.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import Spin4TransformerBlock, build_zero_wd_param_groups
from bench_a5_exp_spin4_frontier import _wait_for_ram_floor
from bench_realistic_delay_and_frontier_a5_dyck import (
    D1_VOCAB,
    DYCK_VOCAB,
    SEEDS,
    _collate_last_token,
    _make_d1_dataset,
    _make_dyck_dataset,
    _set_seed,
)
from sys_metrics import collect_environment_disclosure


class ZeroCarrierExpSpin4LM(nn.Module):
    """Parameter-matched 2-layer causal model with block-decoupled zero-carrier surjective-Exp Spin(4)."""

    def __init__(
        self,
        variant: str,
        vocab_size: int,
        num_classes: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff_base: int = 128,
        bivector_rank: int = 12,
        spin4_block_fraction: float = 0.5,
    ):
        super().__init__()
        self.variant = variant
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        blocks: List[nn.Module] = []
        for li in range(n_layers):
            if variant == "spin4_exp_zc_group":
                dmode = "static"
                ms = False
            elif variant == "spin4_exp_zc_ms_obltr":
                dmode = "lqr_obltr"
                ms = True
            elif variant == "spin4_exp_zc_hybrid":
                dmode = "static" if li == 0 else "lqr_obltr"
                ms = (dmode == "lqr_obltr")
            else:
                raise ValueError(variant)
            blk = Spin4TransformerBlock(
                d_model,
                n_heads,
                d_ff_base,
                causal=True,
                bivector_rank=bivector_rank,
                max_bivector_delta=math.pi,
                spin4_block_fraction=spin4_block_fraction,
                dynamics_mode=dmode,
                interaction_picture=True,
                zero_carrier_structural=True,
                map_type="exp",
                multiscale_delay=ms,
                max_delay_scale=40.0,
            )
            with torch.no_grad():
                nn.init.normal_(blk.attn.biv_up.weight, std=0.05)
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes, bias=False)

    def forward(self, ids: torch.Tensor, *, return_curvature: bool = False):
        x = self.tok_emb(ids)
        c_sum = x.new_tensor(0.0)
        for blk in self.blocks:
            if return_curvature:
                x, c = blk(x, return_curvature=True)
                c_sum = c_sum + c
            else:
                x = blk(x)
        logits = self.head(self.ln_f(x))
        return (logits, c_sum / float(len(self.blocks))) if return_curvature else logits


def run_all() -> Dict[str, Any]:
    t0 = time.perf_counter()
    variants = ("spin4_exp_zc_group", "spin4_exp_zc_ms_obltr")

    # 1. Bench D1 (Exact parity with bench_realistic_delay_and_frontier_a5_dyck.py)
    eval_delays = (4, 8, 16, 32, 64)
    d1_eval = {d: _make_d1_dataset(160, (d,), seed=7100 + d) for d in eval_delays}
    d1_res: Dict[str, Any] = {}
    print("=== [Bench D1] Block-Decoupled Zero-Carrier Surjective-Exp Spin(4) ===", flush=True)
    for v in variants:
        p_cnt = sum(p.numel() for p in ZeroCarrierExpSpin4LM(v, len(D1_VOCAB), 8).parameters())
        assert p_cnt <= 71896, f"D1 param parity violated: {p_cnt} > 71896"
        per_seed = []
        for sd in SEEDS:
            _wait_for_ram_floor(1.10)
            _set_seed(sd)
            tr = _make_d1_dataset(1200, (2, 4, 6, 8), seed=7000 + sd)
            mdl = ZeroCarrierExpSpin4LM(v, len(D1_VOCAB), 8)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.0e-3, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=280)
            rng = random.Random(7500 + sd)
            ts = time.perf_counter()
            mdl.train()
            for st in range(280):
                if (st % 100) == 0:
                    _wait_for_ram_floor(1.10)
                batch = [tr[rng.randrange(len(tr))] for _ in range(48)]
                x, lens, y = _collate_last_token(batch)
                opt.zero_grad(set_to_none=True)
                logits, curv = mdl(x, return_curvature=True)
                loss = F.cross_entropy(logits[torch.arange(len(batch)), lens], y) + 0.005 * curv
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
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "acc_by_delay": d_accs})

        s: Dict[str, Any] = {"params": p_cnt, "per_seed": per_seed}
        for d in eval_delays:
            vals = [r["acc_by_delay"][str(d)] for r in per_seed]
            s[f"d{d}_mean"] = round(float(np.mean(vals)), 2)
            s[f"d{d}_std"] = round(float(np.std(vals)), 2)
        ood = [float(np.mean([r["acc_by_delay"][str(d)] for d in (16, 32, 64)])) for r in per_seed]
        s["ood_16_32_64_mean"] = round(float(np.mean(ood)), 2)
        s["ood_16_32_64_std"] = round(float(np.std(ood)), 2)
        d1_res[v] = s
        print(
            f"  D1   [{v:<24} | p={p_cnt:,}] d4={s['d4_mean']:5.1f}% | d8={s['d8_mean']:5.1f}% | "
            f"OOD d16={s['d16_mean']:5.1f}% | d32={s['d32_mean']:5.1f}% | d64={s['d64_mean']:5.1f}% "
            f"(OOD mean={s['ood_16_32_64_mean']:5.1f}±{s['ood_16_32_64_std']:4.1f}%)",
            flush=True,
        )

    # 2. Bench F1b Deep Dyck-3 (Exact parity with bench_realistic_delay_and_frontier_a5_dyck.py)
    eval_depths = (2, 4, 6)
    dy_eval = {D: _make_dyck_dataset(180, (D,), seed=9100 + D) for D in eval_depths}
    dy_res: Dict[str, Any] = {}
    print("\n=== [Bench F1b] Deep Dyck-3 — Block-Decoupled Zero-Carrier Surjective-Exp Spin(4) ===", flush=True)
    for v in variants:
        p_cnt = sum(p.numel() for p in ZeroCarrierExpSpin4LM(v, len(DYCK_VOCAB), 8).parameters())
        assert p_cnt <= 71640, f"Dyck param parity violated: {p_cnt} > 71640"
        per_seed = []
        for sd in SEEDS:
            _wait_for_ram_floor(1.10)
            _set_seed(sd)
            tr = _make_dyck_dataset(1400, (1, 2), seed=9000 + sd)
            mdl = ZeroCarrierExpSpin4LM(v, len(DYCK_VOCAB), 8)
            opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=3.0e-3, weight_decay=0.01))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300)
            rng = random.Random(9500 + sd)
            ts = time.perf_counter()
            mdl.train()
            for st in range(300):
                if (st % 100) == 0:
                    _wait_for_ram_floor(1.10)
                batch = [tr[rng.randrange(len(tr))] for _ in range(48)]
                x, lens, y = _collate_last_token(batch)
                opt.zero_grad(set_to_none=True)
                logits, curv = mdl(x, return_curvature=True)
                loss = F.cross_entropy(logits[torch.arange(len(batch)), lens], y) + 0.005 * curv
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
            mdl.eval()
            d_accs = {}
            with torch.no_grad():
                for D in eval_depths:
                    x, lens, y = _collate_last_token(dy_eval[D])
                    pred = mdl(x)[torch.arange(len(y)), lens].argmax(dim=-1)
                    d_accs[str(D)] = round(100.0 * float((pred == y).float().mean().item()), 2)
            per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "acc_by_depth": d_accs})

        s = {"params": p_cnt, "per_seed": per_seed}
        for D in eval_depths:
            vals = [r["acc_by_depth"][str(D)] for r in per_seed]
            s[f"D{D}_mean"] = round(float(np.mean(vals)), 2)
            s[f"D{D}_std"] = round(float(np.std(vals)), 2)
        ood = [0.5 * (r["acc_by_depth"]["4"] + r["acc_by_depth"]["6"]) for r in per_seed]
        s["ood_D4_D6_mean"] = round(float(np.mean(ood)), 2)
        s["ood_D4_D6_std"] = round(float(np.std(ood)), 2)
        dy_res[v] = s
        print(
            f"  Dyck [{v:<24} | p={p_cnt:,}] ID D2={s['D2_mean']:5.1f}% | "
            f"OOD D4={s['D4_mean']:5.1f}±{s['D4_std']:4.1f}% | OOD D6={s['D6_mean']:5.1f}±{s['D6_std']:4.1f}% "
            f"(OOD mean={s['ood_D4_D6_mean']:5.1f}±{s['ood_D4_D6_std']:4.1f}%)",
            flush=True,
        )

    payload = {
        "benchmark": "v070_phase2_exp_zerocarrier_d1_dyck",
        "environment": collect_environment_disclosure(torch.device("cpu")),
        "bench_d1": d1_res,
        "bench_f1b_dyck": dy_res,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out = ROOT / "benchmarks" / "results" / "v070_phase2_exp_zerocarrier_d1_dyck.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out} ({payload['total_wall_s']:.1f}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_all()
