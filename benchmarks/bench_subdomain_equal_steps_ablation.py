#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Equal-Total-Steps Ablation (880 pooled steps) for Monolithic 4x Global (A,B) on Bench S1.

Directly closes the reviewer question: "Does Monolithic 4x Global (A,B) catch up to
Isolated Spin4SubdomainTree (97.2%, Neutral 100.0%) when given the exact same 880 total
gradient steps (4 x 220) instead of 480 pooled steps?"
Uses the exact same seeds (11, 22, 33), datasets, initialization, architectures, and
optimizer settings as benchmarks/bench_subdomain_tree_isolation.py.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_subdomain_tree_isolation import (
    LEAF_PATHS,
    SubdomainTreeLM,
    _eval_acc,
    _merge_batches,
    _train_steps,
    make_leaf_dataset,
)
from sys_metrics import PhaseResourceMonitor, collect_environment_disclosure


def main() -> int:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    seeds = [11, 22, 33]

    tr_splits = {lp: make_leaf_dataset(lp, 360, 5000 + i) for i, lp in enumerate(LEAF_PATHS)}
    te_splits = {lp: make_leaf_dataset(lp, 160, 6000 + i) for i, lp in enumerate(LEAF_PATHS)}
    neu_tr = make_leaf_dataset("neutral_general", 360, 5099)
    neu_te = make_leaf_dataset("neutral_general", 160, 6099)
    pooled_tr = _merge_batches([tr_splits[lp] for lp in LEAF_PATHS])

    print("\n=== [Bench S1-EqualSteps] Monolithic Global 4x at Exact 880 Pooled Steps (3 Seeds) ===", flush=True)
    seed_rows = []
    with PhaseResourceMonitor("subdomain_mono4x_880steps") as mon:
        for sd in seeds:
            torch.manual_seed(sd)
            base_rope = SubdomainTreeLM(d_model=48, n_heads=3, n_layers=2, d_ff=96)
            _train_steps(base_rope, neu_tr, steps=200, batch_size=32, lr=3e-3, seed=sd + 1)
            base_neu = round(_eval_acc(base_rope, neu_te), 2)

            mono_4x = copy.deepcopy(base_rope)
            mono_4x.upgrade_to_tree(bivector_rank=32)
            for blk in mono_4x.blocks:
                blk.attn.register_leaf("global/all/monolithic4x", dynamics_mode="lqr_obltr")
                blk.attn.set_trainable_leaf("global/all/monolithic4x", freeze_base=True)
            mono_4x_params = sum(p.numel() for p in mono_4x.parameters() if p.requires_grad)
            tr_s = _train_steps(
                mono_4x, pooled_tr, steps=880, batch_size=32, lr=4e-3, seed=sd + 3, leaf_path="global/all/monolithic4x"
            )
            per_leaf = {
                lp: round(_eval_acc(mono_4x, te_splits[lp], leaf_path="global/all/monolithic4x"), 2)
                for lp in LEAF_PATHS
            }
            mean_acc = round(float(np.mean(list(per_leaf.values()))), 2)
            neu_acc = round(_eval_acc(mono_4x, neu_te, leaf_path="global/all/monolithic4x"), 2)
            row = {
                "seed": sd,
                "steps": 880,
                "trainable_params": mono_4x_params,
                "train_s": tr_s,
                "base_neutral_acc": base_neu,
                "mono4x_880_mean_acc": mean_acc,
                "mono4x_880_neutral_acc": neu_acc,
                "per_leaf": per_leaf,
            }
            seed_rows.append(row)
            print(
                f"  [Seed {sd}] Mono4x-880steps (p={mono_4x_params:,}) Mean={mean_acc:5.1f}% | "
                f"Neutral={neu_acc:5.1f}% (Base={base_neu:5.1f}%) | leaves={per_leaf} ({tr_s}s)",
                flush=True,
            )

    mean_vals = [r["mono4x_880_mean_acc"] for r in seed_rows]
    neu_vals = [r["mono4x_880_neutral_acc"] for r in seed_rows]
    per_leaf_agg = {
        lp: {
            "mean": round(float(np.mean([r["per_leaf"][lp] for r in seed_rows])), 2),
            "std": round(float(np.std([r["per_leaf"][lp] for r in seed_rows])), 2),
        }
        for lp in LEAF_PATHS
    }
    payload: Dict[str, Any] = {
        "benchmark": "Bench S1 Equal-Total-Steps Ablation: Monolithic 4x Global (A,B) at 880 Pooled Steps",
        "environment": collect_environment_disclosure(ROOT),
        "summary": {
            "steps": 880,
            "trainable_params": seed_rows[0]["trainable_params"],
            "mono4x_880_mean": {"mean": round(float(np.mean(mean_vals)), 2), "std": round(float(np.std(mean_vals)), 2)},
            "mono4x_880_neutral": {"mean": round(float(np.mean(neu_vals)), 2), "std": round(float(np.std(neu_vals)), 2)},
            "per_leaf": per_leaf_agg,
            "peak_rss_mib": mon.summary()["phase_peak_tree_rss_mib"],
        },
        "per_seed": seed_rows,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  SUMMARY Mono4x-880steps: 4-Leaf Mean={payload['summary']['mono4x_880_mean']['mean']:.1f}±{payload['summary']['mono4x_880_mean']['std']:.1f}% | "
        f"Neutral={payload['summary']['mono4x_880_neutral']['mean']:.1f}±{payload['summary']['mono4x_880_neutral']['std']:.1f}%",
        flush=True,
    )
    out = ROOT / "benchmarks" / "results" / "v070_subdomain_mono4x_880steps_ablation.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out} ({payload['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
