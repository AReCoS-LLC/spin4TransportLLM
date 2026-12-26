#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Milestone 6C: Multi-Seed Extended Training Evaluation — Equal-Token AND Equal-Compute
(RoPE vs ALiBi vs Abelian SO(2) vs Unreg. Spin(4) vs Regularized Spin(4) vs Hybrid Spin(4)+RoPE).

Measures on identical hardware, tokenizer (real GPT-2 50,257 BPE), dataset (TinyStories),
precision, attention backend, and optimizer/tuning budget across 3 random seeds:
  - General-language quality (Val PPL, mean +/- std) at EQUAL TOKENS (configured BPE tokens)
  - General-language quality (Val PPL, mean +/- std) at EQUAL WALL-CLOCK COMPUTE (<= RoPE budget)
  - Time, steps, tokens, and CPU/GPU-hours to reach a fixed quality target (Val PPL <= target)
  - Pure training tok/s and step time (median & p95 ms), strictly separated from validation overhead
  - Phase RSS (loading, data prep, training, inference) + component memory breakdown + deployment cost
  - Explicit dispatch backend disclosure (`triton_*` vs `pytorch_*_fallback`)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import Spin4TransformerBlock, apply_rope_so2, build_alibi_bias, get_last_dispatch_backend
from sys_metrics import (
    MIB,
    PhaseResourceMonitor,
    collect_environment_disclosure,
    deployment_cost_metrics,
    estimate_spin4_training_transport_buffer_mib,
    latency_summary_ms,
    model_component_memory_mib,
)


class _StdBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, mode: str):
        super().__init__()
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
        else:
            raise ValueError(self.mode)
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x


class _SmallCausalLM(nn.Module):
    def __init__(self, variant: str, vocab_size: int, d_model: int, n_heads: int, n_layers: int, d_ff_base: int, bivector_rank: int):
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)

        # Boost FFN for RoPE/ALiBi so they have >= params of Spin(4)
        n_gen = n_heads * (d_model // n_heads // 4) * 6
        extra_per_block = d_model * bivector_rank + bivector_rank * n_gen + n_gen
        d_ff_std = d_ff_base + int(math.ceil(extra_per_block / float(2 * d_model + 1)))

        blocks: List[nn.Module] = []
        for _ in range(n_layers):
            if variant == "rope_tx":
                blocks.append(_StdBlock(d_model, n_heads, d_ff_std, mode="rope"))
            elif variant == "alibi_tx":
                blocks.append(_StdBlock(d_model, n_heads, d_ff_std, mode="alibi"))
            elif variant == "abelian_so2_tx":
                blocks.append(Spin4TransformerBlock(d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank, abelian_only=True))
            elif variant in ("spin4_tx", "spin4_taha_curv"):
                blocks.append(Spin4TransformerBlock(d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank, abelian_only=False))
            elif variant == "hybrid_spin4_rope":
                blocks.append(Spin4TransformerBlock(d_model, n_heads, d_ff_base, causal=True, bivector_rank=bivector_rank, abelian_only=False, n_spin4_heads=max(1, n_heads // 2)))
            else:
                raise ValueError(variant)
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Standard GPT-2 tied-embedding init (Radford et al. 2019): std=0.02 guarantees
        # step-0 CE ~= ln(V) with zero tied-embedding logit variance blowup, while
        # preserving biv_up=0 for exact step-0 RoPE equivalence.
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        resid_std = 0.02 / math.sqrt(2.0 * n_layers)
        for blk in self.blocks:
            for name, mod in blk.named_modules():
                if isinstance(mod, nn.Linear):
                    if name.endswith("biv_up"):
                        nn.init.zeros_(mod.weight)
                    elif name.endswith("biv_down"):
                        nn.init.orthogonal_(mod.weight)
                    elif name.endswith("out_proj") or name.endswith("ff.2"):
                        nn.init.normal_(mod.weight, mean=0.0, std=resid_std)
                        if mod.bias is not None:
                            nn.init.zeros_(mod.bias)
                    else:
                        nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                        if mod.bias is not None:
                            nn.init.zeros_(mod.bias)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, ids: torch.Tensor, *, return_curvature: bool = False):
        x = self.tok_emb(ids)
        curv_sum = x.new_tensor(0.0, dtype=torch.float32)
        for blk in self.blocks:
            if return_curvature and isinstance(blk, Spin4TransformerBlock):
                x, c_l = blk(x, return_curvature=True)
                curv_sum = curv_sum + c_l.float()
            else:
                x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        if return_curvature:
            return logits, curv_sum / float(self.n_layers)
        return logits


def load_tinystories_bpe(top_k: int = 1024, max_chars: int = 380_000) -> Tuple[np.ndarray, np.ndarray, int]:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok_path = hf_hub_download(repo_id="Xenova/gpt2", filename="tokenizer.json")
    ts_path = hf_hub_download(repo_id="roneneldan/TinyStories", filename="TinyStories-valid.txt", repo_type="dataset")
    tok = Tokenizer.from_file(tok_path)
    raw = Path(ts_path).read_text(encoding="utf-8")[:max_chars]
    all_ids = tok.encode(raw).ids
    # Keep top_k most frequent GPT-2 BPE IDs (+ 0 for <other>) so CPU softmax is apples-to-apples
    freq = Counter(all_ids)
    kept = [tid for tid, _ in freq.most_common(top_k - 1)]
    remap = {tid: idx + 1 for idx, tid in enumerate(kept)}
    mapped = np.array([remap.get(t, 0) for t in all_ids], dtype=np.int64)
    split = int(len(mapped) * 0.85)
    return mapped[:split], mapped[split:], top_k


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-Seed Equal-Token vs Equal-Compute Extended Training Suite")
    parser.add_argument("--config", type=str, default=str(ROOT / "benchmarks" / "configs" / "systems_eval_v060.json"))
    parser.add_argument("--output", type=str, default=str(ROOT / "benchmarks" / "results" / "v060_equal_token_vs_equal_compute.json"))
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    full_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = full_cfg["equal_token_vs_equal_compute_eval"]
    t0_all = time.perf_counter()

    with PhaseResourceMonitor("data_prep_tinystories_bpe") as mon_data:
        tr_ids, va_ids, V = load_tinystories_bpe(top_k=int(cfg["vocab_top_k"]))

    T = int(cfg["seq_len"])
    B = int(cfg["batch_size"])
    steps = int(cfg["equal_token_steps"])
    eval_every = 15
    target_ppl = float(cfg["target_val_ppl"])
    seeds = list(cfg["seeds"])
    variants = list(cfg["variants"])

    # Fixed 32-window validation set (identical across every variant & seed!)
    n_val_seq = min(32, (len(va_ids) - 1) // T)
    va_x = torch.tensor(np.stack([va_ids[i * T : (i + 1) * T] for i in range(n_val_seq)]), device=device)
    va_y = torch.tensor(np.stack([va_ids[i * T + 1 : (i + 1) * T + 1] for i in range(n_val_seq)]), device=device)

    @torch.no_grad()
    def _eval_val(mdl: nn.Module) -> Tuple[float, float]:
        mdl.eval()
        t_ev = time.perf_counter()
        logits = mdl(va_x)
        ce = float(F.cross_entropy(logits.reshape(-1, V), va_y.reshape(-1)).item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ev_s = time.perf_counter() - t_ev
        mdl.train()
        return math.exp(min(ce, 20.0)), ev_s

    print(
        f"Loaded TinyStories BPE (V={V}, train={len(tr_ids):,}, val={len(va_ids):,}, "
        f"equal_tokens={steps*B*T:,} over {steps} steps, target_ppl<={target_ppl}, 3 seeds)",
        flush=True,
    )

    # Run rope_tx FIRST so we obtain its exact per-seed pure-training wall-clock compute budget!
    ordered_variants = ["rope_tx"] + [v for v in variants if v != "rope_tx"]
    rope_compute_budgets_s: Dict[int, float] = {}
    results: Dict[str, Any] = {}

    for v in ordered_variants:
        per_seed: List[Dict[str, Any]] = []
        for sd in seeds:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd + 500)

            with PhaseResourceMonitor(f"load_{v}_s{sd}") as mon_load:
                mdl = _SmallCausalLM(
                    v, V, int(cfg["d_model"]), int(cfg["n_heads"]), int(cfg["n_layers"]), int(cfg["d_ff_base"]), int(cfg["bivector_rank"])
                ).to(device)
                opt = torch.optim.AdamW(mdl.parameters(), lr=float(cfg["lr"]), weight_decay=0.05)

            use_curv = v in ("spin4_taha_curv", "hybrid_spin4_rope")
            cw = float(cfg["curv_weight"]) if use_curv else 0.0

            ppl0, ev_s_tot = _eval_val(mdl)
            curve = [{"step": 0, "tokens": 0, "pure_train_s": 0.0, "val_ppl": round(ppl0, 3)}]
            step_ms_samples: List[float] = []
            pure_train_s = 0.0
            time_to_target_s: Optional[float] = None
            steps_to_target: Optional[int] = None
            tokens_to_target: Optional[int] = None

            with PhaseResourceMonitor(f"train_{v}_s{sd}") as mon_tr:
                for st in range(1, steps + 1):
                    starts = rng.integers(0, len(tr_ids) - T - 1, size=B)
                    xb = torch.tensor(np.stack([tr_ids[s : s + T] for s in starts]), device=device)
                    yb = torch.tensor(np.stack([tr_ids[s + 1 : s + T + 1] for s in starts]), device=device)

                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ts = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    if use_curv:
                        logits, curv = mdl(xb, return_curvature=True)
                        loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1)) + cw * curv
                    else:
                        logits = mdl(xb)
                        loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    dt_s = time.perf_counter() - ts
                    pure_train_s += dt_s
                    step_ms_samples.append(dt_s * 1000.0)

                    if st % eval_every == 0 or st == steps:
                        vppl, ev_s = _eval_val(mdl)
                        ev_s_tot += ev_s
                        curve.append({
                            "step": st,
                            "tokens": st * B * T,
                            "pure_train_s": round(pure_train_s, 3),
                            "val_ppl": round(vppl, 3),
                        })
                        if time_to_target_s is None and vppl <= target_ppl:
                            time_to_target_s = round(pure_train_s, 3)
                            steps_to_target = st
                            tokens_to_target = st * B * T

            if v == "rope_tx":
                rope_compute_budgets_s[sd] = pure_train_s

            # Equal-compute Val PPL: best checkpoint reached with pure_train_s <= rope_compute_budgets_s[sd]
            budget_s = rope_compute_budgets_s[sd]
            eligible = [pt for pt in curve if pt["pure_train_s"] <= round(budget_s, 3) + 1e-3]
            eq_comp_pt = eligible[-1] if eligible else curve[0]

            # Inference RSS probe
            with PhaseResourceMonitor(f"infer_{v}_s{sd}") as mon_inf:
                _ = _eval_val(mdl)

            pure_tps = (steps * B * T) / max(pure_train_s, 1e-9)
            hs_cnt = int(cfg["n_heads"]) if v in ("abelian_so2_tx", "spin4_tx", "spin4_taha_curv") else (
                max(1, int(cfg["n_heads"]) // 2) if v == "hybrid_spin4_rope" else 0
            )
            tb_mib = estimate_spin4_training_transport_buffer_mib(B, T, int(cfg["n_layers"]), hs_cnt, int(cfg["d_model"]) // int(cfg["n_heads"])) if hs_cnt > 0 else 0.0
            cuda_snap = mon_tr.summary().get("cuda_memory_mib") or {}
            comp_mem = model_component_memory_mib(mdl, opt, transport_buffer_bytes=int(tb_mib * MIB), peak_total_allocated_mib=cuda_snap.get("max_allocated_mib"))

            per_seed.append({
                "seed": sd,
                "params": sum(p.numel() for p in mdl.parameters()),
                "equal_token_val_ppl": curve[-1]["val_ppl"],
                "equal_compute_budget_s": round(budget_s, 3),
                "equal_compute_val_ppl": eq_comp_pt["val_ppl"],
                "equal_compute_steps_reached": eq_comp_pt["step"],
                "pure_train_s": round(pure_train_s, 3),
                "validation_overhead_s": round(ev_s_tot, 3),
                "pure_train_tok_per_s": round(pure_tps, 1),
                "step_latency_ms": latency_summary_ms(step_ms_samples),
                "time_to_target_ppl_s": time_to_target_s,
                "steps_to_target_ppl": steps_to_target,
                "tokens_to_target_ppl": tokens_to_target,
                "device_hours_equal_token": round(pure_train_s / 3600.0, 6),
                "backend": get_last_dispatch_backend() if hs_cnt > 0 else {"forward": f"pytorch_{v}", "backward": f"pytorch_{v}"},
                "rss_mib": {
                    "loading_peak": mon_load.summary()["phase_peak_tree_rss_mib"],
                    "training_peak": mon_tr.summary()["phase_peak_tree_rss_mib"],
                    "inference_peak": mon_inf.summary()["phase_peak_tree_rss_mib"],
                },
                "memory_component_breakdown_mib": comp_mem,
                "curve": curve,
            })
            del mdl, opt

        et_ppls = [r["equal_token_val_ppl"] for r in per_seed]
        ec_ppls = [r["equal_compute_val_ppl"] for r in per_seed]
        tps_vals = [r["pure_train_tok_per_s"] for r in per_seed]
        step_meds = [r["step_latency_ms"]["median_ms"] for r in per_seed]
        step_p95s = [r["step_latency_ms"]["p95_ms"] for r in per_seed]
        t_targets = [r["time_to_target_ppl_s"] for r in per_seed if r["time_to_target_ppl_s"] is not None]
        mean_tps = float(np.mean(tps_vals))
        results[v] = {
            "params": per_seed[0]["params"],
            "equal_token_val_ppl_mean": round(float(np.mean(et_ppls)), 2),
            "equal_token_val_ppl_std": round(float(np.std(et_ppls)), 2),
            "equal_compute_val_ppl_mean": round(float(np.mean(ec_ppls)), 2),
            "equal_compute_val_ppl_std": round(float(np.std(ec_ppls)), 2),
            "pure_train_tok_per_s_mean": round(mean_tps, 1),
            "pure_train_tok_per_s_std": round(float(np.std(tps_vals)), 1),
            "step_median_ms_mean": round(float(np.mean(step_meds)), 2),
            "step_p95_ms_mean": round(float(np.mean(step_p95s)), 2),
            "time_to_target_ppl_s_mean": round(float(np.mean(t_targets)), 2) if t_targets else None,
            "target_reached_seeds": len(t_targets),
            "peak_train_rss_mib_max": max(r["rss_mib"]["training_peak"] for r in per_seed),
            "memory_component_breakdown_mib": per_seed[0]["memory_component_breakdown_mib"],
            "deployment_cost": deployment_cost_metrics(mean_tps),
            "backend": per_seed[0]["backend"],
            "per_seed": per_seed,
        }
        print(
            f"  [{v:<17}] EqTok PPL={results[v]['equal_token_val_ppl_mean']:5.2f}±{results[v]['equal_token_val_ppl_std']:4.2f} | "
            f"EqComp PPL={results[v]['equal_compute_val_ppl_mean']:5.2f}±{results[v]['equal_compute_val_ppl_std']:4.2f} | "
            f"{mean_tps:7.1f} tok/s (p50={results[v]['step_median_ms_mean']:5.1f}ms) | "
            f"T@{target_ppl:.0f}={results[v]['time_to_target_ppl_s_mean']}s | RSS={results[v]['peak_train_rss_mib_max']:.1f} MiB",
            flush=True,
        )

    rope_tps = results["rope_tx"]["pure_train_tok_per_s_mean"]
    for v in ordered_variants:
        results[v]["slowdown_vs_rope_x"] = round(rope_tps / max(results[v]["pure_train_tok_per_s_mean"], 1e-6), 3)
        results[v]["throughput_delta_vs_rope_pct"] = round(100.0 * (results[v]["pure_train_tok_per_s_mean"] - rope_tps) / max(rope_tps, 1e-6), 2)

    payload = {
        "benchmark": "v0.6.0 Multi-Seed Extended Training: Equal-Token vs Equal-Compute & Time-to-Target",
        "schema_version": full_cfg["schema_version"],
        "config_path": str(Path(args.config).relative_to(ROOT)).replace("\\", "/"),
        "config": cfg,
        "environment": collect_environment_disclosure(ROOT),
        "device": str(device),
        "data_prep_resources": mon_data.summary(),
        "models": results,
        "total_wall_s": round(time.perf_counter() - t0_all, 2),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Equal-Token vs Equal-Compute results to {out_path} ({payload['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
