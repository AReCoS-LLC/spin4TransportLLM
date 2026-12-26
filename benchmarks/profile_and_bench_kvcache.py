#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Milestone 6A: Profiling, Preallocated/Paged KV-Cache, Concurrency, Capacity & 8K Drift Suite.

Measures on identical hardware, precision, and attention backend:
  1. PyTorch Profiler comparison:
     - Curvature computation: separate `geodesic_curvature_energy()` pass vs fused `return_curvature=True`
     - KV-cache storage: `cat` vs `preallocated` vs `paged` (allocations, bytes copied, copy ratio, latency)
  2. Inference serving benchmark across concurrency levels (B = 1, 4, 8) and context lengths
     (T = 128 .. 8192 + OOM/capacity probe), comparing RoPE vs Spin(4) vs Hybrid Spin(4)+RoPE:
     - Prompt-processing tok/s, TTFT (median & p95 ms)
     - Decode tok/s per request and aggregate across concurrent requests, TPOT (median & p95 ms)
     - System RAM (peak process-tree RSS including worker processes) per phase
     - Explicit KV-cache MiB (O(T)) vs constant-size transport-state MiB (O(1) in T)
     - CUDA allocated & reserved MiB when on GPU + deployment cost ($/1M tokens)
     - Exact dispatch backend (`triton_*` vs `pytorch_*_fallback`)
  3. Long-context numerical drift & parity audit from T = 128 through T = 8192 across supported precisions.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    Spin4KVCache,
    Spin4TransformerBlock,
    apply_rope_so2,
    fused_spin4_transport_qk,
    get_last_dispatch_backend,
    resolve_spin4_backend,
)
from sys_metrics import (
    MIB,
    PhaseResourceMonitor,
    collect_environment_disclosure,
    deployment_cost_metrics,
    get_system_free_ram_gib,
    latency_summary_ms,
    model_component_memory_mib,
    sample_process_tree_rss_mib,
    snapshot_cuda_memory_mib,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class RoPECacheBlock(nn.Module):
    """Parameter-comparable RoPE Transformer block with preallocated KV-cache for apples-to-apples serving."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.dh = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, (n_heads + 2 * n_kv_heads) * self.dh, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def _rope_offset(self, x: torch.Tensor, past_len: int) -> torch.Tensor:
        _, _, T, Dh = x.shape
        half = Dh // 2
        freqs = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
        pos = torch.arange(past_len, past_len + T, device=x.device, dtype=x.dtype)
        ang = torch.outer(pos, freqs)
        cos = ang.cos()[None, None, :, :]
        sin = ang.sin()[None, None, :, :]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        *,
        kv_cache: Optional[Dict[str, Any]] = None,
        use_cache: bool = False,
        max_cache_len: int = 512,
    ):
        B, T, D = x.shape
        h = self.ln1(x)
        q_dim = self.n_heads * self.dh
        kv_dim = self.n_kv_heads * self.dh
        proj = self.qkv(h)
        q = proj[..., :q_dim].reshape(B, T, self.n_heads, self.dh).permute(0, 2, 1, 3)
        k = proj[..., q_dim : q_dim + kv_dim].reshape(B, T, self.n_kv_heads, self.dh).permute(0, 2, 1, 3)
        v = proj[..., q_dim + kv_dim :].reshape(B, T, self.n_kv_heads, self.dh).permute(0, 2, 1, 3)

        past = 0 if kv_cache is None else int(kv_cache["seq_len"])
        q = self._rope_offset(q, past)
        k = self._rope_offset(k, past)

        if kv_cache is None and use_cache:
            cap = max(max_cache_len, T)
            kb = torch.empty((B, self.n_kv_heads, cap, self.dh), dtype=k.dtype, device=k.device)
            vb = torch.empty((B, self.n_kv_heads, cap, self.dh), dtype=v.dtype, device=v.device)
            kb[:, :, :T, :] = k
            vb[:, :, :T, :] = v
            kv_cache = {"k_buf": kb, "v_buf": vb, "seq_len": T, "cap": cap}
            k_all, v_all = kb[:, :, :T, :], vb[:, :, :T, :]
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True, enable_gqa=(self.n_kv_heads != self.n_heads))
        elif kv_cache is not None:
            end = past + T
            if end > kv_cache["cap"]:
                nc = max(end, kv_cache["cap"] * 2)
                nk = torch.empty((B, self.n_kv_heads, nc, self.dh), dtype=k.dtype, device=k.device)
                nv = torch.empty((B, self.n_kv_heads, nc, self.dh), dtype=v.dtype, device=v.device)
                nk[:, :, :past, :] = kv_cache["k_buf"][:, :, :past, :]
                nv[:, :, :past, :] = kv_cache["v_buf"][:, :, :past, :]
                kv_cache["k_buf"], kv_cache["v_buf"], kv_cache["cap"] = nk, nv, nc
            kv_cache["k_buf"][:, :, past:end, :] = k
            kv_cache["v_buf"][:, :, past:end, :] = v
            kv_cache["seq_len"] = end
            k_all = kv_cache["k_buf"][:, :, :end, :]
            v_all = kv_cache["v_buf"][:, :, :end, :]
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, enable_gqa=(self.n_kv_heads != self.n_heads))
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.n_kv_heads != self.n_heads))

        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return (x, kv_cache) if use_cache else x


def profile_curvature_and_kvcache(cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    print("\n=== [1] Profiling Curvature Computation & KV-Cache Storage (cat vs preallocated vs paged) ===", flush=True)
    d_model = cfg["d_model"]
    n_heads = cfg["n_heads"]
    n_kv_heads = cfg["n_kv_heads"]
    d_ff = cfg["d_ff"]
    n_layers = cfg["n_layers"]

    # 1A. Profile separate curvature pass (v0.4.0) vs fused return_curvature=True (v0.5.0+/v0.6.0)
    torch.manual_seed(42)
    blk = Spin4TransformerBlock(d_model, n_heads, d_ff, n_kv_heads=n_kv_heads, causal=True).to(device)
    x_tr = torch.randn(4, 128, d_model, device=device, requires_grad=True)

    def _bench_curv(fused: bool, trials: int = 8) -> Dict[str, Any]:
        ms_list = []
        # Warmup
        for _ in range(2):
            blk.zero_grad(set_to_none=True)
            if fused:
                y, c = blk(x_tr, return_curvature=True)
            else:
                c = blk.attn.geodesic_curvature_energy(blk.ln1(x_tr))
                y = blk(x_tr)
            (y.pow(2).mean() + 0.01 * c).backward()
        _sync(device)
        # Timed trials + profiler top op summary
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
            + ([torch.profiler.ProfilerActivity.CUDA] if device.type == "cuda" else []),
            profile_memory=True,
        ) as prof:
            for _ in range(trials):
                _sync(device)
                t0 = time.perf_counter()
                blk.zero_grad(set_to_none=True)
                if fused:
                    y, c = blk(x_tr, return_curvature=True)
                else:
                    c = blk.attn.geodesic_curvature_energy(blk.ln1(x_tr))
                    y = blk(x_tr)
                (y.pow(2).mean() + 0.01 * c).backward()
                _sync(device)
                ms_list.append((time.perf_counter() - t0) * 1000.0)
        evts = prof.key_averages()
        total_cpu_alloc_mib = sum(max(e.self_cpu_memory_usage, 0) for e in evts) / (MIB * trials)
        top_ops = [
            {
                "op": e.key,
                "self_cpu_ms_per_step": round((e.self_cpu_time_total / 1000.0) / trials, 3),
                "calls_per_step": round(e.count / trials, 1),
            }
            for e in sorted(evts, key=lambda r: r.self_cpu_time_total, reverse=True)[:5]
        ]
        return {
            "latency": latency_summary_ms(ms_list),
            "avg_self_cpu_alloc_mib_per_step": round(total_cpu_alloc_mib, 3),
            "top_5_ops": top_ops,
        }

    curv_sep = _bench_curv(fused=False)
    curv_fus = _bench_curv(fused=True)
    curv_speedup = round(curv_sep["latency"]["median_ms"] / max(curv_fus["latency"]["median_ms"], 1e-6), 3)
    print(
        f"  Curvature Profile (B=4,T=128): Separate={curv_sep['latency']['median_ms']:.2f}ms "
        f"(alloc {curv_sep['avg_self_cpu_alloc_mib_per_step']:.2f} MiB) -> "
        f"Fused={curv_fus['latency']['median_ms']:.2f}ms (alloc {curv_fus['avg_self_cpu_alloc_mib_per_step']:.2f} MiB) "
        f"[{curv_speedup:.2f}x faster]",
        flush=True,
    )

    # 1B. Profile KV-cache storage: cat vs preallocated vs paged (prefill=256 + decode=64 tokens across 4 layers)
    blocks = nn.ModuleList(
        [Spin4TransformerBlock(d_model, n_heads, d_ff, n_kv_heads=n_kv_heads, causal=True) for _ in range(n_layers)]
    ).to(device).eval()
    with torch.no_grad():
        for b in blocks:
            b.attn.biv_up.weight.normal_(0.0, 0.08)

    prefill_t = 256
    decode_g = int(cfg["decode_steps_profile"])
    B_prof = 4
    x_seq = torch.randn(B_prof, prefill_t + decode_g, d_model, device=device)

    with torch.no_grad():
        h_ref = x_seq
        for b in blocks:
            h_ref = b(h_ref)

    kv_profiles: Dict[str, Any] = {}
    for storage in ("cat", "preallocated", "paged"):
        step_ms_all: List[float] = []
        ttft_ms_all: List[float] = []
        last_caches: List[Spin4KVCache] = []
        max_err = 0.0
        n_trials = int(cfg["timed_trials"])
        with PhaseResourceMonitor(f"kv_profile_{storage}") as mon:
            with torch.no_grad():
                for tr in range(int(cfg["warmup_trials"]) + n_trials):
                    _sync(device)
                    t0 = time.perf_counter()
                    h = x_seq[:, :prefill_t, :]
                    caches: List[Spin4KVCache] = []
                    for b in blocks:
                        h, c = b(
                            h,
                            use_cache=True,
                            cache_storage=storage,
                            max_cache_len=prefill_t + decode_g,
                            page_size=int(cfg["page_size"]),
                        )
                        caches.append(c)
                    _sync(device)
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                    outs = [h]
                    for g in range(decode_g):
                        _sync(device)
                        ts = time.perf_counter()
                        ht = x_seq[:, prefill_t + g : prefill_t + g + 1, :]
                        for li, b in enumerate(blocks):
                            ht, caches[li] = b(ht, kv_cache=caches[li], use_cache=True)
                        _sync(device)
                        dt_ms = (time.perf_counter() - ts) * 1000.0
                        if tr >= int(cfg["warmup_trials"]):
                            step_ms_all.append(dt_ms)
                        outs.append(ht)
                    if tr >= int(cfg["warmup_trials"]):
                        ttft_ms_all.append(ttft_ms)
                    if tr == int(cfg["warmup_trials"]) + n_trials - 1:
                        last_caches = caches
                        max_err = float((torch.cat(outs, dim=1) - h_ref).abs().max().item())

        total_allocs = sum(c.memory_breakdown()["allocation_count"] for c in last_caches)
        total_copied_mib = sum(c.memory_breakdown()["bytes_copied"] for c in last_caches) / MIB
        total_kv_alloc_mib = sum(c.memory_breakdown()["kv_allocated_bytes"] for c in last_caches) / MIB
        total_kv_active_mib = sum(c.memory_breakdown()["kv_active_bytes"] for c in last_caches) / MIB
        total_tstate_mib = sum(c.memory_breakdown()["transport_state_bytes"] for c in last_caches) / MIB
        tpot = latency_summary_ms(step_ms_all)
        per_req_tps = 1000.0 / max(tpot["mean_ms"], 1e-6)
        agg_tps = B_prof * per_req_tps

        kv_profiles[storage] = {
            "batch_concurrency": B_prof,
            "prefill_len": prefill_t,
            "decode_steps": decode_g,
            "ttft_ms": latency_summary_ms(ttft_ms_all),
            "tpot_ms": tpot,
            "decode_tok_per_s_per_request": round(per_req_tps, 2),
            "decode_tok_per_s_aggregate": round(agg_tps, 2),
            "total_kv_allocations_across_layers": total_allocs,
            "total_kv_bytes_copied_mib": round(total_copied_mib, 3),
            "kv_cache_allocated_mib": round(total_kv_alloc_mib, 3),
            "kv_cache_active_mib": round(total_kv_active_mib, 3),
            "transport_state_constant_mib": round(total_tstate_mib, 4),
            "parity_max_abs_err_vs_full_prefill": max_err,
            "resources": mon.summary(),
        }
        print(
            f"  KV-Cache [{storage:<12}] | TTFT p50={kv_profiles[storage]['ttft_ms']['median_ms']:6.2f}ms | "
            f"TPOT p50={tpot['median_ms']:5.2f}ms p95={tpot['p95_ms']:5.2f}ms | "
            f"allocs={total_allocs:4d} copied={total_copied_mib:6.2f} MiB | "
            f"KV={total_kv_alloc_mib:.2f} MiB vs TransportState={total_tstate_mib:.4f} MiB | err={max_err:.2e}",
            flush=True,
        )

    copy_reduction_prealloc_pct = round(
        100.0 * (1.0 - kv_profiles["preallocated"]["total_kv_bytes_copied_mib"] / max(kv_profiles["cat"]["total_kv_bytes_copied_mib"], 1e-9)),
        2,
    )
    copy_reduction_paged_pct = round(
        100.0 * (1.0 - kv_profiles["paged"]["total_kv_bytes_copied_mib"] / max(kv_profiles["cat"]["total_kv_bytes_copied_mib"], 1e-9)),
        2,
    )
    print(f"  -> Copy traffic reduction vs torch.cat: preallocated={copy_reduction_prealloc_pct:.1f}%, paged={copy_reduction_paged_pct:.1f}%", flush=True)

    return {
        "curvature_profiling": {
            "separate_pass_v040": curv_sep,
            "fused_return_curvature_v060": curv_fus,
            "median_speedup_x": curv_speedup,
        },
        "kv_cache_storage_comparison": kv_profiles,
        "copy_traffic_reduction_vs_cat_pct": {
            "preallocated": copy_reduction_prealloc_pct,
            "paged": copy_reduction_paged_pct,
        },
    }


def bench_concurrency_and_context_scaling(cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    print("\n=== [2] Concurrency (B=1,4,8) & Context-Length Scaling (T=128..8192) + Capacity Limits ===", flush=True)
    d_model, n_heads, n_kv_heads, n_layers, d_ff = (
        cfg["d_model"], cfg["n_heads"], cfg["n_kv_heads"], cfg["n_layers"], cfg["d_ff"]
    )
    models_spec = [
        ("rope_gqa", lambda: nn.ModuleList([RoPECacheBlock(d_model, n_heads, n_kv_heads, d_ff) for _ in range(n_layers)])),
        ("spin4_gqa", lambda: nn.ModuleList([Spin4TransformerBlock(d_model, n_heads, n_kv_heads=n_kv_heads, d_ff=d_ff, causal=True) for _ in range(n_layers)])),
        ("hybrid_spin4_rope_gqa", lambda: nn.ModuleList([Spin4TransformerBlock(d_model, n_heads, n_kv_heads=n_kv_heads, d_ff=d_ff, causal=True, n_spin4_heads=max(1, n_kv_heads // 2)) for _ in range(n_layers)])),
    ]

    # 2A. Concurrency sweep (B = 1, 4, 8 at T_prefill = 256, G_decode = 32, preallocated KV cache)
    concurrency_out: Dict[str, Any] = {}
    for mname, factory in models_spec:
        torch.manual_seed(7)
        blocks = factory().to(device).eval()
        concurrency_out[mname] = {}
        for B in cfg["concurrencies"]:
            T_pre, G_dec = 256, 32
            x = torch.randn(B, T_pre + G_dec, d_model, device=device)
            ttft_samples, tpot_samples = [], []
            with PhaseResourceMonitor(f"conc_{mname}_B{B}") as mon:
                with torch.no_grad():
                    for tr in range(1 + 3):
                        _sync(device)
                        t0 = time.perf_counter()
                        h = x[:, :T_pre, :]
                        caches = []
                        for blk in blocks:
                            if isinstance(blk, Spin4TransformerBlock):
                                h, c = blk(h, use_cache=True, cache_storage="preallocated", max_cache_len=T_pre + G_dec)
                            else:
                                h, c = blk(h, use_cache=True, max_cache_len=T_pre + G_dec)
                            caches.append(c)
                        _sync(device)
                        ttft = (time.perf_counter() - t0) * 1000.0
                        if tr >= 1:
                            ttft_samples.append(ttft)
                        for g in range(G_dec):
                            _sync(device)
                            ts = time.perf_counter()
                            ht = x[:, T_pre + g : T_pre + g + 1, :]
                            for li, blk in enumerate(blocks):
                                ht, caches[li] = blk(ht, kv_cache=caches[li], use_cache=True)
                            _sync(device)
                            if tr >= 1:
                                tpot_samples.append((time.perf_counter() - ts) * 1000.0)
            ttft_s = latency_summary_ms(ttft_samples)
            tpot_s = latency_summary_ms(tpot_samples)
            prefill_tps = (B * T_pre) / max(ttft_s["mean_ms"] / 1000.0, 1e-9)
            dec_per_req = 1000.0 / max(tpot_s["mean_ms"], 1e-6)
            dec_agg = B * dec_per_req
            concurrency_out[mname][f"B{B}"] = {
                "concurrency": B,
                "prefill_len": T_pre,
                "decode_steps": G_dec,
                "prompt_tok_per_s": round(prefill_tps, 1),
                "ttft_ms": ttft_s,
                "tpot_ms": tpot_s,
                "gen_tok_per_s_per_request": round(dec_per_req, 2),
                "gen_tok_per_s_aggregate": round(dec_agg, 2),
                "deployment_cost_decode": deployment_cost_metrics(dec_agg),
                "resources": mon.summary(),
            }
            print(
                f"  Concurrency [{mname:<21} | B={B}] prefill={prefill_tps:7.1f} tok/s (TTFT p50={ttft_s['median_ms']:5.1f}ms) | "
                f"decode={dec_per_req:5.1f}/req, {dec_agg:6.1f} agg tok/s (TPOT p50={tpot_s['median_ms']:4.2f} p95={tpot_s['p95_ms']:4.2f}ms) | "
                f"RSS={mon.summary()['phase_peak_tree_rss_mib']:.1f} MiB",
                flush=True,
            )
        del blocks
        gc.collect()

    # 2B. Context-length scaling (T = 128 .. 8192 at B = 1, testing exact memory & capacity limits!)
    context_out: Dict[str, Any] = {}
    for mname, factory in models_spec:
        torch.manual_seed(7)
        blocks = factory().to(device).eval()
        context_out[mname] = {"lengths": {}, "max_usable_context_tested": 0, "oom_or_limit_hit": None}
        for T in cfg["context_lengths_prefill"]:
            try:
                if device.type == "cpu":
                    # Dense eager CPU SDPA materializes ~2 * H * T^2 * 4 bytes (scores + softmax)
                    est_sdpa_gib = (2.0 * n_heads * (T ** 2) * 4.0) / float(1024 ** 3)
                    avail_gib = get_system_free_ram_gib()
                    if avail_gib is not None and (avail_gib - est_sdpa_gib) < 1.0:
                        msg = (
                            f"Host RAM capacity limit on eager CPU SDPA: T={T} requires ~{est_sdpa_gib:.2f} GiB "
                            f"dense attention scores/softmax (O(T^2)), leaving < 1.0 GiB OS headroom "
                            f"(avail={avail_gib:.2f} GiB). Run on CUDA GPU FlashAttention/Triton for T>=8192."
                        )
                        context_out[mname]["lengths"][str(T)] = {
                            "status": "HOST_RAM_LIMIT_SDPA_O_T2",
                            "est_dense_sdpa_gib": round(est_sdpa_gib, 3),
                            "system_avail_ram_gib": avail_gib,
                            "error": msg,
                        }
                        context_out[mname]["oom_or_limit_hit"] = T
                        print(f"  Context [{mname:<21} | T={T:4d}] {msg}", flush=True)
                        break
                x = torch.randn(1, T, d_model, device=device)
                x1 = torch.randn(1, 1, d_model, device=device)
                prefill_ms, decode1_ms = [], []
                kv_mib, tstate_mib = 0.0, 0.0
                backend_used = "rope_sdpa"
                with PhaseResourceMonitor(f"ctx_{mname}_T{T}") as mon:
                    with torch.no_grad():
                        for tr in range(1 + 3):
                            _sync(device)
                            t0 = time.perf_counter()
                            h = x
                            caches = []
                            for blk in blocks:
                                if isinstance(blk, Spin4TransformerBlock):
                                    h, c = blk(h, use_cache=True, cache_storage="preallocated", max_cache_len=T + 4)
                                else:
                                    h, c = blk(h, use_cache=True, max_cache_len=T + 4)
                                caches.append(c)
                            _sync(device)
                            dt_p = (time.perf_counter() - t0) * 1000.0
                            # 1-token decode step at context T
                            _sync(device)
                            t1 = time.perf_counter()
                            ht = x1
                            for li, blk in enumerate(blocks):
                                ht, caches[li] = blk(ht, kv_cache=caches[li], use_cache=True)
                            _sync(device)
                            dt_d = (time.perf_counter() - t1) * 1000.0
                            if tr >= 1:
                                prefill_ms.append(dt_p)
                                decode1_ms.append(dt_d)
                            if tr == 3:
                                if isinstance(blocks[0], Spin4TransformerBlock):
                                    kv_mib = sum(c.memory_breakdown()["kv_active_bytes"] for c in caches) / MIB
                                    tstate_mib = sum(c.memory_breakdown()["transport_state_bytes"] for c in caches) / MIB
                                    backend_used = get_last_dispatch_backend()["forward"]
                                else:
                                    kv_mib = sum(2 * c["k_buf"][:, :, : c["seq_len"]].numel() * c["k_buf"].element_size() for c in caches) / MIB
                                    tstate_mib = 0.0
                p_sum = latency_summary_ms(prefill_ms)
                d_sum = latency_summary_ms(decode1_ms)
                context_out[mname]["lengths"][str(T)] = {
                    "status": "OK",
                    "backend": backend_used,
                    "prefill_ms": p_sum,
                    "prompt_tok_per_s": round(T / max(p_sum["median_ms"] / 1000.0, 1e-9), 1),
                    "decode_1tok_at_T_ms": d_sum,
                    "kv_cache_active_mib": round(kv_mib, 3),
                    "transport_state_constant_mib": round(tstate_mib, 4),
                    "resources": mon.summary(),
                }
                context_out[mname]["max_usable_context_tested"] = T
                print(
                    f"  Context [{mname:<21} | T={T:4d} | {backend_used:<20}] "
                    f"prefill p50={p_sum['median_ms']:7.1f}ms ({context_out[mname]['lengths'][str(T)]['prompt_tok_per_s']:7.1f} tok/s) | "
                    f"dec@T p50={d_sum['median_ms']:5.2f}ms | KV={kv_mib:6.2f} MiB vs TState={tstate_mib:.4f} MiB | "
                    f"RSS={mon.summary()['phase_peak_tree_rss_mib']:.1f} MiB",
                    flush=True,
                )
                del x, x1, caches
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except (RuntimeError, MemoryError) as exc:
                context_out[mname]["lengths"][str(T)] = {"status": "OOM", "error": str(exc)[:240]}
                context_out[mname]["oom_or_limit_hit"] = T
                print(f"  Context [{mname:<21} | T={T:4d}] OOM / LIMIT HIT: {str(exc)[:120]}", flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                break
        del blocks
        gc.collect()

    return {"concurrency_sweep": concurrency_out, "context_length_scaling": context_out}


def bench_long_context_numerical_drift(cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    print("\n=== [3] Long-Context Numerical Drift Audit (T = 128 .. 8192 across FP32 & BF16/FP16) ===", flush=True)
    precisions: List[Tuple[str, torch.dtype]] = [("fp32", torch.float32), ("bf16_qk_fp32_lie", torch.bfloat16)]
    if device.type == "cuda":
        precisions.append(("fp16_qk_fp32_lie", torch.float16))

    drift_out: Dict[str, Any] = {}
    for T in cfg["drift_context_lengths"]:
        torch.manual_seed(99 + T)
        gen64 = torch.randn(1, 2, 4, T, 6, device=device, dtype=torch.float64) * 0.15
        q64 = torch.randn(1, 2, 4, T, 4, device=device, dtype=torch.float64)
        k64 = torch.randn(1, 2, 4, T, 4, device=device, dtype=torch.float64)
        qr64, _, ul64, _ = fused_spin4_transport_qk(gen64, q64, k64)

        row: Dict[str, Any] = {}
        for pname, qk_dtype in precisions:
            # Lie-algebra generators stay FP32 by architectural contract; Q/K use target precision
            gen_in = gen64.float()
            q_in = q64.to(dtype=qk_dtype)
            k_in = k64.to(dtype=qk_dtype)
            qr, _, ul, _ = fused_spin4_transport_qk(gen_in, q_in, k_in)
            norm_drift = float((ul.float().norm(dim=-1) - 1.0).abs().max().item())
            isom_drift = float((qr.float().norm(dim=-1) - q_in.float().norm(dim=-1)).abs().max().item())
            ref_err = float((qr.double() - qr64).abs().max().item())
            row[pname] = {
                "backend": get_last_dispatch_backend()["forward"],
                "unit_quat_norm_drift": norm_drift,
                "isometry_q_norm_drift": isom_drift,
                "max_abs_err_vs_fp64": ref_err,
            }
        drift_out[str(T)] = row
        print(
            f"  Drift T={T:4d} | FP32: norm={row['fp32']['unit_quat_norm_drift']:.2e}, "
            f"isom={row['fp32']['isometry_q_norm_drift']:.2e}, vs_FP64={row['fp32']['max_abs_err_vs_fp64']:.2e} | "
            f"BF16-QK/FP32-Lie: isom={row['bf16_qk_fp32_lie']['isometry_q_norm_drift']:.2e}, "
            f"vs_FP64={row['bf16_qk_fp32_lie']['max_abs_err_vs_fp64']:.2e}",
            flush=True,
        )
    return drift_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile & Benchmark Spin4KVCache, Concurrency, Capacity & 8K Drift")
    parser.add_argument("--config", type=str, default=str(ROOT / "benchmarks" / "configs" / "systems_eval_v060.json"))
    parser.add_argument("--output", type=str, default=str(ROOT / "benchmarks" / "results" / "v060_kvcache_profile_and_8k_drift.json"))
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    full_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = full_cfg["kv_cache_and_inference_eval"]
    t0 = time.perf_counter()

    payload = {
        "benchmark": "v0.6.0 Profiling, Preallocated/Paged Spin4KVCache, Concurrency, Capacity & 8K Numerical Drift",
        "schema_version": full_cfg["schema_version"],
        "config_path": str(Path(args.config).relative_to(ROOT)).replace("\\", "/"),
        "config": cfg,
        "environment": collect_environment_disclosure(ROOT),
        "device": str(device),
        "architectural_notes": {
            "transport_state_vs_kv_cache": "Cumulative frame state (U_L, U_R) is constant-size O(B*L*H_spin4_kv*N_b*8) FP32 bytes, independent of T; complete KV cache remains O(B*L*H_kv*T*D_h) linearly growing with sequence length T.",
            "scan_vs_attention_complexity": "Spin(4) prefix scan is O(T) work / O(log T) parallel depth; full causal SDPA remains O(T^2 * D_h).",
            "quantization_policy": "Linear Q/K/V/O/FFN weights support FP16/BF16/INT8/INT4; Lie-algebra generators and cumulative quaternion frames must accumulate in FP32 to bound long-context unit-norm drift.",
        },
        "profiling": profile_curvature_and_kvcache(cfg, device),
        "serving_and_capacity": bench_concurrency_and_context_scaling(cfg, device),
        "long_context_numerical_drift": bench_long_context_numerical_drift(cfg, device),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved v0.6.0 KV-Cache Profile & 8K Drift results to {out_path} ({payload['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
