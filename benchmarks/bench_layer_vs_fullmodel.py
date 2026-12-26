#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Milestone 6B: Strict Separation of Path A Wrapper Overhead vs Path B Isolated Transport,
Isolated Attention Layer, and Complete 124M-Parameter Model Performance + Memory Breakdown.

Publishes:
  - Path B (Trainable Attention Architecture):
      1. Isolated transport-only kernel timings (RoPE vs Spin(4) vs Hybrid Spin(4)+RoPE)
      2. Isolated single attention-layer fwd+bwd timings & memory
      3. Complete 12-layer 124M-parameter Transformer fwd+bwd+AdamW step timings, tok/s,
         explicit slowdown ratios vs RoPE, peak process-tree RSS (loading / training),
         component memory breakdown (weights, gradients, optimizer states, transport buffers,
         activations), CUDA allocated/reserved MiB (if GPU), deployment cost, and exact
         dispatch backend (`triton_*` vs `pytorch_*_fallback`).
  - Path A (Zero-Retraining Wrappers — Strictly Separate!):
      1. Clifford Cl(N,0) reorganizer per-sentence median/p95 latency & RSS delta
      2. Orthogonal Band-Pass & Taha-Gauss + Causal LOO Topic Gate incremental per-token
         overhead (ms/tok and % added on top of real pretrained GPT-2 124M / DistilGPT-2 82M
         decode step) + subspace memory footprint in MiB.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    CliffordSentenceReorganizer,
    OrthogonalSubspaceFilter,
    Spin4FrameTransportAttention,
    Spin4TransformerBlock,
    TahaGaussLeastCurvatureFilter,
    apply_rope_so2,
    build_alibi_bias,
    fused_spin4_transport_qk,
    get_last_dispatch_backend,
)
from gpu_scaling_124m import GPTScaleLM, StandardPositionalBlock
from sys_metrics import (
    MIB,
    PhaseResourceMonitor,
    collect_environment_disclosure,
    deployment_cost_metrics,
    estimate_spin4_training_transport_buffer_mib,
    latency_summary_ms,
    model_component_memory_mib,
    sample_process_tree_rss_mib,
    snapshot_cuda_memory_mib,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def bench_pathB_isolated_vs_full(cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    print("\n=== [Path B] Isolated Transport vs Isolated Attention Layer vs Complete 124M Model ===", flush=True)
    B = int(cfg["batch_size"])
    T = int(cfg["seq_len"])
    D = int(cfg["d_model"])
    H = int(cfg["n_heads"])
    L = int(cfg["n_layers"])
    d_ff = int(cfg["d_ff"])
    r = int(cfg["bivector_rank"])
    Dh = D // H
    NB = Dh // 4
    n_warm = int(cfg["warmup_trials"])
    n_rep = int(cfg["timed_trials"])
    V = 50257

    # ------------------------------------------------------------------
    # 1. Isolated Transport Kernel (fwd+bwd)
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    q_iso = torch.randn(B, H, T, Dh, device=device)
    k_iso = torch.randn(B, H, T, Dh, device=device)
    gen_full = torch.randn(B, H, NB, T, 6, device=device) * 0.2
    gen_hyb = torch.randn(B, H // 2, NB, T, 6, device=device) * 0.2

    def _time_trials(fn) -> Dict[str, Any]:
        for _ in range(n_warm):
            fn()
        _sync(device)
        samples = []
        for _ in range(n_rep):
            _sync(device)
            t0 = time.perf_counter()
            fn()
            _sync(device)
            samples.append((time.perf_counter() - t0) * 1000.0)
        return latency_summary_ms(samples)

    def _iso_rope():
        q = q_iso.detach().requires_grad_(True)
        k = k_iso.detach().requires_grad_(True)
        qr, kr = apply_rope_so2(q, k)
        (qr.pow(2).sum() + kr.pow(2).sum()).backward()

    def _iso_spin4():
        g = gen_full.detach().requires_grad_(True)
        q4 = q_iso.reshape(B, H, T, NB, 4).permute(0, 1, 3, 2, 4).detach().requires_grad_(True)
        k4 = k_iso.reshape(B, H, T, NB, 4).permute(0, 1, 3, 2, 4).detach().requires_grad_(True)
        qr, kr, _, _ = fused_spin4_transport_qk(g, q4, k4)
        (qr.pow(2).sum() + kr.pow(2).sum()).backward()

    def _iso_hybrid():
        hs = H // 2
        g = gen_hyb.detach().requires_grad_(True)
        q4 = q_iso[:, :hs].reshape(B, hs, T, NB, 4).permute(0, 1, 3, 2, 4).detach().requires_grad_(True)
        k4 = k_iso[:, :hs].reshape(B, hs, T, NB, 4).permute(0, 1, 3, 2, 4).detach().requires_grad_(True)
        qr_s, kr_s, _, _ = fused_spin4_transport_qk(g, q4, k4)
        qr_r, kr_r = apply_rope_so2(q_iso[:, hs:].detach().requires_grad_(True), k_iso[:, hs:].detach().requires_grad_(True))
        (qr_s.pow(2).sum() + kr_s.pow(2).sum() + qr_r.pow(2).sum() + kr_r.pow(2).sum()).backward()

    iso_rope_ms = _time_trials(_iso_rope)
    iso_spin4_ms = _time_trials(_iso_spin4)
    iso_spin4_backend = get_last_dispatch_backend()
    iso_hyb_ms = _time_trials(_iso_hybrid)

    isolated_transport = {
        "shape": {"B": B, "H": H, "T": T, "head_dim": Dh},
        "rope_so2": {"latency": iso_rope_ms, "slowdown_vs_rope_x": 1.0, "backend": "pytorch_rope_so2"},
        "spin4_full": {
            "latency": iso_spin4_ms,
            "slowdown_vs_rope_x": round(iso_spin4_ms["median_ms"] / max(iso_rope_ms["median_ms"], 1e-6), 2),
            "backend": iso_spin4_backend,
        },
        "hybrid_spin4_rope": {
            "latency": iso_hyb_ms,
            "slowdown_vs_rope_x": round(iso_hyb_ms["median_ms"] / max(iso_rope_ms["median_ms"], 1e-6), 2),
            "backend": iso_spin4_backend,
        },
    }
    print(
        f"  Isolated Transport (B={B},T={T},H={H},Dh={Dh}): RoPE={iso_rope_ms['median_ms']:.2f}ms | "
        f"Spin4={iso_spin4_ms['median_ms']:.2f}ms ({isolated_transport['spin4_full']['slowdown_vs_rope_x']:.2f}x slower) | "
        f"Hybrid={iso_hyb_ms['median_ms']:.2f}ms ({isolated_transport['hybrid_spin4_rope']['slowdown_vs_rope_x']:.2f}x slower) | "
        f"backend={iso_spin4_backend['forward']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Isolated Single Transformer Block (Attention + FFN, fwd+bwd)
    # ------------------------------------------------------------------
    x_blk = torch.randn(B, T, D, device=device)
    layer_out: Dict[str, Any] = {}
    for v in cfg["variants"]:
        torch.manual_seed(42)
        if v == "rope_tx":
            blk = StandardPositionalBlock(D, H, d_ff, mode="rope", causal=True).to(device)
        elif v == "alibi_tx":
            blk = StandardPositionalBlock(D, H, d_ff, mode="alibi", causal=True).to(device)
        elif v == "abelian_so2_tx":
            blk = Spin4TransformerBlock(D, H, d_ff, causal=True, bivector_rank=r, abelian_only=True).to(device)
        elif v in ("spin4_tx", "spin4_taha_curv"):
            blk = Spin4TransformerBlock(D, H, d_ff, causal=True, bivector_rank=r, abelian_only=False).to(device)
        elif v == "hybrid_spin4_rope":
            blk = Spin4TransformerBlock(D, H, d_ff, causal=True, bivector_rank=r, abelian_only=False, n_spin4_heads=H // 2).to(device)
        else:
            raise ValueError(v)

        def _blk_step():
            blk.zero_grad(set_to_none=True)
            if v == "spin4_taha_curv":
                y, c = blk(x_blk, return_curvature=True)
                (y.pow(2).mean() + 0.01 * c).backward()
            else:
                y = blk(x_blk)
                y.pow(2).mean().backward()

        ms_l = _time_trials(_blk_step)
        layer_out[v] = {
            "params": sum(p.numel() for p in blk.parameters()),
            "latency": ms_l,
            "backend": get_last_dispatch_backend() if isinstance(blk, Spin4TransformerBlock) else {"forward": f"pytorch_{v}", "backward": f"pytorch_{v}"},
        }
        del blk
        gc.collect()

    rope_l_ms = layer_out["rope_tx"]["latency"]["median_ms"]
    for v in cfg["variants"]:
        layer_out[v]["slowdown_vs_rope_x"] = round(layer_out[v]["latency"]["median_ms"] / max(rope_l_ms, 1e-6), 3)
        print(
            f"  Single 124M-Width Layer [{v:<17}] p50={layer_out[v]['latency']['median_ms']:6.2f}ms "
            f"p95={layer_out[v]['latency']['p95_ms']:6.2f}ms ({layer_out[v]['slowdown_vs_rope_x']:.2f}x RoPE)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Complete 12-Layer 124M-Parameter Model (Load + Fwd+Bwd+AdamW)
    # ------------------------------------------------------------------
    x_ids = torch.randint(0, V, (B, T), device=device)
    y_ids = torch.randint(0, V, (B, T), device=device)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    full_out: Dict[str, Any] = {}
    for v in cfg["variants"]:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        torch.manual_seed(42)

        with PhaseResourceMonitor(f"load_124m_{v}") as mon_load:
            mdl = GPTScaleLM(vocab_size=V, d_model=D, n_heads=H, n_layers=L, d_ff=d_ff, variant=v, bivector_rank=r).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=3e-4, weight_decay=0.1)
            scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

        def _full_step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if v in ("spin4_taha_curv",):
                    logits, curv = mdl(x_ids, return_curvature=True)
                    loss = F.cross_entropy(logits.reshape(-1, V), y_ids.reshape(-1)) + 0.01 * curv
                else:
                    logits = mdl(x_ids)
                    loss = F.cross_entropy(logits.reshape(-1, V), y_ids.reshape(-1))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        # Warmup (populates AdamW m/v states cleanly before timed trials!)
        for _ in range(max(1, n_warm)):
            _full_step()
        _sync(device)

        samples = []
        with PhaseResourceMonitor(f"train_124m_{v}") as mon_tr:
            for _ in range(n_rep):
                _sync(device)
                t0 = time.perf_counter()
                _full_step()
                _sync(device)
                samples.append((time.perf_counter() - t0) * 1000.0)

        lat = latency_summary_ms(samples)
        tps = (B * T) / max(lat["median_ms"] / 1000.0, 1e-9)
        if v in ("abelian_so2_tx", "spin4_tx", "spin4_taha_curv"):
            hs_cnt = H
        elif v == "hybrid_spin4_rope":
            hs_cnt = H // 2
        else:
            hs_cnt = 0
        tb_mib = estimate_spin4_training_transport_buffer_mib(B, T, L, hs_cnt, Dh) if hs_cnt > 0 else 0.0
        cuda_snap = mon_tr.summary().get("cuda_memory_mib") or {}
        comp_mem = model_component_memory_mib(
            mdl,
            opt,
            transport_buffer_bytes=int(tb_mib * MIB),
            peak_total_allocated_mib=cuda_snap.get("max_allocated_mib"),
        )
        full_out[v] = {
            "params": sum(p.numel() for p in mdl.parameters()),
            "step_latency_ms": lat,
            "train_tok_per_s": round(tps, 1),
            "backend": get_last_dispatch_backend() if hs_cnt > 0 else {"forward": f"pytorch_{v}", "backward": f"pytorch_{v}"},
            "loading_resources": mon_load.summary(),
            "training_resources": mon_tr.summary(),
            "memory_component_breakdown_mib": comp_mem,
            "deployment_cost": deployment_cost_metrics(tps),
        }
        del mdl, opt, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rope_tps = full_out["rope_tx"]["train_tok_per_s"]
    for v in cfg["variants"]:
        sd = round(rope_tps / max(full_out[v]["train_tok_per_s"], 1e-6), 3)
        tp_pct = round(100.0 * (full_out[v]["train_tok_per_s"] - rope_tps) / max(rope_tps, 1e-6), 2)
        full_out[v]["slowdown_vs_rope_x"] = sd
        full_out[v]["throughput_delta_vs_rope_pct"] = tp_pct
        rss = full_out[v]["training_resources"]["phase_peak_tree_rss_mib"]
        cm = full_out[v]["memory_component_breakdown_mib"]
        print(
            f"  Full 124M [{v:<17}] step p50={full_out[v]['step_latency_ms']['median_ms']:7.1f}ms | "
            f"{full_out[v]['train_tok_per_s']:7.1f} tok/s ({sd:.2f}x slower, {tp_pct:+.1f}%) | "
            f"RSS={rss:6.1f} MiB | W={cm['weights_and_buffers_mib']:.0f} G={cm['gradients_mib']:.0f} "
            f"Opt={cm['optimizer_states_mib']:.0f} TransBuf={cm['transport_buffers_and_state_mib']:.1f} MiB",
            flush=True,
        )

    return {
        "isolated_transport": isolated_transport,
        "isolated_single_layer": layer_out,
        "complete_124m_model": full_out,
    }


def bench_pathA_wrapper_incremental_overhead() -> Dict[str, Any]:
    print("\n=== [Path A] Zero-Retraining Wrapper Incremental Overhead (Strictly Separate from Path B) ===", flush=True)
    # 1. Clifford Cl(N,0) Reorganizer latency & RSS
    reorg = CliffordSentenceReorganizer()
    test_sents = [
        "John drinks water the".split(),
        "The sends pump water tank to the".split(),
        "Maryam morning wakes up in the".split(),
        "John water the not does drinks".split(),
        "no dog cat chased".split(),
        "The pump sends water to the tank".split(),
    ]
    us_samples = []
    with PhaseResourceMonitor("pathA_reorganizer") as mon_reorg:
        for _ in range(100):
            for s in test_sents:
                t0 = time.perf_counter()
                reorg.reorganize(s)
                us_samples.append((time.perf_counter() - t0) * 1e6)
    reorg_lat = latency_summary_ms([u / 1000.0 for u in us_samples])
    print(
        f"  Path A1 Clifford Cl(N,0) Reorganizer: median={reorg_lat['median_ms']*1000:.1f} us, "
        f"p95={reorg_lat['p95_ms']*1000:.1f} us | RSS={mon_reorg.summary()['phase_peak_tree_rss_mib']:.1f} MiB",
        flush=True,
    )

    # 2. Orthogonal Band-Pass & Taha-Gauss + LOO Topic Gate incremental latency on top of real pretrained ONNX GPT-2 124M
    from run_public_qa_pathA_benchmark import _ONNXCausalLM

    llm_out: Dict[str, Any] = {}
    syn_prompts = [
        "In general, the result of", "Because of this, they went", "When she arrived at",
        "It was clear that the", "After a few minutes, he", "Although it seemed like",
    ]
    top_prompts = [
        "The heat exchanger transfers thermal energy through conduction and",
        "In a vapor compression cycle, the refrigerant enters the evaporator at low",
        "According to the second law of thermodynamics, entropy in an adiabatic",
        "Convective heat transfer coefficient increases with Reynolds number and",
        "The compressor raises the refrigerant vapor pressure and saturation",
        "Thermal conductivity of copper is higher than the insulation",
    ]
    not_prompts = [
        "The basketball team scored a decisive three-pointer in the final",
        "The movie director won an academy award for best",
        "In the soccer championship, the goalkeeper blocked the penalty",
        "The rock band released a new album featuring acoustic",
    ]

    for repo_id in ["Xenova/gpt2", "Xenova/distilgpt2"]:
        with PhaseResourceMonitor(f"pathA_load_{repo_id.split('/')[-1]}") as mon_load:
            llm = _ONNXCausalLM(repo_id)
        with PhaseResourceMonitor(f"pathA_fit_{repo_id.split('/')[-1]}") as mon_fit:
            syn_z = [llm.logits_last(p) for p in syn_prompts]
            top_z = [llm.logits_last(p) for p in top_prompts]
            not_z = [llm.logits_last(p) for p in not_prompts]
            filt = OrthogonalSubspaceFilter.fit_from_logit_profiles(
                syn_z, top_z, not_z, syntax_rank=4, topic_rank=6, lam_pass=4.5, lam_notch=3.0, closed_loop=True, enable_topic_gate=True
            )
            taha = TahaGaussLeastCurvatureFilter.from_base_filter(filt, lam_pass_max=4.5, lam_notch_max=3.0, gamma=0.008, enable_topic_gate=True)

        subspace_bytes = (
            filt.U_syn.nbytes + filt.U_top.nbytes + filt.U_not.nbytes
            + filt.topic_pass_gain.nbytes + filt.notch_stop_gain.nbytes
        )
        probe_text = "The condenser rejects heat to the ambient air while the refrigerant condenses from vapor to liquid."
        probe_ids = llm.tokenizer.encode(probe_text).ids

        base_ms, euc_ms, taha_ms = [], [], []
        for _ in range(15):
            t0 = time.perf_counter()
            z = llm._run(np.array([probe_ids], dtype=np.int64))[0, -1, :].astype(np.float64)
            base_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            _ = filt.filter_logits(z, recent_token_ids=probe_ids)
            euc_ms.append((time.perf_counter() - t1) * 1000.0)

            t2 = time.perf_counter()
            _ = taha.filter_logits(z, recent_token_ids=probe_ids)
            taha_ms.append((time.perf_counter() - t2) * 1000.0)

        b_sum = latency_summary_ms(base_ms)
        e_sum = latency_summary_ms(euc_ms)
        t_sum = latency_summary_ms(taha_ms)
        llm_out[repo_id] = {
            "vocab_size": int(filt.U_syn.shape[0]),
            "subspace_ram_mib": round(subspace_bytes / MIB, 3),
            "base_decode_step_ms": b_sum,
            "euclidean_closed_loop_incremental_ms": e_sum,
            "euclidean_overhead_pct_of_base_step": round(100.0 * e_sum["median_ms"] / max(b_sum["median_ms"], 1e-6), 2),
            "taha_gauss_incremental_ms": t_sum,
            "taha_gauss_overhead_pct_of_base_step": round(100.0 * t_sum["median_ms"] / max(b_sum["median_ms"], 1e-6), 2),
            "loading_resources": mon_load.summary(),
            "fitting_resources": mon_fit.summary(),
        }
        print(
            f"  Path A2 [{repo_id:<17} | V={filt.U_syn.shape[0]:,}] base step p50={b_sum['median_ms']:5.2f}ms | "
            f"+EucFilter={e_sum['median_ms']:4.2f}ms (+{llm_out[repo_id]['euclidean_overhead_pct_of_base_step']:.1f}%) | "
            f"+TahaGauss={t_sum['median_ms']:4.2f}ms (+{llm_out[repo_id]['taha_gauss_overhead_pct_of_base_step']:.1f}%) | "
            f"SubspaceRAM={llm_out[repo_id]['subspace_ram_mib']:.2f} MiB",
            flush=True,
        )

    return {
        "pathA1_clifford_reorganizer": {
            "latency_ms": reorg_lat,
            "median_us": round(reorg_lat["median_ms"] * 1000.0, 2),
            "p95_us": round(reorg_lat["p95_ms"] * 1000.0, 2),
            "resources": mon_reorg.summary(),
        },
        "pathA2_subspace_filters_incremental": llm_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Path B Isolated vs Complete 124M Model & Path A Wrapper Overhead")
    parser.add_argument("--config", type=str, default=str(ROOT / "benchmarks" / "configs" / "systems_eval_v060.json"))
    parser.add_argument("--output", type=str, default=str(ROOT / "benchmarks" / "results" / "v060_layer_vs_fullmodel_and_wrappers.json"))
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    full_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = full_cfg["layer_vs_fullmodel_eval"]
    t0 = time.perf_counter()

    payload = {
        "benchmark": "v0.6.0 Separated Path A Wrapper Overhead vs Path B Isolated Transport, Single Layer, and Complete 124M Model",
        "schema_version": full_cfg["schema_version"],
        "config_path": str(Path(args.config).relative_to(ROOT)).replace("\\", "/"),
        "config": cfg,
        "environment": collect_environment_disclosure(ROOT),
        "device": str(device),
        "pathA_wrappers_incremental_overhead": bench_pathA_wrapper_incremental_overhead(),
        "pathB_attention_isolated_vs_complete_124m": bench_pathB_isolated_vs_full(cfg, device),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Layer vs Full-Model & Wrapper Overhead results to {out_path} ({payload['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
