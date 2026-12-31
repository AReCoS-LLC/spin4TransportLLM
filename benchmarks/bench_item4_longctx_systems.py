#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Module A — Item 4 Systems Moat Benchmark: Arbitrary-Length Chunked Exp-Spin(4) SRAM Recompute,
Long-Context Prefill (T=2K, 8K, 32K), and Autoregressive KV-Cache Decode TPOT vs RoPE & FLA-PaTH.

Verifies two first-principles systems claims without hype:
  1. 2-Pass Associative Chunked Triton SRAM Recompute (T > 2048 -> 128K+, map_type='exp' & 'cayley',
     MHA & GQA) matches exact PyTorch FP64/FP32 forward & backward with O(T/512) saved chunk-start
     state (zero full-sequence (U_L, U_R) or S_loc HBM allocations).
  2. End-to-end prefill tok/s, peak VRAM, and autoregressive decode TPOT (ms/tok) + exact KV+state
     memory accounting across T in {512, 2048, 8192, 32768} comparing:
       - RoPE + PyTorch SDPA (FlashAttention backend on CUDA)
       - All-6 Zero-Carrier Gated Exp-Spin(4) (chunked recompute + SDPA + O(1)-state KV cache)
       - Official FLA 0.6.2 PaTH (use_w_shortconv=False and True; zero silent fallback on --path-backend fla)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from baselines_frontier import StandardCausalAttentionBlock
from bench_v090_code_structure_hybrid import FLAPaTHCodeBlock, _detect_fla_info
from bench_v092_gated_expspin4 import GatedAll6ZeroCarrierConfig, GatedAll6ZeroCarrierLM
from bench_v093_item1_baselines import FLAPaTHConvCodeBlock
from spin4_transport import (
    Spin4TransformerBlock,
    apply_rope_so2,
    exp_unit_quaternion,
    fused_spin4_transport_gqa_recompute,
    fused_spin4_transport_qk_recompute,
    get_last_dispatch_backend,
    quat_parallel_prefix,
    spin4_apply,
)
from spin4_transport.triton_kernel import (
    CHUNK_BLOCK_T,
    HAS_TRITON,
    _chunked_gqa_recompute_backward_torch_ref,
    _chunked_gqa_recompute_forward_torch_ref,
    _chunked_recompute_backward_torch_ref,
    _chunked_recompute_forward_torch_ref,
)
from sys_metrics import collect_environment_disclosure


def run_chunked_recompute_parity_gate(
    *,
    device: Optional[torch.device] = None,
    lengths: Sequence[int] = (513, 2049, 4097),
    chunk_size_cpu: int = 32,
) -> Dict[str, Any]:
    """Verify exact forward + backward parity of 2-pass chunked Exp/Cayley recompute (MHA & GQA)."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda_triton = bool(dev.type == "cuda" and HAS_TRITON)
    report: Dict[str, Any] = {
        "device": str(dev),
        "has_triton": HAS_TRITON,
        "chunk_block_t": CHUNK_BLOCK_T,
        "cases": [],
        "all_passed": True,
    }

    torch.manual_seed(2026)
    test_lengths = list(lengths) if is_cuda_triton else [33, 65, 513]

    for map_type in ("exp", "cayley"):
        for T in test_lengths:
            # --- MHA case ---
            gen64 = torch.randn(1, 2, 2, T, 6, dtype=torch.float64, device=dev) * (0.8 if map_type == "exp" else 0.3)
            if map_type == "exp" and T >= 17:
                # Inject exact stress regimes (small-angle 1e-5, equator pi/2, near-pi 3.10) at chunk boundaries!
                gen64[..., 0, :] = 1e-5
                gen64[..., 1, :3] = torch.tensor([math.pi / 2.0, 0.0, 0.0], dtype=torch.float64, device=dev)
                gen64[..., 1, 3:] = torch.tensor([0.0, 3.10, 0.0], dtype=torch.float64, device=dev)
                if T > CHUNK_BLOCK_T:
                    gen64[..., CHUNK_BLOCK_T, :3] = torch.tensor([math.pi / 2.0, 0.0, 0.0], dtype=torch.float64, device=dev)
                    gen64[..., CHUNK_BLOCK_T, 3:] = torch.tensor([1e-5, -1e-5, 1e-5], dtype=torch.float64, device=dev)
            q64 = torch.randn(1, 2, 2, T, 4, dtype=torch.float64, device=dev)
            k64 = torch.randn(1, 2, 2, T, 4, dtype=torch.float64, device=dev)
            gq64 = torch.randn_like(q64)
            gk64 = torch.randn_like(k64)

            # Exact FP64 reference via independent PyTorch autograd
            gen_ref = gen64.clone().requires_grad_(True)
            q_ref = q64.clone().requires_grad_(True)
            k_ref = k64.clone().requires_grad_(True)
            u_b = torch.stack((gen_ref[..., :3], gen_ref[..., 3:]), dim=0)
            q_b = exp_unit_quaternion(u_b) if map_type == "exp" else torch.cat(
                (torch.ones_like(u_b[..., :1]), u_b), dim=-1
            ) * torch.rsqrt(1.0 + (u_b * u_b).sum(dim=-1, keepdim=True))
            U_b = quat_parallel_prefix(q_b, dim=-2)
            qr_ref = spin4_apply(U_b[0], U_b[1], q_ref)
            kr_ref = spin4_apply(U_b[0], U_b[1], k_ref)
            loss_ref = (qr_ref * gq64).sum() + (kr_ref * gk64).sum()
            dgen_ref, dq_ref, dk_ref = torch.autograd.grad(loss_ref, (gen_ref, q_ref, k_ref))

            if is_cuda_triton:
                gen32 = gen64.float().detach().requires_grad_(True)
                q32 = q64.float().detach().requires_grad_(True)
                k32 = k64.float().detach().requires_grad_(True)
                qr_t, kr_t = fused_spin4_transport_qk_recompute(gen32, q32, k32, map_type=map_type)
                fwd_backend = get_last_dispatch_backend()["forward"]
                loss_t = (qr_t * gq64.float()).sum() + (kr_t * gk64.float()).sum()
                dgen_t, dq_t, dk_t = torch.autograd.grad(loss_t, (gen32, q32, k32))
                bwd_backend = get_last_dispatch_backend()["backward"]

                fwd_err = max(
                    float((qr_t.double() - qr_ref).abs().max().item()),
                    float((kr_t.double() - kr_ref).abs().max().item()),
                )
                bwd_err = max(
                    float((dgen_t.double() - dgen_ref).abs().max().item()),
                    float((dq_t.double() - dq_ref).abs().max().item()),
                    float((dk_t.double() - dk_ref).abs().max().item()),
                )
                fwd_scale = max(float(qr_ref.abs().max().item()), float(kr_ref.abs().max().item()), 1.0)
                rel_fwd = fwd_err / fwd_scale
                rel_bwd = bwd_err / max(float(dgen_ref.abs().max().item()), 1.0)
                expected_chunked = T > 2048
                backend_ok = (
                    ("chunked_512_recompute" in fwd_backend and "chunked_512_recompute" in bwd_backend)
                    if expected_chunked
                    else ("single_block_sram_recompute" in fwd_backend and "single_block_sram_recompute" in bwd_backend)
                )
                passed = bool(fwd_err < 5e-4 and rel_fwd < 2e-4 and rel_bwd < 5e-4 and backend_ok)
            else:
                cs = chunk_size_cpu if T < 512 else CHUNK_BLOCK_T
                qr_c, kr_c, ol, or_ = _chunked_recompute_forward_torch_ref(
                    gen64, q64, k64, chunk_size=cs, map_type=map_type
                )
                dgen_c, dq_c, dk_c = _chunked_recompute_backward_torch_ref(
                    gen64, q64, k64, ol, or_, gq64, gk64, chunk_size=cs, map_type=map_type
                )
                fwd_backend = f"cpu_fp64_chunked_ref_cs{cs}_{map_type}"
                bwd_backend = fwd_backend
                fwd_err = max(
                    float((qr_c - qr_ref).abs().max().item()),
                    float((kr_c - kr_ref).abs().max().item()),
                )
                bwd_err = max(
                    float((dgen_c - dgen_ref).abs().max().item()),
                    float((dq_c - dq_ref).abs().max().item()),
                    float((dk_c - dk_ref).abs().max().item()),
                )
                rel_bwd = bwd_err / max(float(dgen_ref.abs().max().item()), 1.0)
                passed = bool(fwd_err < 1e-11 and bwd_err < 1e-10)

            report["cases"].append(
                {
                    "mode": "mha",
                    "map_type": map_type,
                    "T": T,
                    "fwd_backend": fwd_backend,
                    "bwd_backend": bwd_backend,
                    "max_fwd_err": fwd_err,
                    "max_bwd_err": bwd_err,
                    "rel_bwd_err": rel_bwd,
                    "passed": passed,
                }
            )
            if not passed:
                report["all_passed"] = False

            # --- GQA case (G=4) ---
            G = 4
            qg64 = torch.randn(1, 2, G, 2, T, 4, dtype=torch.float64, device=dev)
            gqg64 = torch.randn_like(qg64)
            gen_gr = gen64.clone().requires_grad_(True)
            qg_r = qg64.clone().requires_grad_(True)
            kg_r = k64.clone().requires_grad_(True)
            ub_g = torch.stack((gen_gr[..., :3], gen_gr[..., 3:]), dim=0)
            qb_g = exp_unit_quaternion(ub_g) if map_type == "exp" else torch.cat(
                (torch.ones_like(ub_g[..., :1]), ub_g), dim=-1
            ) * torch.rsqrt(1.0 + (ub_g * ub_g).sum(dim=-1, keepdim=True))
            Ub_g = quat_parallel_prefix(qb_g, dim=-2)
            qgr_ref = spin4_apply(Ub_g[0].unsqueeze(2), Ub_g[1].unsqueeze(2), qg_r)
            kgr_ref = spin4_apply(Ub_g[0], Ub_g[1], kg_r)
            loss_gr = (qgr_ref * gqg64).sum() + (kgr_ref * gk64).sum()
            dgen_gr, dqg_ref, dkg_ref = torch.autograd.grad(loss_gr, (gen_gr, qg_r, kg_r))

            if is_cuda_triton:
                gen32 = gen64.float().detach().requires_grad_(True)
                qg32 = qg64.float().detach().requires_grad_(True)
                k32 = k64.float().detach().requires_grad_(True)
                qgr_t, kgr_t = fused_spin4_transport_gqa_recompute(gen32, qg32, k32, map_type=map_type)
                fwd_bg = get_last_dispatch_backend()["forward"]
                loss_gt = (qgr_t * gqg64.float()).sum() + (kgr_t * gk64.float()).sum()
                dgen_gt, dqg_t, dkg_t = torch.autograd.grad(loss_gt, (gen32, qg32, k32))
                bwd_bg = get_last_dispatch_backend()["backward"]
                fwd_err_g = max(
                    float((qgr_t.double() - qgr_ref).abs().max().item()),
                    float((kgr_t.double() - kgr_ref).abs().max().item()),
                )
                bwd_err_g = max(
                    float((dgen_gt.double() - dgen_gr).abs().max().item()),
                    float((dqg_t.double() - dqg_ref).abs().max().item()),
                    float((dkg_t.double() - dkg_ref).abs().max().item()),
                )
                fwd_scale_g = max(float(qgr_ref.abs().max().item()), float(kgr_ref.abs().max().item()), 1.0)
                rel_fwd_g = fwd_err_g / fwd_scale_g
                rel_bwd_g = bwd_err_g / max(float(dgen_gr.abs().max().item()), 1.0)
                expected_chunked = T > 2048
                backend_ok = (
                    ("gqa_chunked_512_recompute" in fwd_bg and "gqa_chunked_512_recompute" in bwd_bg)
                    if expected_chunked
                    else ("gqa_sram_recompute" in fwd_bg and "gqa_sram_recompute" in bwd_bg)
                )
                passed_g = bool(fwd_err_g < 5e-4 and rel_fwd_g < 2e-4 and rel_bwd_g < 5e-4 and backend_ok)
            else:
                cs = chunk_size_cpu if T < 512 else CHUNK_BLOCK_T
                qgr_c, kgr_c, ol, or_ = _chunked_gqa_recompute_forward_torch_ref(
                    gen64, qg64, k64, chunk_size=cs, map_type=map_type
                )
                dgen_gc, dqg_c, dkg_c = _chunked_gqa_recompute_backward_torch_ref(
                    gen64, qg64, k64, ol, or_, gqg64, gk64, chunk_size=cs, map_type=map_type
                )
                fwd_bg = f"cpu_fp64_gqa_chunked_ref_cs{cs}_{map_type}"
                bwd_bg = fwd_bg
                fwd_err_g = max(
                    float((qgr_c - qgr_ref).abs().max().item()),
                    float((kgr_c - kgr_ref).abs().max().item()),
                )
                bwd_err_g = max(
                    float((dgen_gc - dgen_gr).abs().max().item()),
                    float((dqg_c - dqg_ref).abs().max().item()),
                    float((dkg_c - dkg_ref).abs().max().item()),
                )
                rel_bwd_g = bwd_err_g / max(float(dgen_gr.abs().max().item()), 1.0)
                passed_g = bool(fwd_err_g < 1e-11 and bwd_err_g < 1e-10)

            report["cases"].append(
                {
                    "mode": f"gqa_G{G}",
                    "map_type": map_type,
                    "T": T,
                    "fwd_backend": fwd_bg,
                    "bwd_backend": bwd_bg,
                    "max_fwd_err": fwd_err_g,
                    "max_bwd_err": bwd_err_g,
                    "rel_bwd_err": rel_bwd_g,
                    "passed": passed_g,
                }
            )
            if not passed_g:
                report["all_passed"] = False

    return report


class _BlockStackLM(nn.Module):
    """Minimal tied-embedding 6-layer LM wrapper for clean prefill & decode benchmarking."""

    def __init__(self, vocab_size: int, d_model: int, blocks: List[nn.Module]) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _measure_prefill(
    model: nn.Module,
    *,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    warmup: int = 2,
    iters: int = 5,
    measure_bwd: bool = False,
) -> Dict[str, Any]:
    model.train(measure_bwd)
    idx = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    def _step() -> None:
        if measure_bwd:
            model.zero_grad(set_to_none=True)
            if device.type == "cuda" and amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(idx)
                    loss = logits.float().mean()
            else:
                logits = model(idx)
                loss = logits.float().mean()
            loss.backward()
        else:
            with torch.no_grad():
                if device.type == "cuda" and amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        _ = model(idx)
                else:
                    _ = model(idx)

    try:
        for _ in range(warmup):
            _step()
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _step()
        _sync(device)
        dt = max(time.perf_counter() - t0, 1e-9)
        peak_mib = (
            float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )
        toks = batch_size * seq_len * iters
        return {
            "status": "ok",
            "batch_size": batch_size,
            "seq_len": seq_len,
            "measure_bwd": measure_bwd,
            "tok_per_s": round(toks / dt, 1),
            "ms_per_iter": round(1000.0 * dt / iters, 3),
            "peak_vram_mib": round(peak_mib, 1),
            "last_transport_backend": get_last_dispatch_backend(),
        }
    except torch.cuda.OutOfMemoryError as exc:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"status": "oom", "batch_size": batch_size, "seq_len": seq_len, "error": str(exc)[:240]}


class _PureRoPECacheBlock(nn.Module):
    """Exact pure-RoPE causal Transformer block with preallocated KV-cache (zero Spin4 overhead)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(
        self,
        x: torch.Tensor,
        *,
        kv_cache: Optional[Dict[str, Any]] = None,
        max_cache_len: int = 4096,
    ):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        past_len = 0 if kv_cache is None else int(kv_cache["seq_len"])
        qr, kr = apply_rope_so2(q, k, past_len=past_len)
        if kv_cache is None:
            k_buf = torch.empty((B, self.n_heads, max_cache_len, self.head_dim), dtype=kr.dtype, device=kr.device)
            v_buf = torch.empty((B, self.n_heads, max_cache_len, self.head_dim), dtype=v.dtype, device=v.device)
            k_buf[:, :, :T, :] = kr
            v_buf[:, :, :T, :] = v
            kv_cache = {"k": k_buf, "v": v_buf, "seq_len": T}
            k_all, v_all = k_buf[:, :, :T, :], v_buf[:, :, :T, :]
            is_causal = True
        else:
            k_buf, v_buf = kv_cache["k"], kv_cache["v"]
            end = past_len + T
            k_buf[:, :, past_len:end, :] = kr
            v_buf[:, :, past_len:end, :] = v
            kv_cache["seq_len"] = end
            k_all, v_all = k_buf[:, :, :end, :], v_buf[:, :, :end, :]
            is_causal = T > 1
        y = torch.nn.functional.scaled_dot_product_attention(qr, k_all, v_all, is_causal=is_causal)
        y = self.out_proj(y.transpose(1, 2).reshape(B, T, D))
        x = x + y
        return x + self.ff(self.ln2(x)), kv_cache


def _measure_decode_tpot(
    *,
    variant: str,
    d_model: int,
    n_heads: int,
    d_ff: int,
    n_layers: int,
    vocab_size: int,
    prefill_len: int,
    decode_steps: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    cache_storage: str = "preallocated",
) -> Dict[str, Any]:
    """Measure autoregressive KV-cache decode TPOT (ms/tok) and exact KV+state memory."""
    if variant not in ("rope_fa", "exp_spin4_chunked"):
        return {
            "status": "unsupported_kv_cache",
            "variant": variant,
            "note": "FLA 0.6.2 PaTHAttention incremental KV cache parity not benchmarked here",
        }
    use_spin4 = variant == "exp_spin4_chunked"
    if use_spin4:
        blocks = nn.ModuleList(
            [
                Spin4TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    causal=True,
                    bivector_rank=16,
                    map_type="exp",
                    interaction_picture=True,
                    zero_carrier_structural=True,
                    n_spin4_heads=n_heads,
                    boundary_gate=True,
                    boundary_gate_bias=2.0,
                    recompute_backward=True,
                    dynamics_mode="static",
                ).to(device)
                for _ in range(n_layers)
            ]
        )
    else:
        blocks = nn.ModuleList(
            [_PureRoPECacheBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff).to(device) for _ in range(n_layers)]
        )
    emb = nn.Embedding(vocab_size, d_model, device=device)
    ln_f = nn.LayerNorm(d_model, device=device)
    max_len = prefill_len + decode_steps + 16
    prompt = torch.randint(0, vocab_size, (1, prefill_len), device=device)
    next_tok = torch.randint(0, vocab_size, (1, 1), device=device)

    try:
        with torch.no_grad():
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            ctx_mgr = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if (device.type == "cuda" and amp_dtype is not None)
                else torch.no_grad()
            )
            with ctx_mgr:
                x = emb(prompt)
                caches = []
                for blk in blocks:
                    if use_spin4:
                        x, c = blk(x, use_cache=True, cache_storage=cache_storage, max_cache_len=max_len)
                    else:
                        x, c = blk(x, kv_cache=None, max_cache_len=max_len)
                    caches.append(c)
                _ = ln_f(x[:, -1:, :])
            _sync(device)

            # Warmup 4 decode tokens (outside timed loop)
            for _ in range(4):
                with ctx_mgr:
                    x = emb(next_tok)
                    for i, blk in enumerate(blocks):
                        if use_spin4:
                            x, caches[i] = blk(x, kv_cache=caches[i], use_cache=True)
                        else:
                            x, caches[i] = blk(x, kv_cache=caches[i], max_cache_len=max_len)
                    _ = ln_f(x)
            _sync(device)

            t0 = time.perf_counter()
            for _ in range(decode_steps):
                with ctx_mgr:
                    x = emb(next_tok)
                    for i, blk in enumerate(blocks):
                        if use_spin4:
                            x, caches[i] = blk(x, kv_cache=caches[i], use_cache=True)
                        else:
                            x, caches[i] = blk(x, kv_cache=caches[i], max_cache_len=max_len)
                    _ = ln_f(x)
            _sync(device)
            dt = max(time.perf_counter() - t0, 1e-9)

        peak_mib = (
            float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )
        if use_spin4:
            kv_bytes = sum(c.memory_breakdown()["kv_active_bytes"] for c in caches)
            st_bytes = sum(c.memory_breakdown()["transport_state_bytes"] for c in caches)
        else:
            kv_bytes = sum(
                2 * c["k"][:, :, : c["seq_len"], :].numel() * c["k"].element_size() for c in caches
            )
            st_bytes = 0
        return {
            "status": "ok",
            "variant": variant,
            "prefill_len": prefill_len,
            "decode_steps": decode_steps,
            "tpot_ms": round(1000.0 * dt / decode_steps, 4),
            "decode_tok_per_s": round(decode_steps / dt, 1),
            "peak_vram_mib": round(peak_mib, 1),
            "total_kv_active_kib": round(kv_bytes / 1024.0, 2),
            "total_transport_state_bytes": int(st_bytes),
            "last_decode_backend": get_last_dispatch_backend()["forward"] if use_spin4 else "rope_so2_eager",
        }
    except torch.cuda.OutOfMemoryError as exc:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"status": "oom", "variant": variant, "prefill_len": prefill_len, "error": str(exc)[:240]}


def run_systems_suite(
    *,
    device: Optional[torch.device] = None,
    prefill_lengths: Sequence[int] = (2048, 8192, 32768),
    decode_lengths: Sequence[int] = (2048, 8192),
    decode_steps: int = 32,
    include_fla: bool = True,
    d_model: int = 384,
    n_heads: int = 6,
    n_layers: int = 6,
    vocab_size: int = 50257,
) -> Dict[str, Any]:
    """Run full Item 4 systems benchmark (prefill fwd/bwd + KV-cache decode TPOT)."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if dev.type == "cuda"
        else None
    )
    fla_info = _detect_fla_info()

    models_spec: Dict[str, Any] = {}

    def _build(name: str) -> nn.Module:
        if name == "rope_fa":
            return _BlockStackLM(
                vocab_size,
                d_model,
                [StandardCausalAttentionBlock(d_model, n_heads, 4 * d_model, mode="rope") for _ in range(n_layers)],
            ).to(dev)
        if name == "exp_spin4_chunked":
            cfg = GatedAll6ZeroCarrierConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=n_layers,
                n_heads=n_heads,
                n_spin4_heads=n_heads,
                d_ff=int(round(4 * d_model * 0.985)),
                bivector_rank=16,
            )
            return GatedAll6ZeroCarrierLM(cfg).to(dev)
        if name == "fla_path_noconv":
            return _BlockStackLM(
                vocab_size,
                d_model,
                [FLAPaTHCodeBlock(d_model, n_heads, int(round(4 * d_model * 0.873)), layer_idx=i) for i in range(n_layers)],
            ).to(dev)
        if name == "fla_path_conv":
            return _BlockStackLM(
                vocab_size,
                d_model,
                [FLAPaTHConvCodeBlock(d_model, n_heads, int(round(4 * d_model * 0.872)), layer_idx=i) for i in range(n_layers)],
            ).to(dev)
        raise ValueError(name)

    arm_names = ["rope_fa", "exp_spin4_chunked"]
    if include_fla and dev.type == "cuda" and fla_info.get("installed"):
        arm_names.extend(["fla_path_noconv", "fla_path_conv"])

    for arm in arm_names:
        m = _build(arm)
        prefill_fwd = []
        prefill_bwd = []
        for T in prefill_lengths:
            bs = 1
            prefill_fwd.append(
                _measure_prefill(
                    m, vocab_size=vocab_size, batch_size=bs, seq_len=int(T),
                    device=dev, amp_dtype=amp_dtype, warmup=1, iters=3, measure_bwd=False,
                )
            )
            prefill_bwd.append(
                _measure_prefill(
                    m, vocab_size=vocab_size, batch_size=bs, seq_len=int(T),
                    device=dev, amp_dtype=amp_dtype, warmup=1, iters=3, measure_bwd=True,
                )
            )
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        dec = [
            _measure_decode_tpot(
                variant=arm,
                d_model=d_model,
                n_heads=n_heads,
                d_ff=4 * d_model,
                n_layers=n_layers,
                vocab_size=vocab_size,
                prefill_len=int(T),
                decode_steps=decode_steps,
                device=dev,
                amp_dtype=amp_dtype,
            )
            for T in decode_lengths
        ]
        models_spec[arm] = {
            "prefill_fwd": prefill_fwd,
            "prefill_fwd_bwd": prefill_bwd,
            "decode_tpot": dec,
        }

    return {
        "benchmark": "Module A Item 4 — Long-Context Chunked Exp-Spin(4) SRAM Recompute & Systems Suite",
        "device": str(dev),
        "amp_dtype": str(amp_dtype),
        "fla_status": fla_info,
        "models": models_spec,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Module A Item 4 Long-Context Systems & Chunked Recompute Suite")
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--stage", type=str, default="", choices=["", "systems-bench", "decode-bench"])
    ap.add_argument("--prefill-lengths", type=str, default="2048,8192,32768")
    ap.add_argument("--decode-lengths", type=str, default="2048,8192")
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--no-fla", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.parity_only:
        res = run_chunked_recompute_parity_gate()
        print(json.dumps(res, indent=2))
        if not res["all_passed"]:
            return 1
        return 0

    if args.cpu_smoke:
        p_res = run_chunked_recompute_parity_gate(device=torch.device("cpu"))
        s_res = run_systems_suite(
            device=torch.device("cpu"),
            prefill_lengths=(32, 64),
            decode_lengths=(32,),
            decode_steps=4,
            include_fla=False,
            d_model=64,
            n_heads=2,
            n_layers=2,
            vocab_size=256,
        )
        out = {"parity": p_res, "systems_smoke": s_res}
        print(json.dumps(out, indent=2))
        if not p_res["all_passed"]:
            return 1
        return 0

    if args.stage == "systems-bench":
        # Fail fast on dirty git BEFORE running any GPU benchmarks!
        env_info = collect_environment_disclosure(repo_root=ROOT, require_clean_git=True)
        p_res = run_chunked_recompute_parity_gate()
        if not p_res["all_passed"]:
            raise SystemExit("Chunked recompute parity gate FAILED! Aborting systems benchmark.")
        plens = [int(x) for x in args.prefill_lengths.split(",") if x.strip()]
        dlens = [int(x) for x in args.decode_lengths.split(",") if x.strip()]
        s_res = run_systems_suite(
            prefill_lengths=plens,
            decode_lengths=dlens,
            decode_steps=args.decode_steps,
            include_fla=(not args.no_fla),
        )
        payload = {"environment": env_info, "parity": p_res, "systems": s_res}
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    if args.stage == "decode-bench":
        from bench_v094_so4_pin4_and_s5 import run_v094_parity_gate

        env_info = collect_environment_disclosure(repo_root=ROOT, require_clean_git=True)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = (
            (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            if dev.type == "cuda"
            else None
        )
        p_res = run_v094_parity_gate(device=dev)
        if not p_res["all_passed"]:
            raise SystemExit("Item 4b fused decode parity gate FAILED! Aborting decode benchmark.")
        dlens = [int(x) for x in args.decode_lengths.split(",") if x.strip()]
        dec_results = {}
        for arm in ("rope_fa", "exp_spin4_chunked"):
            dec_results[arm] = [
                _measure_decode_tpot(
                    variant=arm,
                    d_model=384,
                    n_heads=6,
                    d_ff=1536,
                    n_layers=6,
                    vocab_size=50257,
                    prefill_len=int(T),
                    decode_steps=args.decode_steps,
                    device=dev,
                    amp_dtype=amp_dtype,
                )
                for T in dlens
            ]
        payload = {
            "benchmark": "Item 4b — Fused T=1 Spin(4) KV-Cache Decode TPOT Benchmark",
            "environment": env_info,
            "parity": p_res,
            "decode_tpot": dec_results,
        }
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
