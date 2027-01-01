#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Step C Systems & Parity Suite — Pure-Triton FlashAttention-2 + FP32 Scalar Forgetting Gate
for FoX-Spin(4) (`v096_so4_forget_gate`) and Pure FoX (`nope_forget`) up to T = 32,768.

Verifies two first-principles systems gates on NVIDIA L4 (zero external `fla` dependency):
  1. Exact CUDA Triton forward + backward (`dQ, dK, dV, dA, dg`) parity vs FP64 dense reference
     across `T in {17, 64, 128, 512, 2048}` (MHA + GQA, FP32 `<= 1e-5` / BF16 `<= 2e-2`) +
     fused `T = 1` FlashDecoding split-K parity across `T_kv in {64, 512, 2048, 8192}` +
     end-to-end `Spin4FrameTransportAttention(use_forget_gate=True)` prefill-vs-decode parity.
  2. Long-context `T in {2048, 8192, 16384, 32768}` prefill + train (`fwd+bwd`) tok/s & peak VRAM
     plus `Item 4b` fused `T = 1` KV-cache decode TPOT (`2K, 8K, 32K`, 64 steps) comparing:
       - `rope_fa` (RoPE + FlashAttention-2)
       - `exp_spin4_chunked` (v0.9.2 chunked Exp-Spin(4) + PyTorch FA)
       - `pure_fox_fused` (nope_forget + pure-Triton FlashAttention-2 + FP32 forget gate)
       - `fox_spin4_fused` (FoX-Spin(4) = chunked Exp-Spin(4) + pure-Triton FlashAttention-2 + FP32 forget gate)
       - `fla_path_conv` (optional, if `fla` is installed)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from baselines_frontier import StandardCausalAttentionBlock
from bench_item4_longctx_systems import _BlockStackLM, _measure_prefill
from bench_v090_code_structure_hybrid import _detect_fla_info
from bench_v092_gated_expspin4 import GatedAll6ZeroCarrierConfig, GatedAll6ZeroCarrierLM
from bench_v093_item1_baselines import FLAPaTHConvCodeBlock
from bench_v094_so4_pin4_and_s5 import V094Config, V094Spin4LM
from spin4_transport import (
    HAS_TRITON,
    Spin4FrameTransportAttention,
    Spin4TransformerBlock,
    apply_rope_so2,
    compute_forget_cumsum,
    forget_attention_reference,
    forget_decode_t1_reference,
    fused_forget_decode_t1,
    fused_forget_flash_attention,
    get_last_dispatch_backend,
    get_last_forget_attn_backend,
)
from sys_metrics import collect_environment_disclosure


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_stepc_parity_gate(
    *,
    device: Optional[torch.device] = None,
    lengths: Sequence[int] = (17, 64, 128, 512, 2048),
) -> Dict[str, Any]:
    """Verify exact forward/backward parity for fused FlashAttention+ForgetGate and T=1 split-K decode."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda_triton = bool(dev.type == "cuda" and HAS_TRITON)
    test_lengths = list(lengths) if is_cuda_triton else [17, 64, 129]

    report: Dict[str, Any] = {
        "device": str(dev),
        "has_triton": HAS_TRITON,
        "flash_cases": [],
        "decode_t1_cases": [],
        "kv_cache_e2e": {},
        "all_passed": True,
    }
    torch.manual_seed(2026)

    for gqa in (False, True):
        H = 6
        H_kv = 2 if gqa else 6
        D_h = 64 if is_cuda_triton else 16
        for T in test_lengths:
            B = 1
            q64 = torch.randn(B, H, T, D_h, dtype=torch.float64, device=dev) * 0.5
            k64 = torch.randn(B, H_kv, T, D_h, dtype=torch.float64, device=dev) * 0.5
            v64 = torch.randn(B, H_kv, T, D_h, dtype=torch.float64, device=dev) * 0.5
            w_f64 = torch.randn(H, 16, dtype=torch.float64, device=dev) * 0.2
            b_f64 = torch.full((H,), -3.0, dtype=torch.float64, device=dev)
            x64 = torch.randn(B, T, 16, dtype=torch.float64, device=dev)
            dO64 = torch.randn_like(q64) * 0.5

            # Exact FP64 dense reference through softplus -> cumsum -> forget attention
            q_r = q64.clone().requires_grad_(True)
            k_r = k64.clone().requires_grad_(True)
            v_r = v64.clone().requires_grad_(True)
            w_r = w_f64.clone().requires_grad_(True)
            b_r = b_f64.clone().requires_grad_(True)
            alpha_r = F.softplus(F.linear(x64, w_r, b_r)).transpose(1, 2)
            A_r = torch.cumsum(alpha_r, dim=-1)
            A_r.retain_grad()
            out_r = forget_attention_reference(q_r, k_r, v_r, A_r, causal=True)
            dq_r, dk_r, dv_r, dw_r, db_r = torch.autograd.grad((out_r * dO64).sum(), (q_r, k_r, v_r, w_r, b_r))
            da_r = A_r.grad.detach()

            # FP32 fused test
            q32 = q64.float().detach().requires_grad_(True)
            k32 = k64.float().detach().requires_grad_(True)
            v32 = v64.float().detach().requires_grad_(True)
            w32 = w_f64.float().detach().requires_grad_(True)
            b32 = b_f64.float().detach().requires_grad_(True)
            alpha32 = F.softplus(F.linear(x64.float(), w32, b32)).transpose(1, 2)
            A32 = torch.cumsum(alpha32, dim=-1)
            A32.retain_grad()
            out32 = fused_forget_flash_attention(q32, k32, v32, A32, causal=True)
            dq32, dk32, dv32, dw32, db32 = torch.autograd.grad((out32 * dO64.float()).sum(), (q32, k32, v32, w32, b32))
            da32 = A32.grad.detach()
            bk32 = get_last_forget_attn_backend()

            fwd_err32 = float((out32.double() - out_r).abs().max().item())
            dq_err32 = float((dq32.double() - dq_r).abs().max().item())
            dk_err32 = float((dk32.double() - dk_r).abs().max().item())
            dv_err32 = float((dv32.double() - dv_r).abs().max().item())
            da_err32 = float((da32.double() - da_r).abs().max().item())
            dw_err32 = float((dw32.double() - dw_r).abs().max().item()) / max(float(dw_r.abs().max().item()), 1.0)
            db_err32 = float((db32.double() - db_r).abs().max().item()) / max(float(db_r.abs().max().item()), 1.0)

            backend_ok32 = (
                ("triton_forget_flash_fwd_fp32" in bk32["forward"] and "triton_forget_flash_bwd_fp32" in bk32["backward"])
                if is_cuda_triton
                else True
            )
            ok32 = bool(
                fwd_err32 < 1e-5
                and max(dq_err32, dk_err32, dv_err32, da_err32) < 5e-5
                and max(dw_err32, db_err32) < 1e-4
                and backend_ok32
            )

            row: Dict[str, Any] = {
                "mode": "gqa_G3" if gqa else "mha",
                "T": T,
                "D_h": D_h,
                "fp32_fwd_max_abs": round(fwd_err32, 8),
                "fp32_dq_max_abs": round(dq_err32, 8),
                "fp32_dk_max_abs": round(dk_err32, 8),
                "fp32_dv_max_abs": round(dv_err32, 8),
                "fp32_da_max_abs": round(da_err32, 8),
                "fp32_dw_rel": round(dw_err32, 8),
                "fp32_db_rel": round(db_err32, 8),
                "fp32_backend": bk32,
                "fp32_passed": ok32,
            }

            if is_cuda_triton and torch.cuda.is_bf16_supported():
                qbf = q64.bfloat16().detach().requires_grad_(True)
                kbf = k64.bfloat16().detach().requires_grad_(True)
                vbf = v64.bfloat16().detach().requires_grad_(True)
                wbf = w_f64.float().detach().requires_grad_(True)
                bbf = b_f64.float().detach().requires_grad_(True)
                Abf = torch.cumsum(F.softplus(F.linear(x64.float(), wbf, bbf)).transpose(1, 2), dim=-1)
                Abf.retain_grad()
                outbf = fused_forget_flash_attention(qbf, kbf, vbf, Abf, causal=True)
                dqbf, dkbf, dvbf, dwbf, dbbf = torch.autograd.grad((outbf * dO64.bfloat16()).sum(), (qbf, kbf, vbf, wbf, bbf))
                dabf = Abf.grad.detach()
                bkbf = get_last_forget_attn_backend()
                fwd_bf = float((outbf.double() - out_r).abs().max().item())
                bwd_bf = max(
                    float((dqbf.double() - dq_r).abs().max().item()),
                    float((dkbf.double() - dk_r).abs().max().item()),
                    float((dvbf.double() - dv_r).abs().max().item()),
                    float((dabf.double() - da_r).abs().max().item()),
                )
                okbf = bool(fwd_bf < 2e-2 and bwd_bf < 5e-2 and "triton_forget_flash_fwd_amp" in bkbf["forward"])
                row["bf16_fwd_max_abs"] = round(fwd_bf, 6)
                row["bf16_bwd_max_abs"] = round(bwd_bf, 6)
                row["bf16_passed"] = okbf
                ok = ok32 and okbf
            else:
                ok = ok32

            row["passed"] = ok
            report["flash_cases"].append(row)
            if not ok:
                report["all_passed"] = False

    # Extra GQA G=6, D_h=128 (Qwen2.5-1.5B production geometry) parity case on CUDA
    if is_cuda_triton:
        for T in (64, 512):
            B, H, H_kv, D_h = 1, 12, 2, 128
            q64 = torch.randn(B, H, T, D_h, dtype=torch.float64, device=dev) * 0.4
            k64 = torch.randn(B, H_kv, T, D_h, dtype=torch.float64, device=dev) * 0.4
            v64 = torch.randn(B, H_kv, T, D_h, dtype=torch.float64, device=dev) * 0.4
            A64 = torch.cumsum(F.softplus(torch.randn(B, H, T, dtype=torch.float64, device=dev) - 3.5), dim=-1)
            dO64 = torch.randn_like(q64) * 0.4
            q_r = q64.clone().requires_grad_(True)
            k_r = k64.clone().requires_grad_(True)
            v_r = v64.clone().requires_grad_(True)
            a_r = A64.clone().requires_grad_(True)
            out_r = forget_attention_reference(q_r, k_r, v_r, a_r, causal=True)
            dq_r, dk_r, dv_r, da_r = torch.autograd.grad((out_r * dO64).sum(), (q_r, k_r, v_r, a_r))

            qbf = q64.bfloat16().detach().requires_grad_(True)
            kbf = k64.bfloat16().detach().requires_grad_(True)
            vbf = v64.bfloat16().detach().requires_grad_(True)
            abf = A64.float().detach().requires_grad_(True)
            outbf = fused_forget_flash_attention(qbf, kbf, vbf, abf, causal=True)
            dqbf, dkbf, dvbf, dabf = torch.autograd.grad((outbf * dO64.bfloat16()).sum(), (qbf, kbf, vbf, abf))
            fwd_bf = float((outbf.double() - out_r).abs().max().item())
            bwd_bf = max(
                float((dqbf.double() - dq_r).abs().max().item()),
                float((dkbf.double() - dk_r).abs().max().item()),
                float((dvbf.double() - dv_r).abs().max().item()),
                float((dabf.double() - da_r).abs().max().item()),
            )
            ok_15 = bool(fwd_bf < 2e-2 and bwd_bf < 5e-2)
            report["flash_cases"].append(
                {
                    "mode": "gqa_G6_dh128_qwen1p5b",
                    "T": T,
                    "D_h": D_h,
                    "bf16_fwd_max_abs": round(fwd_bf, 6),
                    "bf16_bwd_max_abs": round(bwd_bf, 6),
                    "passed": ok_15,
                }
            )
            if not ok_15:
                report["all_passed"] = False

    # Fused T=1 FlashDecoding split-K parity
    dec_lens = [64, 512, 2048, 8192] if is_cuda_triton else [33, 137]
    D_h = 64 if is_cuda_triton else 16
    for T_kv in dec_lens:
        q64 = torch.randn(1, 6, 1, D_h, dtype=torch.float64, device=dev) * 0.5
        k64 = torch.randn(1, 6, T_kv, D_h, dtype=torch.float64, device=dev) * 0.5
        v64 = torch.randn(1, 6, T_kv, D_h, dtype=torch.float64, device=dev) * 0.5
        Ak64 = torch.cumsum(F.softplus(torch.randn(1, 6, T_kv, dtype=torch.float64, device=dev) - 3.5), dim=-1)
        Aq64 = Ak64[:, :, -1]
        ref = forget_decode_t1_reference(q64, k64, v64, Aq64, Ak64)
        out32 = fused_forget_decode_t1(q64.float(), k64.float(), v64.float(), Aq64.float(), Ak64.float())
        bk_dec = get_last_forget_attn_backend()["decode_t1"]
        err32 = float((out32.double() - ref).abs().max().item())
        passed_d = bool(err32 < 1e-5 and (not is_cuda_triton or "triton_forget_decode_t1" in bk_dec))
        drow: Dict[str, Any] = {
            "T_kv": T_kv,
            "fp32_max_abs": round(err32, 8),
            "backend": bk_dec,
            "passed": passed_d,
        }
        if is_cuda_triton and torch.cuda.is_bf16_supported():
            outbf = fused_forget_decode_t1(q64.bfloat16(), k64.bfloat16(), v64.bfloat16(), Aq64.float(), Ak64.float())
            errbf = float((outbf.double() - ref).abs().max().item())
            drow["bf16_max_abs"] = round(errbf, 6)
            drow["passed"] = bool(passed_d and errbf < 2e-2)
        report["decode_t1_cases"].append(drow)
        if not drow["passed"]:
            report["all_passed"] = False

    # End-to-end FoX-Spin(4) KV-cache prefill-vs-incremental T=1 decode parity
    attn = Spin4FrameTransportAttention(
        d_model=64,
        n_heads=4,
        causal=True,
        bivector_rank=16,
        boundary_gate=True,
        interaction_picture=True,
        zero_carrier_structural=True,
        map_type="exp",
        gen_conv_kernel_size=4,
        use_forget_gate=True,
        forget_gate_bias=-2.5,
        device=dev,
    )
    with torch.no_grad():
        attn.biv_up.weight.normal_(0.0, 0.2)
        attn.gate_proj.weight.normal_(0.0, 0.3)
        attn.forget_proj.weight.normal_(0.0, 0.3)
        x_e2e = torch.randn(1, 72, 64, device=dev)
        y_full = attn(x_e2e)
        y_p, cache = attn(x_e2e[:, :64], use_cache=True, max_cache_len=80)
        ys = [y_p]
        for t in range(8):
            yt, cache = attn(x_e2e[:, 64 + t : 65 + t], kv_cache=cache, use_cache=True)
            ys.append(yt)
        y_inc = torch.cat(ys, dim=1)
        e2e_err = float((y_inc - y_full).abs().max().item())
        e2e_ok = bool(e2e_err < 2e-4)
        report["kv_cache_e2e"] = {
            "max_abs_err": round(e2e_err, 8),
            "memory_breakdown": cache.memory_breakdown(),
            "passed": e2e_ok,
        }
        if not e2e_ok:
            report["all_passed"] = False

    return report


def _measure_fox_spin4_decode_tpot(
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
) -> Dict[str, Any]:
    """Measure T=1 autoregressive decode TPOT for rope_fa, exp_spin4_chunked, and fox_spin4_fused."""
    if variant not in ("rope_fa", "exp_spin4_chunked", "fox_spin4_fused"):
        return {"status": "unsupported_kv_cache", "variant": variant, "prefill_len": prefill_len}

    use_amp = bool(device.type == "cuda" and amp_dtype is not None)
    ctx_mgr = (
        torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    max_len = prefill_len + decode_steps + 16
    emb = nn.Embedding(vocab_size, d_model).to(device)
    ln_f = nn.LayerNorm(d_model).to(device)

    use_spin4 = variant in ("exp_spin4_chunked", "fox_spin4_fused")
    if use_spin4:
        use_fg = variant == "fox_spin4_fused"
        blocks = nn.ModuleList(
            [
                Spin4TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=(int(round(d_ff * 0.946)) if use_fg else int(round(d_ff * 0.985))),
                    causal=True,
                    bivector_rank=((64 if d_model >= 256 else 16) if use_fg else 16),
                    boundary_gate=True,
                    boundary_gate_bias=2.0,
                    interaction_picture=True,
                    zero_carrier_structural=True,
                    map_type="exp",
                    gen_conv_kernel_size=(4 if use_fg else 0),
                    use_forget_gate=use_fg,
                    forget_gate_bias=-4.0,
                    recompute_backward=True,
                ).to(device)
                for _ in range(n_layers)
            ]
        )
    else:
        from bench_item4_longctx_systems import _PureRoPECacheBlock

        blocks = nn.ModuleList([_PureRoPECacheBlock(d_model, n_heads, d_ff).to(device) for _ in range(n_layers)])

    prompt = torch.randint(0, vocab_size, (1, prefill_len), dtype=torch.long, device=device)
    next_tok = torch.randint(0, vocab_size, (1, 1), dtype=torch.long, device=device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    try:
        with torch.no_grad():
            with ctx_mgr:
                x = emb(prompt)
                caches = []
                for blk in blocks:
                    if use_spin4:
                        x, c = blk(x, use_cache=True, cache_storage="preallocated", max_cache_len=max_len)
                    else:
                        x, c = blk(x, kv_cache=None, max_cache_len=max_len)
                    caches.append(c)
                _ = ln_f(x[:, -1:, :])
            _sync(device)

            # Warmup 4 steps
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

        peak_mib = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2) if device.type == "cuda" else 0.0
        if use_spin4:
            kv_bytes = sum(c.memory_breakdown()["kv_active_bytes"] for c in caches)
            st_bytes = sum(c.memory_breakdown()["transport_state_bytes"] for c in caches)
        else:
            kv_bytes = sum(2 * c["k"][:, :, : c["seq_len"], :].numel() * c["k"].element_size() for c in caches)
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
            "last_spin4_backend": get_last_dispatch_backend()["forward"] if use_spin4 else "rope_so2_eager",
            "last_forget_backend": get_last_forget_attn_backend()["decode_t1"] if variant == "fox_spin4_fused" else "none",
        }
    except torch.cuda.OutOfMemoryError as exc:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"status": "oom", "variant": variant, "prefill_len": prefill_len, "error": str(exc)[:240]}


def run_stepc_systems_suite(
    *,
    device: Optional[torch.device] = None,
    prefill_lengths: Sequence[int] = (2048, 8192, 16384, 32768),
    decode_lengths: Sequence[int] = (2048, 8192, 32768),
    decode_steps: int = 64,
    include_fla: bool = True,
    d_model: int = 384,
    n_heads: int = 6,
    n_layers: int = 6,
    vocab_size: int = 50257,
) -> Dict[str, Any]:
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev.type == "cuda" else None
    fla_info = _detect_fla_info()

    def _build(name: str) -> nn.Module:
        if name == "rope_fa":
            return _BlockStackLM(
                vocab_size,
                d_model,
                [StandardCausalAttentionBlock(d_model, n_heads, 4 * d_model, mode="rope") for _ in range(n_layers)],
            ).to(dev)
        if name == "pure_fox_fused":
            return _BlockStackLM(
                vocab_size,
                d_model,
                [StandardCausalAttentionBlock(d_model, n_heads, 4 * d_model - 3, mode="nope_forget") for _ in range(n_layers)],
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
        if name == "fox_spin4_fused":
            cfg = V094Config(
                variant="v096_so4_forget_gate",
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=n_layers,
                n_heads=n_heads,
                n_spin4_heads=n_heads,
                d_ff=int(round(4 * d_model * 0.946)),
                bivector_rank=(64 if d_model >= 256 else 16),
                multiscale_omega_min=None,
                isotropic_squash=False,
                gen_conv_kernel_size=4,
                use_pin4=False,
                butterfly_stages=1,
                use_forget_gate=True,
                forget_gate_bias=-4.0,
            )
            return V094Spin4LM(cfg).to(dev)
        if name == "fla_path_conv":
            return _BlockStackLM(
                vocab_size,
                d_model,
                [FLAPaTHConvCodeBlock(d_model, n_heads, int(round(4 * d_model * 0.872)), layer_idx=i) for i in range(n_layers)],
            ).to(dev)
        raise ValueError(name)

    arm_names = ["rope_fa", "exp_spin4_chunked", "pure_fox_fused", "fox_spin4_fused"]
    if include_fla and dev.type == "cuda" and fla_info.get("installed"):
        arm_names.append("fla_path_conv")

    models_spec: Dict[str, Any] = {}
    for arm in arm_names:
        m = _build(arm)
        prefill_fwd = []
        prefill_bwd = []
        for T in prefill_lengths:
            prefill_fwd.append(
                _measure_prefill(
                    m, vocab_size=vocab_size, batch_size=1, seq_len=int(T),
                    device=dev, amp_dtype=amp_dtype, warmup=1, iters=3, measure_bwd=False,
                )
            )
            prefill_bwd.append(
                _measure_prefill(
                    m, vocab_size=vocab_size, batch_size=1, seq_len=int(T),
                    device=dev, amp_dtype=amp_dtype, warmup=1, iters=3, measure_bwd=True,
                )
            )
        # Record exact forget-attn backend after running
        fg_bk = get_last_forget_attn_backend() if "fox" in arm else None
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        dec = [
            _measure_fox_spin4_decode_tpot(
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
            "forget_attn_backend": fg_bk,
        }

    return {
        "benchmark": "Step C — Pure-Triton FlashAttention-2 + FP32 Forget-Gate Systems Suite (2K..32K)",
        "device": str(dev),
        "amp_dtype": str(amp_dtype),
        "fla_status": fla_info,
        "models": models_spec,
    }


class _SwiGLUFFN(nn.Module):
    """Production Qwen2.5-style SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int, *, dtype: Optional[torch.dtype] = None, device: Optional[torch.device] = None) -> None:
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False, **kw)
        self.down = nn.Linear(d_ff, d_model, bias=False, **kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class _ProdGQABlock(nn.Module):
    """Production-width GQA Transformer block (Qwen2.5-1.5B geometry) for rope_fa, pure_fox_fused, and fox_spin4_fused."""

    def __init__(
        self,
        *,
        variant: str,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        bivector_rank: int = 64,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.G = n_heads // n_kv_heads
        kw = {"dtype": dtype, "device": device}

        self.ln1 = nn.LayerNorm(d_model, **kw)
        self.ln2 = nn.LayerNorm(d_model, **kw)
        self.ff = _SwiGLUFFN(d_model, d_ff, **kw)

        if variant == "fox_spin4_fused":
            self.spin4_attn: Optional[Spin4FrameTransportAttention] = Spin4FrameTransportAttention(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                causal=True,
                bivector_rank=bivector_rank,
                boundary_gate=True,
                boundary_gate_bias=2.0,
                interaction_picture=True,
                zero_carrier_structural=True,
                map_type="exp",
                gen_conv_kernel_size=4,
                use_forget_gate=True,
                forget_gate_bias=-4.0,
                recompute_backward=True,
                dtype=dtype,
                device=device,
            )
            self.qkv = None
            self.out_proj = None
            self.forget_proj = None
        else:
            self.spin4_attn = None
            qkv_dim = (n_heads + 2 * n_kv_heads) * self.head_dim
            self.qkv = nn.Linear(d_model, qkv_dim, bias=False, **kw)
            self.out_proj = nn.Linear(d_model, d_model, bias=False, **kw)
            if variant == "pure_fox_fused":
                self.forget_proj = nn.Linear(d_model, n_heads, bias=True, dtype=torch.float32, device=device)
                nn.init.zeros_(self.forget_proj.weight)
                nn.init.constant_(self.forget_proj.bias, -4.0)
            else:
                self.forget_proj = None

    def forward(
        self,
        x: torch.Tensor,
        *,
        kv_cache: Optional[Any] = None,
        use_cache: bool = False,
        max_cache_len: int = 2048,
    ):
        h = self.ln1(x)
        if self.spin4_attn is not None:
            if use_cache or kv_cache is not None:
                y_attn, next_cache = self.spin4_attn(
                    h, kv_cache=kv_cache, use_cache=True, cache_storage="preallocated", max_cache_len=max_cache_len
                )
                x = x + y_attn
                x = x + self.ff(self.ln2(x))
                return x, next_cache
            x = x + self.spin4_attn(h)
            x = x + self.ff(self.ln2(x))
            return x

        assert self.qkv is not None and self.out_proj is not None
        B, T, D = h.shape
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        qkv = self.qkv(h)
        q = qkv[..., :q_dim].reshape(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k = qkv[..., q_dim : q_dim + kv_dim].reshape(B, T, self.n_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = qkv[..., q_dim + kv_dim :].reshape(B, T, self.n_kv_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.variant == "rope_fa":
            past_len = 0 if kv_cache is None else int(kv_cache["seq_len"])
            q, k = apply_rope_so2(q, k, past_len=past_len)
            if use_cache or kv_cache is not None:
                if kv_cache is None:
                    cap = max(max_cache_len, T)
                    kv_cache = {
                        "k": torch.empty((B, self.n_kv_heads, cap, self.head_dim), dtype=k.dtype, device=k.device),
                        "v": torch.empty((B, self.n_kv_heads, cap, self.head_dim), dtype=v.dtype, device=v.device),
                        "seq_len": 0,
                    }
                sl = int(kv_cache["seq_len"])
                kv_cache["k"][:, :, sl : sl + T, :] = k
                kv_cache["v"][:, :, sl : sl + T, :] = v
                kv_cache["seq_len"] = sl + T
                k_all = kv_cache["k"][:, :, : sl + T, :]
                v_all = kv_cache["v"][:, :, : sl + T, :]
                try:
                    out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(T > 1 and sl == 0), enable_gqa=(self.G > 1))
                except TypeError:
                    out = F.scaled_dot_product_attention(
                        q, k_all.repeat_interleave(self.G, dim=1), v_all.repeat_interleave(self.G, dim=1),
                        is_causal=(T > 1 and sl == 0),
                    )
                x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
                x = x + self.ff(self.ln2(x))
                return x, kv_cache
            try:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.G > 1))
            except TypeError:
                out = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(self.G, dim=1), v.repeat_interleave(self.G, dim=1), is_causal=True
                )
            x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
            x = x + self.ff(self.ln2(x))
            return x

        # pure_fox_fused (NoPE + FP32 forget gate + fused FlashAttention-2 / Split-K T=1 decode)
        assert self.forget_proj is not None
        if use_cache or kv_cache is not None:
            if kv_cache is None:
                _, A_fg = compute_forget_cumsum(h, self.forget_proj)
                cap = max(max_cache_len, T)
                kv_cache = {
                    "k": torch.empty((B, self.n_kv_heads, cap, self.head_dim), dtype=k.dtype, device=k.device),
                    "v": torch.empty((B, self.n_kv_heads, cap, self.head_dim), dtype=v.dtype, device=v.device),
                    "a": torch.empty((B, self.n_heads, cap), dtype=torch.float32, device=k.device),
                    "last_a": A_fg[:, :, -1].detach().float(),
                    "seq_len": T,
                }
                kv_cache["k"][:, :, :T, :] = k
                kv_cache["v"][:, :, :T, :] = v
                kv_cache["a"][:, :, :T] = A_fg.detach().float()
                out = fused_forget_flash_attention(q, k, v, A_fg, causal=True)
            else:
                assert T == 1, "pure_fox_fused incremental decode supports T == 1"
                alpha_1, _ = compute_forget_cumsum(h, self.forget_proj)
                A_next = kv_cache["last_a"] + alpha_1.squeeze(-1).float()
                sl = int(kv_cache["seq_len"])
                kv_cache["k"][:, :, sl : sl + 1, :] = k
                kv_cache["v"][:, :, sl : sl + 1, :] = v
                kv_cache["a"][:, :, sl : sl + 1] = A_next.unsqueeze(-1)
                kv_cache["last_a"] = A_next
                kv_cache["seq_len"] = sl + 1
                out = fused_forget_decode_t1(
                    q, kv_cache["k"][:, :, : sl + 1, :], kv_cache["v"][:, :, : sl + 1, :],
                    A_next, kv_cache["a"][:, :, : sl + 1],
                )
            x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
            x = x + self.ff(self.ln2(x))
            return x, kv_cache

        _, A_fg = compute_forget_cumsum(h, self.forget_proj)
        out = fused_forget_flash_attention(q, k, v, A_fg, causal=True)
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x


def run_stepc_1p5b_systems_suite(
    *,
    device: Optional[torch.device] = None,
    prefill_lengths: Sequence[int] = (2048, 8192, 16384, 32768),
    decode_lengths: Sequence[int] = (2048, 8192, 32768),
    decode_steps: int = 32,
    d_model: int = 1536,
    n_layers: int = 28,
    n_heads: int = 12,
    n_kv_heads: int = 2,
    d_ff: int = 8960,
    bivector_rank: int = 64,
) -> Dict[str, Any]:
    """Phase 1 Production-Width Qwen2.5-1.5B Geometry (28L, d=1536, 12H/2KVH GQA G=6, D_h=128, d_ff=8960)
    32K Prefill, Gradient-Checkpointed Train (fwd+bwd), and Split-K T=1 Decode Systems Suite.
    """
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = (torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32)

    results: Dict[str, Any] = {
        "benchmark": "Step C Phase 1 — Qwen2.5-1.5B Production-Width GQA G=6 Systems Suite (2K..32K)",
        "geometry": {
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "gqa_group_size": n_heads // n_kv_heads,
            "head_dim": d_model // n_heads,
            "d_ff_swiglu": d_ff,
            "model_dtype": str(model_dtype),
            "gradient_checkpointing_on_bwd": True,
        },
        "device": str(dev),
        "models": {},
    }

    for arm in ("rope_fa", "pure_fox_fused", "fox_spin4_fused"):
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        blocks = nn.ModuleList(
            [
                _ProdGQABlock(
                    variant=arm,
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    d_ff=d_ff,
                    bivector_rank=bivector_rank,
                    dtype=model_dtype,
                    device=dev,
                )
                for _ in range(n_layers)
            ]
        )
        ln_f = nn.LayerNorm(d_model, dtype=model_dtype, device=dev)
        n_params = sum(p.numel() for p in blocks.parameters()) + sum(p.numel() for p in ln_f.parameters())

        prefill_fwd: List[Dict[str, Any]] = []
        prefill_bwd: List[Dict[str, Any]] = []
        for T in prefill_lengths:
            for measure_bwd in (False, True):
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(dev)
                try:
                    x_in = torch.randn(1, int(T), d_model, dtype=model_dtype, device=dev)
                    # Warmup 1 + measure 2 iters
                    for it in range(3):
                        if it == 1:
                            _sync(dev)
                            t0 = time.perf_counter()
                        if measure_bwd:
                            blocks.train()
                            for p in blocks.parameters():
                                p.grad = None
                            h = x_in
                            for blk in blocks:
                                h = grad_checkpoint(blk, h, use_reentrant=False)
                            y = ln_f(h)
                            y.float().mean().backward()
                        else:
                            blocks.eval()
                            with torch.no_grad():
                                h = x_in
                                for blk in blocks:
                                    h = blk(h)
                                _ = ln_f(h)
                    _sync(dev)
                    dt = max(time.perf_counter() - t0, 1e-9)
                    iters = 2
                    peak_mib = float(torch.cuda.max_memory_allocated(dev)) / float(1024 ** 2) if dev.type == "cuda" else 0.0
                    row = {
                        "status": "ok",
                        "seq_len": int(T),
                        "measure_bwd": measure_bwd,
                        "tok_per_s": round(int(T) * iters / dt, 1),
                        "ms_per_iter": round(1000.0 * dt / iters, 2),
                        "peak_vram_mib": round(peak_mib, 1),
                    }
                except torch.cuda.OutOfMemoryError as exc:
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    row = {"status": "oom", "seq_len": int(T), "measure_bwd": measure_bwd, "error": str(exc)[:200]}
                (prefill_bwd if measure_bwd else prefill_fwd).append(row)

        # Decode TPOT (T=1 across 2K, 8K, 32K)
        dec_rows: List[Dict[str, Any]] = []
        blocks.eval()
        for T in decode_lengths:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            max_len = int(T) + decode_steps + 16
            try:
                x_pre = torch.randn(1, int(T), d_model, dtype=model_dtype, device=dev)
                x_tok = torch.randn(1, 1, d_model, dtype=model_dtype, device=dev)
                with torch.no_grad():
                    h = x_pre
                    caches = []
                    for blk in blocks:
                        h, c = blk(h, kv_cache=None, use_cache=True, max_cache_len=max_len)
                        caches.append(c)
                    _ = ln_f(h[:, -1:, :])
                    _sync(dev)

                    for _ in range(4):
                        h = x_tok
                        for i, blk in enumerate(blocks):
                            h, caches[i] = blk(h, kv_cache=caches[i], use_cache=True, max_cache_len=max_len)
                        _ = ln_f(h)
                    _sync(dev)

                    t0 = time.perf_counter()
                    for _ in range(decode_steps):
                        h = x_tok
                        for i, blk in enumerate(blocks):
                            h, caches[i] = blk(h, kv_cache=caches[i], use_cache=True, max_cache_len=max_len)
                        _ = ln_f(h)
                    _sync(dev)
                    dt = max(time.perf_counter() - t0, 1e-9)

                peak_mib = float(torch.cuda.max_memory_allocated(dev)) / float(1024 ** 2) if dev.type == "cuda" else 0.0
                if arm == "fox_spin4_fused":
                    kv_bytes = sum(c.memory_breakdown()["kv_active_bytes"] for c in caches)
                    st_bytes = sum(c.memory_breakdown()["transport_state_bytes"] for c in caches)
                else:
                    kv_bytes = sum(
                        2 * c["k"][:, :, : c["seq_len"], :].numel() * c["k"].element_size()
                        + (c["a"][:, :, : c["seq_len"]].numel() * c["a"].element_size() if "a" in c else 0)
                        for c in caches
                    )
                    st_bytes = sum(c["last_a"].numel() * c["last_a"].element_size() for c in caches) if arm == "pure_fox_fused" else 0
                dec_rows.append(
                    {
                        "status": "ok",
                        "prefill_len": int(T),
                        "decode_steps": decode_steps,
                        "tpot_ms": round(1000.0 * dt / decode_steps, 4),
                        "decode_tok_per_s": round(decode_steps / dt, 1),
                        "peak_vram_mib": round(peak_mib, 1),
                        "total_kv_active_mib": round(kv_bytes / float(1024 ** 2), 2),
                        "total_transport_state_bytes": int(st_bytes),
                        "last_spin4_backend": get_last_dispatch_backend()["forward"] if arm == "fox_spin4_fused" else "none",
                        "last_forget_backend": get_last_forget_attn_backend()["decode_t1"] if "fox" in arm else "none",
                    }
                )
                del caches
            except torch.cuda.OutOfMemoryError as exc:
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                dec_rows.append({"status": "oom", "prefill_len": int(T), "error": str(exc)[:200]})

        results["models"][arm] = {
            "backbone_params": int(n_params),
            "prefill_fwd": prefill_fwd,
            "prefill_fwd_bwd": prefill_bwd,
            "decode_tpot": dec_rows,
            "forget_attn_backend": get_last_forget_attn_backend() if "fox" in arm else None,
        }
        del blocks, ln_f
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Step C Pure-Triton FlashAttention-2 + FP32 Forget-Gate Benchmark")
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--stage", type=str, default="", choices=["", "systems-bench"])
    ap.add_argument("--prefill-lengths", type=str, default="2048,8192,16384,32768")
    ap.add_argument("--decode-lengths", type=str, default="2048,8192,32768")
    ap.add_argument("--decode-steps", type=int, default=64)
    ap.add_argument("--include-1p5b", action="store_true")
    ap.add_argument("--no-fla", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.parity_only:
        res = run_stepc_parity_gate()
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1

    if args.cpu_smoke:
        p_res = run_stepc_parity_gate(device=torch.device("cpu"))
        s_res = run_stepc_systems_suite(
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
        s15_res = run_stepc_1p5b_systems_suite(
            device=torch.device("cpu"),
            prefill_lengths=(32,),
            decode_lengths=(32,),
            decode_steps=4,
            d_model=96,
            n_layers=2,
            n_heads=6,
            n_kv_heads=2,
            d_ff=128,
            bivector_rank=16,
        )
        print(json.dumps({"parity": p_res, "systems_smoke": s_res, "systems_1p5b_smoke": s15_res}, indent=2))
        return 0 if p_res["all_passed"] else 1

    if args.stage == "systems-bench":
        env_info = collect_environment_disclosure(repo_root=ROOT, require_clean_git=True)
        p_res = run_stepc_parity_gate()
        if not p_res["all_passed"]:
            print(json.dumps(p_res, indent=2), flush=True)
            raise SystemExit("Step C Triton parity gate FAILED! Aborting systems benchmark.")
        plens = [int(x) for x in args.prefill_lengths.split(",") if x.strip()]
        dlens = [int(x) for x in args.decode_lengths.split(",") if x.strip()]
        s_res = run_stepc_systems_suite(
            prefill_lengths=plens,
            decode_lengths=dlens,
            decode_steps=args.decode_steps,
            include_fla=(not args.no_fla),
        )
        payload: Dict[str, Any] = {"environment": env_info, "parity": p_res, "systems": s_res}
        if args.include_1p5b:
            payload["systems_1p5b"] = run_stepc_1p5b_systems_suite(
                prefill_lengths=plens,
                decode_lengths=dlens,
                decode_steps=min(args.decode_steps, 32),
            )
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
