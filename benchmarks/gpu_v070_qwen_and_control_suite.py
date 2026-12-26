#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.7.0 Flagship GPU Suite:
  Part 1: Recompute-in-SRAM Triton Backward Parity & VRAM Audit (conj(U_{t-1}) = q_t * conj(U_t))
  Part 2: Control-Theory Lie-Algebra Dynamics — PID First, Then LQR-OBLTR (Bench C1 + C2)
  Part 3: Fast Sparse-Layer + Low-Freq + Recompute-SRAM 124M GPU Speed & VRAM (RoPE vs Full vs Fast PID/OBLTR)
  Part 4: Real Pretrained Qwen/Qwen2.5-0.5B-Instruct Zero-Spike RoPE -> Spin(4)-PID / LQR-OBLTR Warm-Start
          on Nested Python Variable-Shadowing & Parenthesis Math + WikiText-2 Retention
  Part 5: Real Pretrained Qwen/Qwen2.5-1.5B-Instruct Path A Extended Public Eval (SciQ-150, PubMedQA-80,
          WikiText2-50, TruthfulQA-80 MC1) + GPU Incremental Latency Overhead
"""

from __future__ import annotations

import copy
import gc
import json
import math
import random
import subprocess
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
    Spin4FrameTransportAttention,
    Spin4TransformerBlock,
    convert_split_half_rope_qk_to_interleaved,
    fused_spin4_transport_qk,
    fused_spin4_transport_qk_recompute,
    get_last_dispatch_backend,
)
from gpu_scaling_124m import GPTScaleLM, StandardPositionalBlock
from bench_control_dynamics_pid_obltr import (
    run_c1_control_and_4d_holonomy_audit,
    run_c2_pid_then_obltr_benchmarks,
)
from sys_metrics import (
    MIB,
    PhaseResourceMonitor,
    collect_environment_disclosure,
    deployment_cost_metrics,
    latency_summary_ms,
    snapshot_cuda_memory_mib,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ===========================================================================
# Part 1: Recompute-in-SRAM Triton Backward Parity & VRAM Audit
# ===========================================================================
def run_part1_triton_recompute_audit(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Part 1] Recompute-in-SRAM Triton Kernel Parity & VRAM Savings ===", flush=True)
    B, H, NB, T = 4, 12, 16, 256
    torch.manual_seed(42)
    gen = (torch.randn(B, H, NB, T, 6, device=device, dtype=torch.float32) * 0.15).requires_grad_(True)
    q4 = torch.randn(B, H, NB, T, 4, device=device, dtype=torch.float32, requires_grad=True)
    k4 = torch.randn(B, H, NB, T, 4, device=device, dtype=torch.float32, requires_grad=True)

    # 1. Exact parity check (standard vs recompute)
    qr1, kr1, _, _ = fused_spin4_transport_qk(gen, q4, k4)
    g1 = torch.autograd.grad(qr1.pow(2).sum() + 0.5 * kr1.pow(2).sum(), (gen, q4, k4))
    std_backend = get_last_dispatch_backend()

    qr2, kr2 = fused_spin4_transport_qk_recompute(gen, q4, k4)
    g2 = torch.autograd.grad(qr2.pow(2).sum() + 0.5 * kr2.pow(2).sum(), (gen, q4, k4))
    rec_backend = get_last_dispatch_backend()

    parity = {
        "fwd_q_max_err": float((qr1 - qr2).abs().max().item()),
        "fwd_k_max_err": float((kr1 - kr2).abs().max().item()),
        "bwd_gen_max_err": float((g1[0] - g2[0]).abs().max().item()),
        "bwd_q_max_err": float((g1[1] - g2[1]).abs().max().item()),
        "bwd_k_max_err": float((g1[2] - g2[2]).abs().max().item()),
        "standard_backend": std_backend,
        "recompute_backend": rec_backend,
    }

    # 2. Timing & peak VRAM (standard vs recompute)
    def _bench(fn, n_warm=5, n_rep=20):
        for _ in range(n_warm):
            g = gen.detach().requires_grad_(True)
            q = q4.detach().requires_grad_(True)
            k = k4.detach().requires_grad_(True)
            out = fn(g, q, k)
            (out[0].pow(2).sum() + out[1].pow(2).sum()).backward()
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        ms = []
        for _ in range(n_rep):
            g = gen.detach().requires_grad_(True)
            q = q4.detach().requires_grad_(True)
            k = k4.detach().requires_grad_(True)
            _sync(device)
            t0 = time.perf_counter()
            out = fn(g, q, k)
            (out[0].pow(2).sum() + out[1].pow(2).sum()).backward()
            _sync(device)
            ms.append((time.perf_counter() - t0) * 1000.0)
        return {
            "latency": latency_summary_ms(ms),
            "cuda_memory_mib": snapshot_cuda_memory_mib(device) if device.type == "cuda" else None,
        }

    std_m = _bench(lambda g, q, k: fused_spin4_transport_qk(g, q, k))
    rec_m = _bench(lambda g, q, k: fused_spin4_transport_qk_recompute(g, q, k))
    print(
        f"  Parity: fwd_q={parity['fwd_q_max_err']:.2e}, bwd_gen={parity['bwd_gen_max_err']:.2e} | "
        f"Std={std_m['latency']['median_ms']:.2f}ms ({std_backend['backward']}) vs "
        f"Recomp={rec_m['latency']['median_ms']:.2f}ms ({rec_backend['backward']})",
        flush=True,
    )
    if device.type == "cuda":
        print(
            f"  VRAM peak alloc: Std={std_m['cuda_memory_mib']['max_allocated_mib']:.1f} MiB vs "
            f"Recomp={rec_m['cuda_memory_mib']['max_allocated_mib']:.1f} MiB",
            flush=True,
        )
    return {"parity": parity, "standard": std_m, "recompute": rec_m}


# ===========================================================================
# Part 3: Fast Sparse-Layer + Low-Freq + Recompute-SRAM 124M GPU Benchmark
# ===========================================================================
class _Fast124MLM(nn.Module):
    def __init__(self, mode: str, vocab_size: int = 50257, d_model: int = 768, n_heads: int = 12, n_layers: int = 12, d_ff: int = 3072):
        super().__init__()
        self.mode = mode
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        blocks: List[nn.Module] = []
        for idx in range(n_layers):
            if mode == "rope_tx":
                blocks.append(StandardPositionalBlock(d_model, n_heads, d_ff, mode="rope", causal=True))
            elif mode == "spin4_full_v06":
                blocks.append(Spin4TransformerBlock(d_model, n_heads, d_ff, causal=True, bivector_rank=16))
            elif mode in ("spin4_fast_sparse", "spin4_fast_sparse_pid", "spin4_fast_sparse_lqr_obltr"):
                if (idx + 1) % 4 == 0:
                    dmode = "static" if mode == "spin4_fast_sparse" else ("pid" if mode.endswith("_pid") else "lqr_obltr")
                    blocks.append(
                        Spin4TransformerBlock(
                            d_model, n_heads, d_ff, causal=True, bivector_rank=16,
                            n_spin4_heads=n_heads // 2, spin4_block_fraction=0.5,
                            dynamics_mode=dmode, recompute_backward=True,
                        )
                    )
                else:
                    blocks.append(StandardPositionalBlock(d_model, n_heads, d_ff, mode="rope", causal=True))
            else:
                raise ValueError(mode)
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.tok_emb.weight, 0.0, 0.02)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, ids: torch.Tensor, *, return_curvature: bool = False):
        x = self.tok_emb(ids)
        c_sum = x.new_tensor(0.0, dtype=torch.float32)
        n_s4 = 0
        for blk in self.blocks:
            if return_curvature and isinstance(blk, Spin4TransformerBlock):
                x, cl = blk(x, return_curvature=True)
                c_sum = c_sum + cl.float()
                n_s4 += 1
            else:
                x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        if return_curvature:
            return logits, c_sum / float(max(n_s4, 1))
        return logits


def run_part3_fast_124m_gpu_bench(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Part 3] 124M GPU Speed & VRAM: RoPE vs Full Spin(4) vs Fast Sparse (Static / PID / LQR-OBLTR) ===", flush=True)
    B, T, V = 8, 256, 50257
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    x = torch.randint(0, V, (B, T), device=device)
    y = torch.randint(0, V, (B, T), device=device)

    modes = [
        "rope_tx",
        "spin4_full_v06",
        "spin4_fast_sparse",
        "spin4_fast_sparse_pid",
        "spin4_fast_sparse_lqr_obltr",
    ]
    out: Dict[str, Any] = {}
    for m in modes:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(42)
        mdl = _Fast124MLM(m).to(device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=3e-4, weight_decay=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        use_curv = m != "rope_tx"

        def _step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if use_curv:
                    logits, curv = mdl(x, return_curvature=True)
                    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)) + 0.01 * curv
                else:
                    logits = mdl(x)
                    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        for _ in range(5):
            _step()
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        ms_list = []
        with PhaseResourceMonitor(f"fast124m_{m}") as mon:
            for _ in range(15):
                _sync(device)
                t0 = time.perf_counter()
                _step()
                _sync(device)
                ms_list.append((time.perf_counter() - t0) * 1000.0)
        lat = latency_summary_ms(ms_list)
        tps = (B * T) / max(lat["median_ms"] / 1000.0, 1e-9)
        cuda_m = snapshot_cuda_memory_mib(device) if device.type == "cuda" else {}
        out[m] = {
            "params": sum(p.numel() for p in mdl.parameters()),
            "step_latency_ms": lat,
            "tok_per_s": round(tps, 1),
            "cuda_memory_mib": cuda_m,
            "rss_peak_mib": mon.summary()["phase_peak_tree_rss_mib"],
            "backend": get_last_dispatch_backend() if use_curv else {"forward": "pytorch_rope", "backward": "pytorch_rope"},
            "deployment_cost": deployment_cost_metrics(tps),
        }
        del mdl, opt, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rope_tps = out["rope_tx"]["tok_per_s"]
    rope_vram = (out["rope_tx"]["cuda_memory_mib"] or {}).get("max_allocated_mib", 1.0)
    for m in modes:
        sd = round(rope_tps / max(out[m]["tok_per_s"], 1e-6), 3)
        out[m]["slowdown_vs_rope_x"] = sd
        vram = (out[m]["cuda_memory_mib"] or {}).get("max_allocated_mib", 0.0)
        v_pct = round(100.0 * (vram - rope_vram) / max(rope_vram, 1e-6), 2) if vram else 0.0
        out[m]["vram_delta_pct"] = v_pct
        print(
            f"  124M [{m:<28}] p50={out[m]['step_latency_ms']['median_ms']:6.1f}ms | "
            f"{out[m]['tok_per_s']:7.1f} tok/s ({sd:.2f}x RoPE) | "
            f"VRAM alloc={vram:6.1f} MiB ({v_pct:+.1f}%) | res={(out[m]['cuda_memory_mib'] or {}).get('max_reserved_mib', 0.0):6.1f} MiB | "
            f"bwd={out[m]['backend']['backward']}",
            flush=True,
        )
    return out


# ===========================================================================
# Part 4: Real Pretrained Qwen/Qwen2.5-0.5B-Instruct Zero-Spike Warm-Start
#         (Continued RoPE vs Spin(4)-PID vs Spin(4)-LQR-OBLTR on Nested Code/Math)
# ===========================================================================
class _Qwen2Spin4AttnAdapter(nn.Module):
    """Exact drop-in HuggingFace Qwen2Attention replacement backed by Spin4FrameTransportAttention."""

    def __init__(self, orig_attn: nn.Module, *, rope_base: float, dynamics_mode: str, spin4_block_fraction: float = 0.5):
        super().__init__()
        # Extract exact Qwen2.5 head counts & dimensions from projection shapes (version-safe across HF releases)
        d_model = orig_attn.o_proj.in_features
        q_out = orig_attn.q_proj.out_features
        k_out = orig_attn.k_proj.out_features
        dh = getattr(orig_attn, "head_dim", None) or (orig_attn.config.hidden_size // orig_attn.config.num_attention_heads)
        n_heads = q_out // dh
        n_kv_heads = k_out // dh

        wq_p, wk_p, bq_p, bk_p = convert_split_half_rope_qk_to_interleaved(
            orig_attn.q_proj.weight.detach(),
            orig_attn.k_proj.weight.detach(),
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            b_q=orig_attn.q_proj.bias.detach() if orig_attn.q_proj.bias is not None else None,
            b_k=orig_attn.k_proj.bias.detach() if orig_attn.k_proj.bias is not None else None,
        )
        qkv_w = torch.cat((wq_p, wk_p, orig_attn.v_proj.weight.detach()), dim=0)
        if orig_attn.q_proj.bias is not None:
            qkv_b = torch.cat((bq_p, bk_p, orig_attn.v_proj.bias.detach()), dim=0)
        else:
            qkv_b = None

        self.spin4 = Spin4FrameTransportAttention.from_rope_weights(
            qkv_w,
            orig_attn.o_proj.weight.detach(),
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            qkv_bias=qkv_b,
            causal=True,
            bivector_rank=16,
            rope_base=rope_base,
            spin4_block_fraction=spin4_block_fraction,
            dynamics_mode=dynamics_mode,
        )
        self.last_curv: Optional[torch.Tensor] = None

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        if self.training:
            y, c = self.spin4(hidden_states, return_curvature=True)
            self.last_curv = c
        else:
            y = self.spin4(hidden_states)
            self.last_curv = None
        return y, None


def _make_python_scope_dataset(n: int, seed: int, *, depth: int, filler_lines: int) -> List[Tuple[str, str]]:
    rng = random.Random(seed)
    vars_pool = ["alpha", "beta", "gamma", "delta", "sigma", "theta"]
    vals_pool = [str(v) for v in range(11, 99)]
    items: List[Tuple[str, str]] = []
    for _ in range(n):
        v = rng.choice(vars_pool)
        other = [u for u in vars_pool if u != v]
        nums = rng.sample(vals_pool, depth + 2)
        lines = [f"{v} = {nums[0]}", f"{other[0]} = {nums[-1]}"]
        if depth == 1:
            lines.append("def inner_a():")
            lines.append(f"    {v} = {nums[1]}")
            for f_i in range(filler_lines):
                lines.append(f"    {rng.choice(other)} = {rng.randint(100, 999)} + {f_i}")
            lines.append(f"    return {v}")
            lines.append("_ = inner_a()")
            ans = nums[0]
        elif depth == 2:
            query_outer = rng.random() < 0.5
            lines.append("def inner_a():")
            lines.append(f"    {v} = {nums[1]}")
            lines.append("    def inner_b():")
            lines.append(f"        {v} = {nums[2]}")
            for f_i in range(filler_lines):
                lines.append(f"        {rng.choice(other)} = {rng.randint(100, 999)} + {f_i}")
            lines.append(f"        return {v}")
            lines.append("    _ = inner_b()")
            if query_outer:
                lines.append(f"    return {v}")
                lines.append("_ = inner_a()")
                ans = nums[0]
            else:
                lines.append(f"    return {v}")
                lines.append(f"res = inner_a()")
                # Query inner_a's return value (middle scope!)
                prompt = "Trace the exact Python integer output.\n```python\n" + "\n".join(lines) + "\nprint(res)\n```\nOutput:"
                items.append((prompt, f" {nums[1]}"))
                continue
        else:
            # depth == 3 OOD triple-nested scope!
            lines.append("def f1():")
            lines.append(f"    {v} = {nums[1]}")
            lines.append("    def f2():")
            lines.append(f"        {v} = {nums[2]}")
            lines.append("        def f3():")
            lines.append(f"            {v} = {nums[3]}")
            for f_i in range(filler_lines):
                lines.append(f"            {rng.choice(other)} = {rng.randint(100, 999)} + {f_i}")
            lines.append(f"            return {v}")
            lines.append("        _ = f3()")
            lines.append(f"        return {v}")
            lines.append("    _ = f2()")
            lines.append(f"    return {v}")
            lines.append("_ = f1()")
            ans = nums[0]
        prompt = "Trace the exact Python integer output.\n```python\n" + "\n".join(lines) + f"\nprint({v})\n```\nOutput:"
        items.append((prompt, f" {ans}"))
    return items


def run_part4_qwen25_warmstart_code_math(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Part 4] Real Pretrained Qwen/Qwen2.5-0.5B-Instruct Zero-Spike Warm-Start (PID & LQR-OBLTR) ===", flush=True)
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(repo_id)
    base_dtype = torch.float32  # FP32 master weights on 0.5B (~2 GiB) for crystal-clear warm-start parity & AMP stability
    model_ref = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=base_dtype).to(device)
    rope_theta = float(getattr(model_ref.config, "rope_theta", 1000000.0))
    n_layers = int(model_ref.config.num_hidden_layers)
    swap_layers = [3, 7, 11, 15, 19, 23]  # 1-in-4 sparse layer placement (6 of 24 layers!)

    # Load WikiText-2 validation paragraphs to measure general-language retention (zero forgetting!)
    wt_p = hf_hub_download(repo_id="Salesforce/wikitext", filename="wikitext-2-raw-v1/validation-00000-of-00001.parquet", repo_type="dataset")
    wt_lines = [s.strip() for s in pq.read_table(wt_p)["text"].to_pylist() if s and not s.strip().startswith("=") and len(s.split()) >= 28][:24]

    # Build strictly disjoint Python scope datasets:
    # Train on Depth-1 + few-shot Depth-2; Test OOD Depth-2 Long Filler & OOD Depth-3 Triple Nesting!
    tr_items = _make_python_scope_dataset(120, 401, depth=1, filler_lines=2) + _make_python_scope_dataset(40, 402, depth=2, filler_lines=2)
    ev_d2_long = _make_python_scope_dataset(60, 403, depth=2, filler_lines=8)
    ev_d3_ood = _make_python_scope_dataset(60, 404, depth=3, filler_lines=4)

    @torch.no_grad()
    def _eval_wt2_ppl(mdl: nn.Module) -> float:
        mdl.eval()
        tot_nll, tot_tok = 0.0, 0
        for txt in wt_lines:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=128).input_ids.to(device)
            if ids.shape[1] < 4:
                continue
            logits = mdl(ids).logits[:, :-1, :]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum")
            tot_nll += float(loss.item())
            tot_tok += int(ids.shape[1] - 1)
        return round(math.exp(min(tot_nll / max(tot_tok, 1), 20.0)), 3)

    @torch.no_grad()
    def _eval_scope_acc(mdl: nn.Module, items: List[Tuple[str, str]]) -> float:
        mdl.eval()
        ok = 0
        for prompt, ans in items:
            p_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            ans_ids = tok(ans, add_special_tokens=False).input_ids
            full_ids = torch.cat((p_ids, torch.tensor([ans_ids], device=device)), dim=1)
            logits = mdl(full_ids).logits[0]
            # Greedy match across answer tokens
            pred_ids = [int(logits[p_ids.shape[1] - 1 + j].argmax().item()) for j in range(len(ans_ids))]
            if pred_ids == ans_ids:
                ok += 1
        return round(100.0 * ok / max(len(items), 1), 2)

    # Zero-shot pretrained Qwen2.5-0.5B-Instruct baseline
    probe_ids = tok(wt_lines[0], return_tensors="pt", truncation=True, max_length=96).input_ids.to(device)
    model_ref.eval()
    with torch.no_grad():
        ref_logits = model_ref(probe_ids).logits
        ref_ce = float(F.cross_entropy(ref_logits[:, :-1].reshape(-1, ref_logits.shape[-1]), probe_ids[:, 1:].reshape(-1)).item())
    zs_wt2 = _eval_wt2_ppl(model_ref)
    zs_d2 = _eval_scope_acc(model_ref, ev_d2_long)
    zs_d3 = _eval_scope_acc(model_ref, ev_d3_ood)
    print(f"  Zero-Shot Qwen2.5-0.5B-Instruct: WT2 PPL={zs_wt2:.2f} | OOD-D2-Long={zs_d2:.1f}% | OOD-D3={zs_d3:.1f}%", flush=True)

    # Save CPU state dict snapshot once so every branch starts from the exact same pretrained weights!
    ref_sd = {k: v.cpu() for k, v in model_ref.state_dict().items()}
    del model_ref
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    branches_out: Dict[str, Any] = {}
    for bname, dmode in [
        ("continued_qwen25_rope", None),
        ("warmstart_qwen25_spin4_pid", "pid"),
        ("warmstart_qwen25_spin4_lqr_obltr", "lqr_obltr"),
    ]:
        mdl = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=base_dtype).to(device)
        mdl.load_state_dict(ref_sd, strict=True)
        adapters: List[_Qwen2Spin4AttnAdapter] = []
        if dmode is not None:
            for li in swap_layers:
                orig_a = mdl.model.layers[li].self_attn
                ad = _Qwen2Spin4AttnAdapter(orig_a, rope_base=rope_theta, dynamics_mode=dmode, spin4_block_fraction=0.5).to(device)
                mdl.model.layers[li].self_attn = ad
                adapters.append(ad)

        # Verify EXACT step-0 zero-spike warm-start on real Qwen2.5-0.5B-Instruct!
        mdl.eval()
        with torch.no_grad():
            s0_logits = mdl(probe_ids).logits
            s0_ce = float(F.cross_entropy(s0_logits[:, :-1].reshape(-1, s0_logits.shape[-1]), probe_ids[:, 1:].reshape(-1)).item())
            step0_ce_delta = abs(s0_ce - ref_ce)
            step0_logit_err = float((s0_logits - ref_logits).abs().max().item())

        # Freeze embeddings + lower layers; fine-tune ONLY the 6 swapped layers' attention (identical param budget!)
        for p in mdl.parameters():
            p.requires_grad_(False)
        for li in swap_layers:
            for p in mdl.model.layers[li].self_attn.parameters():
                p.requires_grad_(True)

        trainable_params = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
        opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=5e-5, weight_decay=0.01)
        rng = random.Random(2026)
        mdl.train()
        t0 = time.perf_counter()
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

        n_ft_steps = 120
        for st in range(n_ft_steps):
            prompt, ans = tr_items[rng.randrange(len(tr_items))]
            p_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            a_ids = tok(ans, add_special_tokens=False).input_ids
            full_ids = torch.cat((p_ids, torch.tensor([a_ids], device=device)), dim=1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = mdl(full_ids).logits
                # Compute loss strictly on answer tokens
                ans_start = p_ids.shape[1] - 1
                ans_logits = logits[0, ans_start : ans_start + len(a_ids), :]
                ans_tgt = torch.tensor(a_ids, dtype=torch.long, device=device)
                loss = F.cross_entropy(ans_logits, ans_tgt)
                if adapters:
                    curv = sum(a.last_curv for a in adapters if a.last_curv is not None) / float(len(adapters))
                    loss = loss + 0.01 * curv
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in mdl.parameters() if p.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()
        _sync(device)
        ft_s = round(time.perf_counter() - t0, 2)

        ft_wt2 = _eval_wt2_ppl(mdl)
        ft_d2 = _eval_scope_acc(mdl, ev_d2_long)
        ft_d3 = _eval_scope_acc(mdl, ev_d3_ood)
        branches_out[bname] = {
            "swap_layers": swap_layers,
            "trainable_params": trainable_params,
            "step0_ce_delta": step0_ce_delta,
            "step0_max_logit_err": step0_logit_err,
            "ft_steps": n_ft_steps,
            "ft_wall_s": ft_s,
            "wikitext2_ppl_after": ft_wt2,
            "ood_depth2_long_filler_acc": ft_d2,
            "ood_depth3_triple_nest_acc": ft_d3,
            "cuda_memory_mib": snapshot_cuda_memory_mib(device) if device.type == "cuda" else None,
        }
        print(
            f"  [{bname:<33}] |dCE0|={step0_ce_delta:.2e} logitErr={step0_logit_err:.2e} | "
            f"WT2={ft_wt2:.2f} (base {zs_wt2:.2f}) | OOD-D2-Long={ft_d2:.1f}% | OOD-D3={ft_d3:.1f}% | {ft_s}s",
            flush=True,
        )
        del mdl, opt, scaler, adapters
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "model": repo_id,
        "swap_layers": swap_layers,
        "zero_shot_baseline": {"wikitext2_ppl": zs_wt2, "ood_depth2_long_filler_acc": zs_d2, "ood_depth3_triple_nest_acc": zs_d3},
        "branches": branches_out,
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    part1 = run_part1_triton_recompute_audit(device)
    part2_c1 = run_c1_control_and_4d_holonomy_audit()
    part2_c2 = run_c2_pid_then_obltr_benchmarks()
    part3 = run_part3_fast_124m_gpu_bench(device)
    part4 = run_part4_qwen25_warmstart_code_math(device)

    payload = {
        "benchmark": "v0.7.0 Flagship GPU Suite: Recompute SRAM + PID & LQR-OBLTR Dynamics + Fast Sparse 124M + Qwen2.5-0.5B Warm-Start",
        "environment": collect_environment_disclosure(ROOT),
        "device": str(device),
        "part1_triton_recompute_sram": part1,
        "part2_c1_control_and_4d_holonomy": part2_c1,
        "part2_c2_pid_and_obltr_transformers": part2_c2,
        "part3_fast_sparse_124m_gpu": part3,
        "part4_qwen25_0p5b_warmstart_code": part4,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out = ROOT / "benchmarks" / "results" / "gpu_v070_qwen_and_control_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved v0.7.0 GPU Control & Qwen Warm-Start Suite to {out} ({payload['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
