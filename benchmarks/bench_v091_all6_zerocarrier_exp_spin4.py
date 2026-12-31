#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.9.1 — All-6 Zero-Carrier Surjective Exp-Spin(4) vs. Official FLA 0.6.2 PaTH on Real Python Code.

Pre-registered in docs/PREREGISTRATION_V091_ALL6_ZEROCARRIER.md BEFORE any GPU run:
  - Directly tests the two mathematical root causes diagnosed from v0.9.0 (PARTIAL):
      1. Removing all static RoPE (6/6 heads Exp-Spin(4), zero_carrier_structural=True,
         max_bivector_delta=pi — eliminating unseen-phase collapse past T=512).
      2. Lie-algebra O(T) curvature conditioning: separate LR scale on (biv_down, biv_up),
         selected strictly on the validation split over {3e-4..4e-3} x {0.25, 1.0}.
      3. Fused Triton SRAM Exp-Spin(4) recompute kernel (mandatory pre-training CUDA parity
         gate verified against FP64 PyTorch across T in {16, 64, 512, 2048} before training).
  - Exact same cached codeparrot-clean permissive-SPDX repo-disjoint shards as v0.9.0
    (hard-verified via train/val/test SHA-256 against benchmarks/results/v090_phase_a_real_code.json).
  - Exact parameter parity: d_ff=1516 -> 29,936,904 params (-0.0004% vs rope_only 29,937,024;
    -0.012% vs official FLA-PaTH 29,940,504; strictly fewer params than both baselines).
  - Confirmatory primary endpoint (m = 1, n = 8 seeds 101..108):
      4x real-code closing-delimiter/dedent accuracy (T=2048, d>=3) vs archived 8-seed
      official FLA 0.6.2 PaTH (66.06% [65.10, 67.02]) + No-Harm 1x PPL vs archived RoPE (4.3695).

Use `--smoke` for fast local CPU verification, `--parity-only` for the mandatory CUDA Triton
Exp-Spin(4) parity gate, and `--stage lr-sweep|train-seed|aggregate` on GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_v090_code_structure_hybrid import (
    NO_HARM_CE_MARGIN,
    NO_HARM_PPL_RATIO,
    PHASE_A_LR_GRID,
    PHASE_A_SEEDS,
    _detect_fla_info,
    _eval_probes_on_file,
    evaluate_model_phase_a,
    extract_delimiter_dedent_probes,
    extract_scope_resolution_probes,
    filter_dedupe_and_split_records,
    make_gpt2_bpe_tokenizer,
    make_regex_code_tokenizer,
    tokenize_with_char_spans,
)
from spin4_transport import (
    Spin4TransformerBlock,
    build_zero_wd_param_groups,
    exp_unit_quaternion,
    fused_spin4_transport_gqa_recompute,
    fused_spin4_transport_qk_recompute,
    get_last_dispatch_backend,
    quat_parallel_prefix,
    spin4_apply,
)
from stats_ci import paired_seed_test, seed_summary_with_ci
from sys_metrics import collect_environment_disclosure

V091_BIV_LR_SCALES: Tuple[float, ...] = (0.25, 1.0)
V091_DEFAULT_V090_ARCHIVE = ROOT / "benchmarks" / "results" / "v090_phase_a_real_code.json"
V091_TIE_EQUIV_MARGIN_PP: float = 2.0  # within +-2.0 pp of FLA-PaTH = statistical tie


# =============================================================================
# 1. All-6 Zero-Carrier Surjective Exp-Spin(4) Model (29,936,904 params)
# =============================================================================
@dataclass(frozen=True)
class All6ZeroCarrierConfig:
    variant: str = "all6_exp_spin4_zc"
    vocab_size: int = 50257
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1516  # 29,936,904 params (-0.0004% vs rope_only; -0.012% vs FLA-PaTH 29,940,504)
    n_spin4_heads: int = 6
    bivector_rank: int = 16
    max_bivector_delta: float = math.pi
    rope_base: float = 10000.0
    zero_carrier_structural: bool = True
    map_type: str = "exp"


class All6ZeroCarrierLM(nn.Module):
    """Tied-embedding causal LM with 6/6 zero-RoPE surjective Exp-Spin(4) heads per layer."""

    def __init__(self, cfg: All6ZeroCarrierConfig) -> None:
        super().__init__()
        if cfg.n_spin4_heads != cfg.n_heads:
            raise ValueError(f"v0.9.1 requires all heads Exp-Spin(4): got {cfg.n_spin4_heads}/{cfg.n_heads}")
        if not cfg.zero_carrier_structural:
            raise ValueError("v0.9.1 requires zero_carrier_structural=True (zero static RoPE)")
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                Spin4TransformerBlock(
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.d_ff,
                    causal=True,
                    n_spin4_heads=cfg.n_spin4_heads,
                    spin4_block_fraction=1.0,
                    bivector_rank=cfg.bivector_rank,
                    rope_base=cfg.rope_base,
                    max_bivector_delta=cfg.max_bivector_delta,
                    map_type=cfg.map_type,
                    interaction_picture=True,
                    zero_carrier_structural=True,
                    recompute_backward=True,
                    dynamics_mode="static",
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self._init_gpt2_weights()

    def _init_gpt2_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            for name, p in blk.named_parameters():
                if name.endswith("biv_up.weight") or name.endswith("biv_down.weight"):
                    continue
                if p.ndim >= 2:
                    nn.init.normal_(p, mean=0.0, std=0.02)
                elif "ln" not in name and "bias" in name:
                    nn.init.zeros_(p)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return F.linear(x, self.tok_emb.weight)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# =============================================================================
# 2. Mandatory Pre-Training CUDA Triton Exp-Spin(4) Parity Gate
# =============================================================================
def _pytorch_fp64_exp_ref(
    gen: torch.Tensor, q4: torch.Tensor, k4: torch.Tensor, *, gqa: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 PyTorch autograd reference for surjective Exp-Spin(4) transport."""
    u_both = torch.stack((gen[..., :3], gen[..., 3:]), dim=0)
    q_both = exp_unit_quaternion(u_both)
    U_both = quat_parallel_prefix(q_both, dim=-2)
    U_l, U_r = U_both[0], U_both[1]
    k_rot = spin4_apply(U_l, U_r, k4)
    if gqa:
        q_rot = spin4_apply(U_l.unsqueeze(2), U_r.unsqueeze(2), q4)
    else:
        q_rot = spin4_apply(U_l, U_r, q4)
    return q_rot, k_rot


def run_triton_exp_parity_gate(device: torch.device) -> Dict[str, Any]:
    """Verify fused Triton SRAM Exp-Spin(4) forward & backward against FP64 PyTorch across T=16..2048.

    Checks both MHA (G=1) and GQA (G=6) kernels, covering small angles near 0, pi/2 equator flips,
    and large angles near pi. Raises RuntimeError immediately on any parity or dispatch failure.
    """
    if device.type != "cuda":
        raise RuntimeError("Triton Exp-Spin(4) parity gate requires CUDA device.")

    torch.manual_seed(20260901)
    report: Dict[str, Any] = {"device": str(device), "mha": {}, "gqa": {}, "all_passed": True}

    fwd_tol = 2e-4
    bwd_tol = 1.5e-3
    rel_tol = 2e-4

    for mode in ("mha", "gqa"):
        for T in (16, 64, 512, 2048):
            B, hs, n_blk = 2, 2, 4
            # Mix small angles (Taylor branch < 1e-4), mid angles (~1.2), and equator/south (~pi/2..pi)
            gen_cpu = torch.randn(B, hs, n_blk, T, 6, dtype=torch.float64) * 1.1
            gen_cpu[:, :, 0, :4, :] *= 1e-5  # exercise small-angle Taylor branch
            gen_cpu[:, :, 1, :4, 0] = math.pi / 2.0  # exercise equator
            gen_cpu[:, :, 2, :4, 0] = math.pi * 0.99  # exercise south pole

            k4_cpu = torch.randn(B, hs, n_blk, T, 4, dtype=torch.float64)
            if mode == "mha":
                q4_cpu = torch.randn(B, hs, n_blk, T, 4, dtype=torch.float64)
            else:
                G = 6
                q4_cpu = torch.randn(B, hs, G, n_blk, T, 4, dtype=torch.float64)
            dq_cpu = torch.randn_like(q4_cpu)
            dk_cpu = torch.randn_like(k4_cpu)

            # Exact FP64 PyTorch reference
            g_ref = gen_cpu.clone().requires_grad_(True)
            q_ref = q4_cpu.clone().requires_grad_(True)
            k_ref = k4_cpu.clone().requires_grad_(True)
            qr_ref, kr_ref = _pytorch_fp64_exp_ref(g_ref, q_ref, k_ref, gqa=(mode == "gqa"))
            loss_ref = (qr_ref * dq_cpu).sum() + (kr_ref * dk_cpu).sum()
            loss_ref.backward()

            # Fused Triton SRAM FP32 execution on CUDA
            g_cu = gen_cpu.to(device=device, dtype=torch.float32).detach().requires_grad_(True)
            q_cu = q4_cpu.to(device=device, dtype=torch.float32).detach().requires_grad_(True)
            k_cu = k4_cpu.to(device=device, dtype=torch.float32).detach().requires_grad_(True)
            if mode == "mha":
                qr_cu, kr_cu = fused_spin4_transport_qk_recompute(g_cu, q_cu, k_cu, map_type="exp")
                exp_backend = "triton_single_block_sram_recompute_exp"
            else:
                qr_cu, kr_cu = fused_spin4_transport_gqa_recompute(g_cu, q_cu, k_cu, map_type="exp")
                exp_backend = "triton_gqa_sram_recompute_exp"
            fwd_backend = get_last_dispatch_backend()["forward"]
            loss_cu = (qr_cu * dq_cpu.to(device=device, dtype=torch.float32)).sum() + (
                kr_cu * dk_cpu.to(device=device, dtype=torch.float32)
            ).sum()
            loss_cu.backward()
            bwd_backend = get_last_dispatch_backend()["backward"]

            def _errs(cu_t: torch.Tensor, ref_t: torch.Tensor) -> Tuple[float, float]:
                diff = (cu_t.detach().cpu().double() - ref_t.detach().double())
                max_abs = float(diff.abs().max().item())
                rel = float(diff.norm().item() / max(ref_t.detach().double().norm().item(), 1e-12))
                return round(max_abs, 7), round(rel, 7)

            fq_abs, fq_rel = _errs(qr_cu, qr_ref)
            fk_abs, fk_rel = _errs(kr_cu, kr_ref)
            dg_abs, dg_rel = _errs(g_cu.grad, g_ref.grad)
            dq_abs, dq_rel = _errs(q_cu.grad, q_ref.grad)
            dk_abs, dk_rel = _errs(k_cu.grad, k_ref.grad)

            # Scale absolute gradient tolerance gently for long T=2048 reverse cumsum accumulation
            t_bwd_tol = bwd_tol * (1.0 if T <= 512 else 4.0)
            passed = bool(
                fwd_backend == exp_backend
                and bwd_backend == exp_backend
                and max(fq_abs, fk_abs) <= fwd_tol
                and max(fq_rel, fk_rel) <= rel_tol
                and max(dq_abs, dk_abs) <= fwd_tol
                and dg_abs <= t_bwd_tol
                and max(dg_rel, dq_rel, dk_rel) <= rel_tol
            )
            report[mode][f"T{T}"] = {
                "fwd_backend": fwd_backend,
                "bwd_backend": bwd_backend,
                "fwd_max_abs": max(fq_abs, fk_abs),
                "fwd_rel_l2": max(fq_rel, fk_rel),
                "d_gen_max_abs": dg_abs,
                "d_gen_rel_l2": dg_rel,
                "d_qk_max_abs": max(dq_abs, dk_abs),
                "d_qk_rel_l2": max(dq_rel, dk_rel),
                "passed": passed,
            }
            if not passed:
                report["all_passed"] = False

    if not report["all_passed"]:
        raise RuntimeError(f"Fused Triton Exp-Spin(4) parity gate FAILED before training:\n{json.dumps(report, indent=2)}")
    return report


# =============================================================================
# 3. Training Loop with Exact Split Lie-Algebra LR Conditioning
# =============================================================================
def build_v091_optimizer(
    model: nn.Module,
    *,
    lr_backbone: float,
    biv_lr_scale: float,
    weight_decay: float = 0.1,
) -> torch.optim.AdamW:
    """Build AdamW with exact zero-WD protection and persistent `lr_scale` for cosine decay."""
    if biv_lr_scale <= 0.0:
        raise ValueError(f"biv_lr_scale must be > 0, got {biv_lr_scale}")
    lr_biv = float(lr_backbone) * float(biv_lr_scale)
    groups = build_zero_wd_param_groups(
        model,
        lr=float(lr_backbone),
        weight_decay=float(weight_decay),
        lr_overrides={"biv_down": lr_biv, "biv_up": lr_biv},
    )
    for pg in groups:
        pg["lr_scale"] = float(pg["lr"]) / float(lr_backbone)
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def train_v091_run(
    cfg: All6ZeroCarrierConfig,
    *,
    train_tokens: np.ndarray,
    lr_backbone: float,
    biv_lr_scale: float,
    seed: int,
    total_tokens: int = 100_000_000,
    t_train: int = 512,
    micro_batch: int = 32,
    grad_accum: int = 2,
    log_every: int = 50,
    device: torch.device,
) -> Tuple[All6ZeroCarrierLM, Dict[str, Any]]:
    """Train one v0.9.1 seed with locked v0.9.0 token budget & effective batch = 64 x 512."""
    assert micro_batch * grad_accum == 64, f"Locked effective batch is 64; got {micro_batch}*{grad_accum}"
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    use_scaler = bool(use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = All6ZeroCarrierLM(cfg).to(device)
    opt = build_v091_optimizer(
        model, lr_backbone=lr_backbone, biv_lr_scale=biv_lr_scale, weight_decay=0.1
    )

    tokens_per_step = micro_batch * grad_accum * t_train
    total_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    warmup_steps = max(1, int(0.05 * total_steps))
    n_tok = len(train_tokens)
    assert n_tok > t_train + 2, "Insufficient training tokens in shard"

    rng = np.random.default_rng(seed * 100003 + 7)  # exact same batch RNG as v0.9.0!
    offsets = np.arange(t_train + 1, dtype=np.int64)[None, :]
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    last_loss = 0.0
    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            base_lr = lr_backbone * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            base_lr = lr_backbone * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * float(pg["lr_scale"])

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            starts = rng.integers(0, n_tok - (t_train + 1), size=micro_batch, dtype=np.int64)
            batch_np = train_tokens[starts[:, None] + offsets].astype(np.int64)
            batch = torch.from_numpy(batch_np).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), batch[:, 1:].reshape(-1)) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        last_loss = step_loss

        if log_every > 0 and (step == 1 or step % log_every == 0 or step == total_steps):
            elapsed = max(time.perf_counter() - t0, 1e-6)
            tps = (step * tokens_per_step) / elapsed
            eta_min = ((total_steps - step) * tokens_per_step / max(tps, 1.0)) / 60.0
            print(
                f"[{cfg.variant} s={seed} lr={lr_backbone:.1e} biv_s={biv_lr_scale:g}] "
                f"step {step}/{total_steps} | loss={last_loss:.4f} | {tps:,.0f} tok/s | "
                f"elapsed={elapsed/60:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = max(time.perf_counter() - t0, 1e-9)
    trained_tokens = total_steps * tokens_per_step
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    return model, {
        "seed": seed,
        "lr_backbone": lr_backbone,
        "biv_lr_scale": biv_lr_scale,
        "lr_biv": lr_backbone * biv_lr_scale,
        "steps": total_steps,
        "trained_tokens": trained_tokens,
        "final_train_loss": round(last_loss, 5),
        "train_wall_s": round(wall_s, 2),
        "train_tok_per_s": round(trained_tokens / wall_s, 1),
        "train_peak_vram_mib": round(peak_vram, 2),
        "amp_dtype": str(amp_dtype) if use_amp else "float32",
        "dispatch_backend": get_last_dispatch_backend(),
    }


# =============================================================================
# 4. Locked v0.9.1 Decision Table Evaluation (m = 1 Primary vs. FLA-PaTH)
# =============================================================================
def _no_harm_test(cand_ce: Sequence[float], ref_ce: Sequence[float]) -> Dict[str, Any]:
    n = len(cand_ce)
    assert n == len(ref_ce) and n >= 2
    diffs = np.asarray(cand_ce, dtype=np.float64) - np.asarray(ref_ce, dtype=np.float64)
    mean_d = float(diffs.mean())
    sd_d = float(diffs.std(ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(0.95, df=n - 1))
    upper95 = mean_d + t_crit * se_d
    if se_d <= 1e-15:
        t_ni = float("-inf") if mean_d < NO_HARM_CE_MARGIN else float("inf")
        p_ni = 0.0 if mean_d < NO_HARM_CE_MARGIN else 1.0
    else:
        t_ni = (mean_d - NO_HARM_CE_MARGIN) / se_d
        p_ni = float(scipy_stats.t.cdf(t_ni, df=n - 1))
    return {
        "margin_ce_nats": NO_HARM_CE_MARGIN,
        "mean_delta_ce": round(mean_d, 6),
        "mean_ppl_ratio": round(math.exp(mean_d), 5),
        "upper95_delta_ce": round(upper95, 6),
        "upper95_ppl_ratio": round(math.exp(upper95), 5),
        "t_noninferiority": round(t_ni, 6),
        "p_noninferiority": round(p_ni, 6),
        "passed": bool(upper95 <= NO_HARM_CE_MARGIN),
    }


def evaluate_v091_decision(
    *,
    all6_ce_seeds: Sequence[float],
    rope_ce_seeds: Sequence[float],
    path_ce_seeds: Sequence[float],
    all6_struct4x_seeds: Sequence[float],
    rope_struct4x_seeds: Sequence[float],
    hybrid_struct4x_seeds: Sequence[float],
    path_struct4x_seeds: Sequence[float],
) -> Dict[str, Any]:
    """Evaluate the locked Part 5 (v0.9.1) decision table cleanly (m = 1 vs. FLA-PaTH)."""
    n = len(all6_struct4x_seeds)
    assert n == len(path_struct4x_seeds) == len(rope_struct4x_seeds) == len(hybrid_struct4x_seeds)

    no_harm_vs_rope = _no_harm_test(all6_ce_seeds, rope_ce_seeds)
    no_harm_vs_path = _no_harm_test(all6_ce_seeds, path_ce_seeds)

    ci_all6 = seed_summary_with_ci(all6_struct4x_seeds)
    ci_path = seed_summary_with_ci(path_struct4x_seeds)
    ci_rope = seed_summary_with_ci(rope_struct4x_seeds)
    ci_hyb = seed_summary_with_ci(hybrid_struct4x_seeds)

    vs_path = paired_seed_test(all6_struct4x_seeds, path_struct4x_seeds)
    vs_rope = paired_seed_test(all6_struct4x_seeds, rope_struct4x_seeds)
    vs_hyb = paired_seed_test(all6_struct4x_seeds, hybrid_struct4x_seeds)

    beats_path = bool(
        vs_path["mean_diff"] > 0.0
        and vs_path["p_paired_t"] < 0.05
        and vs_path["p_paired_perm_exact"] < 0.05
        and ci_all6["t_ci95_low"] > ci_path["t_ci95_high"]
    )
    ties_path = bool(
        (not beats_path)
        and abs(vs_path["mean_diff"]) <= V091_TIE_EQUIV_MARGIN_PP
        and vs_path["diff_t_ci95_low"] >= -3.5
    )
    beats_hybrid = bool(
        vs_hyb["mean_diff"] > 5.0
        and vs_hyb["p_paired_t"] < 0.05
        and vs_hyb["p_paired_perm_exact"] < 0.05
    )

    if beats_path and no_harm_vs_rope["passed"]:
        verdict = "BEAT_PATH"
    elif (beats_path or ties_path) and no_harm_vs_rope["passed"]:
        verdict = "TIE_PATH"
    elif beats_hybrid and vs_rope["mean_diff"] > 0.0:
        verdict = "CLOSED_GAP_SUB_PATH"
    else:
        verdict = "STOP"

    return {
        "n_seeds": n,
        "m_confirmatory": 1,
        "no_harm_vs_rope": no_harm_vs_rope,
        "no_harm_vs_path": no_harm_vs_path,
        "all6_vs_path_4x": vs_path,
        "all6_vs_rope_4x": vs_rope,
        "all6_vs_v090_hybrid_4x": vs_hyb,
        "cis": {
            "all6_exp_spin4_zc": ci_all6,
            "path_noconv": ci_path,
            "hybrid_exp_spin4": ci_hyb,
            "rope_only": ci_rope,
        },
        "decision": verdict,
    }


# =============================================================================
# 5. Fast Local CPU Smoke Test & CLI Stages
# =============================================================================
def run_v091_smoke_test(steps: int = 8, t_train: int = 64) -> Dict[str, Any]:
    """Fast local CPU verification of param parity, zero-carrier NoPE init, lr_scale, and training."""
    t0 = time.perf_counter()
    device = torch.device("cpu")
    torch.manual_seed(42)

    full_cfg = All6ZeroCarrierConfig()
    full_params = All6ZeroCarrierLM(full_cfg).param_count()
    assert full_params == 29_936_904, f"Expected exact 29,936,904 params, got {full_params}"
    assert full_params <= 29_940_504, "v0.9.1 must not exceed FLA-PaTH param count"

    # Verify zero-carrier structural config on every block
    full_mdl = All6ZeroCarrierLM(full_cfg)
    for blk in full_mdl.blocks:
        assert blk.attn.n_spin4_heads == 6 and blk.attn.n_rope_heads == 0
        assert blk.attn.n_rope_blocks == 0 and blk.attn.zero_carrier_structural is True
        assert blk.attn.map_type == "exp" and abs(blk.attn.max_bivector_delta - math.pi) < 1e-12
    del full_mdl

    # Build tiny local real-code smoke corpus from repo python files
    py_files = sorted((ROOT / "python" / "spin4_transport").glob("*.py"))
    raw_texts = [p.read_text(encoding="utf-8", errors="ignore") for p in py_files]
    encode_fn, vocab_size = make_regex_code_tokenizer(raw_texts, max_vocab=512)
    train_chunks: List[List[int]] = []
    eval_docs: List[Tuple[List[int], List[Dict[str, Any]], List[Dict[str, Any]], int]] = []
    for txt in raw_texts:
        ids, spans = tokenize_with_char_spans(txt, encode_fn)
        dp = extract_delimiter_dedent_probes(txt, spans)
        sp = extract_scope_resolution_probes(txt, spans, min_distance_tokens=max(8, t_train // 2))
        w0 = 0
        for p_item in sp:
            if t_train <= p_item["distance_tokens"] < 4 * t_train - 8:
                w0 = max(0, p_item["def_token_idx"] - 4)
                break
        eval_docs.append((ids, dp, sp, w0))
        for off in range(0, max(0, len(ids) - (t_train + 1)), t_train):
            train_chunks.append(ids[off : off + t_train + 1])

    smoke_cfg = All6ZeroCarrierConfig(
        vocab_size=vocab_size, d_model=48, n_layers=2, n_heads=6, d_ff=72, n_spin4_heads=6, bivector_rank=8
    )
    torch.manual_seed(101)
    model = All6ZeroCarrierLM(smoke_cfg).to(device)
    opt = build_v091_optimizer(model, lr_backbone=3e-3, biv_lr_scale=0.25, weight_decay=0.1)
    losses: List[float] = []
    for st in range(steps):
        base_lr = 3e-3 * (0.5 + 0.5 * math.cos(math.pi * st / max(1, steps)))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * float(pg["lr_scale"])
        batch = torch.tensor(
            train_chunks[(st * 4) % (len(train_chunks) - 4) : (st * 4) % (len(train_chunks) - 4) + 4],
            dtype=torch.long,
            device=device,
        )
        opt.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), batch[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    model.eval()
    d_hits = d_tot = s_hits = s_tot = 0
    for ids, dp, sp, w0 in eval_docs:
        r4 = _eval_probes_on_file(model, ids, dp, sp, max_len=4 * t_train, min_pos=t_train, device=device, window_start=w0)
        d_hits += r4["delim_hits"]
        d_tot += r4["delim_total"]
        s_hits += r4["scope_hits"]
        s_tot += r4["scope_total"]

    return {
        "mode": "v091_smoke_test_only",
        "full_scale_params": full_params,
        "smoke_params": model.param_count(),
        "loss_step0": round(losses[0], 4),
        "loss_final": round(losses[-1], 4),
        "loss_decreased": bool(losses[-1] < losses[0]),
        "probe_4x_delim_d3_n": d_tot,
        "probe_4x_scope_n": s_tot,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def _verify_dataset_matches_v090(data_dir: Path, v090_archive: Path) -> Dict[str, Any]:
    card = json.loads((data_dir / "dataset_card.json").read_text(encoding="utf-8"))
    v090 = json.loads(v090_archive.read_text(encoding="utf-8"))
    exp_sha = v090["dataset_card"]["shard_sha256"]
    got_sha = card["shard_sha256"]
    if got_sha != exp_sha:
        raise RuntimeError(f"Dataset shard SHA-256 mismatch vs v0.9.0! got={got_sha} expected={exp_sha}")
    return card


def main() -> int:
    ap = argparse.ArgumentParser(description="v0.9.1 All-6 Zero-Carrier Exp-Spin(4) real-code harness")
    ap.add_argument("--smoke", action="store_true", help="Fast local CPU smoke test")
    ap.add_argument("--parity-only", action="store_true", help="Run mandatory CUDA Triton Exp-Spin(4) parity gate")
    ap.add_argument("--stage", type=str, default="", choices=["", "lr-sweep", "train-seed", "aggregate"])
    ap.add_argument("--data-dir", type=str, default="docs_local/v090_data")
    ap.add_argument("--work-dir", type=str, default="docs_local/v091_runs")
    ap.add_argument("--v090-archive", type=str, default=str(V091_DEFAULT_V090_ARCHIVE))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--biv-lr-scale", type=float, default=0.25)
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--confirm-owner-approval", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.smoke:
        print(json.dumps(run_v091_smoke_test(), indent=2))
        return 0

    if args.parity_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rep = run_triton_exp_parity_gate(dev)
        print(json.dumps(rep, indent=2))
        return 0

    if args.stage in ("lr-sweep", "train-seed"):
        if not args.confirm_owner_approval:
            raise SystemExit("Confirmatory GPU execution requires --confirm-owner-approval.")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        _ = collect_environment_disclosure(repo_root=ROOT, require_clean_git=True)
        parity_report = run_triton_exp_parity_gate(dev)
        print("[v0.9.1] Mandatory Triton Exp-Spin(4) CUDA parity gate PASSED.", flush=True)

        data_dir = Path(args.data_dir)
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        _verify_dataset_matches_v090(data_dir, Path(args.v090_archive))

        if args.micro_batch <= 0 or args.grad_accum <= 0:
            vram_gib = torch.cuda.get_device_properties(dev).total_memory / float(1024 ** 3) if dev.type == "cuda" else 0.0
            mb = 32 if vram_gib >= 20.0 else 16
            ga = 64 // mb
        else:
            mb, ga = args.micro_batch, args.grad_accum
        print(f"[v0.9.1] device={dev} | amp={amp_dtype} | micro_batch={mb} x grad_accum={ga} (eff=64)", flush=True)

        train_tok = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
        val_tok = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
        test_tok = np.memmap(data_dir / "test.bin", dtype=np.uint16, mode="r")
        test_recs = [
            json.loads(l) for l in (data_dir / "test_code_files.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        enc_fn, _, _ = make_gpt2_bpe_tokenizer()
        cfg = All6ZeroCarrierConfig()

        if args.stage == "lr-sweep":
            partial_p = work_dir / "lr_sweep_all6_exp_spin4_zc_partial.json"
            done_map: Dict[Tuple[float, float], Dict[str, Any]] = {}
            if partial_p.exists():
                for prev in json.loads(partial_p.read_text(encoding="utf-8")).get("grid", []):
                    done_map[(float(prev["lr_backbone"]), float(prev["biv_lr_scale"]))] = prev
                print(f"[lr-sweep v0.9.1] Resuming with {len(done_map)}/{len(PHASE_A_LR_GRID)*len(V091_BIV_LR_SCALES)} cached", flush=True)

            rows: List[Dict[str, Any]] = []
            for biv_s in V091_BIV_LR_SCALES:
                for lr in PHASE_A_LR_GRID:
                    key = (float(lr), float(biv_s))
                    if key in done_map:
                        rows.append(done_map[key])
                        print(f"[lr-sweep v0.9.1] SKIP cached lr={lr:.1e} biv_s={biv_s:g} -> val_ppl={done_map[key]['val_ppl']}", flush=True)
                        continue
                    mdl, tr_meta = train_v091_run(
                        cfg,
                        train_tokens=train_tok,
                        lr_backbone=float(lr),
                        biv_lr_scale=float(biv_s),
                        seed=9999,
                        total_tokens=15_000_000,
                        micro_batch=mb,
                        grad_accum=ga,
                        log_every=args.log_every,
                        device=dev,
                    )
                    ev = evaluate_model_phase_a(
                        mdl, test_tokens=val_tok, test_code_records=[], encode_fn=enc_fn, n_ppl_chunks=500, device=dev, amp_dtype=amp_dtype
                    )
                    del mdl
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    row = {"val_ce_nats": ev["eval_1x_ce_nats"], "val_ppl": ev["eval_1x_ppl"], **tr_meta}
                    rows.append(row)
                    partial_p.write_text(json.dumps({"variant": cfg.variant, "grid": rows}, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"[lr-sweep v0.9.1] DONE lr={lr:.1e} biv_s={biv_s:g} -> val_ce={row['val_ce_nats']:.4f} "
                        f"(PPL={row['val_ppl']:.2f}) | {row['train_tok_per_s']:,.0f} tok/s",
                        flush=True,
                    )

            best = min(rows, key=lambda r: r["val_ce_nats"])
            res = {
                "stage": "lr_sweep",
                "variant": cfg.variant,
                "config": asdict(cfg),
                "parity_gate": parity_report,
                "fla_status": _detect_fla_info(),
                "environment": collect_environment_disclosure(repo_root=ROOT, require_clean_git=True, config=asdict(cfg)),
                "selected_lr_backbone": best["lr_backbone"],
                "selected_biv_lr_scale": best["biv_lr_scale"],
                "interior_lr_optimum": best["lr_backbone"] not in (PHASE_A_LR_GRID[0], PHASE_A_LR_GRID[-1]),
                "grid": rows,
            }
            out_p = work_dir / "lr_sweep_all6_exp_spin4_zc.json"
            out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {out_p} | lr={best['lr_backbone']} | biv_scale={best['biv_lr_scale']} | interior={res['interior_lr_optimum']}", flush=True)
            return 0

        # stage == "train-seed"
        mdl, tr_meta = train_v091_run(
            cfg,
            train_tokens=train_tok,
            lr_backbone=args.lr,
            biv_lr_scale=args.biv_lr_scale,
            seed=args.seed,
            total_tokens=100_000_000,
            micro_batch=mb,
            grad_accum=ga,
            log_every=args.log_every,
            device=dev,
        )
        ev = evaluate_model_phase_a(
            mdl, test_tokens=test_tok, test_code_records=test_recs, encode_fn=enc_fn, n_ppl_chunks=2000, device=dev, amp_dtype=amp_dtype
        )
        res = {
            "stage": "train_seed",
            "variant": cfg.variant,
            "config": asdict(cfg),
            "params": mdl.param_count(),
            "parity_gate_passed": True,
            "fla_status": _detect_fla_info(),
            "environment": collect_environment_disclosure(
                repo_root=ROOT,
                require_clean_git=True,
                config={**asdict(cfg), "seed": args.seed, "lr_backbone": args.lr, "biv_lr_scale": args.biv_lr_scale},
            ),
            "train": tr_meta,
            "eval": ev,
        }
        out_p = work_dir / f"seed_{cfg.variant}_s{args.seed}.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote {out_p} | 1x_PPL={ev['eval_1x_ppl']} | 4x_d3={ev['primary_struct_4x_d3_acc_pct']}% | "
            f"4x_scope={ev['horizons']['4x']['scope_acc_pct']}% | inf={ev['inference_tok_per_s']:,.0f} tok/s",
            flush=True,
        )
        return 0

    if args.stage == "aggregate":
        work_dir = Path(args.work_dir)
        data_dir = Path(args.data_dir)
        v090_path = Path(args.v090_archive)
        card = _verify_dataset_matches_v090(data_dir, v090_path)
        v090 = json.loads(v090_path.read_text(encoding="utf-8"))
        all6_rows = [
            json.loads((work_dir / f"seed_all6_exp_spin4_zc_s{s}.json").read_text(encoding="utf-8"))
            for s in PHASE_A_SEEDS
        ]
        decision = evaluate_v091_decision(
            all6_ce_seeds=[r["eval"]["eval_1x_ce_nats"] for r in all6_rows],
            rope_ce_seeds=[r["eval"]["eval_1x_ce_nats"] for r in v090["models"]["rope_only"]],
            path_ce_seeds=[r["eval"]["eval_1x_ce_nats"] for r in v090["models"]["path_noconv"]],
            all6_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in all6_rows],
            rope_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in v090["models"]["rope_only"]],
            hybrid_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in v090["models"]["hybrid_exp_spin4"]],
            path_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in v090["models"]["path_noconv"]],
        )
        out = {
            "benchmark": "v091_all6_zerocarrier_exp_spin4_real_code",
            "dataset_card": card,
            "v090_baseline_source": str(v090_path.name),
            "lr_sweep": json.loads((work_dir / "lr_sweep_all6_exp_spin4_zc.json").read_text(encoding="utf-8")),
            "models": {
                "all6_exp_spin4_zc": all6_rows,
                "v090_path_noconv_ref": v090["models"]["path_noconv"],
                "v090_hybrid_exp_spin4_ref": v090["models"]["hybrid_exp_spin4"],
                "v090_rope_only_ref": v090["models"]["rope_only"],
            },
            "decision_table": decision,
        }
        out_p = Path(args.out) if args.out else ROOT / "benchmarks" / "results" / "v091_all6_zerocarrier_exp_spin4.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_p} | Decision={decision['decision']}", flush=True)
        return 0

    print("Specify --smoke, --parity-only, or --stage lr-sweep|train-seed|aggregate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
