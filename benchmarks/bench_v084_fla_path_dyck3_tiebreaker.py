#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Step A (v0.8.4): Official-Kernel FLA-PaTH Rerun of the 20-Seed Dyck-3 Tiebreaker.

Pre-registered in docs/PREREGISTRATION_STEP_A_FLA_PATH.md BEFORE any GPU execution:
  1. Verifies official `flash-linear-attention` (`fla`) installation, pinning exact version
     and package metadata (`fla_status.installed = True`); refuses confirmatory execution
     if FLA is missing (ZERO silent fallback).
  2. Runs a mandatory pre-training forward + backward parity check between our PyTorch
     `PaTHAttentionBlock` / `path_attention_exact` and official `fla.layers.path_attn.PaTHAttention`
     / `fla.ops.path_attn.parallel.parallel_path_attn` on fixed random inputs at
     `d_model=48, n_heads=3, head_dim=16` (FLA hard-asserts `head_dim in [16, 32, 64, 128]`),
     aborting before training if parity tolerances are exceeded.
  3. Runs the exact v0.8.3 20-seed Dyck-3 protocol (`m = 1`, seeds 101..120, 500 items/length,
     LR grid {1e-3, 2e-3, 4e-3, 8e-3, 1.2e-2, 1.6e-2} tuned on disjoint validation seed 9999):
       - `spin4_exp`       (2L, d=48, H=3, dh=16, d_ff=96  -> 41,232 params)
       - `fla_path_noconv` (2L, d=48, H=3, dh=16, d_ff=87  -> 41,364 params, primary m=1)
       - `fla_path_conv`   (2L, d=48, H=3, dh=16, d_ff=86, conv_size=3 -> 41,458 params, secondary descriptive)
  4. Evaluates the locked decision table: CONFIRM / ATTENUATED / REVERSED.

Use `--check-only` locally on CPU to verify parameter parity and decision logic without GPU.
Confirmatory `--run-gpu` requires official FLA + CUDA GPU and explicit owner approval.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import Spin4TransformerBlock, build_zero_wd_param_groups
from baselines_frontier import PaTHAttentionBlock, path_attention_exact
from bench_v080_standard_state_tracking import (
    DYCK_STACK_VOCAB,
    _collate_dyck_stack,
    _sample_dyck3_stack_top,
    _set_seed,
)
from bench_v081_part2_fair_baselines import _build_part2_block, _sync
from stats_ci import format_mean_ci, paired_seed_test, seed_summary_with_ci
from sys_metrics import collect_environment_disclosure

STEP_A_LR_GRID: Tuple[float, ...] = (1e-3, 2e-3, 4e-3, 8e-3, 1.2e-2, 1.6e-2)
STEP_A_SEEDS: Tuple[int, ...] = tuple(range(101, 121))
STEP_A_D_MODEL: int = 48
STEP_A_N_HEADS: int = 3   # head_dim = 16 in FLA's required {16, 32, 64, 128}
STEP_A_N_LAYERS: int = 2
STEP_A_DFF: Dict[str, int] = {
    "spin4_exp": 96,        # exact 41,232 params
    "fla_path_noconv": 87,  # exact 41,364 params (+0.32%, >= spin4_exp)
    "fla_path_conv": 86,    # exact 41,458 params (+0.55%, >= spin4_exp, secondary descriptive)
}


# =============================================================================
# 1. Official FLA Detection (Zero Silent Fallbacks)
# =============================================================================
def detect_fla_status() -> Dict[str, Any]:
    """Inspect official flash-linear-attention installation, version, and PaTH symbols."""
    info: Dict[str, Any] = {
        "installed": False,
        "version": None,
        "distribution_name": None,
        "direct_url": None,
        "fla_file": None,
        "path_attn_class": None,
        "parallel_path_attn_fn": None,
        "path_attn_init_signature": None,
        "error": None,
    }
    try:
        import fla  # type: ignore
        from fla.layers.path_attn import PaTHAttention  # type: ignore
        from fla.ops.path_attn.parallel import parallel_path_attn  # type: ignore

        info["installed"] = True
        info["fla_file"] = str(getattr(fla, "__file__", ""))
        info["version"] = getattr(fla, "__version__", None)
        info["path_attn_class"] = f"{PaTHAttention.__module__}.{PaTHAttention.__qualname__}"
        info["parallel_path_attn_fn"] = f"{parallel_path_attn.__module__}.{parallel_path_attn.__qualname__}"
        info["path_attn_init_signature"] = str(inspect.signature(PaTHAttention.__init__))

        for dist_name in ("flash-linear-attention", "fla-core", "fla"):
            try:
                dist = importlib.metadata.distribution(dist_name)
                info["distribution_name"] = dist_name
                if not info["version"]:
                    info["version"] = dist.version
                direct_url = dist.read_text("direct_url.json")
                if direct_url:
                    info["direct_url"] = json.loads(direct_url)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def require_official_fla() -> Dict[str, Any]:
    """Hard gate: abort immediately if official FLA PaTHAttention is unavailable."""
    status = detect_fla_status()
    if not status["installed"]:
        raise RuntimeError(
            "Step A requires official flash-linear-attention (fla.layers.path_attn.PaTHAttention) "
            f"installed on CUDA; zero silent fallbacks allowed. Detection error: {status['error']}"
        )
    return status


# =============================================================================
# 2. Step A Models (2L, d_model=48, n_heads=3, head_dim=16, ~41k exact parity)
# =============================================================================
class FLAPaTHTransformerBlock(nn.Module):
    """Pre-Norm Transformer block powered by official `fla.layers.path_attn.PaTHAttention`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        use_w_shortconv: bool = False,
        conv_size: int = 3,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        require_official_fla()
        from fla.layers.path_attn import PaTHAttention  # type: ignore

        head_dim = d_model // n_heads
        if head_dim not in (16, 32, 64, 128):
            raise ValueError(f"FLA PaTHAttention requires head_dim in {{16,32,64,128}}, got {head_dim}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.use_w_shortconv = bool(use_w_shortconv)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = PaTHAttention(
            hidden_size=d_model,
            num_heads=n_heads,
            num_kv_heads=n_heads,
            use_forget_gate=False,
            use_qk_norm=False,
            layer_idx=layer_idx,
            use_low_rank_w=False,
            use_w_shortconv=use_w_shortconv,
            conv_size=conv_size,
            conv_bias=False,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        # FLA parallel_path_attn Triton kernels operate on CUDA fp16/bf16 (or fp32 if supported);
        # preserve caller dtype cleanly without altering model math.
        out = self.attn(h, attention_mask=None, use_cache=False)
        y = out[0] if isinstance(out, tuple) else out
        x = x + y.to(dtype=x.dtype)
        return x + self.ff(self.ln2(x))


class StepADyck3LM(nn.Module):
    """Exact Step A 2-layer Dyck-3 sequence classifier (Spin4 vs official FLA-PaTH)."""

    def __init__(self, variant: str) -> None:
        super().__init__()
        self.variant = variant
        vocab_size = len(DYCK_STACK_VOCAB)
        num_classes = 4
        d_model = STEP_A_D_MODEL
        n_heads = STEP_A_N_HEADS
        n_layers = STEP_A_N_LAYERS

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        blocks: List[nn.Module] = []
        for idx in range(n_layers):
            if variant == "spin4_exp":
                blocks.append(
                    _build_part2_block(
                        "spin4_exp",
                        d_model,
                        n_heads,
                        d_ff=STEP_A_DFF["spin4_exp"],
                        bivector_rank=12,
                        zero_carrier=True,
                    )
                )
            elif variant == "fla_path_noconv":
                blocks.append(
                    FLAPaTHTransformerBlock(
                        d_model,
                        n_heads,
                        d_ff=STEP_A_DFF["fla_path_noconv"],
                        use_w_shortconv=False,
                        layer_idx=idx,
                    )
                )
            elif variant == "fla_path_conv":
                blocks.append(
                    FLAPaTHTransformerBlock(
                        d_model,
                        n_heads,
                        d_ff=STEP_A_DFF["fla_path_conv"],
                        use_w_shortconv=True,
                        conv_size=3,
                        layer_idx=idx,
                    )
                )
            elif variant == "pytorch_path_noconv_ref":
                blocks.append(
                    PaTHAttentionBlock(
                        d_model,
                        n_heads,
                        d_ff=STEP_A_DFF["fla_path_noconv"],
                        use_short_conv=False,
                    )
                )
            else:
                raise ValueError(f"Unknown Step A variant: {variant}")
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def expected_step_a_param_counts() -> Dict[str, int]:
    """Analytical exact parameter counts for Step A (2L, d=48, H=3, dh=16)."""
    spin4_p = StepADyck3LM("spin4_exp").param_count()
    ref_p = StepADyck3LM("pytorch_path_noconv_ref").param_count()
    # Official FLA PaTHAttention (use_low_rank_w=False, no conv) has identical projection dims to
    # pytorch_path_noconv_ref (q,k,v,w,o = 5*48*48 + bt = 48*3+3 = 147), so exact same param count.
    # FLA ShortConvolution(48, kernel_size=3, bias=False) adds 48*3=144 params/layer; d_ff=86 reduces
    # FFN by (87-86)*(2*48+1)=97 params/layer -> net +47/layer -> +94 total.
    fla_conv_p = ref_p + 2 * (STEP_A_D_MODEL * 3 - (STEP_A_DFF["fla_path_noconv"] - STEP_A_DFF["fla_path_conv"]) * (2 * STEP_A_D_MODEL + 1))
    return {
        "spin4_exp": spin4_p,
        "fla_path_noconv": ref_p,
        "fla_path_conv": fla_conv_p,
    }


# =============================================================================
# 3. Mandatory Pre-Training Parity Check (PyTorch PaTH vs Official FLA PaTH)
# =============================================================================
def run_fla_parity_check(
    dev: torch.device,
    *,
    seq_lens: Sequence[int] = (16, 32, 48, 64),
    kernel_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Compare our PyTorch `path_attention_exact` & `PaTHAttentionBlock` against official FLA
    `parallel_path_attn` & `PaTHAttention` on fixed random inputs (forward + backward).

    Tolerances match docs/PREREGISTRATION_STEP_A_FLA_PATH.md Section 2 verbatim:
      - float16:  fwd_abs <= 5.0e-3, fwd_rel <= 5.0e-3, bwd_abs <= 1.5e-2 (eps_fp16 = 2^-10)
      - bfloat16: fwd_abs <= 2.0e-2, fwd_rel <= 1.5e-2, bwd_abs <= 5.0e-2 (eps_bf16 = 2^-7, only if GPU supports BF16)
      - block weight copy (T=48): abs <= 1.0e-2 (fp16) / 2.5e-2 (bf16), rel <= 1.5e-2
    """
    require_official_fla()
    from fla.ops.path_attn.parallel import parallel_path_attn  # type: ignore

    if dev.type != "cuda":
        raise RuntimeError("FLA Triton parity check requires a CUDA device")

    bf16_ok = bool(torch.cuda.is_bf16_supported())
    if kernel_dtype is None:
        kernel_dtype = torch.bfloat16 if bf16_ok else torch.float16

    torch.manual_seed(20260804)
    B, H, dh = 2, STEP_A_N_HEADS, STEP_A_D_MODEL // STEP_A_N_HEADS  # 2, 3, 16
    results: Dict[str, Any] = {"device": str(dev), "bf16_supported": bf16_ok, "tests": {}, "all_passed": True}

    dtype_specs: List[Tuple[str, torch.dtype, float, float, float]] = [
        ("float16", torch.float16, 5.0e-3, 5.0e-3, 1.5e-2),
    ]
    if bf16_ok:
        dtype_specs.append(("bfloat16", torch.bfloat16, 2.0e-2, 1.5e-2, 5.0e-2))

    for dt_name, dt, fwd_tol, rel_tol, bwd_tol in dtype_specs:
        per_len: Dict[str, Any] = {}
        for T in seq_lens:
            # Generate fixed random inputs in FP64 -> cast cleanly so both kernels see identical values
            q0 = (0.3 * torch.randn(B, T, H, dh, device=dev, dtype=torch.float64)).to(dt)
            k0 = (0.3 * torch.randn(B, T, H, dh, device=dev, dtype=torch.float64)).to(dt)
            v0 = (0.3 * torch.randn(B, T, H, dh, device=dev, dtype=torch.float64)).to(dt)
            w_raw = torch.randn(B, T, H, dh, device=dev, dtype=torch.float32)
            w0 = F.normalize(w_raw, dim=-1).to(torch.float32)
            beta0 = (2.0 * torch.sigmoid(torch.randn(B, T, H, device=dev, dtype=torch.float32))).to(torch.float32)
            g_out = torch.randn(B, T, H, dh, device=dev, dtype=torch.float32)

            # 1) Reference: exact FP64 PyTorch path_attention_exact (layout B, H, T, dh)
            qr = q0.transpose(1, 2).double().detach().requires_grad_(True)
            kr = k0.transpose(1, 2).double().detach().requires_grad_(True)
            vr = v0.transpose(1, 2).double().detach().requires_grad_(True)
            wr = w0.transpose(1, 2).double().detach().requires_grad_(True)
            br = beta0.transpose(1, 2).unsqueeze(-1).double().detach().requires_grad_(True)
            yr = path_attention_exact(qr, kr, vr, wr, br).transpose(1, 2)  # (B, T, H, dh)
            (yr * g_out.double()).sum().backward()

            # 2) Official FLA kernel: parallel_path_attn (layout B, T, H, dh).
            # Match fla.layers.path_attn.PaTHAttention.forward: apply L2 normalization
            # outside parallel_path_attn so both sides differentiate the exact same composite
            # map w -> PaTH(q, k, v, w / ||w||_2, beta) (tangent-plane projection I - w w^T).
            qf = q0.detach().clone().requires_grad_(True)
            kf = k0.detach().clone().requires_grad_(True)
            vf = v0.detach().clone().requires_grad_(True)
            wf = w0.detach().clone().requires_grad_(True)
            bf = beta0.detach().clone().requires_grad_(True)
            wf_norm = F.normalize(wf, p=2, dim=-1, eps=1e-12)
            yf, _ = parallel_path_attn(q=qf, k=kf, v=vf, w=wf_norm, beta=bf)
            (yf.float() * g_out).sum().backward()

            fwd_max = float((yf.double() - yr).abs().max().item())
            fwd_rel = float((yf.double() - yr).norm().item() / max(yr.norm().item(), 1e-12))
            grad_diffs = {
                "dq": float((qf.grad.double() - qr.grad.transpose(1, 2)).abs().max().item()),
                "dk": float((kf.grad.double() - kr.grad.transpose(1, 2)).abs().max().item()),
                "dv": float((vf.grad.double() - vr.grad.transpose(1, 2)).abs().max().item()),
                "dw": float((wf.grad.double() - wr.grad.transpose(1, 2)).abs().max().item()),
                "dbeta": float((bf.grad.double() - br.grad.squeeze(-1).transpose(1, 2)).abs().max().item()),
            }
            max_bwd = max(grad_diffs.values())
            passed = bool(fwd_max <= fwd_tol and fwd_rel <= rel_tol and max_bwd <= bwd_tol)
            if not passed:
                results["all_passed"] = False
            per_len[f"T{T}"] = {
                "fwd_max_abs_err": round(fwd_max, 6),
                "fwd_rel_l2_err": round(fwd_rel, 6),
                "bwd_max_abs_err_by_tensor": {k: round(v, 6) for k, v in grad_diffs.items()},
                "fwd_tol": fwd_tol,
                "rel_tol": rel_tol,
                "bwd_tol": bwd_tol,
                "passed": passed,
            }
        results["tests"][dt_name] = per_len

    # 3) Full Block Weight-Copy Parity: PaTHAttentionBlock vs FLAPaTHTransformerBlock at T=48
    torch.manual_seed(20260805)
    ref_blk = PaTHAttentionBlock(STEP_A_D_MODEL, STEP_A_N_HEADS, d_ff=STEP_A_DFF["fla_path_noconv"], use_short_conv=False).to(dev)
    fla_blk = FLAPaTHTransformerBlock(STEP_A_D_MODEL, STEP_A_N_HEADS, d_ff=STEP_A_DFF["fla_path_noconv"], use_w_shortconv=False).to(dev)
    with torch.no_grad():
        fla_blk.ln1.load_state_dict(ref_blk.ln1.state_dict())
        fla_blk.attn.q_proj.weight.copy_(ref_blk.q_proj.weight)
        fla_blk.attn.k_proj.weight.copy_(ref_blk.k_proj.weight)
        fla_blk.attn.v_proj.weight.copy_(ref_blk.v_proj.weight)
        fla_blk.attn.w_proj.weight.copy_(ref_blk.w_proj.weight)
        fla_blk.attn.bt_proj.weight.copy_(ref_blk.beta_proj.weight)
        fla_blk.attn.bt_proj.bias.copy_(ref_blk.beta_proj.bias)
        fla_blk.attn.o_proj.weight.copy_(ref_blk.out_proj.weight)
        fla_blk.ln2.load_state_dict(ref_blk.ln2.state_dict())
        fla_blk.ff.load_state_dict(ref_blk.ff.state_dict())

    x_in = torch.randn(2, 48, STEP_A_D_MODEL, device=dev, dtype=torch.float32)
    with torch.no_grad():
        y_ref_blk = ref_blk(x_in)
        with torch.amp.autocast("cuda", dtype=kernel_dtype):
            y_fla_blk = fla_blk(x_in)
    blk_max = float((y_fla_blk.float() - y_ref_blk.float()).abs().max().item())
    blk_rel = float((y_fla_blk.float() - y_ref_blk.float()).norm().item() / max(y_ref_blk.float().norm().item(), 1e-12))
    blk_tol = 2.5e-2 if kernel_dtype == torch.bfloat16 else 1.0e-2
    blk_rel_tol = 1.5e-2
    blk_pass = bool(blk_max <= blk_tol and blk_rel <= blk_rel_tol)
    if not blk_pass:
        results["all_passed"] = False
    results["block_weight_copy_T48"] = {
        "autocast_dtype": str(kernel_dtype),
        "max_abs_err": round(blk_max, 6),
        "rel_l2_err": round(blk_rel, 6),
        "tol": blk_tol,
        "rel_tol": blk_rel_tol,
        "passed": blk_pass,
    }
    if not results["all_passed"]:
        raise RuntimeError(f"FLA PaTH parity gate FAILED before training: {json.dumps(results, indent=2)}")
    return results


# =============================================================================
# 4. Locked Step A Decision Table Evaluator (CONFIRM / ATTENUATED / REVERSED)
# =============================================================================
def evaluate_step_a_decision(
    spin4_ood_seeds: Sequence[float],
    fla_path_noconv_ood_seeds: Sequence[float],
) -> Dict[str, Any]:
    """Evaluate locked Step A decision table (m = 1, n = 20 paired seeds)."""
    s4 = list(spin4_ood_seeds)
    fp = list(fla_path_noconv_ood_seeds)
    assert len(s4) == len(fp) and len(s4) >= 2
    ci_s4 = seed_summary_with_ci(s4)
    ci_fp = seed_summary_with_ci(fp)
    paired = paired_seed_test(s4, fp)

    diffs = np.asarray(s4, dtype=np.float64) - np.asarray(fp, dtype=np.float64)
    mean_d = float(diffs.mean())
    se_d = float(diffs.std(ddof=1)) / math.sqrt(len(s4))
    from scipy import stats

    t_crit = float(stats.t.ppf(0.975, df=len(s4) - 1))
    diff_ci_low = mean_d - t_crit * se_d
    diff_ci_high = mean_d + t_crit * se_d

    if mean_d <= 0.0:
        decision = "REVERSED"
    elif (
        paired["p_paired_t"] < 0.05
        and paired["p_paired_perm_exact"] < 0.05
        and diff_ci_low > 0.0
    ):
        decision = "CONFIRM"
    else:
        decision = "ATTENUATED"

    return {
        "m_confirmatory": 1,
        "n_seeds": len(s4),
        "spin4_exp": ci_s4,
        "fla_path_noconv": ci_fp,
        "paired_test": paired,
        "paired_diff_ci95": [round(diff_ci_low, 4), round(diff_ci_high, 4)],
        "ci_excludes_zero": bool(diff_ci_low > 0.0),
        "decision": decision,
    }


# =============================================================================
# 5. Confirmatory 20-Seed Runner (CUDA + Official FLA Required)
# =============================================================================
def run_step_a_tiebreaker(
    *,
    seeds: Tuple[int, ...] = STEP_A_SEEDS,
    steps: int = 450,
    batch_size: int = 64,
    eval_n: int = 500,
    lr_grid: Sequence[float] = STEP_A_LR_GRID,
    dev: torch.device,
    require_clean_git: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    fla_status = require_official_fla()
    env = collect_environment_disclosure(
        repo_root=ROOT,
        require_clean_git=require_clean_git,
        config={"step": "step_a_fla_path_dyck3", "seeds": list(seeds), "steps": steps, "eval_n": eval_n, "lr_grid": list(lr_grid)},
    )
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    parity = run_fla_parity_check(dev, kernel_dtype=amp_dtype)

    variants = ("spin4_exp", "fla_path_noconv", "fla_path_conv")
    param_counts = {v: StepADyck3LM(v).param_count() for v in variants}
    assert param_counts["fla_path_noconv"] >= param_counts["spin4_exp"], "Parameter parity violated"
    assert param_counts["fla_path_conv"] >= param_counts["spin4_exp"], "Parameter parity violated"

    # Disjoint held-out validation split (ID D3 L16 ONLY, seed 999901 — identical to v0.8.3)
    val_rng = random.Random(999901)
    vx, vy, vp = _collate_dyck_stack(_sample_dyck3_stack_top(val_rng, min(300, eval_n), min_depth=2, max_depth=3, seq_len=16))
    vx, vy, vp = vx.to(dev), vy.to(dev), vp.to(dev)

    # Disjoint confirmatory test sets (seed 888801 — identical to v0.8.3)
    ev_rng = random.Random(888801)
    eval_sets = {}
    for name, min_d, max_d, L in [
        ("ID_D3_L16", 2, 3, 16),
        ("OOD_D4_L32", 4, 4, 32),
        ("OOD_D6_L48", 5, 6, 48),
    ]:
        ex, ey, ep = _collate_dyck_stack(_sample_dyck3_stack_top(ev_rng, eval_n, min_depth=min_d, max_depth=max_d, seq_len=L))
        eval_sets[name] = (ex.to(dev), ey.to(dev), ep.to(dev))

    def _sample_train(rng: random.Random, st: int) -> Tuple[torch.Tensor, torch.Tensor]:
        max_d = 2 if st <= int(0.30 * steps) else 3
        bx, by, _ = _collate_dyck_stack(_sample_dyck3_stack_top(rng, batch_size, min_depth=1, max_depth=max_d, seq_len=16))
        return bx.to(dev), by.to(dev)

    def _eval_pop(mdl: nn.Module, ex: torch.Tensor, ey: torch.Tensor, ep: torch.Tensor) -> Tuple[float, float]:
        mdl.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            logits = mdl(ex)
            loss = float(F.cross_entropy(logits.reshape(-1, 4), ey.reshape(-1), ignore_index=-100).item())
            preds = logits.argmax(dim=-1)
            mask = ep & (ey != -100)
            acc = 100.0 * float(((preds == ey) & mask).sum().item()) / float(mask.sum().item())
        return acc, loss

    def _train_one(variant: str, lr: float, seed: int) -> StepADyck3LM:
        _set_seed(seed)
        mdl = StepADyck3LM(variant).to(dev)
        opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=lr, weight_decay=0.01))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
        use_scaler = bool(dev.type == "cuda" and amp_dtype == torch.float16)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        rng = random.Random(50000 + seed)
        mdl.train()
        for st in range(1, steps + 1):
            bx, by = _sample_train(rng, st)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                logits = mdl(bx)
                loss = F.cross_entropy(logits.reshape(-1, 4), by.reshape(-1), ignore_index=-100)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            sched.step()
        _sync(dev)
        return mdl

    # 1) Validation LR selection per model (seed=9999)
    lr_sweep: Dict[str, Any] = {}
    selected_lrs: Dict[str, float] = {}
    for v in variants:
        rows = []
        best_lr = float(lr_grid[0])
        best_key = (-1.0, float("-inf"))
        for lr in lr_grid:
            mdl = _train_one(v, float(lr), 9999)
            val_acc, val_loss = _eval_pop(mdl, vx, vy, vp)
            rows.append({"lr": float(lr), "val_id_pop_acc": round(val_acc, 4), "val_loss": round(val_loss, 5)})
            key = (val_acc, -val_loss)
            if key > best_key:
                best_key = key
                best_lr = float(lr)
        selected_lrs[v] = best_lr
        lr_sweep[v] = {"selected_lr": best_lr, "grid_results": rows}

    # 2) Confirmatory 20-seed runs
    per_model: Dict[str, Any] = {}
    for v in variants:
        seed_rows = []
        for s in seeds:
            mdl = _train_one(v, selected_lrs[v], int(s))
            id_acc, _ = _eval_pop(mdl, *eval_sets["ID_D3_L16"])
            d4_acc, _ = _eval_pop(mdl, *eval_sets["OOD_D4_L32"])
            d6_acc, _ = _eval_pop(mdl, *eval_sets["OOD_D6_L48"])
            ood_mean = 0.5 * (d4_acc + d6_acc)
            seed_rows.append(
                {
                    "seed": int(s),
                    "params": param_counts[v],
                    "ID_D3_L16": round(id_acc, 4),
                    "OOD_D4_L32": round(d4_acc, 4),
                    "OOD_D6_L48": round(d6_acc, 4),
                    "OOD_mean": round(ood_mean, 4),
                }
            )
        per_model[v] = {
            "params": param_counts[v],
            "selected_lr": selected_lrs[v],
            "per_seed": seed_rows,
            "summary_ID_D3_L16": seed_summary_with_ci([r["ID_D3_L16"] for r in seed_rows]),
            "summary_OOD_D4_L32": seed_summary_with_ci([r["OOD_D4_L32"] for r in seed_rows]),
            "summary_OOD_D6_L48": seed_summary_with_ci([r["OOD_D6_L48"] for r in seed_rows]),
            "summary_OOD_mean": seed_summary_with_ci([r["OOD_mean"] for r in seed_rows]),
        }

    decision = evaluate_step_a_decision(
        [r["OOD_mean"] for r in per_model["spin4_exp"]["per_seed"]],
        [r["OOD_mean"] for r in per_model["fla_path_noconv"]["per_seed"]],
    )

    return {
        "benchmark": "v084_step_a_fla_path_dyck3_tiebreaker",
        "preregistration_doc": "docs/PREREGISTRATION_STEP_A_FLA_PATH.md",
        "environment": env,
        "fla_status": fla_status,
        "geometry": {"n_layers": STEP_A_N_LAYERS, "d_model": STEP_A_D_MODEL, "n_heads": STEP_A_N_HEADS, "head_dim": STEP_A_D_MODEL // STEP_A_N_HEADS},
        "amp_dtype": str(amp_dtype),
        "parity_check": parity,
        "lr_sweep": lr_sweep,
        "models": per_model,
        "decision_table": decision,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Step A (v0.8.4): Official FLA-PaTH Dyck-3 Tiebreaker")
    ap.add_argument("--check-only", action="store_true", help="Verify local parameter counts, FLA status, and decision logic (CPU, no GPU)")
    ap.add_argument("--parity-only", action="store_true", help="Run ONLY the official FLA vs PyTorch parity check on CUDA GPU")
    ap.add_argument("--run-gpu", action="store_true", help="Run full pre-registered 20-seed Step A on CUDA GPU (requires FLA + owner approval)")
    ap.add_argument("--out", type=str, default="benchmarks/results/v084_step_a_fla_path_dyck3.json")
    args = ap.parse_args()

    if args.check_only:
        out = {
            "mode": "check_only_no_gpu",
            "fla_status": detect_fla_status(),
            "expected_param_counts": expected_step_a_param_counts(),
            "geometry": {"n_layers": STEP_A_N_LAYERS, "d_model": STEP_A_D_MODEL, "n_heads": STEP_A_N_HEADS, "head_dim": STEP_A_D_MODEL // STEP_A_N_HEADS},
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.parity_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(json.dumps({"fla_status": require_official_fla(), "parity_check": run_fla_parity_check(dev)}, indent=2))
        return 0

    if args.run_gpu:
        dev = torch.device("cuda")
        res = run_step_a_tiebreaker(dev=dev, require_clean_git=True)
        out_p = ROOT / args.out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_p} | Decision: {res['decision_table']['decision']}")
        return 0

    print("Specify --check-only (CPU), --parity-only (CUDA+FLA), or --run-gpu (CUDA+FLA, requires owner approval).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
