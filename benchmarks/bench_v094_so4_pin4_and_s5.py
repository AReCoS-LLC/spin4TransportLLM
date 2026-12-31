#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.9.4 — Module A Make-or-Break Harness:
  1. Pre-training CUDA/CPU parity gate (--parity-only) for Exp-Spin(4), Pin(4) SRAM recompute,
     and Item 4b 1-launch fused T=1 decode step.
  2. Fast 1-layer S_5 odd-permutation SGD gradient-descent proof (--s5-proof, n=5 seeds)
     comparing 1-layer SO(4) vs Pin(4) vs PaTH on EVEN vs ODD permutations!
  3. Two parameter-matched real-code arms on exact SHA-256 cached v0.9.0 shards (10.64M body):
       - v094_so4_ms_iso_conv  (d_ff=1511, multiscale pi..pi/32, isotropic ball squash, conv1d k=4)
       - v094_pin4_ms_iso_conv (d_ff=1509, identical + Pin(4) -> O(4) det=-1 reflections)
     with full delimiter-vs-filler gate selectivity diagnostics and locked 2-stage promotion rule
     (3-seed gate: promote to n=8 ONLY if 4x AST scope > 37.5% AND 1x PPL < 4.40).
"""

from __future__ import annotations

import argparse
import itertools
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from baselines_frontier import PaTHAttentionBlock
from bench_v090_code_structure_hybrid import (
    PHASE_A_SEEDS,
    _detect_fla_info,
    evaluate_model_phase_a,
    make_gpt2_bpe_tokenizer,
    make_regex_code_tokenizer,
)
from bench_v091_all6_zerocarrier_exp_spin4 import (
    V091_DEFAULT_V090_ARCHIVE,
    _verify_dataset_matches_v090,
    run_triton_exp_parity_gate,
)
from bench_v093_item1_baselines import (
    FLAPaTHConvCodeBlock,
    benchmark_prefill_2048,
)
from spin4_transport import (
    Spin4TransformerBlock,
    cayley_unit_quaternion,
    compute_gate_selectivity_diagnostics,
    exp_unit_quaternion,
    fused_pin4_transport_qk_recompute,
    fused_spin4_decode_step,
    get_last_dispatch_backend,
    pin4_apply,
    pin4_compose,
)
from stats_ci import paired_seed_test, seed_summary_with_ci
from sys_metrics import collect_environment_disclosure

V094_VARIANTS: Tuple[str, ...] = ("v094_so4_ms_iso_conv", "v094_pin4_ms_iso_conv")
V095_VARIANTS: Tuple[str, ...] = ("v095_so4_uniform_conv_r16", "v095_so4_uniform_conv_r64")
V096_VARIANTS: Tuple[str, ...] = ("v096_butterfly64_so4", "v096_so4_forget_gate")
ALL_VARIANTS: Tuple[str, ...] = V094_VARIANTS + V095_VARIANTS + V096_VARIANTS
V094_STAGE1_SEEDS: Tuple[int, ...] = (101, 102, 103)
V094_STAGE2_SEEDS: Tuple[int, ...] = (104, 105, 106, 107, 108)
V094_LR_GRID: Tuple[float, ...] = (1.0e-3, 1.5e-3, 2.5e-3)
V094_BIV_SCALES: Tuple[float, ...] = (0.20, 0.50, 1.00)
V095_BIV_SCALES: Tuple[float, ...] = (0.15, 0.25, 0.50)
V094_PROMOTE_SCOPE_MIN: float = 37.5
V094_PROMOTE_PPL_MAX: float = 4.40
V095_PROMOTE_D3_MIN: float = 64.5
V094_DEFAULT_V093_ARCHIVE = ROOT / "benchmarks" / "results" / "v093_item1_missing_baselines.json"


@dataclass(frozen=True)
class V094Config:
    variant: str = "v094_so4_ms_iso_conv"
    vocab_size: int = 50257
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1511
    n_spin4_heads: int = 6
    bivector_rank: int = 16
    max_bivector_delta: float = math.pi
    multiscale_omega_min: Optional[float] = math.pi / 32.0
    isotropic_squash: bool = True
    gen_conv_kernel_size: int = 4
    boundary_gate: bool = True
    boundary_gate_bias: float = 2.0
    use_pin4: bool = False
    pin4_parity_bias: float = 0.5
    pin4_temperature: float = 1.0
    butterfly_stages: int = 1
    use_forget_gate: bool = False
    forget_gate_bias: float = -4.0
    map_type: str = "exp"


def v094_locked_configs() -> Dict[str, V094Config]:
    """Return strictly parameter-matched v0.9.4, v0.9.5 & v0.9.6 configs (within 0.002% of 29,937,024 RoPE)."""
    return {
        "v094_so4_ms_iso_conv": V094Config(
            variant="v094_so4_ms_iso_conv",
            d_ff=1511,  # 29,936,910 params (-114 vs RoPE 29,937,024)
            use_pin4=False,
        ),
        "v094_pin4_ms_iso_conv": V094Config(
            variant="v094_pin4_ms_iso_conv",
            d_ff=1509,  # 29,937,474 params (+450 vs RoPE 29,937,024)
            use_pin4=True,
            pin4_parity_bias=0.5,
            pin4_temperature=1.0,
        ),
        "v095_so4_uniform_conv_r16": V094Config(
            variant="v095_so4_uniform_conv_r16",
            d_ff=1511,  # 29,936,910 params (-114 vs RoPE 29,937,024)
            bivector_rank=16,
            multiscale_omega_min=None,
            isotropic_squash=False,
            gen_conv_kernel_size=4,
            boundary_gate=True,
            boundary_gate_bias=2.0,
            use_pin4=False,
        ),
        "v095_so4_uniform_conv_r64": V094Config(
            variant="v095_so4_uniform_conv_r64",
            d_ff=1451,  # 29,936,550 params (-474 vs RoPE 29,937,024, -0.0016%)
            bivector_rank=64,
            multiscale_omega_min=None,
            isotropic_squash=False,
            gen_conv_kernel_size=4,
            boundary_gate=True,
            boundary_gate_bias=2.0,
            use_pin4=False,
        ),
        "v096_butterfly64_so4": V094Config(
            variant="v096_butterfly64_so4",
            d_ff=1448,  # 29,936,568 params (-456 vs RoPE 29,937,024, -0.0015%)
            bivector_rank=32,  # 2 stages x rank 32 = 64 total generator rank
            multiscale_omega_min=None,
            isotropic_squash=False,
            gen_conv_kernel_size=4,
            boundary_gate=True,
            boundary_gate_bias=2.0,
            use_pin4=False,
            butterfly_stages=2,
            use_forget_gate=False,
        ),
        "v096_so4_forget_gate": V094Config(
            variant="v096_so4_forget_gate",
            d_ff=1448,  # 29,936,568 params (-456 vs RoPE 29,937,024, -0.0015%)
            bivector_rank=64,
            multiscale_omega_min=None,
            isotropic_squash=False,
            gen_conv_kernel_size=4,
            boundary_gate=True,
            boundary_gate_bias=2.0,
            use_pin4=False,
            butterfly_stages=1,
            use_forget_gate=True,
            forget_gate_bias=-4.0,
        ),
    }


class V094Spin4LM(nn.Module):
    """Tied-embedding causal LM for v0.9.4 SO(4) & Pin(4) multi-scale isotropic conv1d arms."""

    def __init__(self, cfg: V094Config) -> None:
        super().__init__()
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
                    max_bivector_delta=cfg.max_bivector_delta,
                    multiscale_omega_min=cfg.multiscale_omega_min,
                    isotropic_squash=cfg.isotropic_squash,
                    gen_conv_kernel_size=cfg.gen_conv_kernel_size,
                    boundary_gate=cfg.boundary_gate,
                    boundary_gate_bias=cfg.boundary_gate_bias,
                    use_pin4=cfg.use_pin4,
                    pin4_parity_bias=cfg.pin4_parity_bias,
                    pin4_temperature=cfg.pin4_temperature,
                    butterfly_stages=cfg.butterfly_stages,
                    use_forget_gate=cfg.use_forget_gate,
                    forget_gate_bias=cfg.forget_gate_bias,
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
                if (
                    name.endswith("biv_up.weight")
                    or name.endswith("biv_down.weight")
                    or name.endswith("biv_up_s2.weight")
                    or name.endswith("biv_down_s2.weight")
                    or name.endswith("gate_proj.weight")
                    or name.endswith("gate_proj.bias")
                    or name.endswith("gate_proj_s2.weight")
                    or name.endswith("gate_proj_s2.bias")
                    or name.endswith("forget_proj.weight")
                    or name.endswith("forget_proj.bias")
                    or name.endswith("gen_conv.weight")
                    or name.endswith("parity_proj.weight")
                    or name.endswith("parity_proj.bias")
                ):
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

    def non_embedding_param_count(self) -> int:
        return self.param_count() - self.tok_emb.weight.numel()


def build_v094_optimizer(
    model: nn.Module,
    *,
    lr_backbone: float,
    biv_lr_scale: float,
    weight_decay: float = 0.1,
) -> torch.optim.AdamW:
    """Build AdamW with zero-WD on biases/LayerNorm/gen_conv/gate_proj/parity_proj and biv_lr_scale on generators."""
    if biv_lr_scale <= 0.0:
        raise ValueError(f"biv_lr_scale must be > 0, got {biv_lr_scale}")
    lr_biv = float(lr_backbone) * float(biv_lr_scale)
    bb_decay, bb_nodecay, biv_decay, biv_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_biv = ("biv_down" in name) or ("biv_up" in name) or ("parity_proj" in name)
        is_no_wd = (
            p.ndim < 2
            or name.endswith(".bias")
            or "ln" in name
            or "gen_conv" in name
            or "gate_proj" in name
            or "forget_proj" in name
            or "parity_proj" in name
            or "biv_down" in name
            or "biv_up" in name
        )
        if is_biv:
            (biv_nodecay if is_no_wd else biv_decay).append(p)
        else:
            (bb_nodecay if is_no_wd else bb_decay).append(p)
    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": float(lr_backbone), "weight_decay": float(weight_decay), "lr_scale": 1.0})
    if bb_nodecay:
        groups.append({"params": bb_nodecay, "lr": float(lr_backbone), "weight_decay": 0.0, "lr_scale": 1.0})
    if biv_decay:
        groups.append({"params": biv_decay, "lr": lr_biv, "weight_decay": float(weight_decay), "lr_scale": float(biv_lr_scale)})
    if biv_nodecay:
        groups.append({"params": biv_nodecay, "lr": lr_biv, "weight_decay": 0.0, "lr_scale": float(biv_lr_scale)})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def run_v094_parity_gate(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Verify exact FP64 forward & backward parity for Exp-Spin(4), Pin(4) SRAM recompute & Item 4b fused decode."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = dev.type == "cuda"
    torch.manual_seed(2094)
    report: Dict[str, Any] = {
        "device": str(dev),
        "exp_spin4_gate": None,
        "pin4_cases": [],
        "decode_cases": [],
        "all_passed": True,
    }
    if is_cuda:
        exp_rep = run_triton_exp_parity_gate(dev)
        report["exp_spin4_gate"] = exp_rep
        if not exp_rep.get("all_passed", False):
            report["all_passed"] = False

    lengths = (64, 512, 2048) if is_cuda else (17, 33)
    for T in lengths:
        gen64 = (torch.randn(1, 2, 2, T, 6, dtype=torch.float64, device=dev) * 0.7).requires_grad_(True)
        pl64 = (torch.randn(1, 2, 2, T, dtype=torch.float64, device=dev) * 1.1).requires_grad_(True)
        q64 = torch.randn(1, 2, 2, T, 4, dtype=torch.float64, device=dev, requires_grad=True)
        k64 = torch.randn(1, 2, 2, T, 4, dtype=torch.float64, device=dev, requires_grad=True)
        gq64 = torch.randn_like(q64)
        gk64 = torch.randn_like(k64)

        # Exact FP64 reference via CPU/GPU FP64 Pin4RecomputeTransportFunction (verified against sequential in pytest)
        qr_ref, kr_ref = fused_pin4_transport_qk_recompute(gen64, pl64, q64, k64, map_type="exp", temperature=1.0)
        loss_ref = (qr_ref * gq64).sum() + (kr_ref * gk64).sum()
        dg_ref, dpl_ref, dq_ref, dk_ref = torch.autograd.grad(loss_ref, (gen64, pl64, q64, k64))

        gen32 = gen64.float().detach().requires_grad_(True)
        pl32 = pl64.float().detach().requires_grad_(True)
        q32 = q64.float().detach().requires_grad_(True)
        k32 = k64.float().detach().requires_grad_(True)
        qr_t, kr_t = fused_pin4_transport_qk_recompute(gen32, pl32, q32, k32, map_type="exp", temperature=1.0)
        fwd_be = get_last_dispatch_backend()["forward"]
        loss_t = (qr_t * gq64.float()).sum() + (kr_t * gk64.float()).sum()
        dg_t, dpl_t, dq_t, dk_t = torch.autograd.grad(loss_t, (gen32, pl32, q32, k32))
        bwd_be = get_last_dispatch_backend()["backward"]

        fwd_err = max(
            float((qr_t.double() - qr_ref).abs().max().item()),
            float((kr_t.double() - kr_ref).abs().max().item()),
        )
        bwd_err = max(
            float((dg_t.double() - dg_ref).abs().max().item()),
            float((dpl_t.double() - dpl_ref).abs().max().item()),
            float((dq_t.double() - dq_ref).abs().max().item()),
            float((dk_t.double() - dk_ref).abs().max().item()),
        )
        bwd_scale = max(
            float(dg_ref.abs().max().item()), float(dpl_ref.abs().max().item()), float(dq_ref.abs().max().item()), 1.0
        )
        rel_bwd = bwd_err / bwd_scale
        be_ok = (not is_cuda) or ("triton_pin4_sram_recompute_exp" in fwd_be and "triton_pin4_sram_recompute_exp" in bwd_be)
        passed = bool(fwd_err < 5e-4 and rel_bwd < 5e-4 and be_ok)
        report["pin4_cases"].append(
            {
                "T": T,
                "fwd_backend": fwd_be,
                "bwd_backend": bwd_be,
                "max_fwd_err": fwd_err,
                "rel_bwd_err": rel_bwd,
                "passed": passed,
            }
        )
        if not passed:
            report["all_passed"] = False

    # Item 4b fused decode parity (MHA G=1 and GQA G=4, isotropic=True & False)
    for G in (1, 4):
        for iso in (False, True):
            raw64 = torch.randn(2, 6, 16, 6, dtype=torch.float64, device=dev) * 0.9
            gl64 = torch.randn(2, 6, dtype=torch.float64, device=dev)
            om64 = torch.linspace(math.pi, math.pi / 32.0, 16, dtype=torch.float64, device=dev)
            pL64 = F.normalize(torch.randn(2, 6, 16, 4, dtype=torch.float64, device=dev), dim=-1)
            pR64 = F.normalize(torch.randn(2, 6, 16, 4, dtype=torch.float64, device=dev), dim=-1)
            q64 = torch.randn(2, 6, G, 16, 4, dtype=torch.float64, device=dev)
            k64 = torch.randn(2, 6, 16, 4, dtype=torch.float64, device=dev)

            qr64, kr64, nL64, nR64 = fused_spin4_decode_step(
                raw64, q64, k64, pL64, pR64,
                gate_logit=gl64, block_omega=om64, map_type="exp", isotropic_squash=iso,
            )
            qr32, kr32, nL32, nR32 = fused_spin4_decode_step(
                raw64.float(), q64.float(), k64.float(), pL64.float(), pR64.float(),
                gate_logit=gl64.float(), block_omega=om64.float(), map_type="exp", isotropic_squash=iso,
            )
            be = get_last_dispatch_backend()["forward"]
            max_err = max(
                float((qr32.double() - qr64).abs().max().item()),
                float((kr32.double() - kr64).abs().max().item()),
                float((nL32.double() - nL64).abs().max().item()),
                float((nR32.double() - nR64).abs().max().item()),
            )
            be_ok = (not is_cuda) or ("triton_decode_step_exp" in be)
            passed = bool(max_err < 1e-4 and be_ok)
            report["decode_cases"].append(
                {"G": G, "isotropic": iso, "backend": be, "max_err": max_err, "passed": passed}
            )
            if not passed:
                report["all_passed"] = False

    return report


# ---------------------------------------------------------------------------
# Fast 1-Layer S_5 Odd-Permutation Gradient-Descent Proof (n=5 Seeds)
# ---------------------------------------------------------------------------

def _build_s5_group_tables() -> Tuple[np.ndarray, np.ndarray]:
    """Build exact 120-element S_5 Cayley multiplication table and parity table (0=even, 1=odd)."""
    perms = list(itertools.permutations(range(5)))
    p2i = {p: i for i, p in enumerate(perms)}
    n = len(perms)
    mul = np.zeros((n, n), dtype=np.int64)
    parity = np.zeros(n, dtype=np.int64)
    for i, p in enumerate(perms):
        inv = sum(1 for a in range(5) for b in range(a + 1, 5) if p[a] > p[b])
        parity[i] = inv % 2
        for j, q in enumerate(perms):
            comp = tuple(p[q[k]] for k in range(5))
            mul[i, j] = p2i[comp]
    return mul, parity


def _sample_s5_dataset(
    n_samples: int,
    seq_len: int,
    *,
    mul_table: np.ndarray,
    parity_table: np.ndarray,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate S_5 word-problem sequences over all 120 group elements (50% even, 50% odd)."""
    rng = np.random.default_rng(seed)
    xs = rng.integers(0, 120, size=(n_samples, seq_len), dtype=np.int64)
    ys = np.zeros((n_samples, seq_len), dtype=np.int64)
    par = np.zeros((n_samples, seq_len), dtype=np.int64)
    cur = xs[:, 0].copy()
    ys[:, 0] = cur
    par[:, 0] = parity_table[cur]
    for t in range(1, seq_len):
        cur = mul_table[cur, xs[:, t]]
        ys[:, t] = cur
        par[:, t] = parity_table[cur]
    return torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(par)


class _OneLayerS5Classifier(nn.Module):
    """Strict 1-layer causal sequence model for S_5 word problem (SO(4) vs Pin(4) vs PaTH)."""

    def __init__(self, kind: str, d_model: int = 128, n_heads: int = 4, d_ff: int = 256, *, use_fla: bool = False):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(120, d_model)
        if kind == "so4":
            self.blk = Spin4TransformerBlock(
                d_model, n_heads, d_ff, causal=True,
                bivector_rank=32, max_bivector_delta=math.pi,
                multiscale_omega_min=math.pi / 4.0, isotropic_squash=True,
                boundary_gate=False, map_type="exp",
                interaction_picture=True, zero_carrier_structural=True,
                recompute_backward=True, use_pin4=False,
            )
        elif kind == "pin4":
            self.blk = Spin4TransformerBlock(
                d_model, n_heads, d_ff, causal=True,
                bivector_rank=32, max_bivector_delta=math.pi,
                multiscale_omega_min=math.pi / 4.0, isotropic_squash=True,
                boundary_gate=False, map_type="exp",
                interaction_picture=True, zero_carrier_structural=True,
                recompute_backward=True, use_pin4=True,
                pin4_parity_bias=0.25, pin4_temperature=1.0,
            )
        elif kind == "path":
            if use_fla:
                self.blk = FLAPaTHConvCodeBlock(d_model, n_heads, d_ff, layer_idx=0)
            else:
                self.blk = PaTHAttentionBlock(d_model, n_heads, d_ff, use_short_conv=True, conv_size=3)
        else:
            raise ValueError(f"Unknown S5 kind={kind!r}")
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 120)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blk(self.emb(x))
        return self.head(self.ln(h))


def run_s5_odd_permutation_proof(
    *,
    seeds: Sequence[int] = (101, 102, 103, 104, 105),
    seq_len: int = 12,
    n_train: int = 16384,
    n_test: int = 2048,
    steps: int = 600,
    batch_size: int = 128,
    lr: float = 3e-3,
    device: Optional[torch.device] = None,
    use_fla: bool = False,
) -> Dict[str, Any]:
    """Train 1-layer SO(4) vs Pin(4) vs PaTH on S_5 (reporting ALL, EVEN, and ODD accuracy)."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mul_table, parity_table = _build_s5_group_tables()
    results: Dict[str, Any] = {
        "benchmark": "v0.9.4 1-Layer S_5 Odd-Permutation Gradient-Descent Proof",
        "device": str(dev),
        "seq_len": seq_len,
        "steps": steps,
        "seeds": list(seeds),
        "arms": {},
    }

    for kind in ("so4", "pin4", "path"):
        per_seed = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            x_tr, y_tr, _ = _sample_s5_dataset(n_train, seq_len, mul_table=mul_table, parity_table=parity_table, seed=s * 17)
            x_te, y_te, p_te = _sample_s5_dataset(n_test, seq_len, mul_table=mul_table, parity_table=parity_table, seed=s * 17 + 999)
            x_tr, y_tr = x_tr.to(dev), y_tr.to(dev)
            x_te, y_te, p_te = x_te.to(dev), y_te.to(dev), p_te.to(dev)

            model = _OneLayerS5Classifier(kind, use_fla=(use_fla and dev.type == "cuda")).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
            rng = np.random.default_rng(s * 31)
            model.train()
            t0 = time.perf_counter()
            for step in range(1, steps + 1):
                idx = torch.from_numpy(rng.integers(0, n_train, size=batch_size)).to(dev)
                opt.zero_grad(set_to_none=True)
                logits = model(x_tr[idx])
                loss = F.cross_entropy(logits.reshape(-1, 120), y_tr[idx].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                logits = model(x_te)
                preds = logits.argmax(dim=-1)
                # Evaluate final-position & full-sequence accuracy split by EVEN vs ODD targets!
                correct_all = (preds == y_te).float()
                even_mask = p_te == 0
                odd_mask = p_te == 1
                acc_all = float(correct_all.mean().item() * 100.0)
                acc_even = float(correct_all[even_mask].mean().item() * 100.0)
                acc_odd = float(correct_all[odd_mask].mean().item() * 100.0)
                acc_final = float((preds[:, -1] == y_te[:, -1]).float().mean().item() * 100.0)
                p_neg = (
                    float(model.blk.attn.last_parity_neg_fraction)
                    if (kind == "pin4" and model.blk.attn.last_parity_neg_fraction is not None)
                    else 0.0
                )
            wall = round(time.perf_counter() - t0, 2)
            per_seed.append(
                {
                    "seed": s,
                    "acc_all_pct": round(acc_all, 2),
                    "acc_even_pct": round(acc_even, 2),
                    "acc_odd_pct": round(acc_odd, 2),
                    "acc_final_pct": round(acc_final, 2),
                    "parity_neg_fraction": round(p_neg, 4),
                    "wall_s": wall,
                }
            )
            print(
                f"[S5 1-layer {kind:4s} s={s}] all={acc_all:5.2f}% | even={acc_even:5.2f}% | "
                f"odd={acc_odd:5.2f}% | final={acc_final:5.2f}% | p_neg={p_neg:.3f} | {wall:.1f}s",
                flush=True,
            )
        results["arms"][kind] = {
            "per_seed": per_seed,
            "summary": {
                "acc_all_pct": seed_summary_with_ci([r["acc_all_pct"] for r in per_seed]),
                "acc_even_pct": seed_summary_with_ci([r["acc_even_pct"] for r in per_seed]),
                "acc_odd_pct": seed_summary_with_ci([r["acc_odd_pct"] for r in per_seed]),
                "acc_final_pct": seed_summary_with_ci([r["acc_final_pct"] for r in per_seed]),
                "parity_neg_fraction": seed_summary_with_ci([r["parity_neg_fraction"] for r in per_seed]),
            },
        }

    results["paired_pin4_vs_so4_odd"] = paired_seed_test(
        [r["acc_odd_pct"] for r in results["arms"]["pin4"]["per_seed"]],
        [r["acc_odd_pct"] for r in results["arms"]["so4"]["per_seed"]],
    )
    results["paired_pin4_vs_so4_all"] = paired_seed_test(
        [r["acc_all_pct"] for r in results["arms"]["pin4"]["per_seed"]],
        [r["acc_all_pct"] for r in results["arms"]["so4"]["per_seed"]],
    )
    return results


# ---------------------------------------------------------------------------
# Gate Selectivity Diagnostics on Real Held-Out Python Code
# ---------------------------------------------------------------------------

_PY_DELIM_CHARS = set("()[]{}:;\n")


def make_gpt2_bpe_codec():
    """Return (encode_fn, decode_single_token, vocab_size, eot_id) from official GPT-2 BPE."""
    from tokenizers import Tokenizer  # type: ignore

    tok = Tokenizer.from_pretrained("gpt2")
    vocab_size = int(tok.get_vocab_size())
    eot_id = int(tok.token_to_id("<|endoftext|>"))
    assert vocab_size == 50257 and eot_id == 50256

    def _encode(text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        enc = tok.encode(text)
        return list(enc.ids), [(int(s), int(e)) for s, e in enc.offsets]

    def _decode_single(tid: int) -> str:
        return tok.decode([int(tid)])

    return _encode, _decode_single, vocab_size, eot_id


@torch.no_grad()
def collect_real_code_gate_diagnostics(
    model: V094Spin4LM,
    *,
    test_tokens: np.ndarray,
    decode_fn: Any,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    seq_len: int = 512,
    n_batches: int = 8,
    min_delim_vocab: Optional[int] = None,
) -> Dict[str, Any]:
    """Measure exact delimiter-vs-filler boundary gate selectivity & Pin(4) parity rate on real Python."""
    model.eval()
    delim_ids = set()
    for tid in range(model.cfg.vocab_size):
        s = decode_fn(tid)
        if any(ch in _PY_DELIM_CHARS for ch in s):
            delim_ids.add(tid)

    req_min = (100 if model.cfg.vocab_size >= 50000 else 1) if min_delim_vocab is None else int(min_delim_vocab)
    if len(delim_ids) < req_min:
        raise RuntimeError(
            f"Delimiter vocabulary detection failed: found only {len(delim_ids)} delimiter IDs "
            f"(expected >= {req_min} for vocab_size={model.cfg.vocab_size})."
        )

    layer_gates: List[List[torch.Tensor]] = [[] for _ in model.blocks]
    layer_pneg: List[List[float]] = [[] for _ in model.blocks]
    masks: List[torch.Tensor] = []

    use_amp = bool(device.type == "cuda" and amp_dtype is not None)
    avail = max(1, len(test_tokens) - seq_len)
    stride = max(1, avail // max(n_batches, 1))
    for i in range(n_batches):
        st = min(i * stride, max(0, len(test_tokens) - seq_len))
        chunk = test_tokens[st : st + seq_len].astype(np.int64)
        ids = torch.from_numpy(chunk[None, :]).to(device)
        m = torch.tensor([[int(t) in delim_ids for t in chunk]], dtype=torch.bool, device=device)
        masks.append(m)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _ = model(ids)
        for li, blk in enumerate(model.blocks):
            if blk.attn.last_gate_values is not None:
                layer_gates[li].append(blk.attn.last_gate_values.detach().cpu())
            if blk.attn.last_parity_neg_fraction is not None:
                layer_pneg[li].append(float(blk.attn.last_parity_neg_fraction))

    full_mask = torch.cat(masks, dim=0).cpu()
    delim_frac = float(full_mask.float().mean().item())
    if delim_frac <= 0.0:
        raise RuntimeError("No delimiter tokens appeared in sampled test chunks (delim_token_fraction == 0.0).")

    per_layer = []
    all_g = []
    for li in range(len(model.blocks)):
        if layer_gates[li]:
            g_cat = torch.cat(layer_gates[li], dim=0)
            all_g.append(g_cat)
            diag = compute_gate_selectivity_diagnostics(g_cat, is_delimiter_mask=full_mask)
            diag["layer"] = li
            diag["gate_bias_mean"] = round(float(model.blocks[li].attn.gate_proj.bias.detach().mean().item()), 4)
            if layer_pneg[li]:
                diag["parity_neg_fraction"] = round(float(np.mean(layer_pneg[li])), 4)
            per_layer.append(diag)

    overall = (
        compute_gate_selectivity_diagnostics(torch.cat(all_g, dim=-1), is_delimiter_mask=full_mask)
        if all_g
        else {}
    )
    if any(layer_pneg):
        overall["mean_parity_neg_fraction"] = round(
            float(np.mean([np.mean(lp) for lp in layer_pneg if lp])), 4
        )
    return {
        "delim_vocab_count": len(delim_ids),
        "delim_token_fraction": round(delim_frac, 4),
        "overall": overall,
        "per_layer": per_layer,
    }


def train_v094_run(
    cfg: V094Config,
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
) -> Tuple[V094Spin4LM, Dict[str, Any]]:
    """Train one v0.9.4 seed with exact locked v0.9.0-v0.9.3 token budget & batch RNG."""
    assert micro_batch * grad_accum == 64, f"Locked effective batch is 64; got {micro_batch}*{grad_accum}"
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    use_scaler = bool(use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = V094Spin4LM(cfg).to(device)
    opt = build_v094_optimizer(
        model, lr_backbone=lr_backbone, biv_lr_scale=biv_lr_scale, weight_decay=0.1
    )

    tokens_per_step = micro_batch * grad_accum * t_train
    total_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    warmup_steps = max(1, int(0.05 * total_steps))
    n_tok = len(train_tokens)
    assert n_tok > t_train + 2, "Insufficient training tokens in shard"

    rng = np.random.default_rng(seed * 100003 + 7)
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
                loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), batch[:, 1:].reshape(-1)) / grad_accum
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
        "variant": cfg.variant,
        "lr_backbone": lr_backbone,
        "biv_lr_scale": biv_lr_scale,
        "trained_tokens": trained_tokens,
        "total_steps": total_steps,
        "wall_s": round(wall_s, 2),
        "train_tok_per_s": round(trained_tokens / wall_s, 1),
        "peak_vram_mib": round(peak_vram, 2),
        "final_train_loss": round(last_loss, 5),
        "param_count": model.param_count(),
        "non_embedding_param_count": model.non_embedding_param_count(),
        "last_transport_backend": get_last_dispatch_backend(),
    }


def evaluate_stage1_promotion(
    seed_records: List[Dict[str, Any]],
    *,
    require_d3_min: Optional[float] = None,
) -> Dict[str, Any]:
    """Apply locked 3-seed promotion rule:
      - v0.9.4: 4x scope > 37.5% AND 1x PPL < 4.40
      - v0.9.5: 4x scope > 37.5% AND 1x PPL < 4.40 AND 4x d>=3 >= 64.5%
    """
    ppls = [float(r["eval"]["eval_1x_ppl"]) for r in seed_records]
    d3s = [float(r["eval"]["horizons"]["4x"]["delim_d3_acc_pct"]) for r in seed_records]
    scopes = [float(r["eval"]["horizons"]["4x"]["scope_acc_pct"]) for r in seed_records]
    mean_ppl = float(np.mean(ppls))
    mean_d3 = float(np.mean(d3s))
    mean_scope = float(np.mean(scopes))
    d3_ok = True if require_d3_min is None else bool(mean_d3 >= float(require_d3_min))
    promote = bool(mean_scope > V094_PROMOTE_SCOPE_MIN and mean_ppl < V094_PROMOTE_PPL_MAX and d3_ok)
    return {
        "n_seeds": len(seed_records),
        "mean_1x_ppl": round(mean_ppl, 4),
        "mean_4x_d3": round(mean_d3, 2),
        "mean_4x_scope": round(mean_scope, 2),
        "rule_scope_min": V094_PROMOTE_SCOPE_MIN,
        "rule_ppl_max": V094_PROMOTE_PPL_MAX,
        "rule_d3_min": require_d3_min,
        "promote_to_stage2": promote,
        "decision": "PROMOTE_TO_N8" if promote else "KILL_ON_3SEED_GATE",
    }


def _load_cached_shards(
    data_dir: Path, v090_archive: Path
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    dcard = _verify_dataset_matches_v090(data_dir, v090_archive)
    train_tok = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_tok = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    test_tok = np.memmap(data_dir / "test.bin", dtype=np.uint16, mode="r")
    test_files = [
        json.loads(line)
        for line in (data_dir / "test_code_files.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return train_tok, val_tok, test_tok, test_files, dcard


def run_v094_stage(
    *,
    stage: str,
    variant: str,
    data_dir: Path,
    out_dir: Path,
    v090_archive: Path = V091_DEFAULT_V090_ARCHIVE,
    seed: int = 101,
    lr_backbone: float = 1.5e-3,
    biv_lr_scale: float = 0.50,
    total_tokens: int = 100_000_000,
    sweep_tokens: int = 15_000_000,
    t_train: int = 512,
    micro_batch: int = 32,
    grad_accum: int = 2,
    n_val_chunks: int = 500,
    n_test_chunks: int = 2000,
    lr_grid: Sequence[float] = V094_LR_GRID,
    biv_scales: Sequence[float] = V094_BIV_SCALES,
    require_clean_git: bool = True,
    out_override: Optional[Path] = None,
    cfg_override: Optional[V094Config] = None,
    encode_fn_override: Any = None,
    decode_fn_override: Any = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Execute one resumable v0.9.4 stage (`sweep`, `seed`, or `aggregate`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if dev.type == "cuda" else None)
    )

    if stage == "aggregate":
        agg: Dict[str, Any] = {"benchmark": "v0.9.4/v0.9.5 Real-Code Aggregate", "arms": {}}
        for v in ALL_VARIANTS:
            files = sorted(out_dir.glob(f"seed_{v}_s*.json"))
            if not files:
                continue
            recs = [json.loads(p.read_text(encoding="utf-8")) for p in files]
            recs.sort(key=lambda r: int(r["seed"]))
            d3_min = V095_PROMOTE_D3_MIN if v.startswith("v095_") else None
            agg["arms"][v] = {
                "n_seeds": len(recs),
                "seeds": [int(r["seed"]) for r in recs],
                "stage1_gate": evaluate_stage1_promotion(recs[:3], require_d3_min=d3_min) if len(recs) >= 3 else None,
                "summary": {
                    "eval_1x_ppl": seed_summary_with_ci([float(r["eval"]["eval_1x_ppl"]) for r in recs]),
                    "delim_d3_acc_4x_pct": seed_summary_with_ci(
                        [float(r["eval"]["horizons"]["4x"]["delim_d3_acc_pct"]) for r in recs]
                    ),
                    "scope_acc_4x_pct": seed_summary_with_ci(
                        [float(r["eval"]["horizons"]["4x"]["scope_acc_pct"]) for r in recs]
                    ),
                    "gate_delim_vs_filler_ratio": seed_summary_with_ci(
                        [float(r["gate_diagnostics"]["overall"].get("gate_delim_vs_filler_ratio", float("nan"))) for r in recs]
                    ),
                },
            }
        default_agg = "v095_aggregate.json" if any(k.startswith("v095_") for k in agg["arms"]) else "v094_aggregate.json"
        out_p = out_override or (out_dir / default_agg)
        out_p.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(agg, indent=2))
        return agg

    env = collect_environment_disclosure(ROOT, require_clean_git=require_clean_git)
    cfg = cfg_override if cfg_override is not None else v094_locked_configs()[variant]
    train_tok, val_tok, test_tok, test_files, dcard = _load_cached_shards(data_dir, v090_archive)
    if encode_fn_override is not None and decode_fn_override is not None:
        encode_fn, decode_fn = encode_fn_override, decode_fn_override
    else:
        encode_fn, decode_fn, _, _ = make_gpt2_bpe_codec()

    if stage == "sweep":
        out_p = out_override or (out_dir / f"lr_sweep_{variant}.json")
        partial_p = out_dir / f"lr_sweep_{variant}_partial.json"
        sweep_rows: List[Dict[str, Any]] = []
        if partial_p.exists():
            sweep_rows = json.loads(partial_p.read_text(encoding="utf-8")).get("rows", [])
        done_pairs = {(round(float(r["lr_backbone"]), 10), round(float(r["biv_lr_scale"]), 10)) for r in sweep_rows}

        for lr_bb in lr_grid:
            for biv_s in biv_scales:
                key = (round(float(lr_bb), 10), round(float(biv_s), 10))
                if key in done_pairs:
                    print(f"[v0.9.4] SKIP already-completed sweep {variant} lr={lr_bb:.1e} biv_s={biv_s:g}", flush=True)
                    continue
                model, tr = train_v094_run(
                    cfg, train_tokens=train_tok, lr_backbone=float(lr_bb), biv_lr_scale=float(biv_s),
                    seed=9999, total_tokens=sweep_tokens, t_train=t_train,
                    micro_batch=micro_batch, grad_accum=grad_accum,
                    log_every=100, device=dev,
                )
                ev = evaluate_model_phase_a(
                    model, test_tokens=val_tok, test_code_records=[], encode_fn=encode_fn,
                    t_train=t_train, n_ppl_chunks=n_val_chunks, device=dev, amp_dtype=amp_dtype,
                )
                row = {
                    "lr_backbone": float(lr_bb),
                    "biv_lr_scale": float(biv_s),
                    "val_ce_nats": float(ev["eval_1x_ce_nats"]),
                    "val_ppl_1x": float(ev["eval_1x_ppl"]),
                    "train": tr,
                }
                sweep_rows.append(row)
                partial_p.write_text(json.dumps({"variant": variant, "rows": sweep_rows}, indent=2) + "\n", encoding="utf-8")
                del model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        best_row = min(sweep_rows, key=lambda r: float(r["val_ce_nats"]))
        lrs_u = sorted({float(r["lr_backbone"]) for r in sweep_rows})
        bivs_u = sorted({float(r["biv_lr_scale"]) for r in sweep_rows})
        best_lr = float(best_row["lr_backbone"])
        best_biv = float(best_row["biv_lr_scale"])
        payload = {
            "stage": "sweep",
            "variant": variant,
            "cfg": asdict(cfg),
            "environment": env,
            "selected_lr_backbone": best_lr,
            "selected_biv_lr_scale": best_biv,
            "interior_lr_optimum": bool(len(lrs_u) >= 3 and best_lr != lrs_u[0] and best_lr != lrs_u[-1]),
            "interior_biv_scale_optimum": bool(len(bivs_u) >= 3 and best_biv != bivs_u[0] and best_biv != bivs_u[-1]),
            "best": best_row,
            "rows": sweep_rows,
        }
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote {out_p} | best lr={best_lr:.1e} biv_s={best_biv:g} val_ppl={best_row['val_ppl_1x']:.4f} "
            f"(interior_lr={payload['interior_lr_optimum']}, interior_biv={payload['interior_biv_scale_optimum']})"
        )
        return payload

    # stage == "seed"
    model, tr = train_v094_run(
        cfg, train_tokens=train_tok, lr_backbone=lr_backbone, biv_lr_scale=biv_lr_scale,
        seed=seed, total_tokens=total_tokens, t_train=t_train,
        micro_batch=micro_batch, grad_accum=grad_accum,
        log_every=50, device=dev,
    )
    ev = evaluate_model_phase_a(
        model, test_tokens=test_tok, test_code_records=test_files, encode_fn=encode_fn,
        t_train=t_train, n_ppl_chunks=n_test_chunks, device=dev, amp_dtype=amp_dtype,
    )
    pf = benchmark_prefill_2048(
        model, vocab_size=cfg.vocab_size, device=dev, amp_dtype=amp_dtype, seq_len=4 * t_train
    )
    gdiag = collect_real_code_gate_diagnostics(
        model, test_tokens=test_tok, decode_fn=decode_fn, device=dev, amp_dtype=amp_dtype, seq_len=t_train
    )
    rec = {
        "stage": "seed",
        "variant": variant,
        "seed": seed,
        "cfg": asdict(cfg),
        "dataset_card": dcard,
        "environment": env,
        "train": tr,
        "eval": ev,
        "prefill_2048": pf,
        "gate_diagnostics": gdiag,
    }
    out_p = out_override or (out_dir / f"seed_{variant}_s{seed}.json")
    out_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_p} | 1xPPL={ev['eval_1x_ppl']:.4f} | "
        f"4x_d3={ev['horizons']['4x']['delim_d3_acc_pct']:.2f}% | "
        f"4x_scope={ev['horizons']['4x']['scope_acc_pct']:.2f}% | "
        f"delim_ratio={gdiag['overall'].get('gate_delim_vs_filler_ratio')}"
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="v0.9.4/v0.9.5 Real-Code & S_5 Harness")
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--s5-proof", action="store_true")
    ap.add_argument("--variant", choices=list(ALL_VARIANTS), default="v094_so4_ms_iso_conv")
    ap.add_argument("--stage", choices=["sweep", "seed", "aggregate"], default="seed")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "docs_local" / "v094_live_runs")
    ap.add_argument("--v090-archive", type=Path, default=V091_DEFAULT_V090_ARCHIVE)
    ap.add_argument("--v093-archive", type=Path, default=V094_DEFAULT_V093_ARCHIVE)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lr-backbone", type=float, default=1.5e-3)
    ap.add_argument("--biv-lr-scale", type=float, default=0.50)
    ap.add_argument("--total-tokens", type=int, default=100_000_000)
    ap.add_argument("--sweep-tokens", type=int, default=15_000_000)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--s5-steps", type=int, default=600)
    ap.add_argument("--s5-use-fla", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true", help="Allow dirty git tree for local CPU smoke only.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.parity_only:
        rep = run_v094_parity_gate(device=dev)
        out_p = args.out or (args.out_dir / "v094_parity_gate.json")
        out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0 if rep["all_passed"] else 2

    if args.s5_proof:
        env = collect_environment_disclosure(ROOT, require_clean_git=(not args.allow_dirty))
        rep = run_s5_odd_permutation_proof(
            steps=args.s5_steps, device=dev, use_fla=args.s5_use_fla
        )
        rep["environment"] = env
        out_p = args.out or (args.out_dir / "v094_s5_1layer_proof.json")
        out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_p}")
        return 0

    biv_scales = V095_BIV_SCALES if args.variant.startswith("v095_") else V094_BIV_SCALES
    run_v094_stage(
        stage=args.stage,
        variant=args.variant,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        v090_archive=args.v090_archive,
        seed=args.seed,
        lr_backbone=args.lr_backbone,
        biv_lr_scale=args.biv_lr_scale,
        total_tokens=args.total_tokens,
        sweep_tokens=args.sweep_tokens,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        biv_scales=biv_scales,
        require_clean_git=(not args.allow_dirty),
        out_override=args.out,
        device=dev,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
