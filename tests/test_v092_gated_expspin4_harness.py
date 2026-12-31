# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for v0.9.2 Gated-Step Decoupled All-6 Zero-Carrier Exp-Spin(4) harness."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_v091_all6_zerocarrier_exp_spin4 import build_v091_optimizer
from bench_v092_gated_expspin4 import (
    GatedAll6ZeroCarrierConfig,
    GatedAll6ZeroCarrierLM,
    V092_BIV_LR_SCALES,
    V092_LR_GRID,
    run_v092_smoke_test,
)


def test_v092_exact_parameter_parity_and_step0_gate_init():
    cfg = GatedAll6ZeroCarrierConfig()
    mdl = GatedAll6ZeroCarrierLM(cfg)
    p = mdl.param_count()
    assert p == 29_936_922
    assert p < 29_937_024  # strictly fewer than RoPE
    assert p < 29_940_504  # strictly fewer than FLA-PaTH
    for blk in mdl.blocks:
        assert blk.attn.boundary_gate is True
        assert blk.attn.gate_proj is not None
        assert float(blk.attn.gate_proj.weight.detach().abs().max().item()) == 0.0
        assert float((blk.attn.gate_proj.bias.detach() + 2.0).abs().max().item()) < 1e-6
        assert float(blk.attn.biv_up.weight.detach().abs().max().item()) == 0.0


def test_v092_zero_carrier_step0_equals_exact_nope_fp64():
    torch.manual_seed(17)
    cfg = GatedAll6ZeroCarrierConfig(vocab_size=128, d_model=48, n_layers=2, n_heads=6, d_ff=72, n_spin4_heads=6, bivector_rank=8)
    mdl = GatedAll6ZeroCarrierLM(cfg).double().eval()
    ids = torch.randint(0, 128, (2, 24))
    with torch.no_grad():
        y_s4 = mdl(ids)
        x = mdl.tok_emb(ids)
        for blk in mdl.blocks:
            h = blk.ln1(x)
            B, T, D = h.shape
            qkv = blk.attn.qkv(h).reshape(B, T, 3, cfg.n_heads, D // cfg.n_heads).permute(2, 0, 3, 1, 4)
            out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
            x = x + blk.attn.out_proj(out.transpose(1, 2).reshape(B, T, D))
            x = x + blk.ff(blk.ln2(x))
        y_nope = F.linear(mdl.ln_f(x), mdl.tok_emb.weight)
    assert float((y_s4 - y_nope).abs().max()) < 1e-12


def test_v092_optimizer_decouples_biv_and_protects_gate_bias():
    cfg = GatedAll6ZeroCarrierConfig(vocab_size=64, d_model=48, n_layers=2, n_heads=6, d_ff=72, n_spin4_heads=6, bivector_rank=8)
    mdl = GatedAll6ZeroCarrierLM(cfg)
    opt = build_v091_optimizer(mdl, lr_backbone=2.5e-3, biv_lr_scale=0.06, weight_decay=0.1)
    scales = sorted({round(pg["lr_scale"], 6) for pg in opt.param_groups})
    assert scales == [0.06, 1.0]
    # Verify gate_proj.bias is in weight_decay=0.0 group and lr_scale=1.0
    gate_bias_ids = {id(blk.attn.gate_proj.bias) for blk in mdl.blocks}
    found = 0
    for pg in opt.param_groups:
        for p in pg["params"]:
            if id(p) in gate_bias_ids:
                assert pg["weight_decay"] == 0.0
                assert abs(pg["lr_scale"] - 1.0) < 1e-12
                found += 1
    assert found == len(gate_bias_ids)
    assert 2.5e-3 in V092_LR_GRID and V092_LR_GRID[0] < 1.0e-3 < V092_LR_GRID[-1]
    assert 0.06 in V092_BIV_LR_SCALES


def test_v092_smoke_end_to_end_and_gate_movement():
    out = run_v092_smoke_test(steps=6, t_train=64)
    assert out["full_scale_params"] == 29_936_922
    assert out["loss_decreased"] is True
    assert out["biv_up_moved"] is True
    assert out["gate_w_moved"] is True
    assert out["probe_4x_delim_d3_n"] >= 10
