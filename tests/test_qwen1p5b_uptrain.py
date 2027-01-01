# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for Option B Qwen2.5-1.5B Uptraining Harness (`bench_qwen1p5b_uptrain.py`)."""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_qwen1p5b_uptrain import (
    MockQwen2Config,
    MockQwen2ForCausalLM,
    build_multikey_niah_sample,
    build_uptrain_param_groups,
    patch_qwen2_model_for_arm,
    run_cpu_smoke,
)


def test_step0_identity_fox_spin4_equals_pure_fox_fp64():
    """Exact step-0 mathematical identity: biv_up=0 => U_t=I => fox_spin4 == pure_fox to < 1e-12 in FP64."""
    torch.manual_seed(17)
    cfg = MockQwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    base = MockQwen2ForCausalLM(cfg).double()
    m_fox = copy.deepcopy(base)
    m_s4 = copy.deepcopy(base)
    patch_qwen2_model_for_arm(m_fox, "pure_fox", forget_gate_bias=-6.0)
    patch_qwen2_model_for_arm(m_s4, "fox_spin4", bivector_rank=16, forget_gate_bias=-6.0)

    ids = torch.randint(0, cfg.vocab_size, (2, 19), dtype=torch.long)
    with torch.no_grad():
        diff = float((m_fox(ids).logits - m_s4(ids).logits).abs().max().item())
    assert diff < 1e-12, f"Step-0 FP64 identity violated: {diff}"


def test_zero_wd_param_groups_and_gradient_flow():
    torch.manual_seed(23)
    cfg = MockQwen2Config(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    m_rope = MockQwen2ForCausalLM(cfg)
    rope_info = patch_qwen2_model_for_arm(m_rope, "rope_yarn")
    assert rope_info["added_transport_params"] == 0, f"mlp.gate_proj leaked into rope_yarn: {rope_info}"
    rope_groups = {g["name"]: g for g in build_uptrain_param_groups(m_rope, lr_backbone=2e-5, transport_lr_mult=3.0, weight_decay=0.01)}
    assert "transport_forget_nodecay" not in rope_groups

    m = MockQwen2ForCausalLM(cfg)
    patch_qwen2_model_for_arm(m, "fox_spin4", bivector_rank=16, forget_gate_bias=-6.0)

    groups = build_uptrain_param_groups(m, lr_backbone=2e-5, transport_lr_mult=3.0, weight_decay=0.01)
    by_name = {g["name"]: g for g in groups}
    assert by_name["backbone_decay"]["weight_decay"] == 0.01
    assert by_name["backbone_nodecay"]["weight_decay"] == 0.0
    assert by_name["transport_forget_nodecay"]["weight_decay"] == 0.0
    assert abs(by_name["transport_forget_nodecay"]["lr"] - 6e-5) < 1e-12
    # Explicitly verify mlp.gate_proj is in backbone_decay and self_attn.gate_proj is in transport_forget_nodecay
    tr_ids = {id(p) for p in by_name["transport_forget_nodecay"]["params"]}
    bb_ids = {id(p) for p in by_name["backbone_decay"]["params"]}
    assert id(m.model.layers[0].mlp.gate_proj.weight) in bb_ids
    assert id(m.model.layers[0].mlp.gate_proj.weight) not in tr_ids
    assert id(m.model.layers[0].self_attn.gate_proj.weight) in tr_ids

    ids = torch.randint(0, cfg.vocab_size, (2, 24), dtype=torch.long)
    loss = m(ids, labels=ids).loss
    loss.backward()
    attn0 = m.model.layers[0].self_attn
    assert float(attn0.biv_up.weight.grad.norm().item()) > 0.0
    assert float(attn0.forget_proj.weight.grad.norm().item()) > 0.0
    assert float(attn0.q_proj.weight.grad.norm().item()) > 0.0
    assert float(attn0.k_proj.weight.grad.norm().item()) > 0.0
    assert float(attn0.v_proj.weight.grad.norm().item()) > 0.0


def test_multikey_niah_generator_deterministic_and_embedded():
    p1, t1 = build_multikey_niah_sample(random.Random(42), num_keys=8, approx_chars=1200)
    p2, t2 = build_multikey_niah_sample(random.Random(42), num_keys=8, approx_chars=1200)
    assert p1 == p2 and t1 == t2
    assert len(t1) == 6 and t1.isdigit()
    assert f'"{t1}"' in p1


def test_qwen1p5b_uptrain_cpu_smoke_e2e():
    res = run_cpu_smoke()
    assert res["status"] == "CPU_SMOKE_PASS"
    assert res["step0_fox_vs_foxspin4_max_abs_diff"] < 1e-5
    assert set(res["arms"].keys()) == {"rope_yarn", "pure_fox", "fox_spin4"}
    assert res["arms"]["rope_yarn"]["patch_info"]["rope_mode"] == "native_qwen25_rope_theta_1e6"
    for arm, rep in res["arms"].items():
        assert rep["train"]["trained_tokens"] == 256
        assert "32" in rep["eval_ppl"] and "64" in rep["eval_ppl"]
        assert "32" in rep["eval_multikey_niah"] and "64" in rep["eval_multikey_niah"]


def test_chunked_lm_head_ppl_matches_dense_logits_exact():
    """Verify B1 chunked lm_head PPL matches full-sequence logits CE identically."""
    import numpy as np
    from bench_qwen1p5b_uptrain import evaluate_token_ppl

    torch.manual_seed(55)
    cfg = MockQwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    m = MockQwen2ForCausalLM(cfg).double()
    m.eval()
    val = np.random.default_rng(9).integers(0, cfg.vocab_size, size=64, dtype=np.int64)

    r_chunked = evaluate_token_ppl(m, val, seq_len=32, max_chunks=2, device=torch.device("cpu"), amp_dtype=None, lm_head_chunk=7)
    r_full = evaluate_token_ppl(m, val, seq_len=32, max_chunks=2, device=torch.device("cpu"), amp_dtype=None, lm_head_chunk=64)
    assert abs(r_chunked["ce_nats"] - r_full["ce_nats"]) < 1e-6
    assert abs(r_chunked["ppl"] - r_full["ppl"]) < 1e-4


def test_chunked_causal_lm_loss_backward_exact_fp64():
    """Exact chain-rule identity: chunked CE backward matches full-logits backward to < 1e-12 in FP64."""
    from bench_qwen1p5b_uptrain import _chunked_causal_lm_loss_backward

    torch.manual_seed(77)
    cfg = MockQwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    base = MockQwen2ForCausalLM(cfg).double()
    patch_qwen2_model_for_arm(base, "fox_spin4", bivector_rank=16, forget_gate_bias=-6.0)
    m_full = copy.deepcopy(base)
    m_chunk = copy.deepcopy(base)

    ids = torch.randint(0, cfg.vocab_size, (2, 23), dtype=torch.long)
    loss_full = m_full(ids, labels=ids).loss / 4.0
    loss_full.backward()
    loss_chunk = _chunked_causal_lm_loss_backward(
        m_chunk, ids, grad_accum_steps=4, amp_dtype=None, use_amp=False, lm_head_chunk=5
    )
    assert abs(float(loss_full.item()) - loss_chunk) < 1e-12
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_chunk.named_parameters()):
        assert n1 == n2
        diff = float((p1.grad - p2.grad).abs().max().item())
        assert diff < 1e-11, f"Grad mismatch on {n1}: {diff}"
