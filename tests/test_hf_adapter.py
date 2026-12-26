# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for 3-line HuggingFace plug-and-play adapters (`hf_adapter.py`) covering
Qwen2 / Llama AND Google Gemma2 (`head_dim != hidden_size/n_heads`, `query_pre_attn_scalar`,
`attn_logit_softcapping`, alternating `sliding_window` layers, Option A & Option B Direct Rotor,
strictly isolated `Spin4SubdomainTree` `0.00%` forgetting, and exact FP64 `< 1e-12` step-0 parity).
"""

from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from spin4_transport import (
    IDENTITY_ROPE_LEAF,
    attach_spin4_adapter,
    attach_spin4_subdomain_tree,
)


def _hf_rotate_half(x: torch.Tensor) -> torch.Tensor:
    dh = x.shape[-1]
    return torch.cat((-x[..., dh // 2 :], x[..., : dh // 2]), dim=-1)


def _hf_apply_split_half_rope(q: torch.Tensor, k: torch.Tensor, rope_theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    T, dh = q.shape[2], q.shape[3]
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, dh, 2, device=q.device, dtype=torch.float64) / dh))
    pos = torch.arange(T, device=q.device, dtype=torch.float64)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype=q.dtype)[None, None, :, :]
    sin = emb.sin().to(dtype=q.dtype)[None, None, :, :]
    return q * cos + _hf_rotate_half(q) * sin, k * cos + _hf_rotate_half(k) * sin


class _MockHFAttention(nn.Module):
    """Exact mathematical replica of HuggingFace Qwen2Attention & Gemma2Attention."""

    def __init__(
        self,
        *,
        hidden_size: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        qkv_bias: bool,
        query_pre_attn_scalar: float | None = None,
        attn_logit_softcapping: float | None = None,
        sliding_window: int | None = None,
        layer_idx: int = 0,
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = n_heads
        self.num_key_value_heads = n_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.layer_idx = layer_idx
        self.scaling = float(query_pre_attn_scalar if query_pre_attn_scalar is not None else head_dim) ** -0.5
        self.attn_logit_softcapping = attn_logit_softcapping
        self.sliding_window = sliding_window
        self.is_sliding = sliding_window is not None

        self.q_proj = nn.Linear(hidden_size, n_heads * head_dim, bias=qkv_bias, dtype=dtype)
        self.k_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=qkv_bias, dtype=dtype)
        self.v_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=qkv_bias, dtype=dtype)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden_size, bias=False, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        q, k = _hf_apply_split_half_rope(q, k, self.rope_theta)
        rep = self.num_heads // self.num_key_value_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
        if self.attn_logit_softcapping is not None:
            scores = torch.tanh(scores / self.attn_logit_softcapping) * self.attn_logit_softcapping
        qi = torch.arange(T, device=q.device)[:, None]
        ki = torch.arange(T, device=q.device)[None, :]
        mask = ki > qi
        if self.sliding_window is not None:
            mask = mask | ((qi - ki) >= self.sliding_window)
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
        probs = F.softmax(scores, dim=-1, dtype=torch.float64 if q.dtype == torch.float64 else torch.float32).to(q.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out), None


class _MockHFDecoderLayer(nn.Module):
    def __init__(self, attn: nn.Module, hidden_size: int, dtype: torch.dtype):
        super().__init__()
        self.self_attn = attn
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=False, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size, bias=False, dtype=dtype),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _ = self.self_attn(x)
        x = x + a
        return x + self.mlp(x)


class _MockHFCausalLM(nn.Module):
    def __init__(self, config: SimpleNamespace, layers: list[nn.Module], dtype: torch.dtype):
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=dtype)
        self.model.layers = nn.ModuleList(layers)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, dtype=dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return self.lm_head(x)


def _make_mock_qwen2(dtype: torch.dtype = torch.float64) -> _MockHFCausalLM:
    cfg = SimpleNamespace(
        model_type="qwen2",
        vocab_size=64,
        hidden_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        rope_theta=1000000.0,
        use_cache=True,
    )
    layers = [
        _MockHFDecoderLayer(
            _MockHFAttention(
                hidden_size=128, n_heads=8, n_kv_heads=2, head_dim=16,
                rope_theta=1000000.0, qkv_bias=True, layer_idx=i, dtype=dtype,
            ),
            128, dtype,
        )
        for i in range(4)
    ]
    return _MockHFCausalLM(cfg, layers, dtype)


def _make_mock_gemma2(dtype: torch.dtype = torch.float64) -> _MockHFCausalLM:
    # Deliberately mimics Gemma-2-2B geometry where hidden_size != n_heads * head_dim (144 vs 4*32=128),
    # query_pre_attn_scalar != head_dim (48 vs 32), attn_logit_softcapping=50.0, alternating sliding_window=4!
    cfg = SimpleNamespace(
        model_type="gemma2",
        vocab_size=64,
        hidden_size=144,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rope_theta=10000.0,
        query_pre_attn_scalar=48.0,
        attn_logit_softcapping=50.0,
        sliding_window=4,
        use_cache=True,
    )
    layers = [
        _MockHFDecoderLayer(
            _MockHFAttention(
                hidden_size=144, n_heads=4, n_kv_heads=2, head_dim=32,
                rope_theta=10000.0, qkv_bias=False,
                query_pre_attn_scalar=48.0,
                attn_logit_softcapping=50.0,
                sliding_window=(4 if i % 2 == 0 else None),
                layer_idx=i, dtype=dtype,
            ),
            144, dtype,
        )
        for i in range(4)
    ]
    return _MockHFCausalLM(cfg, layers, dtype)


class TestHFAdapter(unittest.TestCase):
    def test_qwen2_exact_step0_parity_and_gradients_fp64(self) -> None:
        torch.manual_seed(7)
        ref = _make_mock_qwen2(torch.float64)
        ids = torch.randint(0, 64, (2, 12))
        with torch.no_grad():
            ref_logits = ref(ids)

        for tmode, mtype in (("group_scan", "cayley"), ("group_scan", "exp"), ("direct_rotor", "exp")):
            mdl = copy.deepcopy(ref)
            handle = attach_spin4_adapter(
                mdl, layers=[1, 3], dynamics_mode="lqr_obltr",
                transport_mode=tmode, map_type=mtype, bivector_rank=8,
            )
            with torch.no_grad():
                ad_logits = mdl(ids)
            err = float((ref_logits - ad_logits).abs().max().item())
            self.assertLess(err, 1e-12, f"Qwen2 step-0 parity failed for ({tmode}, {mtype}): {err}")

            # Verify non-zero step-1 gradients flow cleanly into biv_up & base remains frozen
            mdl.train()
            out = mdl(ids)
            loss = out.pow(2).mean() + 0.01 * handle.collect_curvature_loss()
            loss.backward()
            for ad in handle.adapters:
                self.assertFalse(ad.qkv.weight.requires_grad)
                self.assertIsNotNone(ad.biv_up.weight.grad)
                self.assertGreater(float(ad.biv_up.weight.grad.abs().max().item()), 1e-10)

    def test_gemma2_non_square_softcap_sliding_window_exact_step0_fp64(self) -> None:
        torch.manual_seed(19)
        ref = _make_mock_gemma2(torch.float64)
        ids = torch.randint(0, 64, (2, 10))
        with torch.no_grad():
            ref_logits = ref(ids)

        # Attach to BOTH a sliding-window layer (0) AND a full-attention layer (3)!
        mdl = copy.deepcopy(ref)
        handle = attach_spin4_adapter(
            mdl, layers=[0, 3], dynamics_mode="lqr_obltr",
            transport_mode="direct_rotor", map_type="exp", bivector_rank=8,
        )
        self.assertEqual(handle.adapters[0].sliding_window, 4)
        self.assertIsNone(handle.adapters[1].sliding_window)
        self.assertAlmostEqual(handle.adapters[0].attn_logit_softcapping, 50.0)
        self.assertAlmostEqual(handle.adapters[0].attn_scale, 48.0 ** -0.5, places=12)

        with torch.no_grad():
            ad_logits = mdl(ids)
        err = float((ref_logits - ad_logits).abs().max().item())
        self.assertLess(err, 1e-12, f"Gemma2 step-0 parity failed across sliding+softcap+qpas: {err}")

        # Verify Option-B direct rotor trains cleanly on Gemma2
        mdl.train()
        (mdl(ids).pow(2).mean() + 0.01 * handle.collect_curvature_loss()).backward()
        for ad in handle.adapters:
            self.assertGreater(float(ad.biv_up.weight.grad.abs().max().item()), 1e-10)

    def test_subdomain_tree_zero_forgetting_on_gemma2_and_qwen2(self) -> None:
        torch.manual_seed(31)
        for builder in (_make_mock_qwen2, _make_mock_gemma2):
            ref = builder(torch.float64)
            ids = torch.randint(0, 64, (1, 10))
            with torch.no_grad():
                ref_logits = ref(ids)

            mdl = copy.deepcopy(ref)
            tree = attach_spin4_subdomain_tree(
                mdl,
                leaf_paths=["coding/python", "physics/sciq"],
                layers=[1, 3],
                transport_mode="direct_rotor",
                map_type="exp",
                bivector_rank=8,
            )
            # IDENTITY_ROPE_LEAF matches stock model to < 1e-12 FP64
            tree.set_active_leaf(IDENTITY_ROPE_LEAF)
            with torch.no_grad():
                id_logits = mdl(ids)
            self.assertLess(float((ref_logits - id_logits).abs().max().item()), 1e-12)

            # Train leaf 1 ("coding/python"), snapshot its exact outputs
            params_1 = tree.set_trainable_leaf("coding/python")
            opt1 = torch.optim.AdamW(params_1, lr=2e-2)
            mdl.train()
            for _ in range(3):
                opt1.zero_grad()
                mdl(ids).pow(2).mean().backward()
                opt1.step()
            mdl.eval()
            with torch.no_grad():
                leaf1_before = mdl(ids).clone()

            # Train leaf 2 ("physics/sciq"), verify EXACT 0.0 forgetting on leaf 1 & IDENTITY_ROPE_LEAF!
            params_2 = tree.set_trainable_leaf("physics/sciq")
            opt2 = torch.optim.AdamW(params_2, lr=2e-2)
            mdl.train()
            for _ in range(3):
                opt2.zero_grad()
                mdl(ids).pow(2).mean().backward()
                opt2.step()
            mdl.eval()
            tree.set_active_leaf("coding/python")
            with torch.no_grad():
                leaf1_after = mdl(ids)
            self.assertEqual(float((leaf1_before - leaf1_after).abs().max().item()), 0.0)

            tree.set_active_leaf(IDENTITY_ROPE_LEAF)
            with torch.no_grad():
                id_after = mdl(ids)
            self.assertLess(float((ref_logits - id_after).abs().max().item()), 1e-12)

            # Verify Hurwitz & Schur certificates on all leaves
            certs = tree.audit_all_leaves()
            for li_certs in certs.values():
                for cert in li_certs.values():
                    self.assertTrue(cert["hurwitz_stable"])
                    self.assertTrue(cert["schur_stable"])

    def test_explicit_mask_and_cache_guards(self) -> None:
        mdl = _make_mock_qwen2(torch.float32)
        handle = attach_spin4_adapter(mdl, layers=[1])
        x = torch.randn(2, 6, 128)
        bad_mask = torch.zeros(2, 1, 6, 6)
        with self.assertRaises(NotImplementedError):
            handle.adapters[0](x, attention_mask=bad_mask)
        populated_cache = SimpleNamespace(get_seq_length=lambda: 4)
        with self.assertRaises(NotImplementedError):
            handle.adapters[0](x, past_key_values=populated_cache)


if __name__ == "__main__":
    unittest.main()
