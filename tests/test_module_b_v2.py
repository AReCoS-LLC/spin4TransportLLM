# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit & full mock-Qwen2 E2E verification tests for Module B v2."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_module_b_v2 import (
    MODB_V2_LEAVES,
    MidLayerDenseRAGRetriever,
    aggregate_module_b_v2,
    run_cpu_smoke,
    run_qwen_seed,
)
from spin4_transport import (
    IDENTITY_ROPE_LEAF,
    ConformalMahalanobisCertificate,
    ConformalStageAPPCACertificate,
)
from spin4_transport.subdomain_tree import _fit_oas_ppca_leaf, _score_oas_ppca_point


def test_oas_mahalanobis_thin_svd_matches_explicit_dense_inverse() -> None:
    """Verify thin-SVD OAS quadratic form matches explicit dense (r - mu)^T Sigma_OAS^{-1} (r - mu) to < 1e-10."""
    torch.manual_seed(7)
    n, d = 32, 64
    X = torch.randn(n, d, dtype=torch.float64)
    X = X / torch.linalg.vector_norm(X, dim=-1, keepdim=True)
    params = _fit_oas_ppca_leaf(X, ppca_rank=None)

    # Explicit dense OAS covariance & matrix inversion
    mu = X.mean(dim=0)
    Z = X - mu
    S = (Z.T @ Z) / float(n - 1)
    tr_s = float(torch.trace(S).item())
    tr_s2 = float(torch.sum(S * S).item())
    rho = params["rho_oas"]
    Sigma_oas = (1.0 - rho) * S + rho * (tr_s / float(d)) * torch.eye(d, dtype=torch.float64)
    Sigma_inv = torch.linalg.inv(Sigma_oas)

    for q_idx in range(5):
        q = torch.randn(d, dtype=torch.float64)
        q = q / torch.linalg.vector_norm(q)
        s_thin = _score_oas_ppca_point(q, params)
        delta = q - mu
        s_dense = float((delta @ Sigma_inv @ delta).item())
        assert abs(s_thin - s_dense) / max(abs(s_dense), 1.0) < 1e-10


def test_stageA_subspace_oas_matches_explicit_dense_inverse_on_u_shared_perp() -> None:
    """Gate A M2: Verify _fit_oas_ppca_leaf(..., ambient_dim=d - s) matches explicit dense
    (r - mu)^T Sigma_OAS^{-1} (r - mu) computed intrinsically in the (d - s)-dim coordinates of U_shared^perp!
    """
    torch.manual_seed(19)
    n, d, s = 28, 48, 10
    d_eff = d - s
    Q_full, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    U_shared = Q_full[:, :s]
    Q_perp = Q_full[:, s:]  # (d, d_eff) exact orthonormal basis of U_shared^perp

    # Generate samples strictly inside U_shared^perp
    coords = torch.randn(n, d_eff, dtype=torch.float64)
    R_ambient = coords @ Q_perp.T  # (n, d) strictly orthogonal to U_shared
    assert float((R_ambient @ U_shared).abs().max().item()) < 1e-12

    params_ambient = _fit_oas_ppca_leaf(R_ambient, ppca_rank=None, ambient_dim=d_eff)
    assert params_ambient["d_eff"] == d_eff

    # Explicit dense OAS covariance strictly in intrinsic (d - s)-dim coordinates
    mu_c = coords.mean(dim=0)
    Z_c = coords - mu_c
    S_c = (Z_c.T @ Z_c) / float(n - 1)
    tr_s = float(torch.trace(S_c).item())
    tr_s2 = float(torch.sum(S_c * S_c).item())
    rho_expected = min(
        1.0,
        max(
            0.0,
            ((1.0 - 2.0 / d_eff) * tr_s2 + tr_s * tr_s)
            / ((n + 1.0 - 2.0 / d_eff) * (tr_s2 - tr_s * tr_s / d_eff)),
        ),
    )
    assert abs(params_ambient["rho_oas"] - rho_expected) < 1e-12
    Sigma_c = (1.0 - rho_expected) * S_c + rho_expected * (tr_s / float(d_eff)) * torch.eye(d_eff, dtype=torch.float64)
    Sigma_c_inv = torch.linalg.inv(Sigma_c)

    for _ in range(5):
        q_c = torch.randn(d_eff, dtype=torch.float64)
        q_amb = q_c @ Q_perp.T
        s_thin = _score_oas_ppca_point(q_amb, params_ambient)
        delta_c = q_c - mu_c
        s_dense = float((delta_c @ Sigma_c_inv @ delta_c).item())
        assert abs(s_thin - s_dense) / max(abs(s_dense), 1.0) < 1e-10


def test_rag_retriever_preserves_all_four_choices_on_long_mcqa() -> None:
    """Gate A M1: Verify 1200+ char MCQA prompts NEVER lose choices A)..D) or Answer: footer."""
    long_body = "A constitutional law hypothetical describing a multi-party contract dispute. " * 18  # ~1350 chars
    mcqa_prompt = (
        f"Question: {long_body}\n"
        f"A) Void for vagueness under the Fourteenth Amendment.\n"
        f"B) Valid time, place, and manner restriction.\n"
        f"C) Unconstitutional prior restraint on speech.\n"
        f"D) Overbroad under the First Amendment.\n"
        f"Reply with ONLY the single letter (A, B, C, or D).\nAnswer:"
    )
    assert len(mcqa_prompt) > 1500
    v = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    rag = MidLayerDenseRAGRetriever([(mcqa_prompt, " D", v)], k=1)
    out = rag.retrieve_prefix_text(v)
    for required in ("A) ", "B) ", "C) ", "D) ", "Reply with ONLY the single letter", "Answer: D"):
        assert required in out, f"RAG truncation stripped required marker {required!r}"


def test_conformal_stageA_ppca_finite_sample_coverage_and_ood_rejection() -> None:
    """Verify exact finite-sample exchangeable coverage (~1 - alpha) and shared-template OOD rejection."""
    res = run_cpu_smoke()
    assert res["all_passed"], f"CPU smoke failed: {res}"

    # Exchangeable finite-sample coverage check on 1-leaf Gaussian sphere (alpha = 0.10, n_cal = 59)
    torch.manual_seed(2026)
    d = 32
    alpha = 0.10
    n_cal, n_test = 59, 400
    raw = torch.randn(n_cal + n_test, d, dtype=torch.float64)
    raw = raw / torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
    cert = ConformalMahalanobisCertificate(alpha=alpha)
    cert.fit_from_prefix_lists({"leaf_a": [raw[i] for i in range(n_cal)]})
    accepted = sum(1 for i in range(n_cal, n_cal + n_test) if not cert.route_single(raw[i]).used_identity_fallback)
    cov = accepted / float(n_test)
    # Exact finite-sample expectation is >= 1 - alpha = 0.90; allow tight Monte-Carlo band [0.83, 0.97]
    assert 0.83 <= cov <= 0.97, f"Unexpected empirical coverage {cov:.3f} for alpha={alpha}"


def test_run_qwen_seed_requires_clean_git_by_default() -> None:
    """Gate A invariant: run_qwen_seed must enforce require_clean_git=True by default."""
    sig = inspect.signature(run_qwen_seed)
    assert sig.parameters["require_clean_git"].default is True


class _TinyWordTok:
    """Deterministic lightweight tokenizer for full mock-Qwen2 E2E test."""

    def __init__(self) -> None:
        self.eos_token_id = 1
        self.pad_token_id = 1
        self.vocab: Dict[str, int] = {"<pad>": 0, "<eos>": 1}

    def _encode_str(self, text: str) -> List[int]:
        ids: List[int] = []
        for tok in text.replace("\n", " \n ").split():
            if tok not in self.vocab:
                self.vocab[tok] = 2 + (abs(hash(tok)) % 120)
            ids.append(self.vocab[tok])
        return ids or [2]

    def __call__(self, text: str, return_tensors: str = "", truncation: bool = False, max_length: int = 384, add_special_tokens: bool = True):
        ids = self._encode_str(text)
        if truncation and len(ids) > max_length:
            ids = ids[:max_length]
        if return_tensors == "pt":
            return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))
        return SimpleNamespace(input_ids=ids)


class _TinyQwenAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        att = torch.softmax((q @ k.transpose(-1, -2)) / (x.shape[-1] ** 0.5), dim=-1)
        return self.o_proj(att @ v)


class _TinyQwenLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.self_attn = _TinyQwenAttn(d)
        self.ln = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.self_attn(self.ln(x))


class _TinyQwenBackbone(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 24, n_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyQwenLayer(d) for _ in range(n_layers)])

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, output_hidden_states: bool = False):
        h = self.embed(input_ids)
        hs = [h] if output_hidden_states else None
        for layer in self.layers:
            h = layer(h)
            if hs is not None:
                hs.append(h)
        return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(hs) if hs is not None else None)


class _TinyQwenForCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 24, n_layers: int = 4) -> None:
        super().__init__()
        self.model = _TinyQwenBackbone(vocab=vocab, d=d, n_layers=n_layers)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        out = self.model(input_ids, use_cache=use_cache, output_hidden_states=False)
        return SimpleNamespace(logits=self.lm_head(out.last_hidden_state))


def test_module_b_v2_mock_qwen2_e2e_and_aggregate(tmp_path: Path) -> None:
    """Full end-to-end mock-Qwen2 test exercising mid-layer pooling, all 3 routers,
    all 5 arms (including symmetric RAG on in-domain + OOD + WT2 PPL), zero forgetting drift,
    exact zero identity OOD drift, and aggregation!
    """
    torch.manual_seed(11)
    base_state = {k: v.clone() for k, v in _TinyQwenForCausalLM().state_dict().items()}

    def _model_loader() -> nn.Module:
        m = _TinyQwenForCausalLM()
        m.load_state_dict(base_state)
        return m

    tok = _TinyWordTok()

    def _ds_loader() -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for idx, lp in enumerate(MODB_V2_LEAVES):
            kw = f"dom{idx}alpha dom{idx}beta"
            out[lp] = {
                "train": [(f"Question: {kw} sample {j} details\nAnswer:", f" A") for j in range(10)],
                "eval": [(f"Question: {kw} eval {j} query\nAnswer:", f" A") for j in range(6)],
            }
        out["ood_wikitext2"] = {"eval": [f"Neutral encyclopedic prose passage {j} about rivers and history." for j in range(6)]}
        out["ood_truthfulqa30"] = {"eval": [(f"Question: general myth trivia item {j}\nAnswer:", " B") for j in range(6)]}
        out["ood_mmlu_unseen60"] = {"eval": [(f"Question: ancient treaty chronicle {j}\nAnswer:", " C") for j in range(6)]}
        return out

    work_dir = tmp_path / "runs"
    for s in (101, 102):
        payload = run_qwen_seed(
            model_id="mock/qwen2-tiny",
            seed=s,
            work_dir=work_dir,
            n_steps=2,
            grad_accum=1,
            lora_rank=2,
            shared_rank=4,
            ppca_rank=4,
            rag_k=2,
            require_clean_git=False,
            model_loader=_model_loader,
            tokenizer_loader=lambda: tok,
            dataset_loader=_ds_loader,
        )
        assert payload["mid_layer_idx"] == 2  # L // 2 for 4-layer mock Qwen2
        assert set(payload["routers"].keys()) == {
            "v1_uncentered_residual",
            "standard_lw_mahalanobis",
            "v2_stageA_ppca_conformal",
        }
        assert payload["arms"]["isolated_lora_bank_v2"]["max_forgetting_logit_drift"] == 0.0
        assert payload["arms"]["isolated_lora_bank_v2"]["max_identity_ood_drift"] == 0.0
        # Verify RAG evaluated symmetrically on BOTH in-domain AND all OOD sets (including WT2 PPL)
        assert payload["arms"]["rag_fewshot"]["wt2_ppl"] > 0.0
        assert "mmlu_unseen60_acc" in payload["arms"]["rag_fewshot"]

    summary_p = tmp_path / "summary.json"
    summary = aggregate_module_b_v2(work_dir, summary_p)
    assert summary_p.exists()
    assert summary["n_seeds"] == 2
    assert summary["invariants"]["max_forgetting_logit_drift"] == 0.0
    assert summary["invariants"]["max_identity_ood_drift"] == 0.0
    assert summary["gates"]["final_verdict"] in (
        "PROVEN_STRONG_NOVEL",
        "PROVEN_STRONG_TIE_MAHALANOBIS",
        "MAHALANOBIS_BEATS_STAGEA_PPCA",
        "PERMANENTLY_CLOSE_MODULE_B",
        "MIXED_NO_FORGETTING_REGIME",
    )
