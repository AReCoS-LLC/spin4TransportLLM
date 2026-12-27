# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""First-principles FP64 unit tests for PaTH Attention, DeltaNet, Neg-Eig DeltaNet,
Gated DeltaNet, statistical confidence intervals, and strict git-reproducibility guards.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from baselines_frontier import (
    DeltaNetBlock,
    DeltaProductBlock,
    PaTHAttentionBlock,
    StandardCausalAttentionBlock,
    deltanet_recurrence_exact,
    deltaproduct_recurrence_exact,
    estimate_block_flops_per_token_seq,
    path_attention_exact,
)
from stats_ci import (
    holm_bonferroni_adjust,
    paired_seed_test,
    seed_summary_with_ci,
    wilson_ci,
)
from spin4_transport import LieAlgebraExpDecayFilter, LieAlgebraLQROBLTRController, Spin4TransformerBlock
from sys_metrics import collect_environment_disclosure


def _dense_path_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, w: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Explicit O(T^2 d^2) dense matrix-product reference for PaTH attention in FP64."""
    B, H, T, dh = q.shape
    w_hat = F.normalize(w, p=2, dim=-1, eps=1e-12)
    I = torch.eye(dh, dtype=q.dtype, device=q.device)
    # Build P_t = I - beta_t w_t w_t^T
    P = I[None, None, None, :, :] - beta.unsqueeze(-1) * torch.einsum("bhti,bhtj->bhtij", w_hat, w_hat)
    scores = torch.full((B, H, T, T), float("-inf"), dtype=q.dtype, device=q.device)
    scale = 1.0 / math.sqrt(float(dh))
    for i in range(T):
        H_prod = I.expand(B, H, dh, dh).clone()
        # j = i: empty product I
        scores[:, :, i, i] = (q[:, :, i] * k[:, :, i]).sum(dim=-1) * scale
        for j in range(i - 1, -1, -1):
            # H_{i, j} = P_i ... P_{j+1} = H_{i, j+1} @ P_{j+1}
            H_prod = torch.matmul(H_prod, P[:, :, j + 1])
            hk = torch.einsum("bhcd,bhd->bhc", H_prod, k[:, :, j])
            scores[:, :, i, j] = (q[:, :, i] * hk).sum(dim=-1) * scale
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, v)


def _dense_deltanet_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, alpha: torch.Tensor | None = None
) -> torch.Tensor:
    """Explicit dense matrix recurrence S_t = alpha_t S_{t-1}(I - beta_t k_t k_t^T) + beta_t v_t k_t^T."""
    B, H, T, dh = q.shape
    k_hat = F.normalize(k, p=2, dim=-1, eps=1e-12)
    q_hat = F.normalize(q, p=2, dim=-1, eps=1e-12)
    I = torch.eye(dh, dtype=q.dtype, device=q.device)
    S = torch.zeros((B, H, dh, dh), dtype=q.dtype, device=q.device)
    ys = []
    for t in range(T):
        k_t = k_hat[:, :, t]
        q_t = q_hat[:, :, t]
        v_t = v[:, :, t]
        b_t = beta[:, :, t, :].unsqueeze(-1)  # (B, H, 1, 1)
        P_t = I[None, None, :, :] - b_t * torch.einsum("bhi,bhj->bhij", k_t, k_t)
        if alpha is not None:
            a_t = alpha[:, :, t, :].unsqueeze(-1)
            S = a_t * torch.matmul(S, P_t) + b_t * torch.einsum("bhi,bhj->bhij", v_t, k_t)
        else:
            S = torch.matmul(S, P_t) + b_t * torch.einsum("bhi,bhj->bhij", v_t, k_t)
        ys.append(torch.einsum("bhij,bhj->bhi", S, q_t).unsqueeze(2))
    return torch.cat(ys, dim=2)


def test_path_attention_exact_fp64_parity_and_beta_limits() -> None:
    torch.manual_seed(7)
    B, H, T, dh = 2, 3, 9, 8
    q = torch.randn(B, H, T, dh, dtype=torch.float64)
    k = torch.randn(B, H, T, dh, dtype=torch.float64)
    v = torch.randn(B, H, T, dh, dtype=torch.float64)
    w = torch.randn(B, H, T, dh, dtype=torch.float64)
    beta = 2.0 * torch.rand(B, H, T, 1, dtype=torch.float64)

    out = path_attention_exact(q, k, v, w, beta)
    ref = _dense_path_reference(q, k, v, w, beta)
    assert float((out - ref).abs().max()) < 1e-13

    # Exact reduction to causal NoPE SDPA at beta = 0
    out_zero = path_attention_exact(q, k, v, w, torch.zeros_like(beta))
    sdpa_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert float((out_zero - sdpa_ref).abs().max()) < 1e-13

    # Singularity-free forward & backward at beta = 1.0 (det(P_t) == 0!)
    q_s = q.clone().requires_grad_(True)
    k_s = k.clone().requires_grad_(True)
    w_s = w.clone().requires_grad_(True)
    beta_one = torch.ones_like(beta, requires_grad=True)
    out_one = path_attention_exact(q_s, k_s, v, w_s, beta_one)
    ref_one = _dense_path_reference(q_s, k_s, v, w_s, beta_one)
    assert float((out_one - ref_one).detach().abs().max()) < 1e-13
    out_one.pow(2).sum().backward()
    for t_grad in (q_s.grad, k_s.grad, w_s.grad, beta_one.grad):
        assert t_grad is not None and torch.isfinite(t_grad).all()

    # Exact Householder orthogonality & det = -1 at beta = 2.0
    w_hat = F.normalize(w[0, 0, 0], p=2, dim=-1)
    P2 = torch.eye(dh, dtype=torch.float64) - 2.0 * torch.outer(w_hat, w_hat)
    assert float((P2.T @ P2 - torch.eye(dh, dtype=torch.float64)).abs().max()) < 1e-14
    assert abs(float(torch.linalg.det(P2)) + 1.0) < 1e-14


@pytest.mark.parametrize("use_alpha", [False, True])
def test_deltanet_recurrence_exact_fp64_parity(use_alpha: bool) -> None:
    torch.manual_seed(13)
    B, H, T, dh = 2, 3, 10, 8
    q = torch.randn(B, H, T, dh, dtype=torch.float64)
    k = torch.randn(B, H, T, dh, dtype=torch.float64)
    v = torch.randn(B, H, T, dh, dtype=torch.float64)
    beta = 2.0 * torch.rand(B, H, T, 1, dtype=torch.float64)
    alpha = torch.rand(B, H, T, 1, dtype=torch.float64) if use_alpha else None

    out = deltanet_recurrence_exact(q, k, v, beta, alpha)
    ref = _dense_deltanet_reference(q, k, v, beta, alpha)
    assert float((out - ref).abs().max()) < 1e-13


def test_deltanet_eigenvalue_spectrum_positive_vs_negeig() -> None:
    torch.manual_seed(19)
    dh = 8
    k_hat = F.normalize(torch.randn(dh, dtype=torch.float64), p=2, dim=-1)
    I = torch.eye(dh, dtype=torch.float64)
    # Standard DeltaNet beta in (0, 1) -> eigenvalues strictly in (0, 1]
    for b in (0.1, 0.5, 0.99):
        eig = torch.linalg.eigvalsh(I - b * torch.outer(k_hat, k_hat))
        assert float(eig.min()) > 0.0 and float(eig.max()) <= 1.0 + 1e-14
    # Neg-Eig DeltaNet beta in (1, 2] -> negative eigenvalue in [-1, 0)
    for b in (1.5, 2.0):
        eig = torch.linalg.eigvalsh(I - b * torch.outer(k_hat, k_hat))
        assert abs(float(eig.min()) - (1.0 - b)) < 1e-14
        assert float(eig.min()) < 0.0


@pytest.mark.parametrize(
    "block_factory",
    [
        lambda: PaTHAttentionBlock(32, 2, 64),
        lambda: PaTHAttentionBlock(32, 2, 64, use_short_conv=True, conv_size=3),
        lambda: DeltaNetBlock(32, 2, 64, beta_scale=1.0),
        lambda: DeltaNetBlock(32, 2, 64, beta_scale=2.0, use_short_conv=True),
        lambda: DeltaNetBlock(32, 2, 64, beta_scale=1.0, use_decay_gate=True, decay_mode="mamba2", use_short_conv=True),
        lambda: DeltaProductBlock(32, 2, 64, num_householder=2, allow_neg_eigval=True, use_short_conv=True),
        lambda: DeltaProductBlock(32, 2, 64, num_householder=3, allow_neg_eigval=True, use_short_conv=True),
        lambda: StandardCausalAttentionBlock(32, 2, 64, mode="rope"),
        lambda: StandardCausalAttentionBlock(32, 2, 64, mode="yarn_rope", train_max_len=16),
        lambda: StandardCausalAttentionBlock(32, 2, 64, mode="alibi"),
        lambda: StandardCausalAttentionBlock(32, 2, 64, mode="nope"),
        lambda: Spin4TransformerBlock(32, 2, 64, causal=True, dynamics_mode="exp_decay", map_type="exp"),
    ],
)
def test_strict_causality_zero_future_leak(block_factory) -> None:
    torch.manual_seed(29)
    blk = block_factory().double().eval()
    x1 = torch.randn(2, 12, 32, dtype=torch.float64)
    x2 = x1.clone()
    x2[:, 6:, :] += 3.5 * torch.randn_like(x2[:, 6:, :])
    with torch.no_grad():
        y1 = blk(x1)
        y2 = blk(x2)
    assert float((y1[:, :6, :] - y2[:, :6, :]).abs().max()) == 0.0
    assert float((y1[:, 6:, :] - y2[:, 6:, :]).abs().max()) > 1e-6


def test_s5_vs_a5_simplex_representation_theorem() -> None:
    """Verify exact representation-theoretic structure on the 4D standard simplex irrep:
      - Every S_5 transposition has det = -1 and rank(P - I) = 1 (exact Householder reflection).
      - Every A_5 5-cycle has det = +1 (in SO(4)) and rank(R - I) = 4 (cannot be 1 reflection).
    """
    E = torch.zeros((4, 5), dtype=torch.float64)
    for k in range(4):
        E[k, : k + 1] = 1.0
        E[k, k + 1] = -(k + 1.0)
        E[k] /= torch.linalg.vector_norm(E[k])

    def _simplex_mat(perm: tuple[int, ...]) -> torch.Tensor:
        P = torch.zeros((5, 5), dtype=torch.float64)
        for src, dst in enumerate(perm):
            P[dst, src] = 1.0
        return E @ P @ E.T

    # Transposition (0 1) in S_5 \ A_5
    R_swap = _simplex_mat((1, 0, 2, 3, 4))
    assert abs(float(torch.linalg.det(R_swap)) + 1.0) < 1e-14
    assert int(torch.linalg.matrix_rank(R_swap - torch.eye(4, dtype=torch.float64))) == 1

    # 5-cycle (0 1 2 3 4) in A_5
    R_cyc5 = _simplex_mat((1, 2, 3, 4, 0))
    assert abs(float(torch.linalg.det(R_cyc5)) - 1.0) < 1e-14
    assert int(torch.linalg.matrix_rank(R_cyc5 - torch.eye(4, dtype=torch.float64))) == 4


def test_wilson_and_seed_ci_and_git_guard() -> None:
    w_zero = wilson_ci(0, 100)
    assert w_zero["rate"] == 0.0 and w_zero["ci95_low"] == 0.0 and 3.0 < w_zero["ci95_high"] < 4.0

    w_full = wilson_ci(100, 100)
    assert w_full["rate"] == 100.0 and 96.0 < w_full["ci95_low"] < 97.0 and w_full["ci95_high"] == 100.0

    w_mid = wilson_ci(88, 100)
    assert w_mid["ci95_low"] < 88.0 < w_mid["ci95_high"]

    s = seed_summary_with_ci([80.0, 82.0, 84.0, 86.0, 88.0])
    assert s["n_seeds"] == 5 and abs(s["mean"] - 84.0) < 1e-6
    assert s["t_ci95_low"] < 84.0 < s["t_ci95_high"]
    assert s["boot_ci95_low"] < 84.0 < s["boot_ci95_high"]

    with pytest.raises(TypeError):
        collect_environment_disclosure(torch.device("cpu"))  # type: ignore[arg-type]

    env = collect_environment_disclosure(ROOT)
    assert env["git_commit"] != "unknown" and len(env["git_commit"]) == 40


def test_deltaproduct_exact_fp64_parity_against_dense_householder_product() -> None:
    """Verify DeltaProduct n_h=2,3 recurrence matches explicit dense matrix-product
    reference S_t = alpha_t * S_{t-1} prod_j (I - beta_{t,j} k k^T) + ... to < 1e-13 FP64."""
    torch.manual_seed(123)
    B, H, T, dh = 2, 2, 6, 4
    for n_h in (2, 3):
        q = torch.randn(B, H, T, dh, dtype=torch.float64)
        k = torch.randn(B, H, T, n_h, dh, dtype=torch.float64)
        v = torch.randn(B, H, T, n_h, dh, dtype=torch.float64)
        beta = 2.0 * torch.sigmoid(torch.randn(B, H, T, n_h, 1, dtype=torch.float64))
        alpha = torch.sigmoid(torch.randn(B, H, T, 1, dtype=torch.float64))

        y_impl = deltaproduct_recurrence_exact(q, k, v, beta, alpha)

        # Explicit dense matrix-product reference
        k_hat = torch.nn.functional.normalize(k, p=2, dim=-1, eps=1e-12)
        q_hat = torch.nn.functional.normalize(q, p=2, dim=-1, eps=1e-12)
        I = torch.eye(dh, dtype=torch.float64)
        S = torch.zeros(B, H, dh, dh, dtype=torch.float64)
        ys_ref = []
        for t in range(T):
            S = alpha[:, :, t, :, None] * S
            for j in range(n_h):
                kj = k_hat[:, :, t, j, :]
                vj = v[:, :, t, j, :]
                bj = beta[:, :, t, j, :, None]
                P = I - bj * (kj.unsqueeze(-1) @ kj.unsqueeze(-2))
                S = S @ P + bj * (vj.unsqueeze(-1) @ kj.unsqueeze(-2))
            ys_ref.append((S @ q_hat[:, :, t, :].unsqueeze(-1)).squeeze(-1))
        y_ref = torch.stack(ys_ref, dim=2)
        assert float((y_impl - y_ref).abs().max()) < 1e-13


def test_non_control_exp_decay_exact_param_parity_and_step0() -> None:
    """Verify LieAlgebraExpDecayFilter has EXACT same param count as LieAlgebraLQROBLTRController
    (8 * n_heads per layer = +64 across 2 layers for n_heads=4) and exact step-0 zero output."""
    n_heads = 4
    ctrl_lqr = LieAlgebraLQROBLTRController(n_heads, multiscale_delay=True)
    ctrl_ema = LieAlgebraExpDecayFilter(n_heads, multiscale_init=True)
    p_lqr = sum(p.numel() for p in ctrl_lqr.parameters())
    p_ema = sum(p.numel() for p in ctrl_ema.parameters())
    assert p_lqr == 32 and p_ema == 32

    r_zero = torch.zeros(2, n_heads, 1, 10, 6, dtype=torch.float64)
    du, st = ctrl_ema(r_zero)
    assert float(du.detach().abs().max()) == 0.0 and float(st.detach().abs().max()) == 0.0


def test_ci_clipping_paired_test_and_holm_bonferroni() -> None:
    """Verify [0, 100] CI clipping, exact paired permutation p-value, and Holm-Bonferroni."""
    # Never print CI > 100 or < 0
    s_hi = seed_summary_with_ci([99.5, 100.0, 99.0, 100.0, 98.5])
    assert 0.0 <= s_hi["t_ci95_low"] <= s_hi["mean"] <= s_hi["t_ci95_high"] <= 100.0
    s_lo = seed_summary_with_ci([0.5, 0.0, 2.0, 0.0, 1.0])
    assert 0.0 <= s_lo["t_ci95_low"] <= s_lo["mean"] <= s_lo["t_ci95_high"] <= 100.0

    # Paired test on 5 seeds where A consistently beats B
    pt = paired_seed_test([95.0, 96.0, 97.0, 98.0, 96.5], [88.0, 89.0, 90.0, 89.5, 90.0])
    assert pt["wins_a_gt_b"] == 5 and pt["mean_diff"] > 6.0
    assert pt["p_paired_t"] < 0.001
    assert abs(pt["p_paired_perm_exact"] - (2.0 / 32.0)) < 1e-6

    # Holm-Bonferroni exact step-down check: raw [0.001, 0.01, 0.04, 0.20] -> [0.004, 0.03, 0.08, 0.20]
    adj = holm_bonferroni_adjust([0.04, 0.001, 0.20, 0.01])
    assert adj == [0.08, 0.004, 0.2, 0.03]

    # FLOPs estimator covers DeltaProduct and exp_decay cleanly
    f_dp2 = estimate_block_flops_per_token_seq("deltaproduct_h2", 48, 4, 96, 17, use_short_conv=True)
    f_dp3 = estimate_block_flops_per_token_seq("deltaproduct_h3", 48, 4, 96, 17, use_short_conv=True)
    assert f_dp3 > f_dp2 > 0
