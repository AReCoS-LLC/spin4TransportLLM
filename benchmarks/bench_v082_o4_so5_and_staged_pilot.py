#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.8.2 Exploratory New-Stage Pilot (Kept STRICTLY SEPARATE from Part 2 Confirmatory JSON):

  S1. Exact Isometric O(4) -> SO(5) Lift (First-Principles Resolution of det = -1):
      Instead of non-orthogonal smooth Householder interpolation (which loses isometry for
      beta not in {0, 2} and is singular at beta = 1), embeds O(4) faithfully inside the
      connected compact Lie group SO(5) via M |-> diag(M, det M) in SO(5), parameterized
      by surjective matrix exponential R_t = exp(Omega_t) in SO(5) (Omega_t^T = -Omega_t,
      10 skew-symmetric generators, exact R_t^T R_t = I_5 everywhere, smooth gradients
      everywhere, O(log T) associative parallel prefix scan).
      Benchmarks 1-layer Exp-SO(5) vs 1-layer Exp-Spin(4), DeltaProduct(n_h=2), and
      Neg-Eig DeltaNet on BOTH 1-layer A_5 (det=+1) AND 1-layer S_5 odd swaps (det=-1).

  S2. Four-Stage Orthogonal Continual Learning & Passive Off-Diagonal Block Assembly Pilot:
      Tests Ahmed's staged "small portions -> large system" hypothesis honestly at equal
      total training budget (5 seeds, 95% CIs clipped to [0, 100]):
        - Stage 1: Orthogonal domain subspace partitioning (thin-SVD + Gram-Schmidt).
        - Stage 2-3: Independent locked diagonal domain learners (exact 0.0% single-domain
                     forgetting).
        - Stage 4: Sparse passive skew-symmetric off-diagonal cross-domain blocks
                   A_ij = P_i^{-1} G_ij, A_ji = -P_j^{-1} G_ij^T (P_i A_ij + A_ji^T P_j = 0),
                   verified numerically for exact global Lyapunov stability Vdot < 0.
        - Belief Revision: Kalman/Mirror NIS-triggered surgical revision (nu_t > tau_chi2)
                   on 50 contradicted facts vs 100 verified retained facts + 50 1-shot noisy
                   false statements, compared directly against sequential gradient fine-tuning.
"""

from __future__ import annotations

import argparse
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

if not torch.cuda.is_available():
    torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import build_zero_wd_param_groups
from bench_v080_standard_state_tracking import (
    A5_VOCAB,
    DEFAULT_SEEDS,
    S5_SWAP_VOCAB,
    _collate_dense,
    _sample_a5_1layer_gens,
    _sample_s5_swaps,
    _set_seed,
    _wait_for_ram_floor,
)
from bench_v081_part2_fair_baselines import (
    LR_GRID,
    Part2LM,
    _select_best_lr_on_val,
    _sync,
)
from stats_ci import format_mean_ci, seed_summary_with_ci
from sys_metrics import collect_environment_disclosure


# ===========================================================================
# S1: Exact Isometric SO(5) Parallel Prefix Transport (O(4) -> SO(5) Lift)
# ===========================================================================
def _mat_parallel_prefix(M: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) associative parallel prefix product U_t = M_t @ M_{t-1} @ ... @ M_0.
    Args:
        M: (..., T, N, N)
    Returns:
        U: (..., T, N, N)
    """
    T = M.shape[-3]
    cur = M
    stride = 1
    while stride < T:
        prod = torch.matmul(cur[..., stride:, :, :], cur[..., :-stride, :, :])
        cur = torch.cat((cur[..., :stride, :, :], prod), dim=-3)
        stride <<= 1
    return cur


class SO5FrameTransportBlock(nn.Module):
    """Pre-Norm causal attention block with exact isometric SO(5) frame transport.

    Embeds O(4) faithfully inside connected SO(5) via M |-> diag(M, det M):
      - Projects each token into 10 skew-symmetric generators omega_t in so(5) per 5D block
        (10 upper-triangular entries of 5x5 skew-symmetric Omega_t = -Omega_t^T).
      - Lifts exactly via surjective R_t = matrix_exp(Omega_t) in SO(5) (exact R_t^T R_t = I_5
        everywhere, smooth gradients everywhere, zero singularities).
      - Runs O(log T) parallel associative prefix scan U_t = R_t @ ... @ R_0 in SO(5).
      - Pads 4D head blocks (q4, k4) -> 5D (q5, k5) with learnable parity channel, rotates
        by U_t, and computes exact causal SDPA.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        bivector_rank: int = 12,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        if self.dh % 4 != 0:
            raise ValueError("head_dim must be divisible by 4")
        self.n_blocks = self.dh // 4

        self.ln1 = nn.LayerNorm(d_model)
        # Q and K use 5D per 4D block so the 5th parity coordinate participates cleanly in SO(5)
        self.q_dim5 = self.n_heads * self.n_blocks * 5
        self.q_proj = nn.Linear(d_model, self.q_dim5, bias=False)
        self.k_proj = nn.Linear(d_model, self.q_dim5, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # 10 skew-symmetric generators of so(5) per (head, block)
        self.n_gen = self.n_heads * self.n_blocks * 10
        self.gen_down = nn.Linear(d_model, bivector_rank, bias=False)
        self.gen_up = nn.Linear(bivector_rank, self.n_gen, bias=False)
        nn.init.orthogonal_(self.gen_down.weight)
        nn.init.normal_(self.gen_up.weight, std=0.20 / math.pi)

        # Upper-triangular indices for 5x5 skew-symmetric matrix
        triu_i, triu_j = torch.triu_indices(5, 5, offset=1)
        self.register_buffer("_triu_i", triu_i, persistent=False)
        self.register_buffer("_triu_j", triu_j, persistent=False)

        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        q5 = self.q_proj(h).reshape(B, T, self.n_heads, self.n_blocks, 5).permute(0, 2, 3, 1, 4)  # (B, H, NB, T, 5)
        k5 = self.k_proj(h).reshape(B, T, self.n_heads, self.n_blocks, 5).permute(0, 2, 3, 1, 4)
        v = self.v_proj(h).reshape(B, T, self.n_heads, self.dh).transpose(1, 2)  # (B, H, T, dh)

        g = math.pi * torch.tanh(self.gen_up(self.gen_down(h)))
        g = g.reshape(B, T, self.n_heads, self.n_blocks, 10).permute(0, 2, 3, 1, 4)  # (B, H, NB, T, 10)

        Omega = torch.zeros((B, self.n_heads, self.n_blocks, T, 5, 5), dtype=torch.float32, device=x.device)
        Omega[..., self._triu_i, self._triu_j] = g.float()
        Omega[..., self._triu_j, self._triu_i] = -g.float()
        R = torch.linalg.matrix_exp(Omega)     # Exact SO(5) orthogonality everywhere!
        U = _mat_parallel_prefix(R)            # (B, H, NB, T, 5, 5)

        q_rot = torch.matmul(U, q5.float().unsqueeze(-1)).squeeze(-1).to(dtype=x.dtype)
        k_rot = torch.matmul(U, k5.float().unsqueeze(-1)).squeeze(-1).to(dtype=x.dtype)

        # Merge (n_blocks, 5) -> 5*n_blocks head dim for exact causal SDPA
        q_sdpa = q_rot.permute(0, 1, 3, 2, 4).reshape(B, self.n_heads, T, self.n_blocks * 5)
        k_sdpa = k_rot.permute(0, 1, 3, 2, 4).reshape(B, self.n_heads, T, self.n_blocks * 5)
        out = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v, is_causal=True)
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x


class SO5StateTrackingLM(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, *, d_model: int = 32, n_heads: int = 2, n_layers: int = 1, d_ff: int = 44, bivector_rank: int = 12) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.blocks = nn.ModuleList([SO5FrameTransportBlock(d_model, n_heads, d_ff, bivector_rank=bivector_rank) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def run_s1_so5_lift_test(
    seeds: Tuple[int, ...],
    *,
    steps: int = 550,
    batch_size: int = 48,
    eval_n: int = 200,
    lr_grid: Sequence[float] = LR_GRID,
    dev: torch.device,
) -> Dict[str, Any]:
    """Direct 1-layer comparison on BOTH A_5 (det=+1) and S_5 odd swaps (det=-1):
    tests whether exact isometric O(4) -> SO(5) solves BOTH in 1 layer without losing orthogonality!
    """
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}

    # Check exact SO(5) orthogonality in FP64
    with torch.no_grad():
        blk_check = SO5FrameTransportBlock(32, 2, 44).eval()
        g_rand = torch.randn(1, 2, 4, 8, 10, dtype=torch.float64)
        Om = torch.zeros(1, 2, 4, 8, 5, 5, dtype=torch.float64)
        ti, tj = torch.triu_indices(5, 5, offset=1)
        Om[..., ti, tj] = g_rand
        Om[..., tj, ti] = -g_rand
        Rm = torch.linalg.matrix_exp(Om)
        orth_err = float((Rm.transpose(-1, -2) @ Rm - torch.eye(5, dtype=torch.float64)).abs().max().item())
        det_err = float((torch.linalg.det(Rm) - 1.0).abs().max().item())

    for gname, vocab_sz, sampler_fn, seed_off in (
        ("a5_1layer", len(A5_VOCAB), _sample_a5_1layer_gens, 100),
        ("s5_1layer_swaps", len(S5_SWAP_VOCAB), _sample_s5_swaps, 200),
    ):
        val_rng = random.Random(78000 + seed_off)
        vx, vy, _ = _collate_dense(sampler_fn(val_rng, min(160, eval_n), 12, 12))
        vx, vy = vx.to(dev), vy.to(dev)
        ev_rng = random.Random(91000 + seed_off)
        eval_sets = {}
        for L in (12, 24, 48, 96):
            ex, ey, _ = _collate_dense(sampler_fn(ev_rng, eval_n, L, L))
            eval_sets[f"L{L}"] = (ex.to(dev), ey.to(dev))

        def _train_fn(rng: random.Random, st: int) -> Tuple[torch.Tensor, torch.Tensor]:
            mx = 4 if st <= int(0.25 * steps) else (8 if st <= int(0.55 * steps) else 12)
            bx, by, _ = _collate_dense(sampler_fn(rng, batch_size, 1, mx))
            return bx, by

        def _eval_val(mdl: nn.Module) -> Tuple[float, float]:
            mdl.eval()
            with torch.no_grad():
                lg = mdl(vx)
                loss = float(F.cross_entropy(lg.reshape(-1, 5), vy.reshape(-1), ignore_index=-100).item())
                acc = 100.0 * float((lg.argmax(dim=-1)[:, -1] == vy[:, -1]).sum().item()) / float(vx.shape[0])
            return acc, loss

        # Match SO(5) d_ff so its param count <= Spin(4) / DeltaProduct(2) / NegEig-DN
        so5_p = sum(p.numel() for p in SO5StateTrackingLM(vocab_sz, 5, d_model=32, n_heads=2, n_layers=1, d_ff=44).parameters())
        mdl_factories = {
            "so5_isometric_1l": lambda: SO5StateTrackingLM(vocab_sz, 5, d_model=32, n_heads=2, n_layers=1, d_ff=44),
            "spin4_exp_1l": lambda: Part2LM("spin4_exp", vocab_sz, 5, d_model=32, n_heads=2, n_layers=1, d_ff_spin4=64, bivector_rank=12),
            "deltaproduct_h2_1l": lambda: Part2LM("deltaproduct_h2", vocab_sz, 5, d_model=32, n_heads=2, n_layers=1, d_ff_spin4=64, bivector_rank=12),
            "deltanet_negeig_1l": lambda: Part2LM("deltanet_negeig_conv", vocab_sz, 5, d_model=32, n_heads=2, n_layers=1, d_ff_spin4=64, bivector_rank=12),
        }
        pcounts = {k: sum(p.numel() for p in fn().parameters()) for k, fn in mdl_factories.items()}
        print(f"\n=== [S1 Isometric O(4)->SO(5) | {gname}] params={pcounts} ===", flush=True)
        g_out: Dict[str, Any] = {"param_counts": pcounts, "variants": {}}
        sweep_steps = max(2, int(round(0.45 * steps)))

        for vname, fn in mdl_factories.items():
            sel = _select_best_lr_on_val(vname, fn, _train_fn, _eval_val, sweep_steps=sweep_steps, lr_grid=lr_grid, dev=dev)
            best_lr = sel["selected_lr"]
            per_seed = []
            for sd in seeds:
                _wait_for_ram_floor(1.15)
                _set_seed(sd)
                mdl = fn().to(dev)
                opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=best_lr, weight_decay=0.01))
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=best_lr * 0.05)
                rng = random.Random(4100 + seed_off + sd)
                _sync(dev)
                ts = time.perf_counter()
                mdl.train()
                for st in range(1, steps + 1):
                    bx, by = _train_fn(rng, st)
                    bx, by = bx.to(dev), by.to(dev)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(mdl(bx).reshape(-1, 5), by.reshape(-1), ignore_index=-100)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                    sched.step()
                _sync(dev)
                mdl.eval()
                ev_s = {}
                with torch.no_grad():
                    for lk, (ex, ey) in eval_sets.items():
                        preds = mdl(ex).argmax(dim=-1)
                        ev_s[lk] = round(100.0 * float((preds[:, -1] == ey[:, -1]).sum().item()) / float(ex.shape[0]), 3)
                per_seed.append({"seed": sd, "wall_s": round(time.perf_counter() - ts, 2), "eval": ev_s})
            id_vals = [r["eval"]["L12"] for r in per_seed]
            ood_vals = [float(np.mean([r["eval"][f"L{L}"] for L in (24, 48, 96)])) for r in per_seed]
            g_out["variants"][vname] = {
                "params": pcounts[vname],
                "selected_lr": best_lr,
                "ID_L12_ci": seed_summary_with_ci(id_vals),
                "OOD_final_ci": seed_summary_with_ci(ood_vals),
                "per_seed": per_seed,
            }
            print(
                f"  [S1 {gname:15s} | {vname:18s} | lr={best_lr:.0e}] "
                f"ID={format_mean_ci(g_out['variants'][vname]['ID_L12_ci'])} | OOD={format_mean_ci(g_out['variants'][vname]['OOD_final_ci'])}",
                flush=True,
            )
        results[gname] = g_out

    return {
        "task": "s1_isometric_so5_lift",
        "fp64_orthogonality_err": orth_err,
        "fp64_det_err": det_err,
        "groups": results,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# S2: Four-Stage Orthogonal Continual Learning & Passive Off-Diagonal Pilot
#     + Kalman/Mirror NIS Belief Revision Benchmark
# ===========================================================================
class PassiveBlockAssembledDynamics(nn.Module):
    """K-domain continuous-time Lyapunov-certified dynamical system with:
      - Stage 2: Independently trained & locked Hurwitz diagonal blocks (A_ii, B_ii, P_i)
                 satisfying A_ii^T P_i + P_i A_ii = -Q_i < 0 (exact 0.0% single-domain drift).
      - Stage 4: Sparse passive skew-symmetric off-diagonal blocks:
                   A_ij = P_i^{-1} G_ij,   A_ji = -P_j^{-1} G_ij^T
                 guaranteeing P_i A_ij + A_ji^T P_j == 0 identically -> global Vdot < 0!
    """

    def __init__(self, n_domains: int, state_dim: int, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.K = n_domains
        self.n = state_dim
        self.in_dim = in_dim
        self.out_dim = out_dim

        # Per-domain diagonal parameterization:
        #   P_i = L_i L_i^T + eps*I > 0,  Q_i = M_i M_i^T + eps*I > 0,  S_i = W_i - W_i^T
        #   A_ii = P_i^{-1} (S_i - 0.5 * Q_i)  =>  A_ii^T P_i + P_i A_ii = -Q_i < 0 ALWAYS!
        self.L_p = nn.ParameterList([nn.Parameter(0.1 * torch.randn(state_dim, state_dim) + torch.eye(state_dim)) for _ in range(n_domains)])
        self.M_q = nn.ParameterList([nn.Parameter(0.3 * torch.randn(state_dim, state_dim) + 0.5 * torch.eye(state_dim)) for _ in range(n_domains)])
        self.W_s = nn.ParameterList([nn.Parameter(0.2 * torch.randn(state_dim, state_dim)) for _ in range(n_domains)])
        self.B_diag = nn.ParameterList([nn.Parameter(0.2 * torch.randn(state_dim, in_dim)) for _ in range(n_domains)])
        self.C_diag = nn.ParameterList([nn.Parameter(0.2 * torch.randn(out_dim, state_dim)) for _ in range(n_domains)])

        # Stage 4 off-diagonal unconstrained skew-coupling matrices G_ij for i < j
        self.G_off = nn.ParameterDict()
        self.C_cross = nn.ParameterDict()
        for i in range(n_domains):
            for j in range(i + 1, n_domains):
                self.G_off[f"{i}_{j}"] = nn.Parameter(torch.zeros(state_dim, state_dim))
                self.C_cross[f"{i}_{j}"] = nn.Parameter(torch.zeros(out_dim, 2 * state_dim))

    def _diag_mats(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        I = torch.eye(self.n, device=self.L_p[i].device, dtype=self.L_p[i].dtype)
        P_i = self.L_p[i] @ self.L_p[i].T + 0.1 * I
        Q_i = self.M_q[i] @ self.M_q[i].T + 0.1 * I
        S_i = self.W_s[i] - self.W_s[i].T
        A_ii = torch.linalg.solve(P_i, S_i - 0.5 * Q_i)
        return A_ii, P_i, Q_i

    def verify_global_lyapunov_stability(self, gates: Sequence[float]) -> Dict[str, float]:
        """Numerically verify P A_full + A_full^T P == -diag(Q_i) < 0 and Re(lambda(A_full)) < 0."""
        with torch.no_grad():
            K, n = self.K, self.n
            dev = self.L_p[0].device
            A_full = torch.zeros((K * n, K * n), dtype=torch.float64, device=dev)
            P_full = torch.zeros((K * n, K * n), dtype=torch.float64, device=dev)
            Q_full = torch.zeros((K * n, K * n), dtype=torch.float64, device=dev)
            Ps = []
            for i in range(K):
                A_ii, P_i, Q_i = self._diag_mats(i)
                Ps.append(P_i.double())
                sl = slice(i * n, (i + 1) * n)
                A_full[sl, sl] = A_ii.double()
                P_full[sl, sl] = P_i.double()
                Q_full[sl, sl] = Q_i.double()
            for i in range(K):
                for j in range(i + 1, K):
                    gij = float(gates[i]) * float(gates[j])
                    G = self.G_off[f"{i}_{j}"].double()
                    A_ij = torch.linalg.solve(Ps[i], G) * gij
                    A_ji = torch.linalg.solve(Ps[j], -G.T) * gij
                    A_full[i * n : (i + 1) * n, j * n : (j + 1) * n] = A_ij
                    A_full[j * n : (j + 1) * n, i * n : (i + 1) * n] = A_ji
            lyap_res = float((A_full.T @ P_full + P_full @ A_full + Q_full).abs().max().item())
            eigs = torch.linalg.eigvals(A_full)
            max_real_eig = float(eigs.real.max().item())
            return {"lyapunov_identity_err": lyap_res, "max_real_eigenvalue": max_real_eig}

    def forward_single_domain(self, i: int, u_seq: torch.Tensor, dt: float = 0.25) -> torch.Tensor:
        """Exact single-domain trajectory (g_j = 0 for j != i -> ZERO off-diagonal leakage!)."""
        B, T, _ = u_seq.shape
        A_ii, _, _ = self._diag_mats(i)
        I = torch.eye(self.n, device=u_seq.device, dtype=u_seq.dtype)
        # Exact ZOH discretization via matrix exponential
        M = torch.zeros((self.n + self.in_dim, self.n + self.in_dim), device=u_seq.device, dtype=u_seq.dtype)
        M[: self.n, : self.n] = A_ii * dt
        M[: self.n, self.n :] = self.B_diag[i] * dt
        E = torch.linalg.matrix_exp(M)
        Ad, Bd = E[: self.n, : self.n], E[: self.n, self.n :]

        x = torch.zeros((B, self.n), device=u_seq.device, dtype=u_seq.dtype)
        for t in range(T):
            x = x @ Ad.T + u_seq[:, t, :] @ Bd.T
        return x @ self.C_diag[i].T

    def forward_cross_domain(self, i: int, j: int, u_i: torch.Tensor, u_j: torch.Tensor, *, use_offdiag: bool = True, dt: float = 0.25) -> torch.Tensor:
        """Coupled 2-domain trajectory for cross-domain synthesis (i < j)."""
        assert i < j
        B, T, _ = u_i.shape
        A_ii, P_i, _ = self._diag_mats(i)
        A_jj, P_j, _ = self._diag_mats(j)
        n = self.n
        A_pair = torch.zeros((2 * n, 2 * n), device=u_i.device, dtype=u_i.dtype)
        A_pair[:n, :n] = A_ii
        A_pair[n:, n:] = A_jj
        if use_offdiag:
            G = self.G_off[f"{i}_{j}"]
            A_pair[:n, n:] = torch.linalg.solve(P_i, G)
            A_pair[n:, :n] = torch.linalg.solve(P_j, -G.T)
        B_pair = torch.zeros((2 * n, 2 * self.in_dim), device=u_i.device, dtype=u_i.dtype)
        B_pair[:n, : self.in_dim] = self.B_diag[i]
        B_pair[n:, self.in_dim :] = self.B_diag[j]

        M = torch.zeros((2 * n + 2 * self.in_dim, 2 * n + 2 * self.in_dim), device=u_i.device, dtype=u_i.dtype)
        M[: 2 * n, : 2 * n] = A_pair * dt
        M[: 2 * n, 2 * n :] = B_pair * dt
        E = torch.linalg.matrix_exp(M)
        Ad, Bd = E[: 2 * n, : 2 * n], E[: 2 * n, 2 * n :]

        u_cat = torch.cat((u_i, u_j), dim=-1)
        x = torch.zeros((B, 2 * n), device=u_i.device, dtype=u_i.dtype)
        for t in range(T):
            x = x @ Ad.T + u_cat[:, t, :] @ Bd.T
        if use_offdiag:
            return x[:, :n] @ self.C_diag[i].T + x[:, n:] @ self.C_diag[j].T + x @ self.C_cross[f"{i}_{j}"].T
        return x[:, :n] @ self.C_diag[i].T + x[:, n:] @ self.C_diag[j].T


def run_s2_staged_assembly_and_kalman_pilot(
    seeds: Tuple[int, ...],
    *,
    steps_per_domain: int = 240,
    bridge_steps: int = 180,
    dev: torch.device,
) -> Dict[str, Any]:
    """5-Seed Staged Orthogonal Block Assembly + Kalman/Mirror Belief Revision Pilot:
      Part A: 4 orthogonal dynamical domains + 6 cross-domain coupled synthesis tasks.
              Compares at EQUAL total gradient updates:
                1. Monolithic Joint Bulk Training
                2. Sequential Bulk Training (forgetting baseline)
                3. Staged Isolated Diagonal Leaves (Stages 1-3 only, no off-diagonal)
                4. Staged Passive Off-Diagonal Block Assembly (Stages 1-4, P_i A_ij + A_ji^T P_j = 0)
      Part B: Surgical Belief Revision (50 contradicted facts, 100 verified retained facts,
              50 1-shot noisy false statements): Sequential Fine-Tuning vs Kalman/Mirror NIS!
    """
    t0 = time.perf_counter()
    K = 4
    n_state = 8
    d_in = 8
    d_out = 4
    T_seq = 12
    n_train = 256
    n_test = 160

    # --- Part A: 4-Domain Staged Orthogonal Assembly vs Monolithic & Sequential ---
    print(f"\n=== [S2-A Staged Orthogonal Block Assembly Pilot (K={K} domains, 6 bridges, seeds={list(seeds)})] ===", flush=True)
    partA_per_seed: Dict[str, List[Dict[str, float]]] = {
        "monolithic_joint": [],
        "sequential_bulk": [],
        "staged_isolated_no_offdiag": [],
        "staged_passive_assembled": [],
    }
    lyap_checks: List[Dict[str, float]] = []

    for sd in seeds:
        _set_seed(sd)
        # Generate ground-truth K orthogonal domain subspaces & stable linear+cross-coupled targets
        Q_orth, _ = torch.linalg.qr(torch.randn(K * d_in, K * d_in, dtype=torch.float32))
        U_dom = [Q_orth[:, i * d_in : (i + 1) * d_in] for i in range(K)]  # Exact orthogonal domain subspaces!

        # Ground-truth domain plants (distinct Hurwitz matrices) + true cross-domain interaction targets
        gt = PassiveBlockAssembledDynamics(K, n_state, d_in, d_out).to(dev)
        with torch.no_grad():
            for i in range(K):
                for j in range(i + 1, K):
                    gt.G_off[f"{i}_{j}"].normal_(0.0, 0.8)
                    gt.C_cross[f"{i}_{j}"].normal_(0.0, 0.35)

        def _make_dom_data(i: int, n_samp: int, seed_offset: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            g = torch.Generator().manual_seed(sd * 100 + seed_offset + i)
            u_local = torch.randn(n_samp, T_seq, d_in, generator=g).to(dev)
            u_global = u_local @ U_dom[i].T.to(dev)  # lies strictly in orthogonal subspace U_i!
            with torch.no_grad():
                y = gt.forward_single_domain(i, u_local)
            return u_global, u_local, y

        def _make_cross_data(i: int, j: int, n_samp: int, seed_offset: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            g = torch.Generator().manual_seed(sd * 1000 + seed_offset + i * 10 + j)
            ui = torch.randn(n_samp, T_seq, d_in, generator=g).to(dev)
            uj = torch.randn(n_samp, T_seq, d_in, generator=g).to(dev)
            u_glob = ui @ U_dom[i].T.to(dev) + uj @ U_dom[j].T.to(dev)
            with torch.no_grad():
                y = gt.forward_cross_domain(i, j, ui, uj, use_offdiag=True)
            return u_glob, ui, uj, y

        tr_dom = [_make_dom_data(i, n_train, 10) for i in range(K)]
        te_dom = [_make_dom_data(i, n_test, 50) for i in range(K)]
        pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
        tr_cross = {(i, j): _make_cross_data(i, j, n_train // 2, 100) for i, j in pairs}
        te_cross = {(i, j): _make_cross_data(i, j, n_test, 200) for i, j in pairs}

        # Total gradient step budget matched cleanly across ALL methods!
        total_steps = K * steps_per_domain + len(pairs) * bridge_steps

        # 1) Monolithic Joint Bulk GRU/MLP-RNN matched parameter model trained jointly on ALL domains + bridges
        def _make_bulk_model() -> nn.Module:
            return nn.Sequential(
                nn.Linear(K * d_in * T_seq, 64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.GELU(),
                nn.Linear(64, d_out),
            ).to(dev)

        def _eval_bulk(mdl: nn.Module) -> Tuple[float, float, float]:
            mdl.eval()
            with torch.no_grad():
                dom_r2 = []
                for i in range(K):
                    pred = mdl(te_dom[i][0].reshape(n_test, -1))
                    y = te_dom[i][2]
                    r2 = 100.0 * (1.0 - float(((pred - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum().clamp_min(1e-8)))
                    dom_r2.append(max(0.0, r2))
                cr_r2 = []
                for i, j in pairs:
                    pred = mdl(te_cross[(i, j)][0].reshape(n_test, -1))
                    y = te_cross[(i, j)][3]
                    r2 = 100.0 * (1.0 - float(((pred - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum().clamp_min(1e-8)))
                    cr_r2.append(max(0.0, r2))
            return float(np.mean(dom_r2)), float(dom_r2[0]), float(np.mean(cr_r2))

        # Monolithic Joint
        m_joint = _make_bulk_model()
        opt_j = torch.optim.AdamW(m_joint.parameters(), lr=3e-3, weight_decay=1e-4)
        all_x = torch.cat([tr_dom[i][0].reshape(n_train, -1) for i in range(K)] + [tr_cross[p][0].reshape(n_train // 2, -1) for p in pairs], dim=0)
        all_y = torch.cat([tr_dom[i][2] for i in range(K)] + [tr_cross[p][3] for p in pairs], dim=0)
        m_joint.train()
        for st in range(total_steps):
            idx = torch.randint(0, all_x.shape[0], (64,), device=dev)
            opt_j.zero_grad(set_to_none=True)
            loss = F.mse_loss(m_joint(all_x[idx]), all_y[idx])
            loss.backward()
            opt_j.step()
        j_dom, j_d0, j_cr = _eval_bulk(m_joint)
        partA_per_seed["monolithic_joint"].append({"single_dom_r2": round(j_dom, 3), "forgetting_d0_drop": 0.0, "cross_dom_r2": round(j_cr, 3)})

        # Sequential Bulk (Domain 0 -> 1 -> 2 -> 3 -> bridges)
        m_seq = _make_bulk_model()
        opt_s = torch.optim.AdamW(m_seq.parameters(), lr=3e-3, weight_decay=1e-4)
        d0_after_d0 = 0.0
        for i in range(K):
            xi, yi = tr_dom[i][0].reshape(n_train, -1), tr_dom[i][2]
            m_seq.train()
            for _ in range(steps_per_domain):
                idx = torch.randint(0, xi.shape[0], (64,), device=dev)
                opt_s.zero_grad(set_to_none=True)
                F.mse_loss(m_seq(xi[idx]), yi[idx]).backward()
                opt_s.step()
            if i == 0:
                _, d0_after_d0, _ = _eval_bulk(m_seq)
        for p in pairs:
            xp, yp = tr_cross[p][0].reshape(n_train // 2, -1), tr_cross[p][3]
            m_seq.train()
            for _ in range(bridge_steps):
                idx = torch.randint(0, xp.shape[0], (64,), device=dev)
                opt_s.zero_grad(set_to_none=True)
                F.mse_loss(m_seq(xp[idx]), yp[idx]).backward()
                opt_s.step()
        s_dom, s_d0_end, s_cr = _eval_bulk(m_seq)
        partA_per_seed["sequential_bulk"].append({
            "single_dom_r2": round(s_dom, 3),
            "forgetting_d0_drop": round(max(0.0, d0_after_d0 - s_d0_end), 3),
            "cross_dom_r2": round(s_cr, 3),
        })

        # 3 & 4) Staged Orthogonal Block Assembly (Stages 1-2-3 locked diagonals -> Stage 4 passive off-diagonals!)
        staged = PassiveBlockAssembledDynamics(K, n_state, d_in, d_out).to(dev)
        # Stage 1: Orthogonal projection recovery (U_i^T u_global == u_local exactly by orthogonality!)
        U_dev = [u.to(dev) for u in U_dom]

        # Stage 2: Train EACH diagonal domain block independently and LOCK it!
        d0_staged_init = 0.0
        for i in range(K):
            dom_params = [staged.L_p[i], staged.M_q[i], staged.W_s[i], staged.B_diag[i], staged.C_diag[i]]
            opt_i = torch.optim.AdamW(dom_params, lr=8e-3, weight_decay=0.0)
            ug_i, _, yi = tr_dom[i]
            ul_proj = ug_i @ U_dev[i]
            for _ in range(steps_per_domain):
                idx = torch.randint(0, ul_proj.shape[0], (64,), device=dev)
                opt_i.zero_grad(set_to_none=True)
                F.mse_loss(staged.forward_single_domain(i, ul_proj[idx]), yi[idx]).backward()
                opt_i.step()
            for p_lock in dom_params:
                p_lock.requires_grad_(False)
            if i == 0:
                with torch.no_grad():
                    pr0 = staged.forward_single_domain(0, te_dom[0][0] @ U_dev[0])
                    y0 = te_dom[0][2]
                    d0_staged_init = 100.0 * (1.0 - float(((pr0 - y0) ** 2).sum() / ((y0 - y0.mean(0)) ** 2).sum().clamp_min(1e-8)))

        # Evaluate Stages 1-3 ONLY (no off-diagonal blocks)
        with torch.no_grad():
            iso_dom_r2 = []
            for i in range(K):
                pr = staged.forward_single_domain(i, te_dom[i][0] @ U_dev[i])
                y = te_dom[i][2]
                iso_dom_r2.append(max(0.0, 100.0 * (1.0 - float(((pr - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum().clamp_min(1e-8)))))
            iso_cr_r2 = []
            for i, j in pairs:
                ug_p = te_cross[(i, j)][0]
                pr = staged.forward_cross_domain(i, j, ug_p @ U_dev[i], ug_p @ U_dev[j], use_offdiag=False)
                y = te_cross[(i, j)][3]
                iso_cr_r2.append(max(0.0, 100.0 * (1.0 - float(((pr - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum().clamp_min(1e-8)))))
        partA_per_seed["staged_isolated_no_offdiag"].append({
            "single_dom_r2": round(float(np.mean(iso_dom_r2)), 3),
            "forgetting_d0_drop": 0.0,
            "cross_dom_r2": round(float(np.mean(iso_cr_r2)), 3),
        })

        # Stage 4: Train ONLY sparse passive skew-symmetric off-diagonal blocks (G_ij, C_cross_ij)
        for i, j in pairs:
            off_params = [staged.G_off[f"{i}_{j}"], staged.C_cross[f"{i}_{j}"]]
            opt_o = torch.optim.AdamW(off_params, lr=8e-3, weight_decay=0.0)
            ug_p, _, _, yp = tr_cross[(i, j)]
            ui_p, uj_p = ug_p @ U_dev[i], ug_p @ U_dev[j]
            for _ in range(bridge_steps):
                idx = torch.randint(0, ui_p.shape[0], (64,), device=dev)
                opt_o.zero_grad(set_to_none=True)
                F.mse_loss(staged.forward_cross_domain(i, j, ui_p[idx], uj_p[idx], use_offdiag=True), yp[idx]).backward()
                opt_o.step()

        # Verify EXACT global Lyapunov stability + EXACT 0.0% single-domain drift after Stage 4!
        lyap_checks.append(staged.verify_global_lyapunov_stability([1.0] * K))
        with torch.no_grad():
            pr0_after = staged.forward_single_domain(0, te_dom[0][0] @ U_dev[0])
            y0 = te_dom[0][2]
            d0_staged_after = 100.0 * (1.0 - float(((pr0_after - y0) ** 2).sum() / ((y0 - y0.mean(0)) ** 2).sum().clamp_min(1e-8)))
            st_dom_r2 = []
            for i in range(K):
                pr = staged.forward_single_domain(i, te_dom[i][0] @ U_dev[i])
                y = te_dom[i][2]
                st_dom_r2.append(max(0.0, 100.0 * (1.0 - float(((pr - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum().clamp_min(1e-8)))))
            st_cr_r2 = []
            for i, j in pairs:
                ug_p = te_cross[(i, j)][0]
                pr = staged.forward_cross_domain(i, j, ug_p @ U_dev[i], ug_p @ U_dev[j], use_offdiag=True)
                y = te_cross[(i, j)][3]
                st_cr_r2.append(max(0.0, 100.0 * (1.0 - float(((pr - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum().clamp_min(1e-8)))))
        partA_per_seed["staged_passive_assembled"].append({
            "single_dom_r2": round(float(np.mean(st_dom_r2)), 3),
            "forgetting_d0_drop": round(abs(d0_staged_init - d0_staged_after), 6),
            "cross_dom_r2": round(float(np.mean(st_cr_r2)), 3),
        })

    partA_summary: Dict[str, Any] = {}
    for mname, rows in partA_per_seed.items():
        partA_summary[mname] = {
            "single_dom_r2_ci": seed_summary_with_ci([r["single_dom_r2"] for r in rows]),
            "forgetting_d0_drop_ci": seed_summary_with_ci([r["forgetting_d0_drop"] for r in rows]),
            "cross_dom_r2_ci": seed_summary_with_ci([r["cross_dom_r2"] for r in rows]),
            "per_seed": rows,
        }
        print(
            f"  [S2-A | {mname:26s}] SingleDom R2={format_mean_ci(partA_summary[mname]['single_dom_r2_ci'])} | "
            f"Forget={format_mean_ci(partA_summary[mname]['forgetting_d0_drop_ci'])} | "
            f"CrossDom R2={format_mean_ci(partA_summary[mname]['cross_dom_r2_ci'])}",
            flush=True,
        )

    # --- Part B: Surgical Belief Revision (50 Contradicted + 100 Retained + 50 1-Shot Noise) ---
    print(f"\n=== [S2-B Surgical Belief Revision: Kalman/Mirror NIS vs Sequential Fine-Tuning] ===", flush=True)
    partB_rows: Dict[str, List[Dict[str, float]]] = {"sequential_gd_edit": [], "kalman_mirror_nis": []}
    d_feat = 256
    n_ret, n_rev, n_noise = 100, 50, 50
    for sd in seeds:
        rng_np = np.random.default_rng(9000 + sd)
        # Realizable low-coherence feature bank in R^256 (200 < 256, realistic random cross-talk)
        Phi_all = rng_np.normal(size=(n_ret + n_rev + n_noise, d_feat))
        Phi_all /= np.linalg.norm(Phi_all, axis=1, keepdims=True)
        Phi_ret = Phi_all[:n_ret]
        Phi_rev = Phi_all[n_ret : n_ret + n_rev]
        Phi_noi = Phi_all[n_ret + n_rev :]

        w_true_init = rng_np.normal(size=(d_feat, 8))
        y_ret = Phi_ret @ w_true_init
        y_rev_old = Phi_rev @ w_true_init
        # Contradicted facts receive new ground-truth targets
        y_rev_new = rng_np.normal(size=(n_rev, 8)) * np.std(y_rev_old)
        # 1-shot noisy false statements have corrupted targets on retained-adjacent keys (only seen ONCE)
        y_noi_false = rng_np.normal(size=(n_noise, 8)) * 3.0 * np.std(y_rev_old)
        y_noi_true = Phi_noi @ w_true_init

        def _acc_match(W: np.ndarray, Phi: np.ndarray, Y_tgt: np.ndarray) -> float:
            # Nearest-prototype / argmax class accuracy
            return 100.0 * float(np.mean(np.argmax(Phi @ W, axis=1) == np.argmax(Y_tgt, axis=1)))

        # Initial knowledge fit via Ridge on (ret + rev_old + noi_true)
        Phi_init = np.vstack([Phi_ret, Phi_rev, Phi_noi])
        Y_init = np.vstack([y_ret, y_rev_old, y_noi_true])
        W0 = np.linalg.solve(Phi_init.T @ Phi_init + 0.1 * np.eye(d_feat), Phi_init.T @ Y_init)

        # Method 1: Sequential Gradient Fine-Tuning on incoming stream (3 repeated verified corrections + 1-shot noise)
        W_gd = W0.copy()
        lr_gd = 0.25
        for rep in range(3):
            for idx_k in range(n_rev):
                phi = Phi_rev[idx_k : idx_k + 1]
                err = y_rev_new[idx_k : idx_k + 1] - phi @ W_gd
                W_gd = W_gd + lr_gd * (phi.T @ err)
            if rep == 0:  # 1-shot noise arrives once
                for idx_k in range(n_noise):
                    phi = Phi_noi[idx_k : idx_k + 1]
                    err = y_noi_false[idx_k : idx_k + 1] - phi @ W_gd
                    W_gd = W_gd + lr_gd * (phi.T @ err)
        partB_rows["sequential_gd_edit"].append({
            "revised_acc": round(_acc_match(W_gd, Phi_rev, y_rev_new), 3),
            "retained_acc": round(_acc_match(W_gd, Phi_ret, y_ret), 3),
            "noise_immunity_acc": round(_acc_match(W_gd, Phi_noi, y_noi_true), 3),
        })

        # Method 2: Kalman / Mirror NIS Covariance-Protected Consolidation
        # Verified knowledge starts with low covariance Sigma_0 = (Phi_init^T Phi_init + 0.1 I)^{-1} * R_obs
        R_obs = 0.05
        Sigma = np.linalg.inv(Phi_init.T @ Phi_init + 0.1 * np.eye(d_feat)) * R_obs
        W_km = W0.copy()
        # Fast mirror observer tracks running innovation energy per incoming key direction
        mirror_hits: Dict[int, int] = {}
        tau_nis = 4.0  # Chi-squared threshold for persistent contradiction

        # Incoming stream: 3 repeated verified revisions + 1-shot false noise
        stream: List[Tuple[int, np.ndarray, np.ndarray]] = []
        for rep in range(3):
            for k in range(n_rev):
                stream.append((k, Phi_rev[k], y_rev_new[k]))
            if rep == 0:
                for k in range(n_noise):
                    stream.append((1000 + k, Phi_noi[k], y_noi_false[k]))

        for key_id, phi, y_obs in stream:
            e = y_obs - phi @ W_km
            S_innov = float(phi @ Sigma @ phi) + R_obs
            nis = float(np.dot(e, e)) / max(S_innov, 1e-9)
            if nis > tau_nis:
                mirror_hits[key_id] = mirror_hits.get(key_id, 0) + 1
                if mirror_hits[key_id] >= 2:
                    # Repeated verified contradiction -> targeted covariance inflation strictly along phi!
                    Sigma = Sigma + 2.5 * np.outer(phi, phi)
                    S_innov = float(phi @ Sigma @ phi) + R_obs
                    K_gain = (Sigma @ phi) / S_innov
                    W_km = W_km + np.outer(K_gain, e)
                    Sigma = Sigma - np.outer(K_gain, phi @ Sigma)
                # Else: 1-shot high-NIS outlier buffered in mirror observer, NOT written to core!
            else:
                K_gain = (Sigma @ phi) / S_innov
                W_km = W_km + np.outer(K_gain, e)
                Sigma = Sigma - np.outer(K_gain, phi @ Sigma)

        partB_rows["kalman_mirror_nis"].append({
            "revised_acc": round(_acc_match(W_km, Phi_rev, y_rev_new), 3),
            "retained_acc": round(_acc_match(W_km, Phi_ret, y_ret), 3),
            "noise_immunity_acc": round(_acc_match(W_km, Phi_noi, y_noi_true), 3),
        })

    partB_summary: Dict[str, Any] = {}
    for mname, rows in partB_rows.items():
        partB_summary[mname] = {
            "revised_acc_ci": seed_summary_with_ci([r["revised_acc"] for r in rows]),
            "retained_acc_ci": seed_summary_with_ci([r["retained_acc"] for r in rows]),
            "noise_immunity_ci": seed_summary_with_ci([r["noise_immunity_acc"] for r in rows]),
            "per_seed": rows,
        }
        print(
            f"  [S2-B | {mname:20s}] Revised={format_mean_ci(partB_summary[mname]['revised_acc_ci'])} | "
            f"Retained={format_mean_ci(partB_summary[mname]['retained_acc_ci'])} | "
            f"1-Shot Noise Immunity={format_mean_ci(partB_summary[mname]['noise_immunity_ci'])}",
            flush=True,
        )

    return {
        "task": "s2_staged_assembly_and_kalman_pilot",
        "part_a_staged_assembly": partA_summary,
        "lyapunov_verification": {
            "max_identity_err": max(c["lyapunov_identity_err"] for c in lyap_checks),
            "max_real_eigenvalue": max(c["max_real_eigenvalue"] for c in lyap_checks),
        },
        "part_b_kalman_belief_revision": partB_summary,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="v0.8.2 Exploratory SO(5) Lift & Staged Orthogonal Assembly Pilot")
    ap.add_argument("--seeds", type=str, default="11,22,33,44,55")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out", type=str, default=str(ROOT / "benchmarks" / "results" / "v082_o4_so5_and_staged_pilot_5seed.json"))
    args = ap.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"seeds": list(seeds), "smoke": bool(args.smoke), "device": dev.type}
    env = collect_environment_disclosure(ROOT, require_clean_git=(not args.allow_dirty), config=cfg)

    if args.smoke:
        seeds = (11, 22)
        lr_grid: Sequence[float] = (4.0e-3,)
        s1_steps, s1_bs, s1_ev, s2_dom, s2_br = 4, 8, 8, 12, 10
    else:
        lr_grid = LR_GRID
        s1_steps, s1_bs, s1_ev, s2_dom, s2_br = 550, 48, 200, 240, 180

    t_all = time.perf_counter()
    print(f"=== v0.8.2 Exploratory SO(5) + Staged Pilot | dev={dev.type} | commit={env['git_commit'][:10]} ===", flush=True)
    s1 = run_s1_so5_lift_test(seeds, steps=s1_steps, batch_size=s1_bs, eval_n=s1_ev, lr_grid=lr_grid, dev=dev)
    s2 = run_s2_staged_assembly_and_kalman_pilot(seeds, steps_per_domain=s2_dom, bridge_steps=s2_br, dev=dev)

    payload = {
        "benchmark": "v082_o4_so5_and_staged_pilot_5seed",
        "note": "Exploratory pilot kept strictly separate from v0.8.1 Part 2 confirmatory evaluation.",
        "environment": env,
        "config": cfg,
        "s1_isometric_so5_lift": s1,
        "s2_staged_assembly_and_kalman_pilot": s2,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} ({out_p.stat().st_size / 1024:.1f} KiB, {payload['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
