# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Control-Theory Orthogonal Band-Pass & Notch Subspace Filter for Pretrained LLMs.

Operates around *any* pretrained language model (zero retraining, zero weight access
needed beyond next-token logits) by decomposing the vocabulary logit space R^V into
three strictly mutually orthogonal subspaces via Gram-Schmidt projection:

    U_syn  (Syntax Passband)       : U_syn^T U_syn = I
    U_top  (Target Topic Passband) : U_syn^T U_top = 0  (protects fluency/grammar)
    U_not  (Distractor Stopband)   : U_syn^T U_not = 0, U_top^T U_not = 0

Closed-Loop Feedback Gain Damping (Anti-Ringing Controller):
    An open-loop static passband gain (lambda >= 4) acts as positive autoregressive
    feedback and triggers high-Q repetition oscillation ("temperature of the temperature...").
    To stabilize the closed loop without ad-hoc token bans, this module implements
    two first-principles control laws:

      1. Entropy-Margin Gain Scheduling:
             eta_H(t) = clip((H(z_t) - H_ref) / (H(z_t) + eps), 0, 1)
         When the base LLM is already confident (low Shannon entropy H(z_t) <= H_ref,
         such as mandatory syntax tokens), eta_H -> 0 so grammar is untouched.
         When the LLM is uncertain (high H(z_t)), eta_H -> 1 to focus search.

      2. Oscillation-Energy & Viscoelastic Passband Damping:
             E_osc(t) = 1 - |unique(y_{t-W:t})| / min(t, W)
             lam_eff(t) = lam_pass * eta_H(t) * exp(-k_d * E_osc(t))
             delta_visc(w) = -k_r * g_pass(w) * count_W(w)
         Damping acts exclusively inside the passband (g_pass perp U_syn), preserving
         syntax repetition ("the", "of") while damping passband pole oscillation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    m = np.max(z64, axis=-1, keepdims=True)
    e = np.exp(z64 - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def shannon_entropy_and_eff_vocab(logits: np.ndarray) -> Tuple[float, float]:
    """Return Shannon entropy H (nats) and effective search vocabulary exp(H)."""
    p = _softmax(logits)
    h = float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0))))
    return h, math.exp(h)


def orthonormal_basis(mat: np.ndarray, rank: int, tol: float = 1e-10) -> np.ndarray:
    """Compute top-`rank` orthonormal column basis U (V x r) via thin SVD (U^T U = I_r)."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    u, s, _ = np.linalg.svd(arr, full_matrices=False)
    r = min(int(rank), int(np.sum(s > tol)))
    return u[:, :r]


def gram_schmidt_perp(U_target: np.ndarray, U_protect: np.ndarray, rank: Optional[int] = None) -> np.ndarray:
    """Project columns of U_target strictly orthogonal to span(U_protect), then orthonormalize."""
    target = np.asarray(U_target, dtype=np.float64)
    if target.ndim == 1:
        target = target[:, None]
    r = target.shape[1] if rank is None else int(rank)
    if U_protect.size == 0:
        return orthonormal_basis(target, r)
    proj = target - U_protect @ (U_protect.T @ target)
    # Second Gram-Schmidt pass (re-orthogonalization) guarantees < 1e-14 in FP64
    proj = proj - U_protect @ (U_protect.T @ proj)
    return orthonormal_basis(proj, r)


def _normalize_profile(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.mean(z)
    nrm = float(np.linalg.norm(z))
    return z / (nrm + 1e-12)


@dataclass(frozen=True)
class DecouplingAudit:
    u_syn_vs_u_top_fro: float
    u_top_vs_u_not_fro: float
    u_syn_vs_u_not_fro: float
    tolerance: float
    status: str  # "VERIFIED" or "FAILED"

    def to_dict(self) -> Dict:
        return {
            "u_syn_vs_u_top_fro": self.u_syn_vs_u_top_fro,
            "u_top_vs_u_not_fro": self.u_top_vs_u_not_fro,
            "u_syn_vs_u_not_fro": self.u_syn_vs_u_not_fro,
            "tolerance": self.tolerance,
            "status": self.status,
        }


class OrthogonalSubspaceFilter:
    """Syntax-protected Band-Pass + Gram-Schmidt Notch filter with closed-loop damping."""

    def __init__(
        self,
        U_syn: np.ndarray,
        U_top: np.ndarray,
        U_not: np.ndarray,
        topic_pass_gain: np.ndarray,
        notch_stop_gain: np.ndarray,
        *,
        lam_pass: float = 2.5,
        lam_notch: float = 2.0,
        closed_loop: bool = True,
        h_ref: float = 2.0,
        k_osc: float = 3.0,
        k_visc: float = 1.25,
        window: int = 12,
    ) -> None:
        self.U_syn = np.asarray(U_syn, dtype=np.float64)
        self.U_top = np.asarray(U_top, dtype=np.float64)
        self.U_not = np.asarray(U_not, dtype=np.float64)
        self.topic_pass_gain = np.asarray(topic_pass_gain, dtype=np.float64)
        self.notch_stop_gain = np.asarray(notch_stop_gain, dtype=np.float64)
        self.lam_pass = float(lam_pass)
        self.lam_notch = float(lam_notch)
        self.closed_loop = bool(closed_loop)
        self.h_ref = float(h_ref)
        self.k_osc = float(k_osc)
        self.k_visc = float(k_visc)
        self.window = int(window)

    @classmethod
    def fit_from_logit_profiles(
        cls,
        syntax_logits: Sequence[np.ndarray],
        topic_logits: Sequence[np.ndarray],
        notch_logits: Optional[Sequence[np.ndarray]] = None,
        *,
        syntax_rank: int = 4,
        topic_rank: Optional[int] = None,
        notch_rank: Optional[int] = None,
        lam_pass: float = 2.5,
        lam_notch: float = 2.0,
        closed_loop: bool = True,
        h_ref: float = 2.0,
        k_osc: float = 3.0,
        k_visc: float = 1.25,
        window: int = 12,
    ) -> "OrthogonalSubspaceFilter":
        """Fit exact Gram-Schmidt decoupled passband/stopband directions from logit vectors."""
        M_syn = np.stack([_normalize_profile(z) for z in syntax_logits], axis=1)
        M_top = np.stack([_normalize_profile(z) for z in topic_logits], axis=1)

        U_syn = orthonormal_basis(M_syn, rank=min(syntax_rank, M_syn.shape[1]))
        U_top = gram_schmidt_perp(M_top, U_syn, rank=topic_rank or M_top.shape[1])

        topic_mean = M_top.mean(axis=1)
        topic_dir = topic_mean - U_syn @ (U_syn.T @ topic_mean)
        topic_dir = topic_dir - U_syn @ (U_syn.T @ topic_dir)
        topic_scale = float(np.max(np.abs(topic_dir))) + 1e-12
        topic_pass_gain = np.clip(topic_dir / topic_scale, 0.0, 1.0)

        V = M_syn.shape[0]
        if notch_logits and len(notch_logits) > 0:
            M_not = np.stack([_normalize_profile(z) for z in notch_logits], axis=1)
            U_prot = np.concatenate([U_syn, U_top], axis=1)
            U_not = gram_schmidt_perp(M_not, U_prot, rank=notch_rank or M_not.shape[1])
            notch_mean = M_not.mean(axis=1)
            notch_dir = notch_mean - U_prot @ (U_prot.T @ notch_mean)
            notch_dir = notch_dir - U_prot @ (U_prot.T @ notch_dir)
            notch_scale = float(np.max(np.abs(notch_dir))) + 1e-12
            notch_stop_gain = np.clip(notch_dir / notch_scale, 0.0, 1.0)
        else:
            U_not = np.zeros((V, 0), dtype=np.float64)
            notch_stop_gain = np.zeros((V,), dtype=np.float64)

        return cls(
            U_syn=U_syn,
            U_top=U_top,
            U_not=U_not,
            topic_pass_gain=topic_pass_gain,
            notch_stop_gain=notch_stop_gain,
            lam_pass=lam_pass,
            lam_notch=lam_notch,
            closed_loop=closed_loop,
            h_ref=h_ref,
            k_osc=k_osc,
            k_visc=k_visc,
            window=window,
        )

    @classmethod
    def fit_from_prompts(
        cls,
        logit_fn: Callable[[str], np.ndarray],
        syntax_prompts: Sequence[str],
        topic_prompts: Sequence[str],
        notch_prompts: Optional[Sequence[str]] = None,
        **kwargs,
    ) -> "OrthogonalSubspaceFilter":
        """Convenience constructor that queries `logit_fn(prompt) -> R^V` for anchor prompts."""
        syn_z = [logit_fn(p) for p in syntax_prompts]
        top_z = [logit_fn(p) for p in topic_prompts]
        not_z = [logit_fn(p) for p in notch_prompts] if notch_prompts else None
        return cls.fit_from_logit_profiles(syn_z, top_z, not_z, **kwargs)

    def verify_decoupling(self, tol: float = 1e-11) -> DecouplingAudit:
        """Strictly verify mutual orthogonality ||U_i^T U_j||_F < tol across all 3 subspaces."""
        e_st = float(np.linalg.norm(self.U_syn.T @ self.U_top)) if self.U_top.size else 0.0
        e_tn = float(np.linalg.norm(self.U_top.T @ self.U_not)) if self.U_not.size else 0.0
        e_sn = float(np.linalg.norm(self.U_syn.T @ self.U_not)) if self.U_not.size else 0.0
        ok = (e_st < tol) and (e_tn < tol) and (e_sn < tol)
        return DecouplingAudit(
            u_syn_vs_u_top_fro=e_st,
            u_top_vs_u_not_fro=e_tn,
            u_syn_vs_u_not_fro=e_sn,
            tolerance=tol,
            status="VERIFIED" if ok else "FAILED",
        )

    def effective_gains(
        self,
        logits: np.ndarray,
        recent_token_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[float, float, float, float]:
        """Compute closed-loop (lam_pass_eff, lam_notch_eff, eta_H, e_osc)."""
        if not self.closed_loop:
            return self.lam_pass, self.lam_notch, 1.0, 0.0

        h0, _ = shannon_entropy_and_eff_vocab(logits)
        eta_h = float(np.clip((h0 - self.h_ref) / (h0 + 1e-12), 0.0, 1.0))

        e_osc = 0.0
        if recent_token_ids and len(recent_token_ids) >= 2:
            tail = list(recent_token_ids)[-self.window:]
            e_osc = 1.0 - (len(set(tail)) / float(len(tail)))

        damp = math.exp(-self.k_osc * e_osc)
        lam_p_eff = self.lam_pass * eta_h * damp
        lam_n_eff = self.lam_notch * eta_h
        return lam_p_eff, lam_n_eff, eta_h, e_osc

    def filter_logits(
        self,
        logits: np.ndarray,
        recent_token_ids: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Apply syntax-protected Band-Pass + Notch filtering to a 1D logit vector R^V."""
        z = np.asarray(logits, dtype=np.float64)
        lam_p, lam_n, _, _ = self.effective_gains(z, recent_token_ids)
        out = z + lam_p * self.topic_pass_gain - lam_n * self.notch_stop_gain

        if self.closed_loop and recent_token_ids and self.k_visc > 0.0:
            tail = list(recent_token_ids)[-self.window:]
            counts: Dict[int, int] = {}
            for tid in tail:
                it = int(tid)
                if 0 <= it < out.shape[0]:
                    counts[it] = counts.get(it, 0) + 1
            for tid, cnt in counts.items():
                g_p = float(self.topic_pass_gain[tid])
                if g_p > 0.0:
                    # Viscoelastic damping acts ONLY on passband tokens (syntax g_p == 0 untouched!)
                    out[tid] -= self.k_visc * self.lam_pass * g_p * float(cnt)
        return out

    def as_torch_logits_processor(self):
        """Return a HuggingFace `transformers.LogitsProcessor`-compatible callable."""
        import torch

        parent = self

        class _Spin4SubspaceLogitsProcessor:
            def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
                out = scores.clone()
                for b in range(scores.shape[0]):
                    recent = input_ids[b].tolist() if input_ids is not None else None
                    filt = parent.filter_logits(scores[b].detach().cpu().numpy(), recent_token_ids=recent)
                    out[b] = torch.from_numpy(filt).to(device=scores.device, dtype=scores.dtype)
                return out

        return _Spin4SubspaceLogitsProcessor()


class TahaGaussLeastCurvatureFilter(OrthogonalSubspaceFilter):
    """Fisher-Rao Appellian Least-Curvature Subspace Filter (Taha-Gauss PMPG Adoption).

    Adapts Haithem Taha's Principle of Minimum Pressure Gradient / Gauss's Principle
    of Least Constraint (Taha & Gonzalez 2022 JFM; Taha, Gonzalez & Shorbagy 2023
    Physics of Fluids) to LLM probability geometry on the simplex Delta^{V-1}:

      - Strictly syntax-orthogonal basis B = [g_top, -g_not] (U_syn^T B = 0)
        so syntax directions are never directly penalized.
      - Instantaneous metric (kinetic mass density): Fisher-Rao metric
            M_t = diag(p_t) - p_t p_t^T   (exact Hessian of D_KL(p || p_0))
            G_t = B^T M_t B  in R^{2 x 2} (live Fisher covariance of pass/stop bands)
      - Maximize expected subspace alignment minus Appellian KL-curvature energy
        plus Tikhonov damping:
            max_{lam}  w^T G_t lam  -  (1 / (2*beta)) * lam^T G_t lam  -  (gamma / 2) * ||lam||^2
        whose exact closed-form first-principles KKT solution is the Wiener-Taha gain:
            (G_t + beta * gamma * I) lam*(t) = beta * G_t w
            dz*(t) = B @ lam*(t).

    All four operating regimes emerge automatically from this single closed-form law:
      1. Confident syntax tokens (sharp p_t -> G_t -> 0)       => lam*(t) -> 0 (zero syntax harm).
      2. Unrelated general-English prose (low topic var G_t)   => lam*(t) -> 0 (minimal unrelated degradation).
      3. High-Q repetition onset (collapsed p_t -> G_t -> 0)   => lam*(t) -> 0 (automatic anti-ringing).
      4. Uncertain in-topic technical steps (high G_t)         => lam*(t) -> beta * w (full band-pass focus).
    """

    def __init__(
        self,
        U_syn: np.ndarray,
        U_top: np.ndarray,
        U_not: np.ndarray,
        topic_pass_gain: np.ndarray,
        notch_stop_gain: np.ndarray,
        *,
        lam_pass_max: float = 5.0,
        lam_notch_max: float = 4.0,
        gamma: float = 0.008,
        k_visc: float = 1.25,
        window: int = 12,
    ) -> None:
        super().__init__(
            U_syn=U_syn,
            U_top=U_top,
            U_not=U_not,
            topic_pass_gain=topic_pass_gain,
            notch_stop_gain=notch_stop_gain,
            lam_pass=lam_pass_max,
            lam_notch=lam_notch_max,
            closed_loop=True,
            k_visc=k_visc,
            window=window,
        )
        self.lam_pass_max = float(lam_pass_max)
        self.lam_notch_max = float(lam_notch_max)
        self.gamma = float(gamma)

        self._has_notch = bool(np.linalg.norm(self.notch_stop_gain) > 1e-12)
        if self._has_notch:
            self._B = np.stack([self.topic_pass_gain, -self.notch_stop_gain], axis=1)  # (V, 2)
            self._w = np.array([self.lam_pass_max, self.lam_notch_max], dtype=np.float64)
        else:
            self._B = self.topic_pass_gain[:, None]  # (V, 1)
            self._w = np.array([self.lam_pass_max], dtype=np.float64)

    @classmethod
    def from_base_filter(
        cls,
        base: OrthogonalSubspaceFilter,
        *,
        lam_pass_max: float = 5.0,
        lam_notch_max: float = 4.0,
        gamma: float = 0.008,
        k_visc: float = 1.25,
        window: int = 12,
    ) -> "TahaGaussLeastCurvatureFilter":
        return cls(
            U_syn=base.U_syn,
            U_top=base.U_top,
            U_not=base.U_not,
            topic_pass_gain=base.topic_pass_gain,
            notch_stop_gain=base.notch_stop_gain,
            lam_pass_max=lam_pass_max,
            lam_notch_max=lam_notch_max,
            gamma=gamma,
            k_visc=k_visc,
            window=window,
        )

    def solve_appellian_step(self, logits: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        """Solve the exact 2x2 Wiener-Taha Fisher-Rao Appellian normal equations.

        Returns ``(dz, appellian_S, lam_star)``.
        """
        p = _softmax(logits)  # (V,)
        B = self._B           # (V, K) where K in {1, 2}
        K = B.shape[1]

        # Exact live Fisher-Rao covariance G_t = B^T (diag(p) - p p^T) B in O(V * K)
        mu = B.T @ p                        # (K,)
        Bp = B * p[:, None]                 # (V, K)
        G_t = B.T @ Bp - np.outer(mu, mu)   # (K, K) symmetric PSD

        # Exact KKT normal equation: (G_t + gamma * I) lam* = G_t @ w
        lhs = G_t + self.gamma * np.eye(K, dtype=np.float64)
        rhs = G_t @ self._w
        lam_star = np.linalg.solve(lhs, rhs)
        # Preserve passband/stopband sign conventions (no sign inversion from cross-covariance noise)
        lam_star = np.clip(lam_star, 0.0, self._w)

        dz = B @ lam_star
        s_eff = max(0.5 * float(lam_star @ (G_t @ lam_star)), 0.0)
        return dz, s_eff, lam_star

    def filter_logits(
        self,
        logits: np.ndarray,
        recent_token_ids: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Apply exact Fisher-Rao Taha-Gauss Least-Curvature steering + passband damping."""
        z = np.asarray(logits, dtype=np.float64)
        dz, _, lam_star = self.solve_appellian_step(z)
        out = z + dz

        if recent_token_ids and self.k_visc > 0.0:
            tail = list(recent_token_ids)[-self.window:]
            counts: Dict[int, int] = {}
            for tid in tail:
                it = int(tid)
                if 0 <= it < out.shape[0]:
                    counts[it] = counts.get(it, 0) + 1
            lam_p_eff = float(lam_star[0])
            for tid, cnt in counts.items():
                g_p = float(self.topic_pass_gain[tid])
                if g_p > 0.0:
                    out[tid] -= self.k_visc * max(lam_p_eff, 0.5) * g_p * float(cnt)
        return out
