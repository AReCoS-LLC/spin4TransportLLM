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


@dataclass(frozen=True)
class TopicGateCalibration:
    """Leave-one-out Fisher LDA calibration for zero-oracle orthogonal energy-ratio topic gating.

    Uses the rank-normalized log-F-ratio between the orthogonal topic passband ``U_top``
    and the syntax passband ``U_syn``:

        l(z_hat) = log( (||U_top^T z_hat||^2 / r_top + eps) / (||U_syn^T z_hat||^2 / r_syn + eps) )

    Calibrated strictly via leave-one-out on the anchor profiles ``(M_syn, M_top)`` passed to
    ``fit_from_logit_profiles`` (zero dictionaries, zero test-set peeking, zero magic constants).
    Under homoscedastic Gaussian moments ``(mu_0, mu_1, s_p^2)``, the exact Bayes posterior
    probability of being in-topic is:

        g_topic = sigmoid( ((mu_1 - mu_0) / s_p^2) * (l_bar - (mu_0 + mu_1) / 2) ).
    """

    midpoint: float
    slope: float
    mu_syn: float
    mu_top: float
    sigma_pooled: float
    separation_d_prime: float
    loo_syn_scores: Tuple[float, ...]
    loo_top_scores: Tuple[float, ...]

    def to_dict(self) -> Dict:
        return {
            "midpoint": self.midpoint,
            "slope": self.slope,
            "mu_syn": self.mu_syn,
            "mu_top": self.mu_top,
            "sigma_pooled": self.sigma_pooled,
            "separation_d_prime": self.separation_d_prime,
            "loo_syn_scores": list(self.loo_syn_scores),
            "loo_top_scores": list(self.loo_top_scores),
        }


def _sigmoid(x: float) -> float:
    xc = max(min(float(x), 60.0), -60.0)
    return 1.0 / (1.0 + math.exp(-xc))


def _rank_norm_log_f_ratio(z_hat: np.ndarray, U_syn: np.ndarray, U_top: np.ndarray, eps: float = 1e-12) -> float:
    """Compute dimension-normalized log-energy ratio log(e_bar_top / e_bar_syn)."""
    r_s = max(int(U_syn.shape[1]), 1)
    r_t = max(int(U_top.shape[1]), 1)
    e_s = float(np.sum((U_syn.T @ z_hat) ** 2)) / r_s if U_syn.size else 0.0
    e_t = float(np.sum((U_top.T @ z_hat) ** 2)) / r_t if U_top.size else 0.0
    return math.log((e_t + eps) / (e_s + eps))


def _calibrate_topic_gate_loo(
    M_syn: np.ndarray,
    M_top: np.ndarray,
    syntax_rank: int,
    topic_rank: int,
) -> Optional[TopicGateCalibration]:
    """Compute unbiased leave-one-out Fisher LDA parameters strictly from anchor profiles."""
    m_s = M_syn.shape[1]
    m_t = M_top.shape[1]
    if m_s < 2 or m_t < 2:
        return None
    loo_syn: List[float] = []
    for i in range(m_s):
        sub_syn = np.delete(M_syn, i, axis=1)
        Us = orthonormal_basis(sub_syn, rank=min(syntax_rank, sub_syn.shape[1]))
        Ut = gram_schmidt_perp(M_top, Us, rank=min(topic_rank, m_t))
        if Us.shape[1] == 0 or Ut.shape[1] == 0:
            return None
        loo_syn.append(_rank_norm_log_f_ratio(M_syn[:, i], Us, Ut))

    Us_full = orthonormal_basis(M_syn, rank=min(syntax_rank, m_s))
    loo_top: List[float] = []
    for j in range(m_t):
        sub_top = np.delete(M_top, j, axis=1)
        Ut = gram_schmidt_perp(sub_top, Us_full, rank=min(topic_rank, sub_top.shape[1]))
        if Us_full.shape[1] == 0 or Ut.shape[1] == 0:
            return None
        loo_top.append(_rank_norm_log_f_ratio(M_top[:, j], Us_full, Ut))

    mu0 = float(np.mean(loo_syn))
    mu1 = float(np.mean(loo_top))
    v0 = float(np.var(loo_syn, ddof=1))
    v1 = float(np.var(loo_top, ddof=1))
    vp = ((m_s - 1) * v0 + (m_t - 1) * v1) / float(m_s + m_t - 2)
    sp = math.sqrt(max(vp, 1e-12))
    slope = (mu1 - mu0) / max(vp, 1e-6)
    mid = 0.5 * (mu0 + mu1)
    d_prime = (mu1 - mu0) / sp
    return TopicGateCalibration(
        midpoint=mid,
        slope=slope,
        mu_syn=mu0,
        mu_top=mu1,
        sigma_pooled=sp,
        separation_d_prime=d_prime,
        loo_syn_scores=tuple(loo_syn),
        loo_top_scores=tuple(loo_top),
    )


class OrthogonalSubspaceFilter:
    """Syntax-protected Band-Pass + Gram-Schmidt Notch filter with closed-loop damping
    and optional zero-oracle orthogonal energy-ratio topic-gate routing.
    """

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
        topic_gate: Optional[TopicGateCalibration] = None,
        enable_topic_gate: bool = False,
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
        self.topic_gate = topic_gate
        self.enable_topic_gate = bool(enable_topic_gate)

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
        enable_topic_gate: bool = False,
    ) -> "OrthogonalSubspaceFilter":
        """Fit exact Gram-Schmidt decoupled passband/stopband directions & LOO topic gate."""
        M_syn = np.stack([_normalize_profile(z) for z in syntax_logits], axis=1)
        M_top = np.stack([_normalize_profile(z) for z in topic_logits], axis=1)

        eff_syn_rank = min(syntax_rank, M_syn.shape[1])
        eff_top_rank = topic_rank or M_top.shape[1]
        U_syn = orthonormal_basis(M_syn, rank=eff_syn_rank)
        U_top = gram_schmidt_perp(M_top, U_syn, rank=eff_top_rank)
        gate_cal = _calibrate_topic_gate_loo(M_syn, M_top, eff_syn_rank, eff_top_rank)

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
            topic_gate=gate_cal,
            enable_topic_gate=enable_topic_gate,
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

    def calibrate_optimal_gain_newton(
        self,
        anchor_logit_seqs: Sequence[Tuple[np.ndarray, Sequence[int]]],
        *,
        max_gain: float = 6.0,
        damping: float = 1e-6,
    ) -> float:
        """Compute exact first-principles convex Newton step minimizing anchor cross-entropy.

        Along ``z(lam) = z + lam * g_top``, the cross-entropy ``L(lam) = -log p_lam(y*)`` is
        strictly convex with exact analytical derivatives at ``lam = 0``:
            L'(0)  = E_p[g_top] - g_top(y*)
            L''(0) = Var_p(g_top) = E_p[g_top^2] - (E_p[g_top])^2 >= 0.
        Aggregating across anchor tokens ``(z_t, y_{t+1})`` (zero test leakage) gives the
        exact zero-hyperparameter second-order optimal passband gain:
            lam*_Newton = clip(-sum L'_t(0) / (sum L''_t(0) + damping), 0, max_gain).
        """
        g = self.topic_pass_gain
        g2 = g * g
        num = 0.0
        den = 0.0
        for logits_seq, tok_ids in anchor_logit_seqs:
            arr = np.asarray(logits_seq, dtype=np.float64)
            T = min(arr.shape[0], len(tok_ids) - 1)
            for t in range(T):
                nxt = int(tok_ids[t + 1])
                if not (0 <= nxt < g.shape[0]):
                    continue
                p = _softmax(arr[t])
                eg = float(np.dot(p, g))
                eg2 = float(np.dot(p, g2))
                var_g = max(eg2 - eg * eg, 0.0)
                num += float(g[nxt]) - eg
                den += var_g
        if den <= 0.0 or num <= 0.0:
            return 0.0
        return float(min(max(num / (den + damping), 0.0), max_gain))

    def with_gains(
        self,
        *,
        lam_pass: Optional[float] = None,
        lam_notch: Optional[float] = None,
        enable_topic_gate: Optional[bool] = None,
    ) -> "OrthogonalSubspaceFilter":
        """Return a copy with updated passband/stopband gains or topic-gate flag."""
        return OrthogonalSubspaceFilter(
            U_syn=self.U_syn,
            U_top=self.U_top,
            U_not=self.U_not,
            topic_pass_gain=self.topic_pass_gain,
            notch_stop_gain=self.notch_stop_gain,
            lam_pass=self.lam_pass if lam_pass is None else float(lam_pass),
            lam_notch=self.lam_notch if lam_notch is None else float(lam_notch),
            closed_loop=self.closed_loop,
            h_ref=self.h_ref,
            k_osc=self.k_osc,
            k_visc=self.k_visc,
            window=self.window,
            topic_gate=self.topic_gate,
            enable_topic_gate=self.enable_topic_gate if enable_topic_gate is None else bool(enable_topic_gate),
        )

    def with_topic_gate(self, enabled: bool = True) -> "OrthogonalSubspaceFilter":
        """Return a copy with zero-oracle topic-gate routing enabled or disabled."""
        return OrthogonalSubspaceFilter(
            U_syn=self.U_syn,
            U_top=self.U_top,
            U_not=self.U_not,
            topic_pass_gain=self.topic_pass_gain,
            notch_stop_gain=self.notch_stop_gain,
            lam_pass=self.lam_pass,
            lam_notch=self.lam_notch,
            closed_loop=self.closed_loop,
            h_ref=self.h_ref,
            k_osc=self.k_osc,
            k_visc=self.k_visc,
            window=self.window,
            topic_gate=self.topic_gate,
            enable_topic_gate=enabled,
        )

    def subspace_energies(self, logits: np.ndarray) -> Dict[str, float]:
        """Compute exact orthogonal projection energies onto U_syn, U_top, and U_not."""
        zh = _normalize_profile(logits)
        e_syn = float(np.sum((self.U_syn.T @ zh) ** 2)) if self.U_syn.size else 0.0
        e_top = float(np.sum((self.U_top.T @ zh) ** 2)) if self.U_top.size else 0.0
        e_not = float(np.sum((self.U_not.T @ zh) ** 2)) if self.U_not.size else 0.0
        r_s = max(int(self.U_syn.shape[1]), 1)
        r_t = max(int(self.U_top.shape[1]), 1)
        return {
            "e_syn": e_syn,
            "e_top": e_top,
            "e_not": e_not,
            "e_syn_per_dim": e_syn / r_s,
            "e_top_per_dim": e_top / r_t,
            "energy_ratio": e_top / (e_top + e_syn + 1e-12),
            "log_f_ratio": _rank_norm_log_f_ratio(zh, self.U_syn, self.U_top),
        }

    def log_energy_ratio(self, logits: np.ndarray) -> float:
        """Return rank-normalized log-F-ratio log((||U_top^T z_hat||^2 / r_top) / (||U_syn^T z_hat||^2 / r_syn))."""
        zh = _normalize_profile(logits)
        return _rank_norm_log_f_ratio(zh, self.U_syn, self.U_top)

    def topic_gate_score(
        self,
        logits: Optional[np.ndarray] = None,
        *,
        context_logits: Optional[Sequence[np.ndarray]] = None,
        context_log_f_mean: Optional[float] = None,
    ) -> float:
        """Compute zero-oracle Bayes posterior topic gate ``g_topic in [0, 1]``.

        Accepts either a single logit vector ``logits``, a causal prompt sequence of logit
        vectors ``context_logits``, or a streaming mean log-F-ratio ``context_log_f_mean``.
        """
        if self.topic_gate is None or self.topic_gate.slope <= 0.0:
            return 1.0
        if context_log_f_mean is not None:
            l_bar = float(context_log_f_mean)
        elif context_logits is not None and len(context_logits) > 0:
            l_bar = float(np.mean([self.log_energy_ratio(z) for z in context_logits]))
        elif logits is not None:
            l_bar = self.log_energy_ratio(logits)
        else:
            raise ValueError("Provide logits, context_logits, or context_log_f_mean.")
        return _sigmoid(self.topic_gate.slope * (l_bar - self.topic_gate.midpoint))

    def compute_causal_topic_gates(self, logits_seq: np.ndarray) -> np.ndarray:
        """Compute strictly causal prefix topic gates ``g_topic[t] in [0, 1]`` from ``logits_seq[:t+1]``.

        Zero lookahead: at position ``t``, ``g_topic[t]`` depends solely on the running mean
        of the rank-normalized log-F-ratio across steps ``0..t``.
        """
        arr = np.asarray(logits_seq, dtype=np.float64)
        T = arr.shape[0]
        if self.topic_gate is None or self.topic_gate.slope <= 0.0:
            return np.ones((T,), dtype=np.float64)
        gates = np.empty((T,), dtype=np.float64)
        running_sum = 0.0
        for t in range(T):
            running_sum += self.log_energy_ratio(arr[t])
            gates[t] = self.topic_gate_score(context_log_f_mean=running_sum / float(t + 1))
        return gates

    def _resolve_topic_gate(
        self,
        logits: np.ndarray,
        *,
        topic_gate_override: Optional[float] = None,
        context_log_f_mean: Optional[float] = None,
    ) -> float:
        if topic_gate_override is not None:
            return float(np.clip(topic_gate_override, 0.0, 1.0))
        if not self.enable_topic_gate or self.topic_gate is None or self.topic_gate.slope <= 0.0:
            return 1.0
        return self.topic_gate_score(logits, context_log_f_mean=context_log_f_mean)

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
        *,
        topic_gate_override: Optional[float] = None,
        context_log_f_mean: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """Compute closed-loop (lam_pass_eff, lam_notch_eff, eta_H, e_osc) scaled by g_topic."""
        g_topic = self._resolve_topic_gate(
            logits,
            topic_gate_override=topic_gate_override,
            context_log_f_mean=context_log_f_mean,
        )
        if not self.closed_loop:
            return g_topic * self.lam_pass, g_topic * self.lam_notch, 1.0, 0.0

        h0, _ = shannon_entropy_and_eff_vocab(logits)
        eta_h = float(np.clip((h0 - self.h_ref) / (h0 + 1e-12), 0.0, 1.0))

        e_osc = 0.0
        if recent_token_ids and len(recent_token_ids) >= 2:
            tail = list(recent_token_ids)[-self.window:]
            e_osc = 1.0 - (len(set(tail)) / float(len(tail)))

        damp = math.exp(-self.k_osc * e_osc)
        lam_p_eff = g_topic * self.lam_pass * eta_h * damp
        lam_n_eff = g_topic * self.lam_notch * eta_h
        return lam_p_eff, lam_n_eff, eta_h, e_osc

    def filter_logits(
        self,
        logits: np.ndarray,
        recent_token_ids: Optional[Sequence[int]] = None,
        *,
        topic_gate_override: Optional[float] = None,
        context_log_f_mean: Optional[float] = None,
    ) -> np.ndarray:
        """Apply syntax-protected Band-Pass + Notch filtering scaled by ``g_topic in [0, 1]``."""
        z = np.asarray(logits, dtype=np.float64)
        g_topic = self._resolve_topic_gate(
            z,
            topic_gate_override=topic_gate_override,
            context_log_f_mean=context_log_f_mean,
        )
        lam_p, lam_n, _, _ = self.effective_gains(
            z,
            recent_token_ids,
            topic_gate_override=g_topic,
        )
        out = z + lam_p * self.topic_pass_gain - lam_n * self.notch_stop_gain

        if self.closed_loop and recent_token_ids and self.k_visc > 0.0 and g_topic > 0.0:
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
                    out[tid] -= g_topic * self.k_visc * self.lam_pass * g_p * float(cnt)
        return out

    def as_torch_logits_processor(self, *, use_topic_gate: Optional[bool] = None):
        """Return a HuggingFace `transformers.LogitsProcessor`-compatible callable.

        When topic gating is active, tracks a strictly causal running mean of each sequence's
        log-F-ratio across generation steps (automatically reset when a new shorter prompt arrives).
        """
        import torch

        parent = self
        gate_on = parent.enable_topic_gate if use_topic_gate is None else bool(use_topic_gate)

        class _Spin4SubspaceLogitsProcessor:
            def __init__(self) -> None:
                self._sum_l: Dict[int, float] = {}
                self._cnt_l: Dict[int, int] = {}
                self._last_len: Dict[int, int] = {}

            def reset(self) -> None:
                self._sum_l.clear()
                self._cnt_l.clear()
                self._last_len.clear()

            def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
                out = scores.clone()
                for b in range(scores.shape[0]):
                    z_np = scores[b].detach().cpu().numpy()
                    recent = input_ids[b].tolist() if input_ids is not None else None
                    g_val: Optional[float] = None
                    if gate_on and parent.topic_gate is not None and parent.topic_gate.slope > 0.0:
                        seq_len = len(recent) if recent is not None else 0
                        if b not in self._last_len or seq_len <= self._last_len[b]:
                            self._sum_l[b] = 0.0
                            self._cnt_l[b] = 0
                        self._last_len[b] = seq_len
                        self._sum_l[b] += parent.log_energy_ratio(z_np)
                        self._cnt_l[b] += 1
                        g_val = parent.topic_gate_score(
                            context_log_f_mean=self._sum_l[b] / float(self._cnt_l[b])
                        )
                    filt = parent.filter_logits(
                        z_np,
                        recent_token_ids=recent,
                        topic_gate_override=g_val if gate_on else 1.0,
                    )
                    out[b] = torch.from_numpy(filt).to(device=scores.device, dtype=scores.dtype)
                return out

        return _Spin4SubspaceLogitsProcessor()

    def as_vllm_logits_processor(self, *, use_topic_gate: Optional[bool] = None):
        """Return a vLLM-compatible per-request logits processor callable.

        Compatible with both vLLM v0 ``(token_ids, logits) -> logits`` and v1
        ``(prompt_token_ids, output_token_ids, logits) -> logits`` signatures.
        """
        import torch

        parent = self
        gate_on = parent.enable_topic_gate if use_topic_gate is None else bool(use_topic_gate)

        class _Spin4VLLMLogitsProcessor:
            def __init__(self) -> None:
                self._sum_l: float = 0.0
                self._cnt_l: int = 0
                self._last_len: int = -1

            def reset(self) -> None:
                self._sum_l = 0.0
                self._cnt_l = 0
                self._last_len = -1

            def __call__(self, *args) -> torch.Tensor:
                if len(args) == 2:
                    token_ids, logits = args
                    recent = list(token_ids)
                elif len(args) == 3:
                    prompt_ids, output_ids, logits = args
                    recent = list(prompt_ids) + list(output_ids)
                else:
                    raise TypeError("Expected (token_ids, logits) or (prompt_ids, output_ids, logits)")
                z_np = logits.detach().cpu().numpy()
                g_val: Optional[float] = None
                if gate_on and parent.topic_gate is not None and parent.topic_gate.slope > 0.0:
                    seq_len = len(recent)
                    if seq_len <= self._last_len:
                        self._sum_l = 0.0
                        self._cnt_l = 0
                    self._last_len = seq_len
                    self._sum_l += parent.log_energy_ratio(z_np)
                    self._cnt_l += 1
                    g_val = parent.topic_gate_score(context_log_f_mean=self._sum_l / float(self._cnt_l))
                filt = parent.filter_logits(
                    z_np,
                    recent_token_ids=recent,
                    topic_gate_override=g_val if gate_on else 1.0,
                )
                return torch.from_numpy(filt).to(device=logits.device, dtype=logits.dtype)

        return _Spin4VLLMLogitsProcessor()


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
            dz*(t) = g_topic * (B @ lam*(t)).

    With optional zero-oracle topic-gate routing ``g_topic in [0, 1]`` from the prompt's
    orthogonal energy ratio, unrelated neutral-English prose stays near raw LLM perplexity.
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
        topic_gate: Optional[TopicGateCalibration] = None,
        enable_topic_gate: bool = False,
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
            topic_gate=topic_gate,
            enable_topic_gate=enable_topic_gate,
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
        enable_topic_gate: Optional[bool] = None,
    ) -> "TahaGaussLeastCurvatureFilter":
        gate_on = base.enable_topic_gate if enable_topic_gate is None else bool(enable_topic_gate)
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
            topic_gate=base.topic_gate,
            enable_topic_gate=gate_on,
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
        *,
        topic_gate_override: Optional[float] = None,
        context_log_f_mean: Optional[float] = None,
    ) -> np.ndarray:
        """Apply exact Fisher-Rao Taha-Gauss steering scaled by ``g_topic`` + passband damping."""
        z = np.asarray(logits, dtype=np.float64)
        g_topic = self._resolve_topic_gate(
            z,
            topic_gate_override=topic_gate_override,
            context_log_f_mean=context_log_f_mean,
        )
        dz, _, lam_star = self.solve_appellian_step(z)
        out = z + g_topic * dz

        if recent_token_ids and self.k_visc > 0.0 and g_topic > 0.0:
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
                    out[tid] -= g_topic * self.k_visc * max(lam_p_eff, 0.5) * g_p * float(cnt)
        return out
