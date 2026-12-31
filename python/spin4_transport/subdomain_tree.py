# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Isolated Hierarchical Sub-Subdomain Plant Bank for Spin(4) Lie-Algebra Control.

Physical-Systems Motivation (Fighter Aircraft vs. Commercial Airliner):
    Even within the same physics field and at the same flight speed, a fighter jet
    (A_fighter, B_fighter) and a commercial airliner (A_airliner, B_airliner) are
    structurally different physical plants. Interpolating or blending (A_1, B_1)
    with (A_2, B_2) across distinct sub-subdomains is physically invalid and can
    even violate Hurwitz stability (a convex combination of two Hurwitz matrices
    need not be Hurwitz).

Architecture:
    Domain (Field) -> Subdomain (Plant Family) -> Sub-Subdomain Leaf k
        Each leaf k owns its OWN isolated Hurwitz-stable Lie-algebra controller
        (A_k, B_k, K_k, L_k) (PID or LQR-OBLTR) and low-rank bivector head
        (biv_down_k, biv_up_k), trained strictly on leaf k's data alone while
        the base attention weights and all other leaves remain frozen.

    Zero-Oracle Causal Tree Routing:
        OrthogonalTreeRouter builds orthonormal SVD bases at each tree level
        after projecting out the exact shared sibling intersection subspace
        via O(d (K r)^2) thin SVD of W = [U_1, ..., U_K] / sqrt(K), supports
        optional neutral/background cone centering at the root, and hard-selects
        ONE isolated leaf k* strictly from causal prompt/prefix tokens (locking
        leaf_path inside Spin4KVCache during autoregressive decoding) or falls
        back cleanly to exact zero-perturbation RoPE (IDENTITY_ROPE_LEAF).

    Exact Interaction-Picture Factorization U_k(t) = S_k(t) * R(t):
        Applies exact analytical RoPE R(t) first, then pure non-commutative
        structural Spin(4) transport S_k(t) = prod_{s<=t} cayley(delta_u_k(s)).
        Relative inner products satisfy:
            <S(i) R(i) q_i, S(j) R(j) k_j> = <R(i) q_i, S(i)^{-1} S(j) R(j) k_j>,
        analytically eliminating the RoPE-carrier commutator [omega e_1, delta_u]
        at all sequence lengths while preserving full non-commutative holonomy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import Spin4KVCache, _apply_rope_block_slice, _paged_sdpa, _sdpa_with_gqa
from .control_dynamics import (
    LieAlgebraLQROBLTRController,
    LieAlgebraPIDController,
    verify_obltr_margins,
    zoh_discretize_batch,
)
from .spin4 import cayley_unit_quaternion, exp_unit_quaternion, quat_mul, quat_parallel_prefix, spin4_apply
from .triton_kernel import (
    fused_spin4_transport_gqa_recompute,
    fused_spin4_transport_qk,
    fused_spin4_transport_qk_recompute,
)

IDENTITY_ROPE_LEAF = "__identity_rope__"


def normalize_leaf_path(path: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    """Canonicalize a hierarchical domain/subdomain/sub-subdomain path."""
    if isinstance(path, str):
        parts = tuple(p.strip() for p in path.strip("/").split("/") if p.strip())
    else:
        parts = tuple(str(p).strip() for p in path if str(p).strip())
    if not parts:
        raise ValueError("Subdomain leaf path must contain at least one non-empty level.")
    return parts


def leaf_key_from_path(path: Union[str, Sequence[str]]) -> str:
    """ModuleDict-safe key for a hierarchical leaf path (replaces '/' with '__')."""
    return "__".join(normalize_leaf_path(path))


def leaf_path_str(path: Union[str, Sequence[str]]) -> str:
    return "/".join(normalize_leaf_path(path))


def _orthonormal_svd_basis(samples: torch.Tensor, max_rank: int) -> torch.Tensor:
    """Compute exact orthonormal basis U in R^{d x r} (U^T U = I_r) via thin SVD."""
    if samples.ndim != 2:
        raise ValueError(f"Expected 2D samples (N, d), got shape {tuple(samples.shape)}")
    work = samples.to(dtype=torch.float64)
    _, s, vh = torch.linalg.svd(work, full_matrices=False)
    tol = float(s[0].item()) * 1e-10 if s.numel() > 0 else 0.0
    eff_rank = int((s > tol).sum().item())
    r = max(1, min(int(max_rank), eff_rank, vh.shape[0])) if eff_rank > 0 else 1
    U = vh[:r, :].T.contiguous()
    q, _ = torch.linalg.qr(U, mode="reduced")
    return q.to(dtype=samples.dtype)


def _extract_sequence_features(x: torch.Tensor, prompt_tokens: Optional[int] = None) -> torch.Tensor:
    """Extract causal prefix feature slice (B, T_eff, d) for subspace energy scoring."""
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if prompt_tokens is not None and prompt_tokens > 0:
        x = x[:, : min(int(prompt_tokens), x.shape[1]), :]
    return x


@dataclass
class RoutingDecision:
    """Audit record returned by OrthogonalTreeRouter for every routed input."""

    leaf_path: str
    used_identity_fallback: bool
    level_scores: List[Dict[str, float]] = field(default_factory=list)
    selected_margins: List[float] = field(default_factory=list)


class OrthogonalSubspaceNode:
    """One internal decision node in the coarse-to-fine orthogonal subspace tree.

    Extracts the exact shared intersection subspace across siblings in O(d (K r)^2)
    time via thin SVD of W = [U_1, ..., U_K] / sqrt(K) (exact eigenvalues of
    P_avg = W W^T are S_w^2; modes with S_w^2 >= shared_eig_threshold lie in the
    sibling intersection). At the root node, optional neutral/background mean
    centering removes anisotropic LLM embedding cones so neutral prose falls back
    cleanly to IDENTITY_ROPE_LEAF.
    """

    def __init__(
        self,
        node_path: Tuple[str, ...],
        *,
        min_energy_threshold: float = 0.12,
        max_rank: int = 8,
        shared_eig_threshold: float = 0.85,
    ) -> None:
        self.node_path = node_path
        self.min_energy_threshold = float(min_energy_threshold)
        self.max_rank = int(max_rank)
        self.shared_eig_threshold = float(shared_eig_threshold)
        self.shared_basis: Optional[torch.Tensor] = None       # (d, r_shared)
        self.bg_mean: Optional[torch.Tensor] = None            # (d,) background/sibling centering
        self.bg_basis: Optional[torch.Tensor] = None           # (d, r_bg) optional neutral cone basis
        self.child_bases: Dict[str, torch.Tensor] = {}         # child_name -> (d, r_c)
        self.child_centroids: Dict[str, torch.Tensor] = {}     # child_name -> (d,)
        self.children: Dict[str, "OrthogonalSubspaceNode"] = {}
        self.is_leaf: bool = False

    def _project_residual(self, H: torch.Tensor) -> torch.Tensor:
        """Center by neutral/sibling mean and project out shared sibling/neutral subspace."""
        R = H
        if self.bg_mean is not None:
            mu = self.bg_mean.to(dtype=R.dtype, device=R.device)
            R = R - mu
        if self.bg_basis is not None and self.bg_basis.numel() > 0:
            Ub = self.bg_basis.to(dtype=R.dtype, device=R.device)
            R = R - (R @ Ub) @ Ub.T
        if self.shared_basis is not None and self.shared_basis.numel() > 0:
            Us = self.shared_basis.to(dtype=R.dtype, device=R.device)
            R = R - (R @ Us) @ Us.T
        return R

    def fit_children(
        self,
        child_samples: Dict[str, torch.Tensor],
        *,
        neutral_samples: Optional[torch.Tensor] = None,
    ) -> None:
        """Fit orthonormal child subspace bases strictly from each child's training samples."""
        if not child_samples:
            return
        d = next(iter(child_samples.values())).shape[-1]
        is_root = (len(self.node_path) == 0)

        self.shared_basis = None
        self.bg_mean = None
        self.bg_basis = None

        if is_root and neutral_samples is not None and neutral_samples.numel() > 0:
            n_mat = neutral_samples.detach().reshape(-1, d).to(dtype=torch.float64)
            self.bg_mean = n_mat.mean(dim=0).to(dtype=torch.float32)
            # Project out only the top-1 neutral cone direction if rank permits, preserving domain variation
            n_centered = n_mat - n_mat.mean(dim=0, keepdim=True)
            if float(n_centered.norm().item()) > 1e-10:
                self.bg_basis = _orthonormal_svd_basis(n_centered, max_rank=min(2, self.max_rank)).to(dtype=torch.float32)
        elif (not is_root) and len(child_samples) >= 2:
            # Exact O(d (K r)^2) thin SVD of W = [U_1, ..., U_K] / sqrt(K):
            # P_avg = W W^T has eigenvalues S_w^2 and eigenvectors U_w!
            raw_bases = [
                _orthonormal_svd_basis(mat.reshape(-1, d).to(dtype=torch.float64), max_rank=self.max_rank)
                for mat in child_samples.values()
            ]
            W = torch.cat(raw_bases, dim=1) / math.sqrt(float(len(raw_bases)))
            U_w, S_w, _ = torch.linalg.svd(W, full_matrices=False)
            evals = S_w * S_w
            shared_mask = evals >= self.shared_eig_threshold
            if bool(shared_mask.any().item()):
                self.shared_basis = U_w[:, shared_mask].to(dtype=torch.float32)

            # Center sibling grand mean after removing shared intersection subspace
            res_rows = []
            for mat in child_samples.values():
                m = mat.reshape(-1, d).to(dtype=torch.float64)
                if self.shared_basis is not None:
                    Us = self.shared_basis.to(dtype=torch.float64, device=m.device)
                    m = m - (m @ Us) @ Us.T
                res_rows.append(m)
            self.bg_mean = torch.cat(res_rows, dim=0).mean(dim=0).to(dtype=torch.float32)

        self.child_bases.clear()
        self.child_centroids.clear()
        for c_name, mat in child_samples.items():
            m = mat.reshape(-1, d).to(dtype=torch.float64)
            r = self._project_residual(m)
            mu_c = r.mean(dim=0, keepdim=True)
            mu_norm = torch.linalg.vector_norm(mu_c)
            if float(mu_norm.item()) > 1e-10:
                self.child_centroids[c_name] = (mu_c.squeeze(0) / mu_norm).to(dtype=torch.float32)
            else:
                self.child_centroids[c_name] = torch.zeros(d, dtype=torch.float32, device=r.device)
            aug = torch.cat((mu_c * math.sqrt(float(r.shape[0])), r), dim=0)
            U_c = _orthonormal_svd_basis(aug, max_rank=self.max_rank).to(dtype=torch.float32)
            self.child_bases[c_name] = U_c

    def score_children(self, H: torch.Tensor) -> Dict[str, float]:
        """Compute exact orthogonal subspace projection energy E_c(H) in [0, 1] per child."""
        R = self._project_residual(H.to(dtype=torch.float64))
        total_energy = float(torch.sum(R * R).item())
        mean_vec = R.mean(dim=0)
        mean_norm = float(torch.linalg.vector_norm(mean_vec).item())
        is_root = (len(self.node_path) == 0)

        scores: Dict[str, float] = {}
        for c_name, U_c in self.child_bases.items():
            Uc = U_c.to(dtype=torch.float64, device=R.device)
            proj = R @ Uc
            sub_e = float(torch.sum(proj * proj).item()) / (total_energy + 1e-12)
            # Use directional alignment inside sibling branches (or at root when neutral-centered)
            use_dir = (len(self.child_bases) >= 2 and mean_norm > 1e-10 and ((not is_root) or (self.bg_mean is not None)))
            if use_dir:
                cen = self.child_centroids[c_name].to(dtype=torch.float64, device=R.device)
                cos_pos = max(0.0, float(torch.dot(mean_vec, cen).item()) / (mean_norm + 1e-12))
                scores[c_name] = round(0.5 * sub_e + 0.5 * (cos_pos * cos_pos), 6)
            else:
                scores[c_name] = round(sub_e, 6)
        return scores


class OrthogonalTreeRouter:
    """Zero-oracle causal coarse-to-fine orthogonal subspace router (Domain -> Subdomain -> Leaf).

    Never blends sibling controllers: hard-selects ONE isolated leaf path k*, or falls
    back cleanly to IDENTITY_ROPE_LEAF when out-of-tree energy is below threshold.
    """

    def __init__(
        self,
        *,
        root_energy_threshold: float = 0.15,
        child_energy_threshold: float = 0.04,
        max_rank: int = 8,
        prompt_tokens: Optional[int] = None,
    ) -> None:
        self.root_energy_threshold = float(root_energy_threshold)
        self.child_energy_threshold = float(child_energy_threshold)
        self.max_rank = int(max_rank)
        self.prompt_tokens = prompt_tokens
        self.root = OrthogonalSubspaceNode((), min_energy_threshold=self.root_energy_threshold, max_rank=max_rank)
        self.leaf_paths: List[str] = []

    def fit_from_leaf_samples(
        self,
        leaf_samples: Dict[str, torch.Tensor],
        *,
        neutral_samples: Optional[torch.Tensor] = None,
    ) -> None:
        """Fit orthonormal subspaces at every tree level strictly from training samples."""
        parsed: Dict[Tuple[str, ...], torch.Tensor] = {}
        for raw_path, tensor in leaf_samples.items():
            p = normalize_leaf_path(raw_path)
            flat = tensor.detach().reshape(-1, tensor.shape[-1]).to(dtype=torch.float32)
            parsed[p] = flat
        self.leaf_paths = sorted(leaf_path_str(p) for p in parsed.keys())
        self.root = OrthogonalSubspaceNode((), min_energy_threshold=self.root_energy_threshold, max_rank=self.max_rank)

        def _build_node(node: OrthogonalSubspaceNode, prefix: Tuple[str, ...]) -> None:
            grouped: Dict[str, List[Tuple[Tuple[str, ...], torch.Tensor]]] = {}
            for p, mat in parsed.items():
                if len(p) > len(prefix) and p[: len(prefix)] == prefix:
                    nxt = p[len(prefix)]
                    grouped.setdefault(nxt, []).append((p, mat))
            if not grouped:
                node.is_leaf = True
                return

            child_agg: Dict[str, torch.Tensor] = {
                c_name: torch.cat([m for _, m in items], dim=0)
                for c_name, items in grouped.items()
            }
            node.fit_children(child_agg, neutral_samples=(neutral_samples if len(prefix) == 0 else None))

            for c_name, items in grouped.items():
                child_prefix = prefix + (c_name,)
                child_node = OrthogonalSubspaceNode(
                    child_prefix,
                    min_energy_threshold=self.child_energy_threshold,
                    max_rank=self.max_rank,
                )
                node.children[c_name] = child_node
                has_deeper = any(len(p) > len(child_prefix) for p, _ in items)
                if has_deeper:
                    _build_node(child_node, child_prefix)
                else:
                    child_node.is_leaf = True

        _build_node(self.root, ())

    def route_single(self, h_seq: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> RoutingDecision:
        """Hard-route one sequence prefix (T_prompt, d) top-down through the tree."""
        eff_pt = self.prompt_tokens if prompt_tokens is None else prompt_tokens
        H = _extract_sequence_features(h_seq, prompt_tokens=eff_pt).squeeze(0)
        node = self.root
        path_parts: List[str] = []
        level_scores: List[Dict[str, float]] = []
        margins: List[float] = []

        while not node.is_leaf and node.children:
            scores = node.score_children(H)
            level_scores.append(scores)
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            best_name, best_score = ranked[0]
            second_score = ranked[1][1] if len(ranked) > 1 else 0.0
            margins.append(round(best_score - second_score, 6))
            if best_score < node.min_energy_threshold:
                return RoutingDecision(
                    leaf_path=IDENTITY_ROPE_LEAF,
                    used_identity_fallback=True,
                    level_scores=level_scores,
                    selected_margins=margins,
                )
            path_parts.append(best_name)
            node = node.children[best_name]

        return RoutingDecision(
            leaf_path=leaf_path_str(path_parts) if path_parts else IDENTITY_ROPE_LEAF,
            used_identity_fallback=(not path_parts),
            level_scores=level_scores,
            selected_margins=margins,
        )

    def route_batch(self, x: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> List[RoutingDecision]:
        """Route each sample in batch (B, T, d) independently to its isolated leaf."""
        return [self.route_single(x[b], prompt_tokens=prompt_tokens) for b in range(x.shape[0])]


def _pool_prefix_unit_vec(h_seq: torch.Tensor, prompt_tokens: Optional[int] = None) -> torch.Tensor:
    """Pool causal prefix tensor (T, d) or (1, T, d) or (d,) -> unit vector in FP64 R^d."""
    t = h_seq.detach().to(dtype=torch.float64)
    if t.ndim == 3:
        t = t.squeeze(0)
    if t.ndim == 2:
        if prompt_tokens is not None and prompt_tokens > 0:
            t = t[: min(int(prompt_tokens), t.shape[0]), :]
        v = t.mean(dim=0)
    elif t.ndim == 1:
        v = t
    else:
        raise ValueError(f"Expected 1D/2D/3D prefix tensor, got shape {tuple(t.shape)}")
    nrm = float(torch.linalg.vector_norm(v).item())
    if nrm <= 1e-12:
        return torch.zeros_like(v)
    return v / nrm


def _extract_shared_sibling_basis(
    leaf_unit_mats: Dict[str, torch.Tensor],
    *,
    shared_rank: int,
    shared_eig_threshold: Optional[float] = None,
) -> Tuple[Optional[torch.Tensor], List[float]]:
    """Stage A: Exact >= 2-leaf shared intersection removal via O(d (K r)^2) thin SVD.

    Given K >= 2 leaves with orthonormal bases U_1, ..., U_K in R^{d x r}:
        W = [U_1, ..., U_K] / sqrt(K),   P_avg = W W^T = (1/K) sum_{c=1}^K U_c U_c^T.
    A direction unique to 1 leaf has eigenvalue 1/K; a direction shared by m >= 2 leaves
    (global LLM anisotropy cone OR partial-sibling prompt template) has eigenvalue m/K >= 2/K.
    The exact midpoint threshold gamma_shared = 1.5 / K strips all m >= 2 nuisance modes
    while preserving 100% of single-leaf discriminative subspaces.
    """
    K = len(leaf_unit_mats)
    if K < 2:
        return None, []
    gamma = (1.5 / float(K)) if shared_eig_threshold is None else float(shared_eig_threshold)
    raw_bases = []
    for mat in leaf_unit_mats.values():
        r_eff = max(1, min(int(shared_rank), mat.shape[0], mat.shape[1]))
        raw_bases.append(_orthonormal_svd_basis(mat.to(dtype=torch.float64), max_rank=r_eff))
    W = torch.cat(raw_bases, dim=1) / math.sqrt(float(K))
    U_w, S_w, _ = torch.linalg.svd(W, full_matrices=False)
    evals = (S_w * S_w)
    mask = evals >= gamma
    U_shared = U_w[:, mask].contiguous() if bool(mask.any().item()) else None
    return U_shared, [round(float(v), 6) for v in evals.tolist()]


def _project_and_unit_normalize(X: torch.Tensor, U_shared: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project out U_shared and L2-normalize each row; returns (R_hat, norms)."""
    R = X.to(dtype=torch.float64)
    if U_shared is not None and U_shared.numel() > 0:
        Us = U_shared.to(dtype=torch.float64, device=R.device)
        R = R - (R @ Us) @ Us.T
    norms = torch.linalg.vector_norm(R, dim=-1, keepdim=True)
    safe_norms = torch.where(norms > 1e-10, norms, torch.ones_like(norms))
    R_hat = torch.where(norms > 1e-10, R / safe_norms, torch.zeros_like(R))
    return R_hat, norms.squeeze(-1)


class ConformalOrthogonalResidualCertificate:
    """First-principles closed-set OOD router with finite-sample LOO conformal guarantees.

    Eliminates all three failure modes of unbounded cosine routing with ZERO OOD peeking
    and ZERO covariance matrix inversion (safe even when N_c << d):
      Stage A: Exact >= 2-leaf shared intersection removal at root via thin SVD of
               W = [U_1, ..., U_K] / sqrt(K) at exact spectral threshold gamma = 1.5 / K.
      Stage B: Scale-invariant discriminative orthogonal residual fraction:
               eta_c(h) = 1 - ||V_c^T r_hat(h)||_2^2 in [0, 1]  (O(d r_c), exact scale invariance).
      Stage C: Exact finite-sample Leave-One-Out conformal radius per leaf:
               tau_c = eta_{c, (k_c)}^{LOO},  k_c = min(N_c, ceil((1 - alpha) * (N_c + 1))).
               Accepts c* = argmin_c (eta_c / tau_c) iff eta_{c*} <= tau_{c*}; otherwise
               falls back deterministically to IDENTITY_ROPE_LEAF (exact 0.0000 perturbation).
    """

    def __init__(
        self,
        *,
        alpha: float = 0.02,
        shared_rank: int = 8,
        leaf_rank: int = 8,
        shared_eig_threshold: Optional[float] = None,
        prompt_tokens: Optional[int] = None,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.shared_rank = int(shared_rank)
        self.leaf_rank = int(leaf_rank)
        self.shared_eig_threshold = shared_eig_threshold
        self.prompt_tokens = prompt_tokens

        self.leaf_paths: List[str] = []
        self.U_shared: Optional[torch.Tensor] = None
        self.shared_evals: List[float] = []
        self.leaf_bases: Dict[str, torch.Tensor] = {}
        self.leaf_taus: Dict[str, float] = {}
        self.loo_residuals: Dict[str, List[float]] = {}

    def _fit_subspaces_core(
        self, leaf_unit_mats: Dict[str, torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], List[float], Dict[str, torch.Tensor]]:
        U_shared, evals = _extract_shared_sibling_basis(
            leaf_unit_mats,
            shared_rank=self.shared_rank,
            shared_eig_threshold=self.shared_eig_threshold,
        )
        leaf_bases: Dict[str, torch.Tensor] = {}
        for lp, mat in leaf_unit_mats.items():
            R_hat, norms = _project_and_unit_normalize(mat, U_shared)
            valid = norms > 1e-10
            R_use = R_hat[valid] if bool(valid.any().item()) else R_hat
            r_eff = max(1, min(self.leaf_rank, max(1, R_use.shape[0] - 1), R_use.shape[1]))
            leaf_bases[lp] = _orthonormal_svd_basis(R_use, max_rank=r_eff)
        return U_shared, evals, leaf_bases

    def fit_from_prefix_lists(
        self,
        leaf_prefixes: Dict[str, Sequence[torch.Tensor]],
    ) -> Dict[str, Any]:
        """Fit shared intersection basis, per-leaf discriminative subspaces, and exact LOO
        conformal radii strictly from per-leaf training prefixes (ZERO OOD data!).
        """
        if not leaf_prefixes:
            raise ValueError("leaf_prefixes must contain at least one leaf.")
        parsed_mats: Dict[str, torch.Tensor] = {}
        for raw_lp, seq_list in leaf_prefixes.items():
            lp = leaf_path_str(raw_lp)
            vecs = [_pool_prefix_unit_vec(t, prompt_tokens=self.prompt_tokens) for t in seq_list]
            if len(vecs) < 3:
                raise ValueError(f"Leaf {lp!r} needs >= 3 training prefixes for LOO conformal calibration, got {len(vecs)}")
            parsed_mats[lp] = torch.stack(vecs, dim=0)

        self.leaf_paths = sorted(parsed_mats.keys())
        self.U_shared, self.shared_evals, self.leaf_bases = self._fit_subspaces_core(parsed_mats)

        # Stage C: Exact Leave-One-Out conformal residuals (refitting BOTH U_shared^{-i} and V_c^{-i})
        self.leaf_taus.clear()
        self.loo_residuals.clear()
        for lp in self.leaf_paths:
            mat = parsed_mats[lp]
            n_c = mat.shape[0]
            etas_loo: List[float] = []
            for i in range(n_c):
                idx_keep = [j for j in range(n_c) if j != i]
                sub_mats = {
                    k: (v[idx_keep] if k == lp else v)
                    for k, v in parsed_mats.items()
                }
                Us_i, _, bases_i = self._fit_subspaces_core(sub_mats)
                r_hat_i, nrm_i = _project_and_unit_normalize(mat[i : i + 1], Us_i)
                if float(nrm_i.item()) <= 1e-10:
                    eta_i = 1.0
                else:
                    V_i = bases_i[lp]
                    proj = r_hat_i @ V_i
                    eta_i = max(0.0, min(1.0, 1.0 - float(torch.sum(proj * proj).item())))
                etas_loo.append(eta_i)
            etas_sorted = sorted(etas_loo)
            # Exact split/LOO finite-sample conformal index: k = min(N, ceil((1-alpha)*(N+1)))
            k_idx = min(n_c, int(math.ceil((1.0 - self.alpha) * float(n_c + 1))))
            tau_c = float(etas_sorted[max(0, k_idx - 1)])
            self.leaf_taus[lp] = tau_c
            self.loo_residuals[lp] = [round(v, 6) for v in etas_loo]

        return {
            "num_leaves": len(self.leaf_paths),
            "alpha": self.alpha,
            "shared_dim": int(self.U_shared.shape[1]) if self.U_shared is not None else 0,
            "shared_eig_threshold": (1.5 / float(len(self.leaf_paths)))
            if (self.shared_eig_threshold is None and len(self.leaf_paths) >= 2)
            else self.shared_eig_threshold,
            "top_shared_evals": self.shared_evals[: min(16, len(self.shared_evals))],
            "leaf_taus": {k: round(v, 6) for k, v in self.leaf_taus.items()},
        }

    def score_residuals(self, h_seq: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> Dict[str, float]:
        """Compute scale-invariant orthogonal residual eta_c(h) in [0, 1] for every leaf."""
        eff_pt = self.prompt_tokens if prompt_tokens is None else prompt_tokens
        v_unit = _pool_prefix_unit_vec(h_seq, prompt_tokens=eff_pt).unsqueeze(0)
        r_hat, nrm = _project_and_unit_normalize(v_unit, self.U_shared)
        if float(nrm.item()) <= 1e-10:
            return {lp: 1.0 for lp in self.leaf_paths}
        out: Dict[str, float] = {}
        for lp in self.leaf_paths:
            V_c = self.leaf_bases[lp].to(dtype=torch.float64, device=r_hat.device)
            proj = r_hat @ V_c
            eta = max(0.0, min(1.0, 1.0 - float(torch.sum(proj * proj).item())))
            out[lp] = round(eta, 8)
        return out

    def route_single(self, h_seq: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> RoutingDecision:
        """Route one causal prefix via closed-set conformal residual certificate."""
        etas = self.score_residuals(h_seq, prompt_tokens=prompt_tokens)
        ratios = {
            lp: round(etas[lp] / max(self.leaf_taus[lp], 1e-12), 6)
            for lp in self.leaf_paths
        }
        ranked = sorted(self.leaf_paths, key=lambda lp: ratios[lp])
        best_lp = ranked[0]
        second_ratio = ratios[ranked[1]] if len(ranked) > 1 else float("inf")
        margin = round(second_ratio - ratios[best_lp], 6) if math.isfinite(second_ratio) else 1.0
        if etas[best_lp] <= self.leaf_taus[best_lp]:
            return RoutingDecision(
                leaf_path=best_lp,
                used_identity_fallback=False,
                level_scores=[etas, ratios],
                selected_margins=[margin],
            )
        return RoutingDecision(
            leaf_path=IDENTITY_ROPE_LEAF,
            used_identity_fallback=True,
            level_scores=[etas, ratios],
            selected_margins=[margin],
        )

    def route_batch(self, x: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> List[RoutingDecision]:
        """Route each sample in batch (B, T, d) independently."""
        return [self.route_single(x[b], prompt_tokens=prompt_tokens) for b in range(x.shape[0])]


def _fit_oas_ppca_leaf(
    R: torch.Tensor,
    *,
    ppca_rank: Optional[int] = None,
    ambient_dim: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit exact Oracle Approximating Shrinkage (OAS, Chen et al. 2010 Eq. 23) + PPCA
    parameters strictly via thin SVD of centered samples Z = R - mu (zero d x d inversion).

    When residuals live strictly in an orthogonal complement U_shared^perp of dimension
    `d_eff = d - shared_dim`, pass `ambient_dim = d_eff` so Chen et al. (2010) OAS and
    Tipping & Bishop (1999) Eq. 8 tail degrees of freedom operate on the exact intrinsic
    dimension `d_eff` rather than counting the `shared_dim` identically-zero projected axes.
    """
    R64 = R.to(dtype=torch.float64)
    n, d = int(R64.shape[0]), int(R64.shape[1])
    if n < 3:
        raise ValueError(f"OAS/PPCA leaf fit requires n >= 3 samples, got n={n}")
    d_eff = d if ambient_dim is None else max(2, min(d, int(ambient_dim)))
    mu = R64.mean(dim=0)
    Z = R64 - mu.unsqueeze(0)
    _, sv, vh = torch.linalg.svd(Z, full_matrices=False)
    m = min(n - 1, d_eff, int(sv.shape[0]))
    sv_m = sv[:m]
    evals = (sv_m * sv_m) / float(n - 1)
    tr_s = float(evals.sum().item())
    tr_s2 = float((evals * evals).sum().item())
    bar_sigma2 = tr_s / float(d_eff)

    # Exact Oracle Approximating Shrinkage (Chen et al., IEEE TSP 2010, Eq. 23) on R^{d_eff}
    num = (1.0 - 2.0 / float(d_eff)) * tr_s2 + (tr_s * tr_s)
    den = (float(n) + 1.0 - 2.0 / float(d_eff)) * (tr_s2 - (tr_s * tr_s) / float(d_eff))
    if den <= 1e-30:
        rho = 1.0
    else:
        rho = max(0.0, min(1.0, num / den))

    r_eff = m if ppca_rank is None else max(1, min(int(ppca_rank), m))
    V = vh[:r_eff, :].T.contiguous()  # (d, r_eff)
    top_evals = evals[:r_eff]
    shrunk_lambdas = (1.0 - rho) * top_evals + rho * bar_sigma2

    tail_sum = max(0.0, tr_s - float(top_evals.sum().item()))
    tail_dof = max(1, d_eff - r_eff)
    sigma_perp2 = (1.0 - rho) * (tail_sum / float(tail_dof)) + rho * bar_sigma2

    # Guard solely against degenerate zero-variance collinear synthetic data
    eps = 1e-12
    shrunk_lambdas = torch.clamp(shrunk_lambdas, min=eps)
    sigma_perp2 = max(float(sigma_perp2), eps)

    return {
        "mu": mu,
        "V": V,
        "lambdas": shrunk_lambdas,
        "sigma_perp2": sigma_perp2,
        "rho_oas": float(rho),
        "r_eff": int(r_eff),
        "d_eff": int(d_eff),
    }


def _score_oas_ppca_point(r: torch.Tensor, params: Dict[str, Any]) -> float:
    """Exact quadratic Mahalanobis / PPCA nonconformity energy s_c(r) >= 0."""
    r64 = r.to(dtype=torch.float64, device=params["mu"].device).reshape(-1)
    delta = r64 - params["mu"]
    V = params["V"]
    lambdas = params["lambdas"]
    sigma_perp2 = float(params["sigma_perp2"])

    proj = delta @ V  # (r_eff,)
    norm2_delta = float(torch.dot(delta, delta).item())
    norm2_proj = float(torch.dot(proj, proj).item())
    norm2_perp = max(0.0, norm2_delta - norm2_proj)

    within = float(torch.sum((proj * proj) / lambdas).item())
    orth = norm2_perp / sigma_perp2
    return within + orth


def _conformal_pvalue(score: float, loo_scores: Sequence[float]) -> float:
    """Exact finite-sample conformal p-value p(x) = (1 + #{i : s_i >= s(x)}) / (N + 1)."""
    n = len(loo_scores)
    ge = sum(1 for v in loo_scores if v >= score)
    return float(1 + ge) / float(n + 1)


class ConformalMahalanobisCertificate:
    """Published Baseline (Lee et al. 2018 + OAS Shrinkage + Exact LOO Conformal Quantile).

    Operates directly on full-prompt unit-normalized hidden representations WITHOUT
    Stage A shared-intersection removal, using exact full-rank OAS-shrunk Mahalanobis
    distance (via thin SVD, zero d x d inversion) and exact Leave-One-Out conformal radii.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        prompt_tokens: Optional[int] = None,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.prompt_tokens = prompt_tokens
        self.leaf_paths: List[str] = []
        self.leaf_params: Dict[str, Dict[str, Any]] = {}
        self.leaf_taus: Dict[str, float] = {}
        self.loo_scores: Dict[str, List[float]] = {}

    def fit_from_prefix_lists(
        self,
        leaf_prefixes: Dict[str, Sequence[torch.Tensor]],
    ) -> Dict[str, Any]:
        if not leaf_prefixes:
            raise ValueError("leaf_prefixes must contain at least one leaf.")
        parsed_mats: Dict[str, torch.Tensor] = {}
        for raw_lp, seq_list in leaf_prefixes.items():
            lp = leaf_path_str(raw_lp)
            vecs = [_pool_prefix_unit_vec(t, prompt_tokens=self.prompt_tokens) for t in seq_list]
            if len(vecs) < 4:
                raise ValueError(f"Leaf {lp!r} needs >= 4 training prompts for LOO OAS calibration, got {len(vecs)}")
            parsed_mats[lp] = torch.stack(vecs, dim=0)

        self.leaf_paths = sorted(parsed_mats.keys())
        self.leaf_params.clear()
        self.leaf_taus.clear()
        self.loo_scores.clear()

        for lp in self.leaf_paths:
            mat = parsed_mats[lp]
            n_c = int(mat.shape[0])
            self.leaf_params[lp] = _fit_oas_ppca_leaf(mat, ppca_rank=None)

            # Strict Leave-One-Out calibration: refit (mu_c, Sigma_OAS) excluding point i
            scores_loo: List[float] = []
            for i in range(n_c):
                idx_keep = [j for j in range(n_c) if j != i]
                p_i = _fit_oas_ppca_leaf(mat[idx_keep], ppca_rank=None)
                scores_loo.append(_score_oas_ppca_point(mat[i], p_i))
            scores_sorted = sorted(scores_loo)
            k_idx = min(n_c, int(math.ceil((1.0 - self.alpha) * float(n_c + 1))))
            self.leaf_taus[lp] = float(scores_sorted[max(0, k_idx - 1)])
            self.loo_scores[lp] = [round(v, 6) for v in scores_loo]

        return {
            "router": "standard_lw_mahalanobis",
            "num_leaves": len(self.leaf_paths),
            "alpha": self.alpha,
            "leaf_rho_oas": {lp: round(float(self.leaf_params[lp]["rho_oas"]), 6) for lp in self.leaf_paths},
            "leaf_taus": {lp: round(v, 6) for lp, v in self.leaf_taus.items()},
        }

    def score_energies(self, h_seq: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> Dict[str, float]:
        eff_pt = self.prompt_tokens if prompt_tokens is None else prompt_tokens
        v_unit = _pool_prefix_unit_vec(h_seq, prompt_tokens=eff_pt)
        return {
            lp: round(_score_oas_ppca_point(v_unit, self.leaf_params[lp]), 6)
            for lp in self.leaf_paths
        }

    def route_single(self, h_seq: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> RoutingDecision:
        energies = self.score_energies(h_seq, prompt_tokens=prompt_tokens)
        ratios = {
            lp: round(energies[lp] / max(self.leaf_taus[lp], 1e-12), 6)
            for lp in self.leaf_paths
        }
        pvals = {
            lp: round(_conformal_pvalue(energies[lp], self.loo_scores[lp]), 6)
            for lp in self.leaf_paths
        }
        # Rank primarily by highest conformal p-value, breaking ties by lowest normalized ratio
        ranked = sorted(self.leaf_paths, key=lambda lp: (-pvals[lp], ratios[lp]))
        best_lp = ranked[0]
        second_ratio = ratios[ranked[1]] if len(ranked) > 1 else float("inf")
        margin = round(second_ratio - ratios[best_lp], 6) if math.isfinite(second_ratio) else 1.0
        if energies[best_lp] <= self.leaf_taus[best_lp]:
            return RoutingDecision(
                leaf_path=best_lp,
                used_identity_fallback=False,
                level_scores=[energies, ratios, pvals],
                selected_margins=[margin],
            )
        return RoutingDecision(
            leaf_path=IDENTITY_ROPE_LEAF,
            used_identity_fallback=True,
            level_scores=[energies, ratios, pvals],
            selected_margins=[margin],
        )

    def route_batch(self, x: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> List[RoutingDecision]:
        return [self.route_single(x[b], prompt_tokens=prompt_tokens) for b in range(x.shape[0])]


class ConformalStageAPPCACertificate:
    """Module B v2 Router: Stage A Shared-Intersection Removal + Centered OAS-Shrunk PPCA + Exact LOO Conformal.

    Fixes both mathematical failure modes of v1 (`ConformalOrthogonalResidualCertificate`) with ZERO OOD data:
      Stage A: Exact >= 2-leaf shared intersection removal via thin SVD of W = [U_1, ..., U_K] / sqrt(K)
               at exact spectral midpoint gamma = 1.5 / K (strips shared LLM anisotropy cone & QA template).
      Stage B: Per-leaf centered OAS-shrunk PPCA energy in the Stage-A projected space:
               s_c(r) = (r - mu_c)^T V_c Lambda_c^{-1} V_c^T (r - mu_c) + ||(I - V_c V_c^T)(r - mu_c)||^2 / sigma_{perp,c}^2.
               Uses exact Oracle Approximating Shrinkage (Chen et al. 2010 Eq. 23, zero magic constants).
      Stage C: Strict Leave-One-Out calibration refitting BOTH U_shared^{-i} AND leaf PPCA parameters
               (mu_c^{-i}, V_c^{-i}, Lambda_c^{-i}, sigma_{perp,c}^{2,-i}) on every held-out training prompt.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        shared_rank: int = 16,
        ppca_rank: Optional[int] = 16,
        shared_eig_threshold: Optional[float] = None,
        prompt_tokens: Optional[int] = None,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.shared_rank = int(shared_rank)
        self.ppca_rank = None if ppca_rank is None else int(ppca_rank)
        self.shared_eig_threshold = shared_eig_threshold
        self.prompt_tokens = prompt_tokens

        self.leaf_paths: List[str] = []
        self.U_shared: Optional[torch.Tensor] = None
        self.shared_evals: List[float] = []
        self.leaf_params: Dict[str, Dict[str, Any]] = {}
        self.leaf_taus: Dict[str, float] = {}
        self.loo_scores: Dict[str, List[float]] = {}

    def _shared_from_raw_bases(
        self, raw_bases: Sequence[torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], List[float]]:
        K = len(raw_bases)
        if K < 2:
            return None, []
        gamma = (1.5 / float(K)) if self.shared_eig_threshold is None else float(self.shared_eig_threshold)
        W = torch.cat(list(raw_bases), dim=1) / math.sqrt(float(K))
        U_w, S_w, _ = torch.linalg.svd(W, full_matrices=False)
        evals = S_w * S_w
        mask = evals >= gamma
        U_shared = U_w[:, mask].contiguous() if bool(mask.any().item()) else None
        return U_shared, [round(float(v), 6) for v in evals.tolist()]

    def _raw_basis(self, mat: torch.Tensor) -> torch.Tensor:
        r_eff = max(1, min(self.shared_rank, int(mat.shape[0]), int(mat.shape[1])))
        return _orthonormal_svd_basis(mat.to(dtype=torch.float64), max_rank=r_eff)

    def fit_from_prefix_lists(
        self,
        leaf_prefixes: Dict[str, Sequence[torch.Tensor]],
    ) -> Dict[str, Any]:
        if not leaf_prefixes:
            raise ValueError("leaf_prefixes must contain at least one leaf.")
        parsed_mats: Dict[str, torch.Tensor] = {}
        for raw_lp, seq_list in leaf_prefixes.items():
            lp = leaf_path_str(raw_lp)
            vecs = [_pool_prefix_unit_vec(t, prompt_tokens=self.prompt_tokens) for t in seq_list]
            if len(vecs) < 4:
                raise ValueError(f"Leaf {lp!r} needs >= 4 training prompts for LOO Stage-A PPCA, got {len(vecs)}")
            parsed_mats[lp] = torch.stack(vecs, dim=0)

        self.leaf_paths = sorted(parsed_mats.keys())
        full_raw_bases = {lp: self._raw_basis(parsed_mats[lp]) for lp in self.leaf_paths}
        self.U_shared, self.shared_evals = self._shared_from_raw_bases(
            [full_raw_bases[lp] for lp in self.leaf_paths]
        )

        self.leaf_params.clear()
        full_shared_dim = int(self.U_shared.shape[1]) if self.U_shared is not None else 0
        for lp in self.leaf_paths:
            R_hat, _ = _project_and_unit_normalize(parsed_mats[lp], self.U_shared)
            d_eff_full = int(R_hat.shape[1]) - full_shared_dim
            self.leaf_params[lp] = _fit_oas_ppca_leaf(R_hat, ppca_rank=self.ppca_rank, ambient_dim=d_eff_full)

        # Stage C: Exact Leave-One-Out calibration refitting U_shared^{-i} AND leaf PPCA^{-i}
        # Cache untouched sibling raw bases U_k (k != lp) for exact bit-identical 4x speedup!
        self.leaf_taus.clear()
        self.loo_scores.clear()
        for lp in self.leaf_paths:
            mat = parsed_mats[lp]
            n_c = int(mat.shape[0])
            other_bases = [full_raw_bases[k] for k in self.leaf_paths if k != lp]
            scores_loo: List[float] = []
            for i in range(n_c):
                idx_keep = [j for j in range(n_c) if j != i]
                mat_keep = mat[idx_keep]
                u_lp_i = self._raw_basis(mat_keep)
                Us_i, _ = self._shared_from_raw_bases(other_bases + [u_lp_i])
                shared_dim_i = int(Us_i.shape[1]) if Us_i is not None else 0
                R_keep, _ = _project_and_unit_normalize(mat_keep, Us_i)
                p_i = _fit_oas_ppca_leaf(
                    R_keep, ppca_rank=self.ppca_rank, ambient_dim=int(R_keep.shape[1]) - shared_dim_i
                )
                r_i, nrm_i = _project_and_unit_normalize(mat[i : i + 1], Us_i)
                if float(nrm_i.item()) <= 1e-10:
                    scores_loo.append(float("inf"))
                else:
                    scores_loo.append(_score_oas_ppca_point(r_i[0], p_i))
            finite_sorted = sorted(scores_loo)
            k_idx = min(n_c, int(math.ceil((1.0 - self.alpha) * float(n_c + 1))))
            self.leaf_taus[lp] = float(finite_sorted[max(0, k_idx - 1)])
            self.loo_scores[lp] = [round(v, 6) if math.isfinite(v) else 1e12 for v in scores_loo]

        return {
            "router": "v2_stageA_ppca_conformal",
            "num_leaves": len(self.leaf_paths),
            "alpha": self.alpha,
            "shared_dim": int(self.U_shared.shape[1]) if self.U_shared is not None else 0,
            "shared_eig_threshold": (1.5 / float(len(self.leaf_paths)))
            if (self.shared_eig_threshold is None and len(self.leaf_paths) >= 2)
            else self.shared_eig_threshold,
            "top_shared_evals": self.shared_evals[: min(16, len(self.shared_evals))],
            "leaf_rho_oas": {lp: round(float(self.leaf_params[lp]["rho_oas"]), 6) for lp in self.leaf_paths},
            "leaf_taus": {lp: round(v, 6) for lp, v in self.leaf_taus.items()},
        }

    def score_energies(self, h_seq: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> Dict[str, float]:
        eff_pt = self.prompt_tokens if prompt_tokens is None else prompt_tokens
        v_unit = _pool_prefix_unit_vec(h_seq, prompt_tokens=eff_pt).unsqueeze(0)
        r_hat, nrm = _project_and_unit_normalize(v_unit, self.U_shared)
        if float(nrm.item()) <= 1e-10:
            return {lp: 1e12 for lp in self.leaf_paths}
        return {
            lp: round(_score_oas_ppca_point(r_hat[0], self.leaf_params[lp]), 6)
            for lp in self.leaf_paths
        }

    def route_single(self, h_seq: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> RoutingDecision:
        energies = self.score_energies(h_seq, prompt_tokens=prompt_tokens)
        ratios = {
            lp: round(energies[lp] / max(self.leaf_taus[lp], 1e-12), 6)
            for lp in self.leaf_paths
        }
        pvals = {
            lp: round(_conformal_pvalue(energies[lp], self.loo_scores[lp]), 6)
            for lp in self.leaf_paths
        }
        ranked = sorted(self.leaf_paths, key=lambda lp: (-pvals[lp], ratios[lp]))
        best_lp = ranked[0]
        second_ratio = ratios[ranked[1]] if len(ranked) > 1 else float("inf")
        margin = round(second_ratio - ratios[best_lp], 6) if math.isfinite(second_ratio) else 1.0
        if energies[best_lp] <= self.leaf_taus[best_lp]:
            return RoutingDecision(
                leaf_path=best_lp,
                used_identity_fallback=False,
                level_scores=[energies, ratios, pvals],
                selected_margins=[margin],
            )
        return RoutingDecision(
            leaf_path=IDENTITY_ROPE_LEAF,
            used_identity_fallback=True,
            level_scores=[energies, ratios, pvals],
            selected_margins=[margin],
        )

    def route_batch(self, x: torch.Tensor, *, prompt_tokens: Optional[int] = None) -> List[RoutingDecision]:
        return [self.route_single(x[b], prompt_tokens=prompt_tokens) for b in range(x.shape[0])]


class SubdomainLeafController(nn.Module):
    """One completely isolated sub-subdomain plant controller + bivector head.

    Never shares dynamic parameters with any other sub-subdomain leaf.
    Initialized with biv_up = 0 so every new leaf starts at exact RoPE equivalence (0 loss spike).
    Supports both Cayley and surjective Exp-Spin(4) (`map_type='exp'`) plus optional
    continuous-time boundary gate (`boundary_gate=True`) and `dynamics_mode='static'`.
    """

    def __init__(
        self,
        leaf_path: str,
        *,
        d_model: int,
        n_spin4_heads: int,
        n_spin4_blocks: int,
        bivector_rank: int = 8,
        max_bivector_delta: float = 1.5,
        dynamics_mode: str = "lqr_obltr",
        map_type: str = "cayley",
        boundary_gate: bool = False,
        boundary_gate_bias: float = 2.0,
        controller_kwargs: Optional[Dict[str, float]] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if map_type not in ("cayley", "exp"):
            raise ValueError(f"Unsupported map_type={map_type!r}; expected 'cayley' or 'exp'.")
        self.leaf_path = leaf_path_str(leaf_path)
        self.d_model = int(d_model)
        self.n_spin4_heads = int(n_spin4_heads)
        self.n_spin4_blocks = int(n_spin4_blocks)
        self.bivector_rank = int(bivector_rank)
        self.max_bivector_delta = float(max_bivector_delta)
        self.dynamics_mode = str(dynamics_mode)
        self.map_type = str(map_type)
        self.boundary_gate = bool(boundary_gate)
        self.n_gen = self.n_spin4_heads * self.n_spin4_blocks * 6

        factory = {"dtype": dtype, "device": device}
        ckw = dict(controller_kwargs or {})

        self.biv_down = nn.Linear(self.d_model, self.bivector_rank, bias=False, **factory)
        self.biv_up = nn.Linear(self.bivector_rank, self.n_gen, bias=False, **factory)
        nn.init.normal_(self.biv_down.weight, std=1.0 / math.sqrt(max(self.d_model, 1)))
        nn.init.zeros_(self.biv_up.weight)

        if self.boundary_gate:
            self.gate_proj = nn.Linear(self.d_model, self.n_spin4_heads, bias=True, **factory)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.constant_(self.gate_proj.bias, -abs(float(boundary_gate_bias)))
        else:
            self.gate_proj = None

        if self.dynamics_mode == "lqr_obltr":
            self.dynamics_ctrl: Optional[nn.Module] = LieAlgebraLQROBLTRController(
                self.n_spin4_heads, **ckw, **factory
            )
        elif self.dynamics_mode == "pid":
            self.dynamics_ctrl = LieAlgebraPIDController(
                self.n_spin4_heads, **ckw, **factory
            )
        elif self.dynamics_mode == "static":
            self.dynamics_ctrl = None
        else:
            raise ValueError(f"Unsupported dynamics_mode={dynamics_mode!r}; expected 'lqr_obltr', 'pid', or 'static'.")

    def forward(
        self,
        x: torch.Tensor,
        prev_ctrl_state: Optional[torch.Tensor] = None,
        *,
        return_theta: bool = False,
    ):
        """Compute structural Lie-algebra increment delta_u_k of shape (B, hs, n_blk, T, 6)."""
        B, T, _ = x.shape
        raw = self.max_bivector_delta * torch.tanh(self.biv_up(self.biv_down(x)))
        delta_perm = raw.reshape(B, T, self.n_spin4_heads, self.n_spin4_blocks, 6).permute(0, 2, 3, 1, 4)
        if self.gate_proj is not None:
            g = torch.sigmoid(self.gate_proj(x)).permute(0, 2, 1)[:, :, None, :, None]
            delta_perm = delta_perm * g
        if self.dynamics_ctrl is not None:
            return self.dynamics_ctrl(delta_perm, prev_state=prev_ctrl_state, return_theta=return_theta)
        if return_theta:
            return delta_perm, None, delta_perm
        return delta_perm, None

    @torch.no_grad()
    def stability_certificate(self) -> Dict[str, Union[float, str, bool]]:
        """Exact closed-loop Hurwitz/Schur stability & Riccati margin certificate across ALL heads."""
        cert: Dict[str, Union[float, str, bool]] = {
            "leaf_path": self.leaf_path,
            "dynamics_mode": self.dynamics_mode,
            "n_spin4_heads": self.n_spin4_heads,
            "num_params": int(sum(p.numel() for p in self.parameters())),
        }
        if isinstance(self.dynamics_ctrl, LieAlgebraPIDController):
            A, B_mat, _, _ = self.dynamics_ctrl.build_matrices(torch.float64, torch.device("cpu"))
            dt_h = self.dynamics_ctrl.dt / self.dynamics_ctrl.delay_scales.to(dtype=torch.float64, device="cpu")
            A_d, _ = zoh_discretize_batch(A, B_mat, dt=dt_h)
            max_re = float(torch.linalg.eigvals(A).real.max().item())
            max_rad = float(torch.linalg.eigvals(A_d).abs().max().item())
            cert.update({
                "hurwitz_stable": bool(max_re < 0.0),
                "schur_stable": bool(max_rad < 1.0),
                "max_continuous_pole_real": round(max_re, 6),
                "max_discrete_pole_radius": round(max_rad, 6),
            })
        elif isinstance(self.dynamics_ctrl, LieAlgebraLQROBLTRController):
            A_cl, B_cl = self.dynamics_ctrl.build_matrices(torch.float64, torch.device("cpu"))
            dt_h = self.dynamics_ctrl.dt / self.dynamics_ctrl.delay_scales.to(dtype=torch.float64, device="cpu")
            A_d, _ = zoh_discretize_batch(A_cl, B_cl, dt=dt_h)
            max_re = float(torch.linalg.eigvals(A_cl).real.max().item())
            max_rad = float(torch.linalg.eigvals(A_d).abs().max().item())
            lqr_pms, ob_pms, care_rels, fare_rels = [], [], [], []
            for h in range(self.n_spin4_heads):
                q1 = float((F.softplus(self.dynamics_ctrl.raw_q1[h].double()) + 0.02).item())
                q2 = float((F.softplus(self.dynamics_ctrl.raw_q2[h].double()) + 0.01).item())
                r_cost = float((F.softplus(self.dynamics_ctrl.raw_r_cost[h].double()) + 0.05).item())
                zeta = float((F.softplus(self.dynamics_ctrl.raw_zeta[h].double()) + 1e-3).item())
                w1 = float((F.softplus(self.dynamics_ctrl.raw_w1[h].double()) + 1e-3).item())
                w2 = float((F.softplus(self.dynamics_ctrl.raw_w2[h].double()) + 1e-3).item())
                v_n = float((F.softplus(self.dynamics_ctrl.raw_v_noise[h].double()) + 0.05).item())
                q_ltr = float((F.softplus(self.dynamics_ctrl.raw_q_ltr[h].double()) + 0.05).item())
                m = verify_obltr_margins(q1=q1, q2=q2, r_cost=r_cost, zeta=zeta, w1=w1, w2=w2, v_noise=v_n, q_ltr=q_ltr)
                lqr_pms.append(m["lqr_phase_margin_deg"])
                ob_pms.append(m["obltr_phase_margin_deg"])
                care_rels.append(m["care_rel_residual"])
                fare_rels.append(m["fare_rel_residual"])
            cert.update({
                "hurwitz_stable": bool(max_re < 0.0),
                "schur_stable": bool(max_rad < 1.0),
                "max_continuous_pole_real": round(max_re, 6),
                "max_discrete_pole_radius": round(max_rad, 6),
                "max_care_rel_residual": max(care_rels),
                "max_fare_rel_residual": max(fare_rels),
                "min_lqr_phase_margin_deg": min(lqr_pms),
                "min_obltr_phase_margin_deg": min(ob_pms),
            })
        else:
            cert.update({"hurwitz_stable": False, "schur_stable": False})
        return cert


class Spin4SubdomainTreeAttention(nn.Module):
    """Attention layer hosting a bank of strictly isolated sub-subdomain (A_k, B_k, K_k, L_k) leaves.

    Uses exact Dirac Interaction-Picture factorization U_k(t) = S_k(t) * R(t):
      1. Apply exact analytical RoPE R(t) to (Q, K) first (with past_len offset for KV-cache).
      2. Route causal prompt prefix via OrthogonalTreeRouter (or explicit leaf_path / locked
         kv_cache.leaf_path) to ONE isolated SubdomainLeafController k* (or zero-perturbation RoPE).
      3. Apply pure structural non-commutative transport S_{k*}(t) = prod cayley(delta_u_{k*}(s)).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        n_kv_heads: Optional[int] = None,
        causal: bool = True,
        bivector_rank: int = 8,
        rope_base: float = 10000.0,
        max_bivector_delta: float = 1.5,
        n_spin4_heads: Optional[int] = None,
        spin4_block_fraction: float = 1.0,
        qkv_bias: bool = False,
        recompute_backward: bool = False,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_heads if n_kv_heads is None else n_kv_heads)
        self.head_dim = self.d_model // self.n_heads
        if self.head_dim % 4 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be divisible by 4")
        self.kv_group_size = self.n_heads // self.n_kv_heads
        self.causal = bool(causal)
        self.bivector_rank = int(bivector_rank)
        self.rope_base = float(rope_base)
        self.max_bivector_delta = float(max_bivector_delta)
        self.n_blocks = self.head_dim // 4
        self.n_spin4_heads = int(self.n_kv_heads if n_spin4_heads is None else n_spin4_heads)
        self.n_spin4_blocks = max(1, min(self.n_blocks, int(round(self.n_blocks * float(spin4_block_fraction)))))
        self.n_rope_blocks = self.n_blocks - self.n_spin4_blocks
        self.recompute_backward = bool(recompute_backward)

        factory = {"dtype": dtype, "device": device}
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        self.qkv = nn.Linear(self.d_model, q_dim + 2 * kv_dim, bias=qkv_bias, **factory)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False, **factory)

        self.leaves = nn.ModuleDict()
        self.router = OrthogonalTreeRouter()

    @classmethod
    def from_rope_weights(
        cls,
        qkv_weight: torch.Tensor,
        out_weight: torch.Tensor,
        n_heads: int,
        *,
        qkv_bias: Optional[torch.Tensor] = None,
        n_kv_heads: Optional[int] = None,
        causal: bool = True,
        bivector_rank: int = 8,
        rope_base: float = 10000.0,
        n_spin4_heads: Optional[int] = None,
        spin4_block_fraction: float = 1.0,
        recompute_backward: bool = False,
    ) -> "Spin4SubdomainTreeAttention":
        mod = cls(
            d_model=out_weight.shape[0],
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            causal=causal,
            bivector_rank=bivector_rank,
            rope_base=rope_base,
            n_spin4_heads=n_spin4_heads,
            spin4_block_fraction=spin4_block_fraction,
            qkv_bias=(qkv_bias is not None),
            recompute_backward=recompute_backward,
            dtype=qkv_weight.dtype,
            device=qkv_weight.device,
        )
        with torch.no_grad():
            mod.qkv.weight.copy_(qkv_weight)
            if qkv_bias is not None and mod.qkv.bias is not None:
                mod.qkv.bias.copy_(qkv_bias)
            mod.out_proj.weight.copy_(out_weight)
        return mod

    def register_leaf(
        self,
        leaf_path: Union[str, Sequence[str]],
        *,
        dynamics_mode: str = "lqr_obltr",
        map_type: str = "cayley",
        boundary_gate: bool = False,
        boundary_gate_bias: float = 2.0,
        controller_kwargs: Optional[Dict[str, float]] = None,
    ) -> SubdomainLeafController:
        """Add a completely isolated sub-subdomain leaf without touching any existing leaf."""
        key = leaf_key_from_path(leaf_path)
        if key in self.leaves:
            raise ValueError(f"Subdomain leaf already registered: {leaf_path_str(leaf_path)}")
        leaf = SubdomainLeafController(
            leaf_path_str(leaf_path),
            d_model=self.d_model,
            n_spin4_heads=self.n_spin4_heads,
            n_spin4_blocks=self.n_spin4_blocks,
            bivector_rank=self.bivector_rank,
            max_bivector_delta=self.max_bivector_delta,
            dynamics_mode=dynamics_mode,
            map_type=map_type,
            boundary_gate=boundary_gate,
            boundary_gate_bias=boundary_gate_bias,
            controller_kwargs=controller_kwargs,
            dtype=self.qkv.weight.dtype,
            device=self.qkv.weight.device,
        )
        self.leaves[key] = leaf
        return leaf

    def get_leaf(self, leaf_path: Union[str, Sequence[str]]) -> SubdomainLeafController:
        return self.leaves[leaf_key_from_path(leaf_path)]  # type: ignore[return-value]

    def set_trainable_leaf(self, leaf_path: Union[str, Sequence[str]], *, freeze_base: bool = True) -> List[nn.Parameter]:
        """Freeze base attention and all other leaves; unfreeze ONLY the target sub-subdomain leaf."""
        target_key = leaf_key_from_path(leaf_path)
        if target_key not in self.leaves:
            raise KeyError(f"Unknown leaf_path={leaf_path!r}")
        if freeze_base:
            for p in self.qkv.parameters():
                p.requires_grad_(False)
            for p in self.out_proj.parameters():
                p.requires_grad_(False)
        trainable: List[nn.Parameter] = []
        for k, mod in self.leaves.items():
            is_tgt = (k == target_key)
            for p in mod.parameters():
                p.requires_grad_(is_tgt)
                if is_tgt:
                    trainable.append(p)
        return trainable

    def audit_all_leaves(self) -> Dict[str, Dict[str, Union[float, str, bool]]]:
        """Return exact stability & Riccati margin certificates for every isolated leaf in the tree."""
        return {
            leaf.leaf_path: leaf.stability_certificate()  # type: ignore[union-attr]
            for leaf in self.leaves.values()
        }

    def _apply_single_leaf_transport(
        self,
        x_sub: torch.Tensor,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        leaf_path: str,
        *,
        kv_cache: Optional[Spin4KVCache] = None,
        use_cache: bool = False,
        return_curvature: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Apply exact interaction-picture structural Spin(4) transport S_k(t) on top of RoPE(q, k)."""
        B_sub, T, _ = x_sub.shape
        hs = self.n_spin4_heads
        G = self.kv_group_size
        q_hs = hs * G
        rope_dim_split = self.n_rope_blocks * 4
        s4_dim = self.n_spin4_blocks * 4

        if leaf_path == IDENTITY_ROPE_LEAF or leaf_key_from_path(leaf_path) not in self.leaves:
            id_q = None
            if use_cache:
                id_q = torch.zeros((B_sub, hs, self.n_spin4_blocks, 4), dtype=x_sub.dtype, device=x_sub.device)
                id_q[..., 0] = 1.0
            return q_rope, k_rope, x_sub.new_tensor(0.0), id_q, id_q, None

        leaf: SubdomainLeafController = self.leaves[leaf_key_from_path(leaf_path)]  # type: ignore[assignment]
        prev_cstate = kv_cache.ctrl_state if kv_cache is not None else None
        delta_u, next_cstate = leaf(x_sub, prev_ctrl_state=prev_cstate)

        curv = x_sub.new_tensor(0.0)
        if return_curvature:
            curv = 0.5 * torch.mean(delta_u * delta_u)
            if T >= 3:
                accel = delta_u[..., 2:, :] - 2.0 * delta_u[..., 1:-1, :] + delta_u[..., :-2, :]
                curv = curv + 0.25 * torch.mean(accel * accel)

        q_out = q_rope.clone()
        k_out = k_rope.clone()

        q_s_lo = q_rope[:, :q_hs, :, rope_dim_split:]
        k_s_lo = k_rope[:, :hs, :, rope_dim_split:]
        k4 = k_s_lo.reshape(B_sub, hs, T, self.n_spin4_blocks, 4).permute(0, 1, 3, 2, 4)

        S_l_last: Optional[torch.Tensor] = None
        S_r_last: Optional[torch.Tensor] = None
        l_map = leaf.map_type
        if kv_cache is None:
            if G == 1:
                q4 = q_s_lo.reshape(B_sub, hs, T, self.n_spin4_blocks, 4).permute(0, 1, 3, 2, 4)
                if self.recompute_backward and not use_cache:
                    q_rot4, k_rot4 = fused_spin4_transport_qk_recompute(delta_u, q4, k4, map_type=l_map)
                else:
                    q_rot4, k_rot4, S_l, S_r = fused_spin4_transport_qk(delta_u, q4, k4, map_type=l_map)
                    S_l_last, S_r_last = S_l[..., -1, :], S_r[..., -1, :]
                q_out[:, :hs, :, rope_dim_split:] = q_rot4.permute(0, 1, 3, 2, 4).reshape(B_sub, hs, T, s4_dim)
                k_out[:, :hs, :, rope_dim_split:] = k_rot4.permute(0, 1, 3, 2, 4).reshape(B_sub, hs, T, s4_dim)
            else:
                q4_g = q_s_lo.reshape(B_sub, hs, G, T, self.n_spin4_blocks, 4).permute(0, 1, 2, 4, 3, 5)
                if self.recompute_backward and not use_cache:
                    q_rot4_g, k_rot4 = fused_spin4_transport_gqa_recompute(delta_u, q4_g, k4, map_type=l_map)
                else:
                    _, k_rot4, S_l, S_r = fused_spin4_transport_qk(delta_u, k4, k4, map_type=l_map)
                    q_rot4_g = spin4_apply(S_l.unsqueeze(2), S_r.unsqueeze(2), q4_g.to(dtype=S_l.dtype)).to(dtype=q_s_lo.dtype)
                    S_l_last, S_r_last = S_l[..., -1, :], S_r[..., -1, :]
                k_out[:, :hs, :, rope_dim_split:] = k_rot4.permute(0, 1, 3, 2, 4).reshape(B_sub, hs, T, s4_dim)
                q_out[:, :q_hs, :, rope_dim_split:] = q_rot4_g.permute(0, 1, 2, 4, 3, 5).reshape(B_sub, q_hs, T, s4_dim)
        else:
            u_both = torch.stack((delta_u[..., :3], delta_u[..., 3:]), dim=0)
            q_both = exp_unit_quaternion(u_both) if l_map == "exp" else cayley_unit_quaternion(u_both)
            S_loc = quat_parallel_prefix(q_both, dim=-2)
            prev_both = torch.stack((kv_cache.last_U_l, kv_cache.last_U_r), dim=0).to(
                dtype=S_loc.dtype, device=S_loc.device
            )
            S_both = quat_mul(prev_both.unsqueeze(-2), S_loc)
            S_both = S_both / torch.linalg.vector_norm(S_both, dim=-1, keepdim=True).clamp_min(1e-12)
            S_l, S_r = S_both[0], S_both[1]
            S_l_last, S_r_last = S_l[..., -1, :], S_r[..., -1, :]
            k_rot4 = spin4_apply(S_l, S_r, k4.to(dtype=S_l.dtype)).to(dtype=k4.dtype)
            k_out[:, :hs, :, rope_dim_split:] = k_rot4.permute(0, 1, 3, 2, 4).reshape(B_sub, hs, T, s4_dim)
            if G == 1:
                q4 = q_s_lo.reshape(B_sub, hs, T, self.n_spin4_blocks, 4).permute(0, 1, 3, 2, 4)
                q_rot4 = spin4_apply(S_l, S_r, q4.to(dtype=S_l.dtype)).to(dtype=q4.dtype)
                q_out[:, :hs, :, rope_dim_split:] = q_rot4.permute(0, 1, 3, 2, 4).reshape(B_sub, hs, T, s4_dim)
            else:
                q4_g = q_s_lo.reshape(B_sub, hs, G, T, self.n_spin4_blocks, 4).permute(0, 1, 2, 4, 3, 5)
                q_rot4_g = spin4_apply(S_l.unsqueeze(2), S_r.unsqueeze(2), q4_g.to(dtype=S_l.dtype)).to(dtype=q_s_lo.dtype)
                q_out[:, :q_hs, :, rope_dim_split:] = q_rot4_g.permute(0, 1, 2, 4, 3, 5).reshape(B_sub, q_hs, T, s4_dim)

        return q_out, k_out, curv, S_l_last, S_r_last, next_cstate

    def forward(
        self,
        x: torch.Tensor,
        *,
        leaf_path: Optional[Union[str, Sequence[str]]] = None,
        x_route: Optional[torch.Tensor] = None,
        prompt_tokens: Optional[int] = None,
        kv_cache: Optional[Spin4KVCache] = None,
        use_cache: bool = False,
        cache_storage: str = "preallocated",
        max_cache_len: Optional[int] = None,
        page_size: int = 64,
        return_curvature: bool = False,
        return_routing: bool = False,
    ):
        B, T, _ = x.shape
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        qkv_proj = self.qkv(x)
        q = qkv_proj[..., :q_dim].reshape(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k = qkv_proj[..., q_dim : q_dim + kv_dim].reshape(B, T, self.n_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = qkv_proj[..., q_dim + kv_dim :].reshape(B, T, self.n_kv_heads, self.head_dim).permute(0, 2, 1, 3)

        past_len = 0 if kv_cache is None else kv_cache.seq_len
        # Stage 1: Exact analytical RoPE carrier R(t) applied FIRST at [past_len, past_len + T)
        q_rope, k_rope = _apply_rope_block_slice(
            q, k, pair_start=0, pair_end=self.head_dim // 2, full_head_dim=self.head_dim, base=self.rope_base, past_len=past_len
        )

        # Stage 2: Strict causal isolated leaf selection (zero blending across plants!)
        decisions: List[RoutingDecision] = []
        S_l_last = S_r_last = next_cstate = None
        locked_leaf: Optional[str] = None

        if kv_cache is not None and kv_cache.leaf_path is not None:
            locked_leaf = kv_cache.leaf_path
        elif leaf_path is not None:
            locked_leaf = IDENTITY_ROPE_LEAF if leaf_path == IDENTITY_ROPE_LEAF else leaf_path_str(leaf_path)

        if locked_leaf is not None:
            q_rot, k_rot, curv, S_l_last, S_r_last, next_cstate = self._apply_single_leaf_transport(
                x, q_rope, k_rope, locked_leaf, kv_cache=kv_cache, use_cache=use_cache, return_curvature=return_curvature
            )
            decisions = [RoutingDecision(leaf_path=locked_leaf, used_identity_fallback=(locked_leaf == IDENTITY_ROPE_LEAF)) for _ in range(B)]
        else:
            # Causal guard: prevent future-token leakage unless explicit prompt prefix or prefill is given
            eff_pt = self.router.prompt_tokens if prompt_tokens is None else prompt_tokens
            if self.causal and x_route is None and eff_pt is None and not use_cache:
                raise ValueError(
                    "Causal zero-oracle routing requires explicit prompt_tokens, x_route, leaf_path, "
                    "or use_cache=True (prefill) to guarantee zero future-token leakage."
                )
            route_src = x if x_route is None else x_route
            decisions = self.router.route_batch(route_src, prompt_tokens=eff_pt)
            groups: Dict[str, List[int]] = {}
            for b_idx, dec in enumerate(decisions):
                groups.setdefault(dec.leaf_path, []).append(b_idx)
            if len(groups) == 1:
                only_leaf = next(iter(groups.keys()))
                locked_leaf = only_leaf
                q_rot, k_rot, curv, S_l_last, S_r_last, next_cstate = self._apply_single_leaf_transport(
                    x, q_rope, k_rope, only_leaf, kv_cache=kv_cache, use_cache=use_cache, return_curvature=return_curvature
                )
            else:
                if use_cache:
                    raise ValueError("Spin4KVCache requires homogeneous leaf selection across batch elements (B=1 or same leaf).")
                q_rot = q_rope.clone()
                k_rot = k_rope.clone()
                curv = x.new_tensor(0.0)
                for l_path, idxs in groups.items():
                    idx_t = torch.tensor(idxs, dtype=torch.long, device=x.device)
                    q_g, k_g, c_g, _, _, _ = self._apply_single_leaf_transport(
                        x.index_select(0, idx_t),
                        q_rope.index_select(0, idx_t),
                        k_rope.index_select(0, idx_t),
                        l_path,
                        return_curvature=return_curvature,
                    )
                    q_rot[idx_t] = q_g
                    k_rot[idx_t] = k_g
                    curv = curv + c_g * (float(len(idxs)) / float(B))

        next_cache: Optional[Spin4KVCache] = None
        if kv_cache is None:
            attn_out = _sdpa_with_gqa(q_rot, k_rot, v, is_causal=self.causal)
            if use_cache:
                next_cache = Spin4KVCache(
                    last_U_l=S_l_last,
                    last_U_r=S_r_last,
                    ctrl_state=next_cstate,
                    leaf_path=locked_leaf,
                    storage=cache_storage,
                    k_rot=k_rot,
                    v=v,
                    max_cache_len=max_cache_len,
                    page_size=page_size,
                )
        else:
            kv_cache.append(k_rot, v, S_l_last, S_r_last, ctrl_state=next_cstate)
            next_cache = kv_cache
            if kv_cache.storage == "paged":
                attn_out = _paged_sdpa(
                    q_rot, kv_cache._k_pages, kv_cache._v_pages, kv_cache.seq_len, kv_cache.page_size,
                    past_len=past_len, causal=self.causal,
                )
            else:
                if T == 1 or not self.causal:
                    attn_out = _sdpa_with_gqa(q_rot, kv_cache.k_rot, kv_cache.v, is_causal=False)
                else:
                    total_len = kv_cache.seq_len
                    q_pos = torch.arange(past_len, total_len, device=x.device)[:, None]
                    k_pos = torch.arange(total_len, device=x.device)[None, :]
                    attn_out = _sdpa_with_gqa(
                        q_rot, kv_cache.k_rot, kv_cache.v, attn_mask=(k_pos <= q_pos), is_causal=False
                    )

        y = self.out_proj(attn_out.permute(0, 2, 1, 3).reshape(B, T, self.d_model))

        if not use_cache and not return_curvature and not return_routing:
            return y
        extras: List[object] = []
        if use_cache:
            extras.append(next_cache)
        if return_curvature:
            extras.append(curv)
        if return_routing:
            extras.append(decisions)
        return (y, *extras)
