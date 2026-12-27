# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Backwards-compatible re-export shim for Path A (spin4_wrappers.subspace_filter)."""
from spin4_wrappers.subspace_filter import *  # noqa: F401, F403
from spin4_wrappers.subspace_filter import (
    DecouplingAudit,
    OrthogonalSubspaceFilter,
    TahaGaussLeastCurvatureFilter,
    TopicGateCalibration,
    _calibrate_topic_gate_loo,
    _normalize_profile,
    _rank_norm_log_f_ratio,
    _sigmoid,
    _softmax,
    gram_schmidt_perp,
    orthonormal_basis,
    shannon_entropy_and_eff_vocab,
)
