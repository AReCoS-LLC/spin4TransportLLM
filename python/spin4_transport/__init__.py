# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Spin(4) Transport LLM: Non-Commutative Clifford Spin(4) / SO(4) Frame-Transport Attention
plus Control-Theory Orthogonal Subspace Filtering & Cl(N,0) Deterministic Reorganizer.
"""

__version__ = "0.6.0"

from .spin4 import (
    cayley_unit_quaternion,
    exact_rope_spin4_bias,
    quat_conj,
    quat_mul,
    quat_parallel_prefix,
    spin4_apply,
    spin4_compose,
    spin4_to_so4_matrix,
)
from .attention import (
    Spin4FrameTransportAttention,
    Spin4KVCache,
    Spin4TransformerBlock,
    alibi_slopes,
    apply_rope_so2,
    build_alibi_bias,
)
from .triton_kernel import (
    HAS_TRITON,
    Spin4TransportFunction,
    fused_spin4_transport_qk,
    get_last_dispatch_backend,
    resolve_spin4_backend,
)
from .reorganizer import (
    NEGATION_TOKENS,
    CliffordSentenceReorganizer,
    ReorgCandidate,
    ReorgResult,
)
from .subspace_filter import (
    DecouplingAudit,
    OrthogonalSubspaceFilter,
    TahaGaussLeastCurvatureFilter,
    TopicGateCalibration,
    gram_schmidt_perp,
    orthonormal_basis,
    shannon_entropy_and_eff_vocab,
)

__all__ = [
    "__version__",
    "HAS_TRITON",
    "NEGATION_TOKENS",
    "Spin4TransportFunction",
    "get_last_dispatch_backend",
    "resolve_spin4_backend",
    "alibi_slopes",
    "build_alibi_bias",
    "cayley_unit_quaternion",
    "exact_rope_spin4_bias",
    "fused_spin4_transport_qk",
    "quat_conj",
    "quat_mul",
    "quat_parallel_prefix",
    "spin4_apply",
    "spin4_compose",
    "spin4_to_so4_matrix",
    "Spin4FrameTransportAttention",
    "Spin4KVCache",
    "Spin4TransformerBlock",
    "apply_rope_so2",
    "CliffordSentenceReorganizer",
    "ReorgCandidate",
    "ReorgResult",
    "DecouplingAudit",
    "OrthogonalSubspaceFilter",
    "TahaGaussLeastCurvatureFilter",
    "TopicGateCalibration",
    "gram_schmidt_perp",
    "orthonormal_basis",
    "shannon_entropy_and_eff_vocab",
]
