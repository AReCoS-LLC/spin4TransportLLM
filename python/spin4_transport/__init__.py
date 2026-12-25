# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Spin(4) Transport LLM: Non-Commutative Clifford Spin(4) / SO(4) Frame-Transport Attention
plus Control-Theory Orthogonal Subspace Filtering & Cl(N,0) Deterministic Reorganizer.
"""

__version__ = "0.3.2"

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
    Spin4TransformerBlock,
    apply_rope_so2,
)
from .triton_kernel import HAS_TRITON, Spin4TransportFunction, fused_spin4_transport_qk
from .reorganizer import (
    CliffordSentenceReorganizer,
    ReorgCandidate,
    ReorgResult,
)
from .subspace_filter import (
    DecouplingAudit,
    OrthogonalSubspaceFilter,
    TahaGaussLeastCurvatureFilter,
    gram_schmidt_perp,
    orthonormal_basis,
    shannon_entropy_and_eff_vocab,
)

__all__ = [
    "__version__",
    "HAS_TRITON",
    "Spin4TransportFunction",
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
    "Spin4TransformerBlock",
    "apply_rope_so2",
    "CliffordSentenceReorganizer",
    "ReorgCandidate",
    "ReorgResult",
    "DecouplingAudit",
    "OrthogonalSubspaceFilter",
    "TahaGaussLeastCurvatureFilter",
    "gram_schmidt_perp",
    "orthonormal_basis",
    "shannon_entropy_and_eff_vocab",
]
