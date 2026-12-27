# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Path A: Standalone Zero-Retraining Inference Wrappers (Pure NumPy, zero Path B / PyTorch imports)."""

__version__ = "0.8.0"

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
    "NEGATION_TOKENS",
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
