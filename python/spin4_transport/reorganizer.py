# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Backwards-compatible re-export shim for Path A (spin4_wrappers.reorganizer)."""
from spin4_wrappers.reorganizer import *  # noqa: F401, F403
from spin4_wrappers.reorganizer import (
    NEGATION_TOKENS,
    CliffordSentenceReorganizer,
    ReorgCandidate,
    ReorgResult,
)
