# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Backwards-compatible re-export shim for Path A (spin4_wrappers.reorganizer)."""
from spin4_wrappers.reorganizer import *  # noqa: F401, F403
from spin4_wrappers.reorganizer import (
    NEGATION_TOKENS,
    CliffordSentenceReorganizer,
    ReorgCandidate,
    ReorgResult,
)
