# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Standard Repository Physics Gate powered by Orthog-PhysGuard (gracefully skipped if not installed)."""

from __future__ import annotations

import unittest
from pathlib import Path

try:
    from orthog_physguard.testing import OrthogPhysGuardTestCase

    HAS_PHYSGUARD = True
except ImportError:
    HAS_PHYSGUARD = False


if HAS_PHYSGUARD:

    class TestSpin4RepoPhysGuardGate(OrthogPhysGuardTestCase):
        REPO_ROOT = Path(__file__).resolve().parent.parent
        TARGET_PATHS = ("python", "benchmarks")
        ALLOW_ZERO_ANNOTATIONS = True

else:

    class TestSpin4RepoPhysGuardGate(unittest.TestCase):
        @unittest.skip("orthog_physguard package not installed in this environment")
        def test_physguard_gate_skipped(self) -> None:
            pass


if __name__ == "__main__":
    unittest.main()
