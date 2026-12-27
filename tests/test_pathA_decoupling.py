# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Phase 0.6 Verification: Path A (`spin4_wrappers`) is strictly decoupled from Path B
(`spin4_transport`) and PyTorch (`torch`), while preserving backwards-compatible re-exports.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_pathA_imports_without_torch_or_pathB() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python")
    code = (
        "import sys, spin4_wrappers as w; "
        "assert 'torch' not in sys.modules, 'Path A must not import torch'; "
        "assert 'spin4_transport' not in sys.modules, 'Path A must not import Path B'; "
        "assert hasattr(w, 'OrthogonalSubspaceFilter'); "
        "assert hasattr(w, 'CliffordSentenceReorganizer'); "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"


def test_backwards_compatible_reexports() -> None:
    sys.path.insert(0, str(ROOT / "python"))
    import spin4_wrappers
    from spin4_transport import subspace_filter, reorganizer

    assert subspace_filter.OrthogonalSubspaceFilter is spin4_wrappers.OrthogonalSubspaceFilter
    assert reorganizer.CliffordSentenceReorganizer is spin4_wrappers.CliffordSentenceReorganizer
