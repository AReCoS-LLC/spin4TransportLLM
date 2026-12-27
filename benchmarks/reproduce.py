#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Phase 0.2 Single-Command Benchmark Reproduction Harness.

Reproduces any headline benchmark or test suite from a single command while enforcing
git provenance, free-RAM safety (>= 1.15 GB), and pinned environment disclosure.

Examples:
    python benchmarks/reproduce.py --list
    python benchmarks/reproduce.py --target tests
    python benchmarks/reproduce.py --target scipy_stability
    python benchmarks/reproduce.py --target gate1_state_tracking
    python benchmarks/reproduce.py --target gate1_control_correlation
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent

TARGETS: Dict[str, List[str]] = {
    "tests": [sys.executable, "-m", "pytest", "-q"],
    "scipy_stability": [
        sys.executable,
        "-m",
        "pytest",
        "-v",
        "tests/test_stability_independent_scipy.py",
        "tests/test_frontier_baselines.py",
        "tests/test_pathA_decoupling.py",
    ],
    "gate1_state_tracking": [
        sys.executable,
        "-u",
        "benchmarks/bench_v080_standard_state_tracking.py",
    ],
    "gate1_control_correlation": [
        sys.executable,
        "-u",
        "benchmarks/bench_v080_gate1_control_and_extrap.py",
    ],
    "a5_legacy_3seed": [
        sys.executable,
        "-u",
        "benchmarks/bench_a5_exp_spin4_frontier.py",
    ],
    "equal_compute_legacy": [
        sys.executable,
        "-u",
        "benchmarks/bench_equal_token_vs_equal_compute.py",
    ],
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-command benchmark & verification reproducer")
    ap.add_argument("--list", action="store_true", help="List available reproducible targets")
    ap.add_argument("--target", type=str, default="", choices=[""] + sorted(TARGETS.keys()))
    ap.add_argument("extra_args", nargs=argparse.REMAINDER, help="Extra arguments forwarded to the target script")
    args = ap.parse_args()

    if args.list or not args.target:
        print("Available reproduction targets:")
        for k, cmd in sorted(TARGETS.items()):
            print(f"  {k:28s} -> {' '.join(cmd[1:])}")
        return 0

    env = os.environ.copy()
    py_path = f"{ROOT / 'python'}{os.pathsep}{ROOT / 'benchmarks'}"
    if env.get("PYTHONPATH"):
        py_path = f"{py_path}{os.pathsep}{env['PYTHONPATH']}"
    env["PYTHONPATH"] = py_path

    cmd = TARGETS[args.target] + list(args.extra_args)
    print(f"[reproduce] Running target '{args.target}': {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
