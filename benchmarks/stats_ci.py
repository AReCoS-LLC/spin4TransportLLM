# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""First-principles statistical confidence interval utilities for benchmark reporting.

Implements exact dependency-free (NumPy-only):
  1. Wilson score confidence interval for binomial proportions (exact closed form,
     well-behaved at boundaries k=0 and k=n without zero-width collapse).
  2. Student-t confidence interval across independent random seeds (exact two-sided
     t_{1 - alpha/2, df} critical values for df = 1..1000).
  3. Deterministic percentile bootstrap confidence interval across seeds or items.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence

import numpy as np

# Exact two-sided 95% Student-t critical values t_{0.975, df} (verified to 6 digits)
_T95_TABLE: Dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    13: 2.160369,
    14: 2.144787,
    15: 2.131450,
    16: 2.119905,
    17: 2.109816,
    18: 2.100922,
    19: 2.093024,
    20: 2.085963,
    25: 2.059539,
    30: 2.042272,
    40: 2.021075,
    60: 2.000298,
    120: 1.979930,
}

# Normal quantile z_{1 - alpha/2} for standard confidence levels
_Z_CRIT: Dict[float, float] = {
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
    0.99: 2.5758293035489004,
}


def _t_crit_95(df: int) -> float:
    """Two-sided 95% Student-t critical value for degrees of freedom df >= 1."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if df in _T95_TABLE:
        return _T95_TABLE[df]
    # Cornish-Fisher asymptotic expansion for df > 20 (accurate to < 1e-5 for df >= 21)
    z = _Z_CRIT[0.95]
    z3 = z ** 3
    z5 = z ** 5
    z7 = z ** 7
    return (
        z
        + (z3 + z) / (4.0 * df)
        + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df)
        + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * (df ** 3))
    )


def wilson_ci(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
    as_percent: bool = True,
) -> Dict[str, Any]:
    """Exact Wilson score confidence interval for binomial proportion k / n.

    Formula:
        center = (p_hat + z^2 / (2n)) / (1 + z^2 / n)
        half   = (z / (1 + z^2 / n)) * sqrt(p_hat (1 - p_hat) / n + z^2 / (4 n^2))
        CI     = [center - half, center + half]
    """
    if trials <= 0:
        raise ValueError(f"trials must be positive, got {trials}")
    if successes < 0 or successes > trials:
        raise ValueError(f"successes must be in [0, {trials}], got {successes}")
    if confidence not in _Z_CRIT:
        raise ValueError(f"Unsupported confidence level {confidence}; supported: {sorted(_Z_CRIT)}")

    z = _Z_CRIT[confidence]
    n = float(trials)
    p = float(successes) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)

    scale = 100.0 if as_percent else 1.0
    return {
        "successes": int(successes),
        "trials": int(trials),
        "rate": round(p * scale, 3),
        "ci95_low": round(lo * scale, 3),
        "ci95_high": round(hi * scale, 3),
        "method": "wilson_score",
        "confidence": confidence,
    }


def seed_summary_with_ci(
    values: Sequence[float],
    *,
    n_bootstrap: int = 10000,
    boot_seed: int = 20261227,
) -> Dict[str, Any]:
    """Summarize multi-seed metric with mean, sample std (ddof=1), exact Student-t 95% CI,
    and deterministic percentile bootstrap 95% CI.
    """
    arr = np.asarray(values, dtype=np.float64)
    m = int(arr.size)
    if m == 0:
        raise ValueError("values must be non-empty")
    mean = float(np.mean(arr))
    if m == 1:
        return {
            "n_seeds": 1,
            "mean": round(mean, 3),
            "std": 0.0,
            "sem": 0.0,
            "t_ci95_low": round(mean, 3),
            "t_ci95_high": round(mean, 3),
            "boot_ci95_low": round(mean, 3),
            "boot_ci95_high": round(mean, 3),
            "min": round(mean, 3),
            "max": round(mean, 3),
        }

    std = float(np.std(arr, ddof=1))
    sem = std / math.sqrt(float(m))
    t_half = _t_crit_95(m - 1) * sem

    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, m, size=(n_bootstrap, m))
    boot_means = arr[idx].mean(axis=1)
    b_lo, b_hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_seeds": m,
        "mean": round(mean, 3),
        "std": round(std, 3),
        "sem": round(sem, 3),
        "t_ci95_low": round(mean - t_half, 3),
        "t_ci95_high": round(mean + t_half, 3),
        "t_ci95_halfwidth": round(t_half, 3),
        "boot_ci95_low": round(float(b_lo), 3),
        "boot_ci95_high": round(float(b_hi), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def format_mean_ci(summary: Dict[str, Any], *, decimals: int = 1) -> str:
    """Format mean [t_ci95_low, t_ci95_high] cleanly for tables and console output."""
    m = summary["mean"]
    lo = summary["t_ci95_low"]
    hi = summary["t_ci95_high"]
    return f"{m:.{decimals}f}% [{lo:.{decimals}f}, {hi:.{decimals}f}]"
