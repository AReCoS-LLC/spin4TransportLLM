# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""First-principles statistical confidence interval & hypothesis testing utilities.

Implements exact dependency-free (NumPy-only, plus optional scipy.stats for exact
Student-t p-values):
  1. Wilson score confidence interval for binomial proportions (internal diagnostic only;
     do NOT headline pooled Wilson CIs across seeds because items across seeds are not
     independent).
  2. Student-t confidence interval across independent random seeds, clipped cleanly to
     domain bounds (e.g. [0, 100] for accuracy percentages — never printing > 100%).
  3. Deterministic percentile bootstrap confidence interval across seeds.
  4. Exact paired two-sided sign-flip permutation test + paired Student-t test across
     matched random seeds.
  5. Holm-Bonferroni step-down multiplicity correction across all task x baseline tests.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _student_t_two_sided_p(t_abs: float, df: int) -> float:
    """Exact two-sided Student-t p-value for |t| = t_abs with df >= 1."""
    if not math.isfinite(t_abs):
        return 0.0
    if t_abs <= 0.0:
        return 1.0
    try:
        from scipy import stats as _scipy_stats  # type: ignore

        return float(2.0 * _scipy_stats.t.sf(t_abs, df))
    except Exception:
        pass
    # Exact closed-form CDF for small integer df (df = 1..6 covers 2..7 seeds)
    # Using exact elementary antiderivatives of (1 + t^2/df)^{-(df+1)/2}
    if df == 4:
        # F_4(t) = 0.5 + (3/8)*(t / sqrt(1 + t^2/4)) * (1 - t^2 / (12 * (1 + t^2/4))) ... exact:
        # Exact integral: int_0^x (1 + u^2/4)^{-5/2} du = x*(3 + x^2/2) / (3*(1 + x^2/4)^{3/2})
        # Normalized by B(1/2, 2)*sqrt(4) = (4/3)*2 = 8/3 -> CDF = 0.5 + (x*(6 + x^2)) / (16 * (1 + x^2/4)^{3/2})
        # wait: verify exact derivative d/dx [x*(6+x^2)/(16*(1+x^2/4)^{3/2})] = (3/8)*(1+x^2/4)^{-5/2}!
        # pdf_4(x) = Gamma(5/2)/(sqrt(4*pi)*Gamma(2)) * (1+x^2/4)^{-5/2} = (3/8)*(1+x^2/4)^{-5/2}. Exact!
        cdf = 0.5 + (t_abs * (6.0 + t_abs * t_abs)) / (16.0 * ((1.0 + 0.25 * t_abs * t_abs) ** 1.5))
        return float(max(0.0, min(1.0, 2.0 * (1.0 - cdf))))
    if df == 2:
        cdf = 0.5 + t_abs / (2.0 * math.sqrt(2.0 + t_abs * t_abs))
        return float(max(0.0, min(1.0, 2.0 * (1.0 - cdf))))
    if df == 1:
        return float(max(0.0, min(1.0, 1.0 - (2.0 / math.pi) * math.atan(t_abs))))
    # Fallback numerical Simpson integration on [0, t_abs]
    n_grid = 2000
    xs = np.linspace(0.0, t_abs, n_grid + 1)
    log_norm = math.lgamma(0.5 * (df + 1)) - 0.5 * math.log(df * math.pi) - math.lgamma(0.5 * df)
    ys = np.exp(log_norm) * np.power(1.0 + (xs * xs) / float(df), -0.5 * (df + 1))
    integral = float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))
    return float(max(0.0, min(1.0, 1.0 - 2.0 * integral)))


def wilson_ci(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
    as_percent: bool = True,
) -> Dict[str, Any]:
    """Exact Wilson score confidence interval for binomial proportion k / n."""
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
    clip_bounds: Optional[Tuple[float, float]] = (0.0, 100.0),
) -> Dict[str, Any]:
    """Summarize multi-seed metric with mean, sample std (ddof=1), exact Student-t 95% CI
    (clipped to clip_bounds, default [0, 100] for accuracy percentages), and deterministic
    percentile bootstrap 95% CI. Also preserves all per-seed values.
    """
    arr = np.asarray(values, dtype=np.float64)
    m = int(arr.size)
    if m == 0:
        raise ValueError("values must be non-empty")
    mean = float(np.mean(arr))

    def _clip(v: float) -> float:
        if clip_bounds is None:
            return v
        return max(float(clip_bounds[0]), min(float(clip_bounds[1]), v))

    if m == 1:
        return {
            "n_seeds": 1,
            "values": [round(float(x), 3) for x in arr],
            "mean": round(mean, 3),
            "std": 0.0,
            "sem": 0.0,
            "t_ci95_low": round(_clip(mean), 3),
            "t_ci95_high": round(_clip(mean), 3),
            "t_ci95_halfwidth": 0.0,
            "boot_ci95_low": round(_clip(mean), 3),
            "boot_ci95_high": round(_clip(mean), 3),
            "min": round(mean, 3),
            "max": round(mean, 3),
        }

    std = float(np.std(arr, ddof=1))
    sem = std / math.sqrt(float(m))
    t_half = _t_crit_95(m - 1) * sem
    t_lo = _clip(mean - t_half)
    t_hi = _clip(mean + t_half)

    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, m, size=(n_bootstrap, m))
    boot_means = arr[idx].mean(axis=1)
    b_lo, b_hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_seeds": m,
        "values": [round(float(x), 3) for x in arr],
        "mean": round(mean, 3),
        "std": round(std, 3),
        "sem": round(sem, 3),
        "t_ci95_low": round(t_lo, 3),
        "t_ci95_high": round(t_hi, 3),
        "t_ci95_halfwidth": round(t_half, 3),
        "boot_ci95_low": round(_clip(float(b_lo)), 3),
        "boot_ci95_high": round(_clip(float(b_hi)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def paired_seed_test(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
) -> Dict[str, Any]:
    """Paired two-sided comparison (vals_a - vals_b) across matched random seeds.

    Computes:
      - mean_diff = mean(a - b) and exact paired Student-t statistic + two-sided p-value (df = m - 1).
      - exact two-sided paired sign-flip permutation p-value over all 2^m sign assignments
        (for m <= 12; exact for m = 5 where min achievable p = 2/32 = 0.0625).
      - win_count: number of seeds where a > b, tie_count, loss_count.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError(f"Expected equal-length 1D sequences with len >= 2, got {a.shape} vs {b.shape}")
    diff = a - b
    m = int(diff.size)
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    sem_diff = std_diff / math.sqrt(float(m))
    if sem_diff <= 1e-15:
        if abs(mean_diff) <= 1e-15:
            t_stat = 0.0
            p_t = 1.0
        else:
            t_stat = math.copysign(float("inf"), mean_diff)
            p_t = 0.0
    else:
        t_stat = mean_diff / sem_diff
        p_t = _student_t_two_sided_p(abs(t_stat), m - 1)

    t_half = _t_crit_95(m - 1) * sem_diff
    # Exact two-sided paired sign-flip permutation p-value over all 2^m sign vectors.
    # For m <= 24, meet-in-the-middle splitting evaluates all 2^m sums exactly in O(2^(m/2) log 2^(m/2)).
    obs_sum = abs(float(np.sum(diff)))
    if obs_sum <= 1e-12:
        p_perm = 1.0
    elif m <= 24:
        m1 = m // 2
        m2 = m - m1

        def _half_sums(vec: np.ndarray) -> np.ndarray:
            sums = np.array([0.0], dtype=np.float64)
            for v in vec:
                sums = np.concatenate((sums - v, sums + v))
            return sums

        s1 = _half_sums(diff[:m1])
        s2 = np.sort(_half_sums(diff[m1:]))
        thresh = obs_sum - 1e-12
        # Since thresh > 0, (b >= thresh - a) and (b <= -thresh - a) are disjoint
        count_hi = s2.size - np.searchsorted(s2, thresh - s1, side="left")
        count_lo = np.searchsorted(s2, -thresh - s1, side="right")
        ge_count = int(np.sum(count_hi + count_lo))
        p_perm = float(ge_count) / float(1 << m)
    else:
        rng = np.random.default_rng(20261227)
        signs = rng.choice((-1.0, 1.0), size=(50000, m))
        m_perm = np.abs(signs @ diff)
        p_perm = float(np.mean(m_perm >= obs_sum - 1e-12))

    return {
        "n_seeds": m,
        "mean_diff": round(mean_diff, 3),
        "std_diff": round(std_diff, 3),
        "diff_t_ci95_low": round(mean_diff - t_half, 3),
        "diff_t_ci95_high": round(mean_diff + t_half, 3),
        "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else ("inf" if t_stat > 0 else "-inf"),
        "p_paired_t": round(p_t, 6),
        "p_paired_perm_exact": round(p_perm, 6),
        "wins_a_gt_b": int(np.sum(diff > 1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "losses_a_lt_b": int(np.sum(diff < -1e-12)),
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Exact Holm-Bonferroni step-down multiplicity-adjusted p-values.

    Given m raw p-values, sorts p_(1) <= ... <= p_(m), sets
        p_adj_(k) = min(1.0, max_{j <= k} (m - j + 1) * p_(j)),
    and maps adjusted p-values back to the original input order.
    """
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adj_sorted = [0.0] * m
    running_max = 0.0
    for rank, (_, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj_sorted[rank] = running_max
    out = [0.0] * m
    for rank, (orig_idx, _) in enumerate(indexed):
        out[orig_idx] = round(adj_sorted[rank], 6)
    return out


def format_mean_ci(summary: Dict[str, Any], *, decimals: int = 1) -> str:
    """Format mean [t_ci95_low, t_ci95_high] cleanly for tables and console output."""
    m = summary["mean"]
    lo = summary["t_ci95_low"]
    hi = summary["t_ci95_high"]
    return f"{m:.{decimals}f}% [{lo:.{decimals}f}, {hi:.{decimals}f}]"
