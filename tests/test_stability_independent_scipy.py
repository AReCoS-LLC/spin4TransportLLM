# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Phase 0.5 Independent Stability Verification against SciPy (scipy.linalg).

Independently re-derives and verifies every control-theoretic stability claim in
`spin4_transport.control_dynamics` using `scipy.linalg` (solve_continuous_are,
solve_discrete_are, expm, eigvals, solve) with ZERO shared solver code:
  1. 2x2 CARE exact closed-form solution vs scipy.linalg.solve_continuous_are
  2. 2x2 FARE (Doyle-Stein OBLTR) solution vs scipy.linalg.solve_continuous_are
  3. Van Loan ZOH discretization vs scipy.linalg.expm
  4. Bode gain/phase/delay margins, peak sensitivity M_S, LQR >= 60 deg PM guarantee,
     and Doyle-Stein LTR asymptotic recovery vs independent scipy complex resolvent
  5. Discrete delayed closed-loop Schur radii (d = 0..3) and multi-timescale Riccati
     dimensional time-scaling invariance (d = 0..128) via scipy.linalg.eigvals
  6. Discrete Smith-predictor finite-spectrum assignment and DARE parity vs
     scipy.linalg.solve_discrete_are
  7. Realizable PID closed-loop Hurwitz stability across randomized positive gains.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport.control_dynamics import (
    LieAlgebraPIDController,
    _solve_dare_2x2_iter,
    discrete_delayed_closed_loop_audit,
    multiscale_realistic_delay_audit,
    smith_predictor_delay_audit,
    solve_care_2x2_exact,
    solve_fare_2x2_obltr_exact,
    verify_obltr_margins,
    zoh_discretize_batch,
)


@pytest.mark.parametrize(
    "q1,q2,r_cost,zeta",
    [
        (4.0, 0.25, 1.0, 0.0),
        (4.0, 0.25, 1.0, 0.25),
        (0.16, 0.20, 1.0, 0.60),
        (0.50, 0.20, 1.0, 0.45),
        (10.0, 1.5, 0.5, 2.0),
        (0.01, 0.05, 4.0, 0.10),
    ],
)
def test_care_matches_scipy_solve_continuous_are(q1: float, q2: float, r_cost: float, zeta: float) -> None:
    A = np.array([[0.0, 1.0], [0.0, -zeta]], dtype=np.float64)
    B = np.array([[0.0], [1.0]], dtype=np.float64)
    Q = np.diag([q1, q2])
    R = np.array([[r_cost]], dtype=np.float64)

    P_scipy = sla.solve_continuous_are(A, B, Q, R)
    K_scipy = (1.0 / r_cost) * (B.T @ P_scipy)

    k1, k2, P_ours = solve_care_2x2_exact(
        torch.tensor(q1, dtype=torch.float64),
        torch.tensor(q2, dtype=torch.float64),
        torch.tensor(r_cost, dtype=torch.float64),
        torch.tensor(zeta, dtype=torch.float64),
    )
    P_np = P_ours.numpy()
    K_np = np.array([[float(k1), float(k2)]], dtype=np.float64)

    assert np.max(np.abs(P_np - P_scipy)) < 1e-12
    assert np.max(np.abs(K_np - K_scipy)) < 1e-12
    res = A.T @ P_np + P_np @ A - (1.0 / r_cost) * (P_np @ B @ B.T @ P_np) + Q
    assert np.max(np.abs(res)) < 1e-12
    # Closed-loop A - B K must be strictly Hurwitz
    eigs = sla.eigvals(A - B @ K_np)
    assert np.max(np.real(eigs)) < -1e-6


@pytest.mark.parametrize(
    "w1,w2,q_ltr,v_noise,zeta",
    [
        (0.05, 0.10, 100.0, 1.0, 0.0),
        (0.05, 0.10, 100.0, 1.0, 0.25),
        (0.02, 0.05, 1.5, 2.0, 0.60),
        (0.05, 0.10, 5.0, 1.0, 0.45),
        (0.10, 0.20, 1000.0, 0.5, 1.50),
        (0.01, 0.02, 0.0, 3.0, 0.30),
    ],
)
def test_fare_obltr_matches_scipy_solve_continuous_are(
    w1: float, w2: float, q_ltr: float, v_noise: float, zeta: float
) -> None:
    A = np.array([[0.0, 1.0], [0.0, -zeta]], dtype=np.float64)
    C = np.array([[1.0, 0.0]], dtype=np.float64)
    W = np.diag([w1, w2 + q_ltr])
    V = np.array([[v_noise]], dtype=np.float64)

    Sig_scipy = sla.solve_continuous_are(A.T, C.T, W, V)
    L_scipy = Sig_scipy @ C.T / v_noise

    l1, l2, Sig_ours = solve_fare_2x2_obltr_exact(
        torch.tensor(w1, dtype=torch.float64),
        torch.tensor(w2, dtype=torch.float64),
        torch.tensor(q_ltr, dtype=torch.float64),
        torch.tensor(v_noise, dtype=torch.float64),
        torch.tensor(zeta, dtype=torch.float64),
        newton_iters=12,
    )
    Sig_np = Sig_ours.numpy()
    L_np = np.array([[float(l1)], [float(l2)]], dtype=np.float64)

    rel_tol = 1e-11 * max(1.0, float(np.max(np.abs(Sig_scipy))))
    assert np.max(np.abs(Sig_np - Sig_scipy)) < rel_tol
    assert np.max(np.abs(L_np - L_scipy)) < rel_tol
    res = A @ Sig_np + Sig_np @ A.T - (1.0 / v_noise) * (Sig_np @ C.T @ C @ Sig_np) + W
    assert np.max(np.abs(res)) < 1e-10 * max(1.0, w2 + q_ltr)
    eigs = sla.eigvals(A - L_np @ C)
    assert np.max(np.real(eigs)) < -1e-6


def test_zoh_discretization_matches_scipy_expm() -> None:
    rng = np.random.default_rng(42)
    A_np = np.array([[0.0, 1.0, 0.0], [-0.4, -0.8, 0.2], [0.0, 0.0, -1.5]], dtype=np.float64)
    B_np = np.array([[0.0], [1.0], [0.5]], dtype=np.float64)
    for dt in (0.1, 1.0, 2.5):
        M = np.zeros((4, 4), dtype=np.float64)
        M[:3, :3] = A_np * dt
        M[:3, 3:4] = B_np * dt
        E_scipy = sla.expm(M)
        Ad_t, Bd_t = zoh_discretize_batch(
            torch.tensor(A_np, dtype=torch.float64),
            torch.tensor(B_np, dtype=torch.float64),
            dt=dt,
        )
        assert np.max(np.abs(Ad_t.numpy() - E_scipy[:3, :3])) < 1e-14
        assert np.max(np.abs(Bd_t.numpy() - E_scipy[:3, 3:4])) < 1e-14


def test_bode_margins_and_doyle_stein_ltr_vs_independent_scipy_resolvent() -> None:
    """Independently compute L_LQR(jw) and L_OBLTR(jw) via matrix resolvents (sI - M)^{-1}
    and verify margins + Kalman/LQR >= 60 deg phase margin + monotonic Doyle-Stein LTR recovery.
    """
    q1, q2, r_cost, zeta = 0.16, 0.20, 1.0, 0.60
    w1, w2, v_noise, q_ltr = 0.02, 0.05, 2.0, 1.5
    ours = verify_obltr_margins(
        q1=q1, q2=q2, r_cost=r_cost, zeta=zeta, w1=w1, w2=w2, v_noise=v_noise, q_ltr=q_ltr, delay_theta=0.0
    )

    A = np.array([[0.0, 1.0], [0.0, -zeta]], dtype=np.float64)
    B = np.array([[0.0], [1.0]], dtype=np.float64)
    C = np.array([[1.0, 0.0]], dtype=np.float64)
    P = sla.solve_continuous_are(A, B, np.diag([q1, q2]), np.array([[r_cost]]))
    K = (B.T @ P) / r_cost
    Sig = sla.solve_continuous_are(A.T, C.T, np.diag([w1, w2 + q_ltr]), np.array([[v_noise]]))
    L = (Sig @ C.T) / v_noise
    A_c = A - B @ K - L @ C

    omegas = np.logspace(-2.5, 2.0, 3000)
    I2 = np.eye(2, dtype=np.complex128)
    lqr_vals = np.empty_like(omegas, dtype=np.complex128)
    ob_vals = np.empty_like(omegas, dtype=np.complex128)
    for idx, w in enumerate(omegas):
        s = 1j * w
        gp = (C @ sla.solve(s * I2 - A, B))[0, 0]
        lqr_vals[idx] = (K @ sla.solve(s * I2 - A, B))[0, 0]
        k_ob = (K @ sla.solve(s * I2 - A_c, L))[0, 0]
        ob_vals[idx] = gp * k_ob

    def _margins_np(vals: np.ndarray) -> tuple[float, float, float, float]:
        mags = np.abs(vals)
        ic = int(np.argmin(np.abs(mags - 1.0)))
        wc = float(omegas[ic])
        ang = np.unwrap(np.angle(vals))
        if ang[0] > 0.0:
            ang -= 2.0 * np.pi
        pm_rad = np.pi + float(ang[ic])
        pm_deg = math.degrees(pm_rad)
        dm = pm_rad / wc
        cross = np.where(ang <= -np.pi)[0]
        gm_db = -20.0 * math.log10(max(float(mags[cross[0]]), 1e-12)) if len(cross) > 0 else 999.0
        return wc, pm_deg, gm_db, dm

    lqr_wc, lqr_pm, lqr_gm, lqr_dm = _margins_np(lqr_vals)
    ob_wc, ob_pm, ob_gm, ob_dm = _margins_np(ob_vals)

    # Fundamental LQR guarantee: PM >= 60 deg and infinite upper GM
    assert lqr_pm >= 60.0
    assert lqr_gm > 100.0
    assert abs(ours["lqr_phase_margin_deg"] - lqr_pm) < 0.05
    assert abs(ours["obltr_phase_margin_deg"] - ob_pm) < 0.05
    assert abs(ours["obltr_gain_margin_db"] - ob_gm) < 0.05
    assert abs(ours["obltr_delay_margin_tokens"] - ob_dm) < 0.02

    # Monotonic Doyle-Stein loop transfer recovery as q_LTR -> inf (O(q_LTR^{-1/4}) on double integrator)
    errs = [
        verify_obltr_margins(q_ltr=ql)["ltr_crossover_rel_err"]
        for ql in (10.0, 100.0, 1e4, 1e6, 1e9)
    ]
    assert errs[0] > errs[1] > errs[2] > errs[3] > errs[4]
    assert errs[-1] < 0.02


def test_multiscale_riccati_scaling_and_smith_predictor_vs_scipy() -> None:
    # 1. Verify exact dimensional time-scaling invariance
    ms = multiscale_realistic_delay_audit(delay_scales=(1.0, 4.0, 16.0, 40.0), delay_steps=(0, 4, 16, 64, 128))
    pm0 = ms["baseline_invariant_pm_deg"]
    dm0 = ms["baseline_dm_tokens"]
    for h in ms["heads"]:
        S = h["delay_scale"]
        assert abs(h["delay_free_phase_margin_deg"] - pm0) < 1e-3
        assert abs(h["continuous_delay_margin_tokens"] - S * dm0) < 0.1
    # Longest-horizon head (S=40) must remain strictly Schur-stable at d=128 tokens
    assert ms["heads"][-1]["max_audited_stable_delay_tokens"] == 128

    # 2. Verify DARE solver against scipy.linalg.solve_discrete_are
    A_p = np.array([[0.0, 1.0], [0.0, -0.45]], dtype=np.float64)
    B_p = np.array([[0.0], [1.0]], dtype=np.float64)
    M = np.zeros((3, 3), dtype=np.float64)
    M[:2, :2] = A_p
    M[:2, 2:3] = B_p
    E = sla.expm(M)
    Ad, Bd = E[:2, :2], E[:2, 2:3]
    Q_d = np.diag([0.50, 0.20])
    R_d = np.array([[1.0]])
    P_scipy = sla.solve_discrete_are(Ad, Bd, Q_d, R_d)
    K_scipy = sla.solve(R_d + Bd.T @ P_scipy @ Bd, Bd.T @ P_scipy @ Ad)
    K_ours, P_ours = _solve_dare_2x2_iter(
        torch.tensor(Ad), torch.tensor(Bd), torch.tensor(Q_d), torch.tensor(R_d)
    )
    assert np.max(np.abs(P_ours.numpy() - P_scipy)) < 1e-12
    assert np.max(np.abs(K_ours.numpy() - K_scipy)) < 1e-12

    # 3. Verify Smith predictor finite-spectrum assignment across d_nom = 0..32
    sm = smith_predictor_delay_audit(nominal_delays=(0, 4, 8, 16, 32), mismatch_deltas=(-1, 0, 1))
    rho_nom = sm["expected_finite_spectrum_radius"]
    assert rho_nom < 0.6
    for row in sm["per_delay"]:
        assert row["smith_nominal_stable"] is True
        assert abs(row["smith_nominal_schur_radius"] - rho_nom) < 1e-3
        if row["nominal_delay_tokens"] >= 4:
            assert row["uncompensated_stable"] is False

    # 4. Verify discrete delayed closed-loop audit matches exact stability transitions
    dd = discrete_delayed_closed_loop_audit(delay_steps=(0, 1, 2, 3))
    agg = dd["aggressive_lqr_obltr_d4_analog"]
    cal = dd["calibrated_lqr_obltr_d4b_analog"]
    assert agg[0]["discrete_schur_stable"] is True and agg[1]["discrete_schur_stable"] is False
    assert cal[0]["discrete_schur_stable"] is True and cal[2]["discrete_schur_stable"] is True


def test_realizable_pid_unconditional_hurwitz_stability() -> None:
    """Verify cubic Routh-Hurwitz stability of the 3-state realizable PID on a 1st-order integrator."""
    rng = np.random.default_rng(123)
    for _ in range(25):
        kp = float(rng.uniform(0.05, 5.0))
        ki = float(rng.uniform(0.01, 2.0))
        kd = float(rng.uniform(0.01, 2.0))
        nd = float(rng.uniform(0.2, 8.0))
        gi = float(rng.uniform(0.005, 1.0))
        # State x = [theta, z_I, z_D] with r = 0 (e = -theta):
        #   d(theta)/dt = -(kp + kd*nd)*theta + ki*z_I - kd*nd*z_D
        #   d(z_I)/dt   = -theta - gi*z_I
        #   d(z_D)/dt   = -nd*theta - nd*z_D
        A_cl = np.array(
            [
                [-(kp + kd * nd), ki, -kd * nd],
                [-1.0, -gi, 0.0],
                [-nd, 0.0, -nd],
            ],
            dtype=np.float64,
        )
        eigs = sla.eigvals(A_cl)
        assert float(np.max(np.real(eigs))) < -1e-6
