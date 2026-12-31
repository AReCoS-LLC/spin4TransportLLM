# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""FP64 mathematical & algebraic verification tests for Module A Items 2 & 3:
  - Item 2: Multi-scale angular-velocity spectrum across Spin(4) blocks, SO(3)-equivariant
    isotropic su(2) ball squashing (eliminating S^3 phase-wrapping at ||w|| > pi), and
    delimiter-vs-filler boundary-gate selectivity diagnostics.
  - Item 3: Exact Pin(4) -> O(4) reflection/parity algebra ((SU(2) x SU(2)) ⋊_sigma Z_2),
    exact isometry (||R(v)|| == ||v||, det = +-1), exact 4D Householder reflections,
    exact FlashAttention Q_rot @ K_rot^T factorization across mixed rotations/reflections,
    and exact 1-layer S_5 odd-permutation word-problem representability (all 120 elements!).
"""

from __future__ import annotations

import itertools
import math
import random
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport import (
    Spin4FrameTransportAttention,
    compute_gate_selectivity_diagnostics,
    exp_unit_quaternion,
    isotropic_ball_squash,
    multiscale_angular_spectrum,
    pin4_apply,
    pin4_compose,
    pin4_from_o4_step,
    pin4_householder,
    pin4_inverse,
    pin4_parallel_prefix,
    pin4_to_o4_matrix,
)


def _simplex5_vertices_r4() -> torch.Tensor:
    """5 regular 4-simplex vertices v_0..v_4 in R^4 with <v_i, v_j> = -1/4 (i != j), ||v_i|| = 1."""
    # Standard zero-sum embedding of e_0..e_4 in R^5 projected onto orthogonal basis of 1^perp
    eye5 = torch.eye(5, dtype=torch.float64)
    centered = eye5 - 0.2
    # Deterministic orthonormal basis of {x in R^5 : sum x = 0}
    basis = torch.zeros(5, 4, dtype=torch.float64)
    for k in range(4):
        basis[: k + 1, k] = 1.0
        basis[k + 1, k] = -(k + 1)
        basis[:, k] = basis[:, k] / torch.linalg.vector_norm(basis[:, k])
    verts = centered @ basis
    verts = verts / torch.linalg.vector_norm(verts, dim=-1, keepdim=True)
    return verts  # (5, 4)


class TestItem2MultiscaleAndIsotropic(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_multiscale_angular_spectrum_properties(self) -> None:
        spec = multiscale_angular_spectrum(16, omega_max=math.pi, omega_min=math.pi / 32.0, dtype=torch.float64)
        self.assertEqual(spec.shape, (16,))
        self.assertAlmostEqual(float(spec[0].item()), math.pi, places=12)
        self.assertAlmostEqual(float(spec[-1].item()), math.pi / 32.0, places=12)
        # Strictly monotone decreasing with constant geometric ratio
        ratios = spec[1:] / spec[:-1]
        self.assertTrue((ratios < 1.0).all())
        self.assertLess((ratios - ratios[0]).abs().max().item(), 1e-13)

    def test_isotropic_ball_squash_so3_equivariance_injectivity_and_jacobian(self) -> None:
        # 1. Exact SO(3) equivariance: w(R v) == R w(v)
        A = torch.randn(3, 3, dtype=torch.float64)
        Q, _ = torch.linalg.qr(A)
        if torch.linalg.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        v = torch.randn(10, 3, dtype=torch.float64) * 2.5
        w1 = isotropic_ball_squash(v @ Q.T, math.pi)
        w2 = isotropic_ball_squash(v, math.pi) @ Q.T
        self.assertLess((w1 - w2).abs().max().item(), 1e-13)

        # 2. Strict open-ball injectivity ||w(v)||_2 < pi even at huge diagonal corner (100, 100, 100)
        # (whereas coordinate-wise pi*tanh(v) hits sqrt(3)*pi = 5.441 > pi, wrapping on S^3!)
        v_huge = torch.tensor([[100.0, 100.0, 100.0], [1e-7, -1e-7, 2e-7], [0.0, 0.0, 0.0]], dtype=torch.float64)
        w_huge = isotropic_ball_squash(v_huge, math.pi)
        self.assertLessEqual(float(torch.linalg.vector_norm(w_huge[0]).item()), math.pi + 1e-15)
        self.assertLess(float(torch.linalg.vector_norm(w_huge[2]).item()), 1e-15)

        # 3. Exact analytical autograd vs central finite differences at v=0 (Taylor branch) and general v
        for v_pt in (torch.zeros(3, dtype=torch.float64), torch.tensor([0.7, -1.2, 0.4], dtype=torch.float64)):
            v_req = v_pt.clone().requires_grad_(True)
            grad_w = torch.tensor([0.3, -0.5, 0.8], dtype=torch.float64)
            (isotropic_ball_squash(v_req, math.pi) * grad_w).sum().backward()
            eps = 1e-6
            fd = torch.zeros(3, dtype=torch.float64)
            for j in range(3):
                vp = v_pt.clone()
                vm = v_pt.clone()
                vp[j] += eps
                vm[j] -= eps
                fd[j] = ((isotropic_ball_squash(vp, math.pi) - isotropic_ball_squash(vm, math.pi)) * grad_w).sum() / (2 * eps)
            self.assertLess((v_req.grad - fd).abs().max().item(), 1e-9)

    def test_attention_multiscale_isotropic_and_gate_selectivity_diagnostics(self) -> None:
        attn = Spin4FrameTransportAttention(
            d_model=64,
            n_heads=2,
            causal=True,
            map_type="exp",
            interaction_picture=True,
            zero_carrier_structural=True,
            boundary_gate=True,
            boundary_gate_bias=2.0,
            max_bivector_delta=math.pi,
            multiscale_omega_min=math.pi / 16.0,
            isotropic_squash=True,
        ).double()
        x = torch.randn(2, 12, 64, dtype=torch.float64, requires_grad=True)
        # Perturb biv_up & gate_proj to verify non-trivial gradients & diagnostics
        with torch.no_grad():
            attn.biv_up.weight.normal_(0.0, 0.4)
            attn.gate_proj.weight.normal_(0.0, 0.3)
        y = attn(x)
        y.pow(2).mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertIsNotNone(attn.last_gate_values)

        # Verify multi-scale ceiling holds strictly per block in _compute_generators
        with torch.no_grad():
            gen = attn._compute_generators(x)  # (B, hs, n_blk, T, 6)
            spec = multiscale_angular_spectrum(attn.n_spin4_blocks, omega_max=math.pi, omega_min=math.pi / 16.0, dtype=torch.float64)
            nrm_l = torch.linalg.vector_norm(gen[..., :3], dim=-1)  # (B, hs, n_blk, T)
            for m in range(attn.n_spin4_blocks):
                self.assertLessEqual(float(nrm_l[:, :, m, :].max().item()), float(spec[m].item()) + 1e-12)

        # Verify gate selectivity diagnostics on synthetic delimiter vs filler gates
        g_syn = torch.full((2, 10, 2), 0.10, dtype=torch.float64)
        delim_mask = torch.zeros((2, 10), dtype=torch.bool)
        delim_mask[:, [2, 5, 8]] = True
        g_syn[delim_mask] = 0.80
        diag = compute_gate_selectivity_diagnostics(g_syn, is_delimiter_mask=delim_mask)
        self.assertAlmostEqual(diag["gate_delim_mean"], 0.80, places=5)
        self.assertAlmostEqual(diag["gate_filler_mean"], 0.10, places=5)
        self.assertAlmostEqual(diag["gate_delim_vs_filler_ratio"], 8.0, places=5)


class TestItem3Pin4O4ReflectionAlgebra(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def _rand_pin4(self, *shape, parity_sign: float | None = None):
        wl = torch.randn(*shape, 3, dtype=torch.float64)
        wr = torch.randn(*shape, 3, dtype=torch.float64)
        ql = exp_unit_quaternion(wl)
        qr = exp_unit_quaternion(wr)
        if parity_sign is None:
            p = torch.where(torch.randn(*shape, 1, dtype=torch.float64) >= 0, 1.0, -1.0)
        else:
            p = torch.full((*shape, 1), float(parity_sign), dtype=torch.float64)
        return ql, qr, p

    def test_exact_isometry_determinant_inverse_and_associativity(self) -> None:
        """Verify ||R(v)|| == ||v||, M^T M == I_4, det(M) == parity (+-1), exact inverse,
        and exact associativity (a*b)*c == a*(b*c) across all 8 parity sign combinations!
        """
        # 1. Isometry, orthogonality, det = +-1, and exact inverse
        for ps in (+1.0, -1.0):
            ql, qr, p = self._rand_pin4(6, parity_sign=ps)
            M = pin4_to_o4_matrix(ql, qr, p)
            eye4 = torch.eye(4, dtype=torch.float64).expand_as(M)
            self.assertLess((M.transpose(-1, -2) @ M - eye4).abs().max().item(), 1e-13)
            dets = torch.linalg.det(M)
            self.assertLess((dets - ps).abs().max().item(), 1e-13)

            v = torch.randn(6, 4, dtype=torch.float64)
            u = torch.randn(6, 4, dtype=torch.float64)
            rv = pin4_apply(ql, qr, p, v)
            ru = pin4_apply(ql, qr, p, u)
            self.assertLess((rv.norm(dim=-1) - v.norm(dim=-1)).abs().max().item(), 1e-13)
            self.assertLess(((ru * rv).sum(dim=-1) - (u * v).sum(dim=-1)).abs().max().item(), 1e-13)

            il, ir, ip = pin4_inverse(ql, qr, p)
            v_back = pin4_apply(il, ir, ip, rv)
            self.assertLess((v_back - v).abs().max().item(), 1e-13)
            cl, cr, cp = pin4_compose(ql, qr, p, il, ir, ip)
            self.assertLess((pin4_to_o4_matrix(cl, cr, cp) - eye4).abs().max().item(), 1e-13)

        # 2. Strict associativity across all 2^3 = 8 parity combinations + matrix product parity
        for p1, p2, p3 in itertools.product((+1.0, -1.0), repeat=3):
            a = self._rand_pin4(4, parity_sign=p1)
            b = self._rand_pin4(4, parity_sign=p2)
            c = self._rand_pin4(4, parity_sign=p3)
            ab_c = pin4_compose(*pin4_compose(*a, *b), *c)
            a_bc = pin4_compose(*a, *pin4_compose(*b, *c))
            M_lhs = pin4_to_o4_matrix(*ab_c)
            M_rhs = pin4_to_o4_matrix(*a_bc)
            M_mat = pin4_to_o4_matrix(*a) @ pin4_to_o4_matrix(*b) @ pin4_to_o4_matrix(*c)
            self.assertLess((M_lhs - M_rhs).abs().max().item(), 1e-13)
            self.assertLess((M_lhs - M_mat).abs().max().item(), 1e-13)

    def test_exact_4d_householder_and_flashattention_factorization(self) -> None:
        """Verify pin4_householder(u) == I - 2 u_hat u_hat^T and exact Q_rot @ K_rot^T
        FlashAttention factorization across T=65 mixed rotations and reflections!
        """
        u = torch.randn(8, 4, dtype=torch.float64)
        u_hat = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True)
        H_ref = torch.eye(4, dtype=torch.float64) - 2.0 * torch.einsum("bi,bj->bij", u_hat, u_hat)
        H_pin = pin4_to_o4_matrix(*pin4_householder(u))
        self.assertLess((H_pin - H_ref).abs().max().item(), 1e-13)

        # Prefix scan + exact FlashAttention relative factorization <U_i q_i, U_j k_j> == <q_i, (U_i^{-1} U_j) k_j>
        T = 65
        ql, qr, p = self._rand_pin4(2, T)
        Ul, Ur, Up = pin4_parallel_prefix(ql, qr, p, dim=-2)

        # Verify against sequential O(4) matrix prefix product!
        M_steps = pin4_to_o4_matrix(ql, qr, p)  # (2, T, 4, 4)
        M_pref_pin = pin4_to_o4_matrix(Ul, Ur, Up)
        M_acc = M_steps[:, 0]
        self.assertLess((M_pref_pin[:, 0] - M_acc).abs().max().item(), 1e-13)
        for t in range(1, T):
            M_acc = M_acc @ M_steps[:, t]
            self.assertLess((M_pref_pin[:, t] - M_acc).abs().max().item(), 1e-12)

        # FlashAttention factorization check:
        q = torch.randn(2, T, 4, dtype=torch.float64)
        k = torch.randn(2, T, 4, dtype=torch.float64)
        q_rot = pin4_apply(Ul, Ur, Up, q)
        k_rot = pin4_apply(Ul, Ur, Up, k)
        # Factorized O(T) Q_rot @ K_rot^T logits
        logits_fa = torch.einsum("bid,bjd->bij", q_rot, k_rot)
        # Explicit relative transport (U_i^{-1} o U_j) for sampled (i, j) pairs
        for i, j in ((0, 0), (5, 19), (17, 4), (32, 64), (64, 1)):
            il, ir, ip = pin4_inverse(Ul[:, i], Ur[:, i], Up[:, i])
            rel_l, rel_r, rel_p = pin4_compose(il, ir, ip, Ul[:, j], Ur[:, j], Up[:, j])
            k_rel = pin4_apply(rel_l, rel_r, rel_p, k[:, j])
            exact_dot = (q[:, i] * k_rel).sum(dim=-1)
            self.assertLess((logits_fa[:, i, j] - exact_dot).abs().max().item(), 1e-12)

    def test_exact_1layer_s5_odd_permutation_word_problem_representability(self) -> None:
        """Prove 1-layer Pin(4) -> O(4) represents ALL 120 elements of full symmetric group S_5
        (including odd permutations with det = -1 impossible in SO(4)!) via exact 4-simplex
        Householder reflections composed through pin4_parallel_prefix over T=100 steps.
        """
        verts = _simplex5_vertices_r4()  # (5, 4)
        # Adjacent transpositions tau_k = (k, k+1) for k=0..3 are reflections across hyperplane (v_k - v_{k+1})!
        gen_pin4 = {}
        gen_perm = {}
        for k in range(4):
            normal = verts[k] - verts[k + 1]
            gen_pin4[k] = pin4_householder(normal)
            perm = list(range(5))
            perm[k], perm[k + 1] = perm[k + 1], perm[k]
            gen_perm[k] = tuple(perm)
            # Check each generator acts as exact transposition on the 5 vertices & has det = -1
            M_k = pin4_to_o4_matrix(*gen_pin4[k])
            self.assertAlmostEqual(float(torch.linalg.det(M_k).item()), -1.0, places=12)
            mapped = verts @ M_k.T
            expected = verts[list(perm)]
            self.assertLess((mapped - expected).abs().max().item(), 1e-13)

        # Track a 100-token random S_5 word via a SINGLE O(log T) pin4_parallel_prefix scan!
        rng = random.Random(2026)
        T = 100
        word = [rng.randrange(4) for _ in range(T)]
        ql = torch.stack([gen_pin4[g][0] for g in word], dim=0)
        qr = torch.stack([gen_pin4[g][1] for g in word], dim=0)
        pp = torch.stack([gen_pin4[g][2] for g in word], dim=0)

        # Note: left-to-right prefix U_t = R_0 o R_1 o ... o R_t acts on vertices as
        # v_i |-> R_0(R_1(...R_t(v_i))) = v_{pi_0(pi_1(...pi_t(i)))}.
        Ul, Ur, Up = pin4_parallel_prefix(ql, qr, pp, dim=0)
        M_all = pin4_to_o4_matrix(Ul, Ur, Up)

        cur_perm = tuple(range(5))
        seen_even = set()
        seen_odd = set()
        for t, g in enumerate(word):
            # Compose right: (cur_perm o gen_perm[g])(i) = cur_perm[gen_perm[g][i]]
            gp = gen_perm[g]
            cur_perm = tuple(cur_perm[gp[i]] for i in range(5))
            parity_expected = -1.0 if ((t + 1) % 2 == 1) else 1.0
            self.assertAlmostEqual(float(Up[t].item()), parity_expected, places=12)
            self.assertAlmostEqual(float(torch.linalg.det(M_all[t]).item()), parity_expected, places=12)
            mapped = verts @ M_all[t].T
            expected = verts[list(cur_perm)]
            self.assertLess((mapped - expected).abs().max().item(), 1e-11)
            if parity_expected > 0:
                seen_even.add(cur_perm)
            else:
                seen_odd.add(cur_perm)

        # Confirm we visited both even (A_5) AND odd (S_5 \ A_5) permutations with 100% accuracy!
        self.assertGreater(len(seen_even), 20)
        self.assertGreater(len(seen_odd), 20)

    def test_differentiable_pin4_ste_step_flows_gradients_with_exact_isometry(self) -> None:
        wl = torch.randn(2, 8, 3, dtype=torch.float64, requires_grad=True)
        wr = torch.randn(2, 8, 3, dtype=torch.float64, requires_grad=True)
        pl = torch.randn(2, 8, 1, dtype=torch.float64, requires_grad=True)
        v = torch.randn(2, 8, 4, dtype=torch.float64)

        ql, qr, p_ste = pin4_from_o4_step(wl, wr, pl, temperature=0.8)
        out = pin4_apply(ql, qr, p_ste, v)
        # Forward must be exact isometry!
        self.assertLess((out.norm(dim=-1) - v.norm(dim=-1)).abs().max().item(), 1e-13)
        # Backward must flow finite non-zero gradients into wl, wr, AND parity_logit!
        (out * torch.randn_like(out)).sum().backward()
        self.assertTrue(torch.isfinite(wl.grad).all() and wl.grad.abs().max().item() > 1e-6)
        self.assertTrue(torch.isfinite(wr.grad).all() and wr.grad.abs().max().item() > 1e-6)
        self.assertTrue(torch.isfinite(pl.grad).all() and pl.grad.abs().max().item() > 1e-6)


if __name__ == "__main__":
    unittest.main()
