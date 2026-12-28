# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for Step A (v0.8.4) official FLA-PaTH Dyck-3 tiebreaker harness."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_v084_fla_path_dyck3_tiebreaker import (
    STEP_A_D_MODEL,
    STEP_A_N_HEADS,
    detect_fla_status,
    evaluate_step_a_decision,
    expected_step_a_param_counts,
    require_official_fla,
)


class TestV084StepAFlAPaTHHarness(unittest.TestCase):
    def test_step_a_geometry_matches_fla_head_dim_and_exact_param_parity(self) -> None:
        head_dim = STEP_A_D_MODEL // STEP_A_N_HEADS
        self.assertIn(head_dim, (16, 32, 64, 128))
        self.assertEqual(head_dim % 4, 0)
        counts = expected_step_a_param_counts()
        self.assertEqual(counts["spin4_exp"], 41_232)
        self.assertEqual(counts["fla_path_noconv"], 41_364)
        self.assertEqual(counts["fla_path_conv"], 41_458)
        self.assertGreaterEqual(counts["fla_path_noconv"], counts["spin4_exp"])
        self.assertGreaterEqual(counts["fla_path_conv"], counts["spin4_exp"])
        self.assertLess((counts["fla_path_noconv"] - counts["spin4_exp"]) / counts["spin4_exp"], 0.01)

    def test_zero_silent_fallback_when_fla_unavailable(self) -> None:
        status = detect_fla_status()
        if not status["installed"]:
            with self.assertRaises(RuntimeError):
                require_official_fla()

    def test_reference_path_block_weight_layout_matches_fla_copy(self) -> None:
        from baselines_frontier import PaTHAttentionBlock

        ref_blk = PaTHAttentionBlock(STEP_A_D_MODEL, STEP_A_N_HEADS, d_ff=87, use_short_conv=False)
        for attr in ("q_proj", "k_proj", "v_proj", "w_proj", "out_proj"):
            self.assertEqual(tuple(getattr(ref_blk, attr).weight.shape), (STEP_A_D_MODEL, STEP_A_D_MODEL))
        self.assertEqual(tuple(ref_blk.beta_proj.weight.shape), (STEP_A_N_HEADS, STEP_A_D_MODEL))
        self.assertEqual(tuple(ref_blk.beta_proj.bias.shape), (STEP_A_N_HEADS,))

    def test_decision_table_confirm_attenuated_reversed(self) -> None:
        # CONFIRM: Spin4 > FLA-PaTH with p_t < 0.05, p_perm < 0.05, paired CI > 0
        s4_hi = [96.0 + (i % 3) * 0.4 for i in range(20)]
        fp_lo = [85.0 + (i % 4) * 0.3 for i in range(20)]
        conf = evaluate_step_a_decision(s4_hi, fp_lo)
        self.assertEqual(conf["decision"], "CONFIRM")
        self.assertTrue(conf["ci_excludes_zero"])
        self.assertLess(conf["paired_test"]["p_paired_t"], 0.05)
        self.assertLess(conf["paired_test"]["p_paired_perm_exact"], 0.05)

        # ATTENUATED: Spin4 slightly ahead in mean, but noisy / p >= 0.05
        s4_att = [86.0 if i % 2 == 0 else 84.5 for i in range(20)]
        fp_att = [85.0 if i % 2 == 0 else 85.4 for i in range(20)]
        att = evaluate_step_a_decision(s4_att, fp_att)
        self.assertEqual(att["decision"], "ATTENUATED")

        # REVERSED: FLA-PaTH >= Spin4
        rev = evaluate_step_a_decision(fp_lo, s4_hi)
        self.assertEqual(rev["decision"], "REVERSED")


if __name__ == "__main__":
    unittest.main()
