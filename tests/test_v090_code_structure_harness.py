# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for v0.9.0 Phase A real-code hybrid Exp-Spin(4) + RoPE harness."""

from __future__ import annotations

import gzip
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import apply_rope_so2
from baselines_frontier import path_attention_exact
from bench_v090_code_structure_hybrid import (
    CodeLMConfig,
    CodeStructureLM,
    evaluate_model_phase_a,
    evaluate_phase_a_decision,
    extract_delimiter_dedent_probes,
    extract_scope_resolution_probes,
    filter_dedupe_and_split_records,
    make_byte_tokenizer,
    make_regex_code_tokenizer,
    path_attention_compact_wy,
    phase_a_locked_configs,
    prepare_codeparrot_phase_a_data,
    run_smoke_test,
    tokenize_with_char_spans,
)


class TestV090CodeStructureHarness(unittest.TestCase):
    def test_compact_wy_path_exact_fp64_forward_and_backward_parity(self) -> None:
        torch.manual_seed(17)
        B, H, T, dh = 2, 2, 21, 8
        q = torch.randn(B, H, T, dh, dtype=torch.float64, requires_grad=True)
        k = torch.randn(B, H, T, dh, dtype=torch.float64, requires_grad=True)
        v = torch.randn(B, H, T, dh, dtype=torch.float64, requires_grad=True)
        w = torch.randn(B, H, T, dh, dtype=torch.float64, requires_grad=True)
        beta = (2.0 * torch.sigmoid(torch.randn(B, H, T, 1, dtype=torch.float64))).detach().requires_grad_(True)

        q2, k2, v2, w2, b2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, w, beta)]
        y_ref = path_attention_exact(q, k, v, w, beta)
        y_wy = path_attention_compact_wy(q2, k2, v2, w2, b2, chunk_size=7)

        self.assertLess(float((y_ref - y_wy).abs().max().item()), 1e-13)
        grad_out = torch.randn_like(y_ref)
        (y_ref * grad_out).sum().backward()
        (y_wy * grad_out).sum().backward()
        for name, a, b in [("q", q.grad, q2.grad), ("k", k.grad, k2.grad), ("v", v.grad, v2.grad), ("w", w.grad, w2.grad), ("beta", beta.grad, b2.grad)]:
            self.assertLess(float((a - b).abs().max().item()), 1e-12, f"Compact-WY grad mismatch for {name}")

    def test_phase_a_locked_param_parity_within_1pct(self) -> None:
        cfgs = phase_a_locked_configs()
        counts = {k: CodeStructureLM(c).param_count() for k, c in cfgs.items()}
        rope_p = counts["rope_only"]
        self.assertEqual(rope_p, 29_937_024)
        self.assertLessEqual(counts["hybrid_exp_spin4"], rope_p)
        self.assertGreaterEqual(counts["path_noconv"], counts["hybrid_exp_spin4"])
        for k, p in counts.items():
            self.assertLess(abs(p - rope_p) / rope_p, 0.01, f"{k} exceeded 1% param parity")

    def test_exact_step0_rope_to_hybrid_warmstart_fp64(self) -> None:
        torch.manual_seed(9)
        rope = CodeStructureLM(CodeLMConfig("rope_only", vocab_size=64, d_model=48, n_layers=2, n_heads=6, d_ff=96)).double()
        hyb = CodeStructureLM.hybrid_from_rope_model(rope, n_spin4_heads=2)
        ids = torch.randint(0, 64, (2, 16))
        with torch.no_grad():
            err = float((rope(ids) - hyb(ids)).abs().max().item())
        self.assertLess(err, 1e-12)

    def test_repo_disjoint_split_and_permissive_license_filter(self) -> None:
        recs = [
            {"repo_name": "org/a", "license": "mit", "content": "def f(x):\n    return x + 1\n" * 15},
            {"repo_name": "org/a", "license": "mit", "content": "def g(y):\n    return y * 2\n" * 15},
            {"repo_name": "org/b", "license": "gpl-3.0", "content": "def h(z):\n    return z - 1\n" * 15},
            {"repo_name": "org/c", "license": "apache-2.0", "content": "def f(x):\n    return x + 1\n" * 15},  # exact dup
        ]
        splits, meta = filter_dedupe_and_split_records(recs, min_chars=50)
        self.assertEqual(meta["dropped"]["license"], 1)
        self.assertEqual(meta["dropped"]["duplicate"], 1)
        self.assertEqual(sum(meta["retained_files_by_split"].values()), 2)

    def test_real_python_delimiter_dedent_and_scope_probes(self) -> None:
        sample = (
            "def outer_fn(outer_val):\n"
            "    total = outer_val + 1\n"
            "    if total > 0:\n"
            "        for i in range(3):\n"
            "            x = [i, (i + 1, {i: total})]\n"
            "        def inner_fn(z):\n"
            "            # padding comment to ensure token distance > 16\n"
            "            return z + outer_val + total\n"
            "        return inner_fn(total)\n"
            "    return 0\n"
        )
        enc, _ = make_byte_tokenizer()
        ids, spans = tokenize_with_char_spans(sample, enc)
        d_probes = extract_delimiter_dedent_probes(sample, spans)
        s_probes = extract_scope_resolution_probes(sample, spans, min_distance_tokens=16)
        self.assertTrue(any(p["depth"] >= 3 and p["kind"].startswith("close_") for p in d_probes))
        self.assertTrue(any(p["kind"] == "dedent" and p["depth"] >= 3 for p in d_probes))
        self.assertTrue(any(p["var_name"] in ("outer_val", "total") for p in s_probes))

    def test_decision_table_go_partial_stop(self) -> None:
        # 8 seeds: clear GO-A
        go = evaluate_phase_a_decision(
            rope_ce_seeds=[2.00] * 8,
            hybrid_ce_seeds=[1.999, 2.001, 2.000, 1.998, 2.002, 2.000, 1.999, 2.001],
            rope_struct4x_seeds=[60.0, 61.0, 59.5, 60.5, 60.2, 59.8, 60.1, 60.3],
            hybrid_struct4x_seeds=[72.0, 73.5, 71.8, 72.4, 73.0, 71.5, 72.8, 72.1],
            path_struct4x_seeds=[68.0, 69.0, 67.5, 68.2, 68.5, 67.8, 68.1, 68.4],
        )
        self.assertEqual(go["decision"], "GO-A")
        self.assertTrue(go["no_harm"]["passed"])
        self.assertLess(go["hybrid_vs_rope_4x"]["p_perm_holm2"], 0.05)

        # PARTIAL (branch 1): beats RoPE but fails no-harm margin
        partial_nh = evaluate_phase_a_decision(
            rope_ce_seeds=[2.00] * 8,
            hybrid_ce_seeds=[2.05] * 8,
            rope_struct4x_seeds=[60.0, 61.0, 59.5, 60.5, 60.2, 59.8, 60.1, 60.3],
            hybrid_struct4x_seeds=[72.0, 73.5, 71.8, 72.4, 73.0, 71.5, 72.8, 72.1],
            path_struct4x_seeds=[68.0, 69.0, 67.5, 68.2, 68.5, 67.8, 68.1, 68.4],
        )
        self.assertEqual(partial_nh["decision"], "PARTIAL")

        # PARTIAL (branch 2): beats RoPE and passes no-harm, but significantly loses to PaTH
        partial_path = evaluate_phase_a_decision(
            rope_ce_seeds=[2.00] * 8,
            hybrid_ce_seeds=[2.000] * 8,
            rope_struct4x_seeds=[60.0, 61.0, 59.5, 60.5, 60.2, 59.8, 60.1, 60.3],
            hybrid_struct4x_seeds=[72.0, 73.5, 71.8, 72.4, 73.0, 71.5, 72.8, 72.1],
            path_struct4x_seeds=[84.0, 85.0, 83.5, 84.2, 84.5, 83.8, 84.1, 84.4],
        )
        self.assertEqual(partial_path["decision"], "PARTIAL")

        # STOP: no win over RoPE
        stop = evaluate_phase_a_decision(
            rope_ce_seeds=[2.00] * 8,
            hybrid_ce_seeds=[2.00] * 8,
            rope_struct4x_seeds=[60.0, 61.0, 59.5, 60.5, 60.2, 59.8, 60.1, 60.3],
            hybrid_struct4x_seeds=[60.2, 60.8, 59.7, 60.3, 60.1, 60.0, 60.0, 60.4],
            path_struct4x_seeds=[61.0, 61.5, 60.5, 61.2, 61.0, 60.8, 61.1, 61.3],
        )
        self.assertEqual(stop["decision"], "STOP")

    def test_smoke_run_end_to_end(self) -> None:
        res = run_smoke_test(steps=3, t_train=64)
        self.assertNotEqual(res["environment"]["git_commit"], "unknown")
        self.assertLess(res["fp64_rope_to_hybrid_warmstart_max_err"], 1e-12)
        for k in ("rope_only", "hybrid_exp_spin4", "path_noconv", "hybrid_exp_spin4_ema"):
            self.assertIn(k, res["models"])
            self.assertTrue(res["models"][k]["loss_decreased"], f"{k} failed to decrease loss in smoke test")
            self.assertGreater(res["models"][k]["probe_4x_delim_d3_n"], 0)
            self.assertGreater(res["models"][k]["probe_4x_scope_n"], 0)

    def test_fla_backend_zero_silent_fallback(self) -> None:
        try:
            import fla  # type: ignore  # noqa: F401
            has_fla = True
        except Exception:
            has_fla = False
        if not has_fla:
            with self.assertRaises(RuntimeError):
                CodeStructureLM(
                    CodeLMConfig("path_noconv", vocab_size=64, d_model=48, n_layers=1, n_heads=3, d_ff=96, path_backend="fla")
                )

    def test_dataset_card_shard_builder_zero_leakage_and_per_depth_eval(self) -> None:
        body = (
            "def outer_worker(scale_factor):\n"
            "    acc_val = scale_factor + 1\n"
            "    if acc_val > 0:\n"
            "        for idx in range(4):\n"
            "            grid = [idx, (idx + 1, {idx: acc_val})]\n"
            "        def inner_helper(z):\n"
            "            return z + scale_factor + acc_val\n"
            "        return inner_helper(acc_val)\n"
            "    return 0\n"
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shard_p = td_p / "mock_001.json.gz"
            rows = []
            # Create 40 distinct repos so train/val/test all receive repositories deterministically
            for i in range(40):
                rows.append({"repo_name": f"org/repo_{i}", "license": "mit" if i % 2 == 0 else "apache-2.0", "content": f"# repo {i}\n" + body * 6})
            rows.append({"repo_name": "org/gpl_repo", "license": "gpl-3.0", "content": "# gpl\n" + body * 6})
            rows.append({"repo_name": "org/dup_repo", "license": "mit", "content": "# repo 0\n" + body * 6})
            with gzip.open(shard_p, "wt", encoding="utf-8") as gz:
                for r in rows:
                    gz.write(json.dumps(r) + "\n")

            enc_fn, vocab_size = make_regex_code_tokenizer([r["content"] for r in rows], max_vocab=256)
            out_dir = td_p / "prepared"
            card = prepare_codeparrot_phase_a_data(
                out_dir,
                local_jsonl_gz_files=[shard_p],
                max_train_tokens=50000,
                max_val_tokens=10000,
                max_test_tokens=10000,
                max_test_long_files=5,
                min_long_file_tokens=128,
                encode_fn=enc_fn,
                eot_id=0,
            )
            self.assertEqual(card["dropped"]["license"], 1)
            self.assertEqual(card["dropped"]["duplicate"], 1)
            self.assertTrue(card["zero_repo_overlap_verified"])
            self.assertTrue(card["zero_hash_overlap_verified"])
            self.assertGreater(card["token_counts_by_split"]["train"], 0)
            self.assertTrue((out_dir / "dataset_card.json").exists())

            # Exercise 1x/2x/4x per-depth evaluator
            mdl = CodeStructureLM(CodeLMConfig("hybrid_exp_spin4", vocab_size=vocab_size, d_model=48, n_layers=1, n_heads=6, d_ff=88, n_spin4_heads=2, bivector_rank=8))
            test_arr = np.frombuffer((out_dir / "train.bin").read_bytes(), dtype=np.uint16)
            ev = evaluate_model_phase_a(
                mdl,
                test_tokens=test_arr,
                test_code_records=[{"content": body * 6}],
                encode_fn=enc_fn,
                t_train=32,
                n_ppl_chunks=4,
                device=torch.device("cpu"),
            )
            self.assertGreater(ev["eval_1x_ppl"], 1.0)
            for h in ("1x", "2x", "4x"):
                self.assertIn(h, ev["horizons"])
                self.assertEqual(set(ev["horizons"][h]["per_depth_acc_pct"].keys()), {"1", "2", "3", "4", "ge5"})
            self.assertGreater(ev["horizons"]["4x"]["delim_d3_n"], 0)

    def test_rope_bfloat16_no_position_quantization_at_2048(self) -> None:
        torch.manual_seed(7)
        q32 = torch.randn(1, 2, 2048, 32, dtype=torch.float32)
        k32 = torch.randn(1, 2, 2048, 32, dtype=torch.float32)
        qr_ref, kr_ref = apply_rope_so2(q32, k32)
        qr_bf, kr_bf = apply_rope_so2(q32.bfloat16(), k32.bfloat16())
        # Before fix, BF16 arange(0, 2048) collapsed 8-token blocks -> max err > 2.0!
        self.assertLess(float((qr_bf.float() - qr_ref).abs().max().item()), 0.08)
        self.assertLess(float((kr_bf.float() - kr_ref).abs().max().item()), 0.08)

    def test_compact_wy_path_bfloat16_runs_cleanly_in_fp32(self) -> None:
        torch.manual_seed(11)
        B, H, T, dh = 1, 2, 24, 8
        q = torch.randn(B, H, T, dh, dtype=torch.float32)
        k = torch.randn(B, H, T, dh, dtype=torch.float32)
        v = torch.randn(B, H, T, dh, dtype=torch.float32)
        w = torch.randn(B, H, T, dh, dtype=torch.float32)
        beta = 2.0 * torch.sigmoid(torch.randn(B, H, T, 1, dtype=torch.float32))
        y32 = path_attention_compact_wy(q, k, v, w, beta, chunk_size=8)
        ybf = path_attention_compact_wy(q.bfloat16(), k.bfloat16(), v.bfloat16(), w.bfloat16(), beta.bfloat16(), chunk_size=8)
        self.assertEqual(ybf.dtype, torch.bfloat16)
        self.assertLess(float((ybf.float() - y32).abs().max().item()), 0.05)

    def test_probe_dedup_non_ascii_and_comprehension_scoping(self) -> None:
        sample = (
            "def outer(outer_var):\n"
            "    x = outer_var + 1\n"
            "    # αβγδε — non-ASCII prefix on line\n"
            "    vals = [x * 2 for x in range(4)]\n"
            "    def inner(y):\n"
            "        z = 'αβγ'  # unicode before var load\n"
            "        return y + outer_var\n"
            "    return inner(vals[0])\n"
        )
        # Single merged token spanning `])` to test deduplication
        enc, _ = make_byte_tokenizer()
        _, spans = tokenize_with_char_spans(sample, enc)
        d_probes = extract_delimiter_dedent_probes(sample, spans)
        tok_ids = [p["token_idx"] for p in d_probes]
        self.assertEqual(len(tok_ids), len(set(tok_ids)), "Duplicate token_idx in delimiter probes")

        s_probes = extract_scope_resolution_probes(sample, spans, min_distance_tokens=10)
        # `x` inside `[x * 2 for x in range(4)]` binds to comprehension target, NOT outer `x`!
        self.assertFalse(any(p["var_name"] == "x" for p in s_probes))
        self.assertTrue(any(p["var_name"] == "outer_var" for p in s_probes))


if __name__ == "__main__":
    unittest.main()
