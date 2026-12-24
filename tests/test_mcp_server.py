# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for the zero-dependency Spin(4) MCP stdio server."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport.mcp_server import handle_jsonrpc


class TestSpin4MCPServer(unittest.TestCase):
    def test_initialize_and_list_tools(self) -> None:
        r_init = handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(r_init)
        self.assertEqual(r_init["result"]["serverInfo"]["name"], "spin4-transport-llm")

        r_list = handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in r_list["result"]["tools"]}
        self.assertEqual(
            names,
            {
                "verify_spin4_invariants",
                "audit_rope_to_spin4",
                "simulate_clause_transport",
                "generate_dropin_snippet",
                "reorganize_scrambled_sentence",
                "curate_corpus_batch",
                "verify_subspace_filter_decoupling",
            },
        )

    def test_all_four_tools_succeed(self) -> None:
        calls = [
            ("verify_spin4_invariants", {"d_model": 32, "n_heads": 2, "seq_len": 8}),
            ("audit_rope_to_spin4", {"d_model": 768, "n_heads": 12, "d_ff": 3072, "n_layers": 12}),
            ("simulate_clause_transport", {}),
            ("generate_dropin_snippet", {"d_model": 768, "n_heads": 12}),
            ("reorganize_scrambled_sentence", {"sentence": "John drinks water the"}),
            ("curate_corpus_batch", {}),
            ("verify_subspace_filter_decoupling", {"vocab_size": 256}),
        ]
        for idx, (tool_name, args) in enumerate(calls, start=10):
            resp = handle_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": args},
                }
            )
            self.assertNotIn("error", resp, f"Tool {tool_name} failed: {resp}")
            self.assertFalse(resp["result"].get("isError", False), f"Tool {tool_name} returned isError: {resp}")
            data = json.loads(resp["result"]["content"][0]["text"])
            if tool_name == "verify_spin4_invariants":
                self.assertEqual(data["status"], "VERIFIED")
                self.assertEqual(data["failed_checks"], [])
                self.assertTrue(all(data["checks"].values()))
                self.assertLess(data["step0_exact_rope_equivalence_err_fp64"], 1e-11)
            elif tool_name == "audit_rope_to_spin4":
                self.assertLess(data["parameter_overhead_pct"], 1.0)
                self.assertIn("mcp_scope_note", data)
            elif tool_name == "simulate_clause_transport":
                self.assertEqual(data["mode"], "mathematical_mechanism_demonstration")
                self.assertIn("disclaimer", data)
                self.assertEqual(data["non_commutative_spin4"]["closer_to_verb"], "subject")

    def test_verify_invariants_fails_when_threshold_violated(self) -> None:
        resp = handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "verify_spin4_invariants", "arguments": {"d_model": 32, "n_heads": 2, "tol_fp64": 1e-20, "min_noncomm": 999.0}},
            }
        )
        data = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(data["status"], "FAILED")
        self.assertIn("mean_non_commutativity_norm", data["failed_checks"])


if __name__ == "__main__":
    unittest.main()
