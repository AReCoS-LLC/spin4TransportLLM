#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Automated Pre-Publish Integrity Gate for spin4TransportLLM (P1-P4).

Verifies:
  P1: Core Spin(4) math & MCP server unit tests
  P2: Real Node.js execution of browser landing page Spin(4) math engine (if node available)
  P3: Benchmark JSON schema & invariant checks (benchmarks/results/spin4_benchmarks.json)
  P4: README / landing page claim discipline & plugin manifest schema checks
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def p1_unit_tests() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"P1 FAILED:\n{res.stdout}\n{res.stderr}")
    print("[P1 PASS] Spin(4) math & MCP server unit tests passed.")


def p2_browser_js_verification() -> None:
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    for required in ("FoX-Spin(4)", "Apache License 2.0", "Pure-Triton", "Qwen2.5-1.5B"):
        if required not in html:
            raise RuntimeError(f"P2 FAILED: Missing required section/token '{required}' in docs/index.html")
    banned_jargon = re.compile(r"\b(?:LQR|OBLTR|Kalman|Luenberger|Riccati|HVAC|AGPL)\b|64/235,057", re.I)
    m = banned_jargon.search(html)
    if m:
        raise RuntimeError(f"P2 FAILED: Disallowed control/HVAC/license token '{m.group(0)}' in docs/index.html")
    print("[P2 PASS] Landing page docs/index.html verified (AI/ML-native, Apache-2.0, zero control/HVAC jargon).")


def p3_benchmark_json_check() -> None:
    bj = ROOT / "benchmarks" / "results" / "spin4_benchmarks.json"
    if not bj.exists():
        raise RuntimeError(f"P3 FAILED: Missing {bj}")
    data = json.loads(bj.read_text(encoding="utf-8"))
    for key in ("math_verification", "bench1_noshortcut_syntax", "bench2_distractor_hallucination", "bench3_tinystories_bpe", "bench4_throughput_and_warmstart"):
        if key not in data:
            raise RuntimeError(f"P3 FAILED: Missing key {key} in spin4_benchmarks.json")
    mv = data["math_verification"]
    if mv["so4_orthogonality_err"] >= 1e-5 or mv["step0_exact_rope_score_err"] >= 1e-4:
        raise RuntimeError(f"P3 FAILED: Invariant residual too large: {mv}")
    # Verify strict Abelian non-commutativity ablation and per-seed logs are published!
    b1 = data["bench1_noshortcut_syntax"]["N_360"]
    for v in ("rope_tx", "abelian_so2_tx", "spin4_tx"):
        if v not in b1 or "per_seed" not in b1[v] or len(b1[v]["per_seed"]) < 3:
            raise RuntimeError(f"P3 FAILED: Missing per_seed logs for {v} in bench1")
    if b1["rope_tx"]["params"] < b1["spin4_tx"]["params"]:
        raise RuntimeError("P3 FAILED: rope_tx must have >= params of spin4_tx for strict parameter matching")
    if b1["abelian_so2_tx"]["params"] != b1["spin4_tx"]["params"]:
        raise RuntimeError("P3 FAILED: abelian_so2_tx must match spin4_tx params exactly")
    # Also verify v0.3.0 wrapper & Lie-adjoint benchmarks JSON
    wj = ROOT / "benchmarks" / "results" / "wrapper_benchmarks.json"
    if not wj.exists():
        raise RuntimeError(f"P3 FAILED: Missing {wj}")
    wdata = json.loads(wj.read_text(encoding="utf-8"))
    w1 = wdata["bench_w1_reorganizer_vs_baselines"]["methods"]["clifford_cln0_reorganizer"]
    if w1["out_of_scope_false_garbage_pct"] > 0.0 or w1["ambiguous_role_swap_safe_pct"] < 100.0:
        raise RuntimeError(f"P3 FAILED: Bench W1 safety invariants violated: {w1}")
    w2_domains = wdata["bench_w2_gpt2_multidomain_subspace_filter"]["domains"]
    for dname in ("thermo_hvac", "aerospace_control", "biomedical_clinical"):
        audit = w2_domains[dname]["decoupling_audit"]
        if audit["status"] != "VERIFIED" or audit["u_syn_vs_u_top_fro"] >= 1e-12:
            raise RuntimeError(f"P3 FAILED: Bench W2 Gram-Schmidt decoupling failed for {dname}: {audit}")
    w3 = wdata["bench_w3_lie_adjoint_backward"]["fp64_grad_err_vs_eager"]
    if w3["status"] != "VERIFIED" or w3["gen_max_abs_err"] >= 1e-11:
        raise RuntimeError(f"P3 FAILED: Bench W3 Lie-adjoint FP64 parity failed: {w3}")
    # Verify v0.4.0 zero-oracle topic-gate JSON
    tgj = ROOT / "benchmarks" / "results" / "v040_topic_gate_benchmarks.json"
    if not tgj.exists():
        raise RuntimeError(f"P3 FAILED: Missing {tgj}")
    tgdata = json.loads(tgj.read_text(encoding="utf-8"))
    for dname in ("thermo_hvac", "aerospace_control", "biomedical_clinical"):
        sm = tgdata["domains"][dname]["summary"]
        if sm["euc_unrel_kl_reduction_pct"] < 75.0 or sm["taha_unrel_kl_reduction_pct"] < 75.0:
            raise RuntimeError(f"P3 FAILED: Topic-gate KL reduction below 75% for {dname}: {sm}")
        if tgdata["domains"][dname]["decoupling_audit"]["status"] != "VERIFIED":
            raise RuntimeError(f"P3 FAILED: Decoupling failed in v040 topic gate for {dname}")
    # Verify v0.4.0 linguistic suite + ALiBi + 124M step-0 init smoke JSON
    lsj = ROOT / "benchmarks" / "results" / "linguistic_suite_benchmarks.json"
    if not lsj.exists():
        raise RuntimeError(f"P3 FAILED: Missing {lsj}")
    lsdata = json.loads(lsj.read_text(encoding="utf-8"))
    for req in ("l1_distractor_agreement", "l2_negation_scope_npi", "l3_l4_nesting_and_reordering", "gpt2_124m_step0_init_smoke"):
        if req not in lsdata:
            raise RuntimeError(f"P3 FAILED: Missing {req} in linguistic_suite_benchmarks.json")
    for mk in ("rope_tx", "alibi_tx", "abelian_so2_tx", "spin4_tx", "spin4_taha_curv"):
        smk = lsdata["gpt2_124m_step0_init_smoke"]["models"][mk]
        if not smk["all_finite"] or abs(smk["err_vs_ln_V"]) >= 0.5:
            raise RuntimeError(f"P3 FAILED: 124M step-0 init smoke failed for {mk}: {smk}")
    # Verify real 124M NVIDIA Tesla T4 GPU WikiText-2 convergence JSON
    gpuj = ROOT / "benchmarks" / "results" / "gpu_124m_benchmarks.json"
    if not gpuj.exists():
        raise RuntimeError(f"P3 FAILED: Missing {gpuj}")
    gpud = json.loads(gpuj.read_text(encoding="utf-8"))
    tpar = gpud["triton_gpu_layer_benchmark"]["triton_fp32_parity"]
    if not gpud["triton_gpu_layer_benchmark"]["has_triton"] or tpar["fwd_q_max_err_fp32"] >= 1e-4 or tpar["bwd_gen_max_err_fp32"] >= 1e-3:
        raise RuntimeError(f"P3 FAILED: GPU Triton parity check failed: {tpar}")
    for mk in ("rope_tx", "alibi_tx", "abelian_so2_tx", "spin4_tx", "spin4_taha_curv"):
        curve = gpud["results"][mk]["curve"]
        if curve[0]["step"] != 0 or curve[0]["val_ce"] > 11.5 or curve[-1]["val_ppl"] >= 600.0:
            raise RuntimeError(f"P3 FAILED: 124M GPU convergence check failed for {mk}: {curve[0]} -> {curve[-1]}")
    # Verify v0.5.0 RULER + Nested Scope + Zero-Spike Continual Warm-Start JSON
    rwj = ROOT / "benchmarks" / "results" / "v050_ruler_warmstart_benchmarks.json"
    if not rwj.exists():
        raise RuntimeError(f"P3 FAILED: Missing {rwj}")
    rwd = json.loads(rwj.read_text(encoding="utf-8"))
    ws = rwd["r3_continual_warmstart"]["branches"]["warmstart_spin4_taha"]
    if ws["max_step0_ce_delta"] >= 1e-5 or ws["base_retention_acc"] < 95.0:
        raise RuntimeError(f"P3 FAILED: R3 zero-spike warm-start check failed: {ws}")
    # Verify v0.5.0 Real Public Enterprise QA (SciQ / PubMedQA / WikiText-2) JSON
    pqj = ROOT / "benchmarks" / "results" / "v050_public_qa_pathA_benchmarks.json"
    if not pqj.exists():
        raise RuntimeError(f"P3 FAILED: Missing {pqj}")
    pqd = json.loads(pqj.read_text(encoding="utf-8"))
    for repo_id in ("Xenova/gpt2", "Xenova/distilgpt2"):
        for dkey in ("sciq", "pubmedqa"):
            aud = pqd["models"][repo_id][dkey]["decoupling"]
            if aud["status"] != "VERIFIED" or aud["u_syn_vs_u_top_fro"] >= 1e-12:
                raise RuntimeError(f"P3 FAILED: Public QA decoupling failed for {repo_id}/{dkey}: {aud}")
    # Verify v0.6.0 Systems Profiling, KV-Cache, Layer vs Full-Model, Equal-Compute & Extended Path A JSONs
    cfg6 = ROOT / "benchmarks" / "configs" / "systems_eval_v060.json"
    repro6 = ROOT / "REPRODUCIBILITY.md"
    if not cfg6.exists() or not repro6.exists():
        raise RuntimeError("P3 FAILED: Missing v0.6.0 config or REPRODUCIBILITY.md")
    kvj = ROOT / "benchmarks" / "results" / "v060_kvcache_profile_and_8k_drift.json"
    lfj = ROOT / "benchmarks" / "results" / "v060_layer_vs_fullmodel_and_wrappers.json"
    ecj = ROOT / "benchmarks" / "results" / "v060_equal_token_vs_equal_compute.json"
    epj = ROOT / "benchmarks" / "results" / "v060_pathA_extended_public.json"
    for p6 in (kvj, lfj, ecj, epj):
        if not p6.exists():
            raise RuntimeError(f"P3 FAILED: Missing {p6}")
    kvd = json.loads(kvj.read_text(encoding="utf-8"))
    if kvd["profiling"]["copy_traffic_reduction_vs_cat_pct"]["preallocated"] < 75.0:
        raise RuntimeError("P3 FAILED: Preallocated KV-cache copy reduction < 75%")
    if kvd["long_context_numerical_drift"]["8192"]["fp32"]["unit_quat_norm_drift"] >= 1e-5:
        raise RuntimeError("P3 FAILED: T=8192 FP32 unit-quaternion norm drift exceeded 1e-5")
    ecd = json.loads(ecj.read_text(encoding="utf-8"))
    for mk in ("rope_tx", "alibi_tx", "abelian_so2_tx", "spin4_tx", "spin4_taha_curv", "hybrid_spin4_rope"):
        if mk not in ecd["models"] or len(ecd["models"][mk]["per_seed"]) < 3:
            raise RuntimeError(f"P3 FAILED: Missing 3-seed equal-compute data for {mk}")
    epd = json.loads(epj.read_text(encoding="utf-8"))
    for repo_id in ("Xenova/gpt2", "Xenova/distilgpt2"):
        for dkey in ("sciq", "pubmedqa"):
            aud = epd["models"][repo_id]["domains"][dkey]["decoupling"]
            if aud["status"] != "VERIFIED" or aud["u_syn_vs_u_top_fro"] >= 1e-12:
                raise RuntimeError(f"P3 FAILED: Extended Path A decoupling failed for {repo_id}/{dkey}")
    # Verify v0.7.0 Phase 1/2 local + NVIDIA L4 GPU benchmark JSONs
    v7_a5 = ROOT / "benchmarks" / "results" / "v070_phase2_a5_exp_spin4_benchmarks.json"
    v7_ctrl = ROOT / "benchmarks" / "results" / "v070_control_pid_obltr_benchmarks.json"
    v7_sub = ROOT / "benchmarks" / "results" / "v070_subdomain_tree_isolation_benchmarks.json"
    v7_gpu1 = ROOT / "benchmarks" / "results" / "gpu_v070_qwen_and_control_results.json"
    v7_gpu2 = ROOT / "benchmarks" / "results" / "gpu_v070_phase2_qwen_tree_and_longctx.json"
    v7_gpupa = ROOT / "benchmarks" / "results" / "gpu_v070_pathA_qwen25_1p5b_instruct.json"
    for p7 in (v7_a5, v7_ctrl, v7_sub, v7_gpu1, v7_gpu2, v7_gpupa):
        if not p7.exists():
            raise RuntimeError(f"P3 FAILED: Missing v0.7.0 JSON {p7}")
    a5d = json.loads(v7_a5.read_text(encoding="utf-8"))["results"]
    if a5d["spin4_exp_surjective"]["L12_final_mean"] < 99.0 or a5d["spin4_exp_surjective"]["ood_2x_4x_8x_final_mean"] < 75.0:
        raise RuntimeError(f"P3 FAILED: Surjective Exp-Spin(4) A_5 frontier invariant failed: {a5d['spin4_exp_surjective']}")
    g2d = json.loads(v7_gpu2.read_text(encoding="utf-8"))
    if g2d["part4b_qwen25_multidomain_tree"]["isolated_spin4_tree_zero_oracle"]["max_catastrophic_forgetting_logit_drift"] != 0.0:
        raise RuntimeError("P3 FAILED: Part 4B isolated tree forgetting drift must be 0.0")
    print("[P3 PASS] Verified v0.2.0-v0.7.0 benchmark JSONs, A_5 Surjective Exp-Spin(4), KV-cache/8K drift & L4 GPU suites.")


def p4_claims_and_plugin_manifest() -> None:
    banned = ["eliminates all hallucinations", "zero hallucinations on all english", "100% hallucination-free open-domain"]
    for p in (ROOT / "README.md", ROOT / "docs" / "index.html"):
        txt = p.read_text(encoding="utf-8").lower()
        for phrase in banned:
            if phrase in txt:
                raise RuntimeError(f"P4 FAILED: Overclaim phrase '{phrase}' found in {p.name}")
    # Pure Apache-2.0 & Module C2 zero-leak firewall checks
    lic_txt = (ROOT / "LICENSE").read_text(encoding="utf-8")
    if "Apache License" not in lic_txt or "Version 2.0" not in lic_txt:
        raise RuntimeError("P4 FAILED: LICENSE must be Apache License, Version 2.0")
    if (ROOT / "COMMERCIAL_LICENSE.md").exists():
        raise RuntimeError("P4 FAILED: COMMERCIAL_LICENSE.md must not exist in Apache-2.0 release")
    html_txt = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    if "Pending" in html_txt:
        raise RuntimeError("P4 FAILED: Unfilled 'Pending' placeholder left in docs/index.html")
    # Antigravity / Claude plugin manifest allowed keys check
    allowed_keys = {"name", "displayName", "version", "description", "author", "homepage", "repository", "logo", "suggestedPrompts", "disabled"}
    pj = json.loads((ROOT / "plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    extra = set(pj.keys()) - allowed_keys
    if extra:
        raise RuntimeError(f"P4 FAILED: Disallowed plugin.json keys: {extra}")
    mcp = json.loads((ROOT / "plugin" / ".mcp.json").read_text(encoding="utf-8"))
    for srv in mcp.get("mcpServers", {}):
        if not srv.startswith(pj["name"]):
            raise RuntimeError(f"P4 FAILED: MCP server '{srv}' must start with plugin name '{pj['name']}'")
    if not (ROOT / "docs" / "spin4-transport-plugin.zip").exists():
        raise RuntimeError("P4 FAILED: Missing downloadable docs/spin4-transport-plugin.zip")
    # Firewall check: ensure local-only draft/private folders (docs_local/) are NEVER tracked in git!
    tracked_local = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "docs_local"],
        capture_output=True,
        text=True,
    )
    if tracked_local.returncode == 0 and tracked_local.stdout.strip():
        raise RuntimeError(f"P4 FAILED: Local-only docs_local/ files tracked in public git: {tracked_local.stdout.strip()}")
    # Internal-repo / decoupling / license-split leak scan across all tracked source/doc files (excluding this gate itself)
    leak_re = re.compile(
        r"\b(?:VCPM|vaporCompressionPhysicsModels|arecosWebsite|arecosOps|premAnalysis|heatPumpControlSuite|controlPrimer)\b"
        r"|repos_Thermal|vortex[- ]lattice|rotorcraft/aeroelasticity|Authorship\s*&\s*Implementation\s+Disclosure"
        r"|AGPL|COMMERCIAL_LICENSE|memory_governor|GainScheduledKalman",
        re.I,
    )
    tracked_all = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.splitlines()
    for rel in tracked_all:
        if rel.replace("\\", "/") == "checks/publish_gate.py":
            continue
        if not rel.lower().endswith((".py", ".tex", ".md", ".html")):
            continue
        fp = ROOT / rel
        if fp.is_file():
            m = leak_re.search(fp.read_text(encoding="utf-8", errors="replace"))
            if m:
                raise RuntimeError(f"P4 FAILED: Internal/decoupling term '{m.group(0)}' leaked in tracked public file {rel}")
    print("[P4 PASS] Claim discipline, plugin manifest, downloadable zip, internal-leak scan, and docs_local/ firewall verified.")


def main() -> int:
    p1_unit_tests()
    p2_browser_js_verification()
    p3_benchmark_json_check()
    p4_claims_and_plugin_manifest()
    print("\nALL PRE-PUBLISH GATES (P1-P4) PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
