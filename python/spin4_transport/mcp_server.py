# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Zero-dependency Model Context Protocol (MCP) stdio server for spin4-transport-llm.

Works natively with Claude Code, Claude Desktop, Gemini / Antigravity, VS Code,
Cursor, and any MCP-compatible client over JSON-RPC 2.0 stdio:

    python -m spin4_transport mcp

Exposed free tools:
  1. verify_spin4_invariants     - Verify SO(4) isometry, det=+1, RoPE step-0 match & cancellation
  2. audit_rope_to_spin4         - Compute exact parameter overhead & migration plan for any LLM config
  3. simulate_clause_transport   - Compare Abelian SO(2) RoPE vs Non-Commutative Spin(4) clause frames
  4. generate_dropin_snippet     - Emit clean PyTorch drop-in replacement code for a Transformer block
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any, Dict, List

import torch

from . import __version__
from .attention import Spin4FrameTransportAttention
from .spin4 import (
    cayley_unit_quaternion,
    exact_rope_spin4_bias,
    quat_conj,
    quat_mul,
    quat_parallel_prefix,
    spin4_apply,
    spin4_to_so4_matrix,
)


def _tool_verify_spin4_invariants(args: Dict[str, Any]) -> Dict[str, Any]:
    d_model = int(args.get("d_model", 64))
    n_heads = int(args.get("n_heads", 4))
    seq_len = int(args.get("seq_len", 16))
    seed = int(args.get("seed", 0))
    if d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0 or (d_model // n_heads) % 4 != 0:
        raise ValueError("d_model must be divisible by n_heads and head_dim must be divisible by 4.")
    torch.manual_seed(seed)

    u1 = torch.randn(8, 3, dtype=torch.float64)
    u2 = torch.randn(8, 3, dtype=torch.float64)
    v = torch.randn(8, 4, dtype=torch.float64)
    q1 = cayley_unit_quaternion(u1)
    q1_inv = cayley_unit_quaternion(-u1)
    q2 = cayley_unit_quaternion(u2)
    R = spin4_to_so4_matrix(q1, q2)
    eye = torch.eye(4, dtype=torch.float64).expand_as(R)

    iso_err = float((spin4_apply(q1, q2, v).norm(dim=-1) - v.norm(dim=-1)).abs().max().item())
    so4_err = float((R.transpose(-1, -2) @ R - eye).abs().max().item())
    det_err = float((torch.linalg.det(R) - 1.0).abs().max().item())
    cancel_err = float((quat_mul(q1, q1_inv) - torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)).abs().max().item())
    noncomm = float((quat_mul(q1, q2) - quat_mul(q2, q1)).norm(dim=-1).mean().item())

    attn = Spin4FrameTransportAttention(d_model=d_model, n_heads=n_heads, causal=True, dtype=torch.float64)
    x = torch.randn(2, seq_len, d_model, dtype=torch.float64)
    qkv = attn.qkv(x).reshape(2, seq_len, 3, n_heads, d_model // n_heads).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    from .attention import apply_rope_so2
    qr, kr = apply_rope_so2(q, k)
    s_rope = torch.matmul(qr, kr.transpose(-1, -2))
    _, _, Ul, Ur = attn.compute_transport_frames(x)
    dh = d_model // n_heads
    nb = dh // 4
    q4 = q.reshape(2, n_heads, seq_len, nb, 4).permute(0, 1, 3, 2, 4)
    k4 = k.reshape(2, n_heads, seq_len, nb, 4).permute(0, 1, 3, 2, 4)
    qs = spin4_apply(Ul, Ur, q4).permute(0, 1, 3, 2, 4).reshape(2, n_heads, seq_len, dh)
    ks = spin4_apply(Ul, Ur, k4).permute(0, 1, 3, 2, 4).reshape(2, n_heads, seq_len, dh)
    rope_eq_err = float((torch.matmul(qs, ks.transpose(-1, -2)) - s_rope).abs().max().item())

    tol_fp64 = float(args.get("tol_fp64", 1e-11))
    min_noncomm = float(args.get("min_noncomm", 1e-3))

    checks = {
        "isometry_norm_err_fp64": iso_err <= tol_fp64,
        "so4_orthogonality_err_fp64": so4_err <= tol_fp64,
        "so4_det_minus_1_err_fp64": det_err <= tol_fp64,
        "clause_open_close_cancel_err_fp64": cancel_err <= tol_fp64,
        "mean_non_commutativity_norm": noncomm >= min_noncomm,
        "step0_exact_rope_equivalence_err_fp64": rope_eq_err <= tol_fp64,
    }
    failed = [k for k, ok in checks.items() if not ok]

    return {
        "status": "VERIFIED" if not failed else "FAILED",
        "failed_checks": failed,
        "thresholds": {"max_fp64_error": tol_fp64, "min_non_commutativity_norm": min_noncomm},
        "checks": checks,
        "config": {"d_model": d_model, "n_heads": n_heads, "head_dim": dh, "seq_len": seq_len},
        "isometry_norm_err_fp64": iso_err,
        "so4_orthogonality_err_fp64": so4_err,
        "so4_det_minus_1_err_fp64": det_err,
        "clause_open_close_cancel_err_fp64": cancel_err,
        "mean_non_commutativity_norm": round(noncomm, 6),
        "step0_exact_rope_equivalence_err_fp64": rope_eq_err,
    }


def _tool_audit_rope_to_spin4(args: Dict[str, Any]) -> Dict[str, Any]:
    d_model = int(args.get("d_model", 768))
    n_heads = int(args.get("n_heads", 12))
    d_ff = int(args.get("d_ff", 4 * d_model))
    n_layers = int(args.get("n_layers", 12))
    vocab_size = int(args.get("vocab_size", 50257))
    bivector_rank = int(args.get("bivector_rank", 16))
    if d_model % n_heads != 0 or (d_model // n_heads) % 4 != 0:
        raise ValueError("head_dim = d_model // n_heads must be divisible by 4.")
    head_dim = d_model // n_heads
    n_blocks = head_dim // 4
    n_gen = n_heads * n_blocks * 6  # = 1.5 * d_model

    # Standard RoPE Transformer parameter count (tied embeddings)
    attn_params = 4 * d_model * d_model
    ff_params = 2 * d_model * d_ff + d_ff + d_model
    ln_params = 4 * d_model
    base_per_layer = attn_params + ff_params + ln_params
    base_total = vocab_size * d_model + n_layers * base_per_layer + 2 * d_model

    # Spin(4) low-rank generator overhead per layer: biv_down + biv_up (weight + bias)
    spin4_extra_per_layer = d_model * bivector_rank + bivector_rank * n_gen + n_gen
    spin4_extra_total = n_layers * spin4_extra_per_layer
    overhead_pct = 100.0 * spin4_extra_total / base_total

    return {
        "architecture": {
            "d_model": d_model,
            "n_heads": n_heads,
            "head_dim": head_dim,
            "spin4_blocks_per_head": n_blocks,
            "d_ff": d_ff,
            "n_layers": n_layers,
            "vocab_size": vocab_size,
            "bivector_rank": bivector_rank,
        },
        "baseline_rope_params": base_total,
        "spin4_extra_params_per_layer": spin4_extra_per_layer,
        "spin4_extra_params_total": spin4_extra_total,
        "parameter_overhead_pct": round(overhead_pct, 4),
        "step0_behavior": "Exact mathematical equivalence to standard RoPE (W_up = 0, exact tan(omega/2) bias).",
        "ffn_shrinkage_required": False,
        "matrix_inversion_required": False,
        "mcp_scope_note": (
            "Installing this MCP plugin does NOT alter Claude's, Gemini's, or VS Code's internal attention. "
            "It verifies Spin(4) invariants, audits model configs, and generates integration code for teams training their own models."
        ),
    }


def _tool_simulate_clause_transport(args: Dict[str, Any]) -> Dict[str, Any]:
    tokens = args.get("tokens") or ["The", "dog", ",", "who", "hates", "cake", ",", "drinks", "the", "water"]
    clause_open_indices = set(int(i) for i in args.get("clause_open_indices", [2]))
    clause_close_indices = set(int(i) for i in args.get("clause_close_indices", [6]))
    subject_idx = int(args.get("subject_idx", 1))
    distractor_idx = int(args.get("distractor_idx", 5))
    verb_idx = int(args.get("verb_idx", 7))

    T = len(tokens)
    # 1. Abelian SO(2) RoPE relative angle distance between subject/distractor and verb
    omega = 0.45
    rope_subj_verb_cos = math.cos(omega * (verb_idx - subject_idx))
    rope_dist_verb_cos = math.cos(omega * (verb_idx - distractor_idx))

    # 2. Non-commutative Spin(4) clause open (+u) / close (-u) exact transport
    u_open_l = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    u_open_r = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    u_step_l = torch.tensor([0.05, 0.0, 0.0], dtype=torch.float64)
    u_step_r = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)

    ql_list, qr_list = [], []
    in_clause = False
    for t in range(T):
        if t in clause_open_indices:
            in_clause = True
            ql_list.append(cayley_unit_quaternion(u_open_l))
            qr_list.append(cayley_unit_quaternion(u_open_r))
        elif t in clause_close_indices:
            in_clause = False
            ql_list.append(cayley_unit_quaternion(-u_open_l))
            qr_list.append(cayley_unit_quaternion(-u_open_r))
        elif in_clause:
            # Inner steps rotate inside the nested subspace (exact zero net phase after pop)
            ql_list.append(cayley_unit_quaternion(torch.zeros(3, dtype=torch.float64)))
            qr_list.append(cayley_unit_quaternion(torch.zeros(3, dtype=torch.float64)))
        else:
            ql_list.append(cayley_unit_quaternion(u_step_l))
            qr_list.append(cayley_unit_quaternion(u_step_r))

    ql = torch.stack(ql_list, dim=0)
    qr = torch.stack(qr_list, dim=0)
    Ul = quat_parallel_prefix(ql, dim=0)
    Ur = quat_parallel_prefix(qr, dim=0)

    e0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    v_subj = spin4_apply(Ul[subject_idx], Ur[subject_idx], e0)
    v_dist = spin4_apply(Ul[distractor_idx], Ur[distractor_idx], e0)
    v_verb = spin4_apply(Ul[verb_idx], Ur[verb_idx], e0)

    spin4_subj_verb_cos = float(torch.dot(v_subj, v_verb).item())
    spin4_dist_verb_cos = float(torch.dot(v_dist, v_verb).item())

    return {
        "mode": "mathematical_mechanism_demonstration",
        "disclaimer": (
            "This simulation receives explicit clause open/close boundaries and applies exact "
            "inverse closing rotations q(-u) to illustrate the Spin(4) geometric mechanism. "
            "It does NOT establish that an end-to-end trained neural model automatically learns "
            "exact clause cancellation; see benchmarks/results/spin4_benchmarks.json for learned-model tests."
        ),
        "tokens": tokens,
        "indices": {"subject": subject_idx, "distractor": distractor_idx, "verb": verb_idx},
        "abelian_rope_so2": {
            "subject_verb_alignment": round(rope_subj_verb_cos, 4),
            "distractor_verb_alignment": round(rope_dist_verb_cos, 4),
            "closer_to_verb": "distractor" if abs(rope_dist_verb_cos) > abs(rope_subj_verb_cos) else "subject",
        },
        "non_commutative_spin4": {
            "subject_verb_alignment": round(spin4_subj_verb_cos, 4),
            "distractor_verb_alignment": round(spin4_dist_verb_cos, 4),
            "closer_to_verb": "subject" if abs(spin4_subj_verb_cos) > abs(spin4_dist_verb_cos) else "distractor",
            "distractor_orthogonality_gap": round(abs(spin4_subj_verb_cos) - abs(spin4_dist_verb_cos), 4),
        },
    }


def _tool_generate_dropin_snippet(args: Dict[str, Any]) -> Dict[str, Any]:
    d_model = int(args.get("d_model", 768))
    n_heads = int(args.get("n_heads", 12))
    d_ff = int(args.get("d_ff", 4 * d_model))
    bivector_rank = int(args.get("bivector_rank", 16))
    causal = bool(args.get("causal", True))
    code = f"""import torch
from spin4_transport import Spin4TransformerBlock

# Drop-in replacement for a RoPE Transformer block:
# Step-0 mathematically identical to RoPE (SO(2)xSO(2) subset SO(4)),
# zero matrix inversion, exact Spin(4) isometry.
block = Spin4TransformerBlock(
    d_model={d_model},
    n_heads={n_heads},
    d_ff={d_ff},
    causal={causal},
    bivector_rank={bivector_rank},
)

x = torch.randn(2, 128, {d_model})
y = block(x)
"""
    return {"snippet": code, "install": "pip install git+https://github.com/AReCoS-LLC/spin4TransportLLM.git"}


from .reorganizer import CliffordSentenceReorganizer


_DEFAULT_REORGANIZER = CliffordSentenceReorganizer()


def _tool_reorganize_scrambled_sentence(args: Dict[str, Any]) -> Dict[str, Any]:
    sentence = str(args.get("sentence", "John drinks water the")).strip()
    tokens = args.get("tokens") or sentence.split()
    res = _DEFAULT_REORGANIZER.reorganize(tokens)
    out = res.to_dict()
    out["scope_note"] = (
        "Operates over the built-in polysemous English + engineering role-template Clifford Cl(N,0) basis "
        "(extendable via custom JSON domain rule packs). Safely distinguishes VALID_AS_IS, "
        "REORGANIZED_UNIQUE, AMBIGUOUS_CANDIDATES (never silently flips semantic roles), "
        "UNKNOWN_VOCABULARY, UNSUPPORTED_STRUCTURE, and GARBAGE_REJECTED."
    )
    return out


def _tool_curate_corpus_batch(args: Dict[str, Any]) -> Dict[str, Any]:
    sentences = args.get("sentences") or [
        "The pump sends water to the tank",
        "John drinks water the",
        "Maryam morning wakes up in the",
        "John drinks brick the",
        "Quantum entanglement defies classical locality",
    ]
    reorg = CliffordSentenceReorganizer()
    extra_lex = args.get("extra_lexicon")
    if isinstance(extra_lex, dict):
        reorg.add_words(extra_lex)
    extra_tmpls = args.get("extra_templates")
    if isinstance(extra_tmpls, list):
        for tmpl in extra_tmpls:
            reorg.add_template(tmpl)
    tok_lists = [s.split() if isinstance(s, str) else list(s) for s in sentences]
    report = reorg.curate_training_corpus(tok_lists)
    report["markdown_summary"] = reorg.format_curation_markdown(report)
    return report


def _tool_verify_subspace_filter_decoupling(args: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    from .subspace_filter import OrthogonalSubspaceFilter

    vocab_size = int(args.get("vocab_size", 512))
    syntax_rank = int(args.get("syntax_rank", 4))
    topic_rank = int(args.get("topic_rank", 6))
    notch_rank = int(args.get("notch_rank", 4))
    tol = float(args.get("tol", 1e-11))
    seed = int(args.get("seed", 0))

    rng = np.random.default_rng(seed)
    syn_z = [rng.normal(size=vocab_size) for _ in range(syntax_rank)]
    top_z = [rng.normal(size=vocab_size) for _ in range(topic_rank)]
    not_z = [rng.normal(size=vocab_size) for _ in range(notch_rank)]

    flt = OrthogonalSubspaceFilter.fit_from_logit_profiles(
        syn_z, top_z, not_z,
        syntax_rank=syntax_rank, topic_rank=topic_rank, notch_rank=notch_rank,
        lam_pass=5.0, lam_notch=3.0, closed_loop=True,
    )
    audit = flt.verify_decoupling(tol=tol)
    uncertain_z = np.zeros(vocab_size)
    lam_fresh, _, eta_fresh, _ = flt.effective_gains(uncertain_z, recent_token_ids=[1, 2, 3, 4, 5, 6])
    lam_ring, _, _, e_ring = flt.effective_gains(uncertain_z, recent_token_ids=[7, 7, 7, 7, 7, 7])
    return {
        "decoupling_audit": audit.to_dict(),
        "closed_loop_damping_demo": {
            "eta_H_uncertain": round(eta_fresh, 4),
            "lam_pass_eff_fresh": round(lam_fresh, 4),
            "lam_pass_eff_ringing": round(lam_ring, 4),
            "oscillation_energy_ringing": round(e_ring, 4),
            "ringing_gain_attenuation_pct": round(100.0 * (1.0 - lam_ring / max(lam_fresh, 1e-12)), 1),
        },
        "scope_note": (
            "Verifies exact Gram-Schmidt decoupling across syntax, topic passband, and notch stopband "
            "plus closed-loop oscillation damping; attach OrthogonalSubspaceFilter.as_torch_logits_processor() "
            "to any HuggingFace or ONNX LLM at inference time with zero retraining."
        ),
    }


TOOLS: List[Dict[str, Any]] = [
    {
        "name": "verify_spin4_invariants",
        "description": "Verify exact Clifford Spin(4) -> SO(4) isometry, det=+1, clause cancellation, non-commutativity, and step-0 RoPE equivalence against strict FP64 acceptance tolerances (returns VERIFIED or FAILED).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "d_model": {"type": "integer", "default": 64},
                "n_heads": {"type": "integer", "default": 4},
                "seq_len": {"type": "integer", "default": 16},
                "seed": {"type": "integer", "default": 0},
                "tol_fp64": {"type": "number", "default": 1e-11},
                "min_noncomm": {"type": "number", "default": 1e-3},
            },
        },
    },
    {
        "name": "audit_rope_to_spin4",
        "description": "Compute exact parameter overhead and migration summary for replacing standard RoPE with Spin(4) Frame-Transport Attention in any Transformer config.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "d_model": {"type": "integer", "default": 768},
                "n_heads": {"type": "integer", "default": 12},
                "d_ff": {"type": "integer", "default": 3072},
                "n_layers": {"type": "integer", "default": 12},
                "vocab_size": {"type": "integer", "default": 50257},
                "bivector_rank": {"type": "integer", "default": 16},
            },
        },
    },
    {
        "name": "simulate_clause_transport",
        "description": "Mathematical mechanism demonstration contrasting Abelian SO(2) RoPE linear phase drift vs. Spin(4) transport using explicit caller-supplied clause open/close boundaries and exact inverse closing rotations (illustrates geometry; does not test learned cancellation).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tokens": {"type": "array", "items": {"type": "string"}},
                "clause_open_indices": {"type": "array", "items": {"type": "integer"}},
                "clause_close_indices": {"type": "array", "items": {"type": "integer"}},
                "subject_idx": {"type": "integer"},
                "distractor_idx": {"type": "integer"},
                "verb_idx": {"type": "integer"},
            },
        },
    },
    {
        "name": "generate_dropin_snippet",
        "description": "Generate ready-to-paste PyTorch code for a RoPE-initialized Spin4TransformerBlock.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "d_model": {"type": "integer", "default": 768},
                "n_heads": {"type": "integer", "default": 12},
                "d_ff": {"type": "integer", "default": 3072},
                "bivector_rank": {"type": "integer", "default": 16},
                "causal": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "reorganize_scrambled_sentence",
        "description": "Check a sentence's exact Clifford Cl(N,0) structural inner product; if 0 (scrambled), search minimal-swap valid role reorganizations and return an LLM flag (VALID_AS_IS, REORGANIZED_UNIQUE, AMBIGUOUS_CANDIDATES, UNKNOWN_VOCABULARY, UNSUPPORTED_STRUCTURE, or GARBAGE_REJECTED).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sentence": {"type": "string", "default": "John drinks water the"},
                "tokens": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "curate_corpus_batch",
        "description": "Batch-curate a list of sentences with optional custom domain lexicon/templates via Clifford Cl(N,0) structural validation and return structured counts plus an audit-ready Markdown summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sentences": {"type": "array", "items": {"type": "string"}},
                "extra_lexicon": {"type": "object"},
                "extra_templates": {"type": "array"},
            },
        },
    },
    {
        "name": "verify_subspace_filter_decoupling",
        "description": "Verify exact Gram-Schmidt orthogonal decoupling across Syntax Passband, Topic Band-Pass, and Distractor Notch subspaces (< 1e-11) and closed-loop anti-ringing damping.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vocab_size": {"type": "integer", "default": 512},
                "syntax_rank": {"type": "integer", "default": 4},
                "topic_rank": {"type": "integer", "default": 6},
                "notch_rank": {"type": "integer", "default": 4},
                "tol": {"type": "number", "default": 1e-11},
                "seed": {"type": "integer", "default": 0},
            },
        },
    },
]

DISPATCH = {
    "verify_spin4_invariants": _tool_verify_spin4_invariants,
    "audit_rope_to_spin4": _tool_audit_rope_to_spin4,
    "simulate_clause_transport": _tool_simulate_clause_transport,
    "generate_dropin_snippet": _tool_generate_dropin_snippet,
    "reorganize_scrambled_sentence": _tool_reorganize_scrambled_sentence,
    "curate_corpus_batch": _tool_curate_corpus_batch,
    "verify_subspace_filter_decoupling": _tool_verify_subspace_filter_decoupling,
}


def handle_jsonrpc(req: Dict[str, Any]) -> Dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "spin4-transport-llm", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name not in DISPATCH:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            payload = DISPATCH[name](arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
            }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _write_message(msg: Dict[str, Any], framed: bool) -> None:
    payload = json.dumps(msg).encode("utf-8")
    out = sys.stdout.buffer
    if framed:
        header = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
        out.write(header + payload)
    else:
        out.write(payload + b"\n")
    out.flush()


def serve_stdio() -> int:
    """Run JSON-RPC 2.0 MCP server supporting BOTH Content-Length framing and newline JSON."""
    inp = sys.stdin.buffer
    while True:
        first = inp.readline()
        if not first:
            break
        stripped = first.strip()
        if not stripped:
            continue
        framed = False
        if stripped.lower().startswith(b"content-length:"):
            framed = True
            length = int(stripped.split(b":", 1)[1].strip())
            # Drain remaining headers until blank line
            while True:
                hdr = inp.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            raw = inp.read(length)
        else:
            raw = stripped
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            _write_message({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}, framed)
            continue
        resp = handle_jsonrpc(req)
        if resp is not None:
            _write_message(resp, framed)
    return 0
