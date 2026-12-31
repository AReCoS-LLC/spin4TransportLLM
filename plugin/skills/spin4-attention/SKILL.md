---
name: spin4-attention
description: Drop-in Non-Commutative Clifford Spin(4) / SO(4) Frame-Transport Attention assistant for PyTorch Transformers. Use when upgrading RoPE attention, checking Spin(4) isometry & step-0 RoPE equivalence, auditing parameter overhead, or mitigating nested-clause distractor hallucinations.
---

# Spin(4) Transport LLM Skill (AReCoS LLC)

Use the `spin4-transport` MCP server tools (`python -m spin4_transport mcp`) or the Python SDK (`spin4_transport`) to:

1. **Verify exact mathematical invariants** (`verify_spin4_invariants`):
   - Enforces strict numerical FP64 acceptance tolerances (`<= 1e-11` error, `>= 1e-3` non-commutativity) and returns `VERIFIED` or `FAILED` with per-check pass/fail status.
2. **Audit RoPE $\to$ Spin(4) migration overhead** (`audit_rope_to_spin4`):
   - Computes exact parameter overhead for any `(d_model, n_heads, d_ff, n_layers, vocab_size, bivector_rank)` without shrinking FFN capacity.
3. **Demonstrate nested-clause frame transport** (`simulate_clause_transport`):
   - Mathematical mechanism demonstration contrasting Abelian $\mathrm{SO}(2)$ RoPE linear phase drift vs. $\mathrm{Spin}(4)$ transport using explicit caller-supplied clause boundaries and exact inverse closing rotations (illustrates geometry; does not prove learned cancellation).
4. **Generate drop-in PyTorch blocks** (`generate_dropin_snippet`):
   - Emits a ready-to-train `Spin4TransformerBlock` with `W_up = 0` exact RoPE initialization (`from_rope_weights` zero-spike continual warm-start), optional direct-sum hybrid `n_spin4_heads` head partitioning, $O(1)$-frame `Spin4KVCache` incremental decoding, and arbitrary-length (`T > 2048 -> 128K+`) chunked Triton kernels.
5. **Closed-vocabulary schema curation & negation safety** (`reorganize_scrambled_sentence`, `curate_corpus_batch`):
   - Preserves negation tokens (`not`, `never`, `no`), runs do-support agreement rotors, and blocks silent negation-scope flips via `FLAG_NEGATION_SCOPE_AMBIGUOUS_DISAMBIGUATE_WITH_LLM`.
6. **Zero-oracle orthogonal subspace filtering, topic gating & Newton calibration** (`verify_subspace_filter_decoupling`):
   - Verifies exact Gram-Schmidt decoupling across Syntax, Topic, and Notch subspaces (`<= 1e-11`), LOO Fisher LDA orthogonal energy-ratio topic gating (`g_topic in [0, 1]`), zero-leakage convex Newton gain calibration (`calibrate_optimal_gain_newton`), and 1-line HuggingFace / vLLM `LogitsProcessor` wrappers (`as_torch_logits_processor`, `as_vllm_logits_processor`).

> **Scope note:** This plugin does not change Claude's or Gemini's own internal attention; architectural gains require training or fine-tuning models with `spin4_transport`.

## Quick Install
```bash
pip install git+https://github.com/AReCoS-LLC/spin4TransportLLM.git
```

## Licensing
- Permissive open-source license: **Apache-2.0** (`LICENSE`).
- Enterprise engineering verification & closed-loop memory governance: see `AReCoS-LLC/orthogAndphysGuardLLM` or contact `info@arecos.net`.
