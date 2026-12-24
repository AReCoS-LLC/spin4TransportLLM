---
name: spin4-attention
description: Drop-in Non-Commutative Clifford Spin(4) / SO(4) Frame-Transport Attention assistant for PyTorch Transformers. Use when upgrading RoPE attention, checking Spin(4) isometry & step-0 RoPE equivalence, auditing parameter overhead, or mitigating nested-clause distractor hallucinations.
---

# Spin(4) Transport LLM Skill (AReCoS LLC)

Use the `spin4-transport` MCP server tools (`python -m spin4_transport mcp`) or the Python SDK (`spin4_transport`) to:

1. **Verify exact mathematical invariants** (`verify_spin4_invariants`):
   - Exact $\mathrm{SO}(4)$ orthogonality & $\det = +1$ (FP64 `< 1e-13`)
   - Exact isometry $\|U_t x\|_2 = \|x\|_2$ (zero residual erasure)
   - Exact clause open/close cancellation $q(\mathbf{u}) q(-\mathbf{u}) = 1$
   - Exact step-0 RoPE equivalence ($\mathrm{SO}(2) \times \mathrm{SO}(2) \subset \mathrm{SO}(4)$)
2. **Audit RoPE $\to$ Spin(4) migration overhead** (`audit_rope_to_spin4`):
   - Computes exact parameter overhead for any `(d_model, n_heads, d_ff, n_layers, vocab_size, bivector_rank)` without shrinking FFN capacity.
3. **Simulate nested-clause frame transport** (`simulate_clause_transport`):
   - Contrasts Abelian $\mathrm{SO}(2)$ RoPE linear phase drift against non-commutative $\mathrm{Spin}(4)$ clause push/pop isolation.
4. **Generate drop-in PyTorch blocks** (`generate_dropin_snippet`):
   - Emits a ready-to-train `Spin4TransformerBlock` with `W_up = 0` exact RoPE initialization.

## Quick Install
```bash
pip install git+https://github.com/AReCoS-LLC/spin4TransportLLM.git
```

## Licensing
- Free open-source evaluation & academic use: GNU AGPL-3.0.
- Commercial pretraining, proprietary serving, or enterprise pilots: contact `info@arecos.net`.
