# Free Universal Plugin — Claude, Gemini, VS Code, Cursor & Codex

Install the **free `spin4-transport-llm` MCP plugin + Agent Skill** in under 60 seconds to inspect $\mathrm{Spin}(4)$ mathematical invariants, audit RoPE-to-$\mathrm{Spin}(4)$ parameter overhead on your Transformer configs, run mathematical mechanism demonstrations, and generate drop-in PyTorch blocks directly inside your AI coding assistant.

> **Important scope clarification:** Installing this MCP plugin does **not** alter Claude's, Gemini's, or VS Code's own internal attention weights. Architectural benefits require training or fine-tuning your own PyTorch/GPU model using `spin4_transport` (`Spin4TransformerBlock`). The MCP plugin is a developer workbench for verifying invariants, auditing configs, and generating integration code.

## Step 1 — Install the Python Package (Required Once)
```bash
pip install git+https://github.com/AReCoS-LLC/spin4TransportLLM.git
```

## Step 2 — Add to Your Tool

### Claude Code (1-Command CLI or Plugin Directory)
```bash
claude mcp add spin4-transport-llm -- python -m spin4_transport mcp
```
Or point Claude Code directly at this repository's `plugin/` directory (includes `.claude-plugin/plugin.json`, `.mcp.json`, and `skills/spin4-attention/SKILL.md`).

### Claude Desktop
Add [`configs/claude_desktop_config.json`](configs/claude_desktop_config.json) to your `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "spin4-transport-llm": {
      "command": "python",
      "args": ["-m", "spin4_transport", "mcp"]
    }
  }
}
```

### Gemini CLI / Antigravity
Add [`configs/gemini_agy_mcp.json`](configs/gemini_agy_mcp.json) to your MCP config (`~/.gemini/settings.json` or Antigravity MCP settings) and optionally copy `skills/spin4-attention/SKILL.md` into your skills directory:
```json
{
  "mcpServers": {
    "spin4-transport-llm": {
      "command": "python",
      "args": ["-m", "spin4_transport", "mcp"]
    }
  }
}
```

### VS Code / Cursor / Codex
Copy [`configs/vscode_mcp.json`](configs/vscode_mcp.json) into `.vscode/mcp.json` (VS Code) or `.cursor/mcp.json` (Cursor), or add the `spin4-transport-llm` stdio server to Codex's `config.toml`:
```json
{
  "servers": {
    "spin4-transport-llm": {
      "type": "stdio",
      "command": "python",
      "args": ["-m", "spin4_transport", "mcp"]
    }
  }
}
```

## Included MCP Tools
| Tool | What It Does |
| :--- | :--- |
| `verify_spin4_invariants` | Runs live FP64 proofs of $\mathrm{SO}(4)$ isometry, $\det=+1$, clause cancellation, non-commutativity, and step-0 RoPE equivalence with strict numerical pass/fail thresholds (`VERIFIED` / `FAILED`). |
| `audit_rope_to_spin4` | Calculates exact parameter overhead and migration summary for any `(d_model, n_heads, d_ff, n_layers, vocab_size)` config. |
| `simulate_clause_transport` | Mathematical mechanism demonstration contrasting Abelian $\mathrm{SO}(2)$ RoPE linear drift vs. $\mathrm{Spin}(4)$ transport with explicit caller-supplied clause boundaries and exact inverse closing rotations. |
| `generate_dropin_snippet` | Emits clean, ready-to-train `Spin4TransformerBlock` PyTorch code (and `from_rope_weights` warm-start). |
| `reorganize_scrambled_sentence` | Evaluates exact Clifford $\mathrm{Cl}(N,0)$ structure; if `0.0` (scrambled), searches minimal-swap valid role reorganizations and preserves negation scope/cardinality (`VALID_AS_IS`, `REORGANIZED_UNIQUE`, `AMBIGUOUS_CANDIDATES`, `UNKNOWN_VOCABULARY`, `UNSUPPORTED_STRUCTURE`, or `GARBAGE_REJECTED`). |
| `curate_corpus_batch` | Batch-curates a corpus with optional custom JSON domain lexicon/templates and returns structured counts plus an audit-ready Markdown summary. |
| `verify_subspace_filter_decoupling` | Verifies exact Gram-Schmidt decoupling across Syntax, Topic, and Notch subspaces (`< 1e-11`), zero-oracle LOO Fisher LDA topic gating, and closed-loop anti-ringing damping. |
