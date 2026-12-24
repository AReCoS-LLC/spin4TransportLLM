# Spin(4) Transport LLM (`spin4TransportLLM` v0.2.0)

**Non-Commutative Clifford $\mathrm{Spin}(4) \cong \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R \to \mathrm{SO}(4)$ Frame-Transport Attention — a zero-inversion, RoPE-initialized drop-in generalization of Abelian $\mathrm{SO}(2)$ RoPE showing promising gains on selected structural-generalization tasks, paired with a strict parameter-matched Abelian ablation, fused Triton GPU kernel, 124M GPU scaling harness, Clifford $\mathrm{Cl}(N,0)$ input reorganizer, and free developer MCP workbench.**

Developed by **Ahmed Hussein — [AReCoS LLC](https://arecos.net)** (`info@arecos.net`).

[![CI](https://github.com/AReCoS-LLC/spin4TransportLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/AReCoS-LLC/spin4TransportLLM/actions/workflows/ci.yml)
[![Dual License: AGPL-3.0 OR Commercial](https://img.shields.io/badge/license-AGPL--3.0%20OR%20Commercial-1F4E9E.svg)](COMMERCIAL_LICENSE.md)
[![Interactive Studio & Plugin](https://img.shields.io/badge/Live%20Studio-GitHub%20Pages-0F766E.svg)](https://arecos-llc.github.io/spin4TransportLLM/)
[![Free MCP Workbench](https://img.shields.io/badge/Free%20MCP-Claude%20%7C%20Gemini%20%7C%20VS%20Code-14212A.svg)](plugin/README.md)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)

![Spin(4) Transport LLM Overview](docs/banner.png)

---

## 30-Second Install, Drop-In PyTorch & RoPE Warm-Start

```bash
git clone https://github.com/AReCoS-LLC/spin4TransportLLM.git
cd spin4TransportLLM
pip install -e .
```

```python
import torch
from spin4_transport import Spin4FrameTransportAttention, Spin4TransformerBlock

# 1. Drop-in Transformer block (step-0 identical to RoPE, zero matrix inversion, SDPA-backed)
block = Spin4TransformerBlock(d_model=768, n_heads=12, d_ff=3072, causal=True, bivector_rank=16)
y = block(torch.randn(2, 128, 768))

# 2. Strict parameter-matched Abelian SO(2)xSO(2) ablation (isolates non-commutativity)
ab_block = Spin4TransformerBlock(d_model=768, n_heads=12, d_ff=3072, causal=True, bivector_rank=16, abelian_only=True)

# 3. Warm-start from pretrained RoPE QKV & out weights (exact 3.33e-16 FP64 fidelity at step 0!)
attn = Spin4FrameTransportAttention.from_rope_weights(qkv_weight, out_weight, n_heads=12, causal=True)
```

Verify every mathematical invariant, MCP check, and browser JS test locally:
```bash
python -m spin4_transport verify
python checks/publish_gate.py
```

---

## What's New in v0.2.0

1. **Saddle-Free Bounded Lie-Algebra Residual (`attention.py`):** Replaced `F.silu` with $\text{gen}_t = \mathbf{b}_{\text{RoPE}} + \alpha \tanh(W_{\text{up}}(W_{\text{down}} x_t))$ (`W_down` orthonormal, `W_up = 0`, $\tanh'(0)=1$), eliminating the v0.1.0 Depth-2 regression (`46.0% → 85.0%`) while preserving `< 1e-11` FP64 step-0 RoPE equivalence.
2. **Strict Parameter-Matched Non-Commutativity Ablation (`abelian_only=True`):** Isolates the 4 non-commutative $\mathrm{Spin}(4)$ cross-planes from extra learned parameters (`47,136` vs `47,136` params) while boosting `rope_tx` FFN width so `rope_tx` has $\ge$ `spin4_tx` parameters.
3. **Fused Triton GPU Kernel & 124M GPU Scaling Harness:** [`python/spin4_transport/triton_kernel.py`](python/spin4_transport/triton_kernel.py) implements single-pass GPU SRAM `tl.associative_scan` dual-quaternion transport (with batched PyTorch fallback that cut CPU SDPA latency by `−46.6%`, `593 ms → 316 ms`); [`benchmarks/gpu_scaling_124m.py`](benchmarks/gpu_scaling_124m.py) runs GPT-2 124M BF16/`torch.compile` scaling curves with the real 50,257-token GPT-2 BPE tokenizer.
4. **Clifford $\mathrm{Cl}(N,0)$ Scrambled-Sentence Reorganizer (`reorganizer.py`):** Recovers scrambled inputs (`"John drinks water the"` → `"John drinks the water"`, `+1.0`, `1` swap) via minimal-swap role search, explicitly flags tied ambiguities (`AMBIGUOUS_CANDIDATES`), and rejects unrecoverable garbage (`GARBAGE_REJECTED`).
5. **Hardened MCP Workbench (`mcp_server.py`):** Adds strict FP64 numerical acceptance tolerances (`VERIFIED`/`FAILED`) to `verify_spin4_invariants`, explicitly labels `simulate_clause_transport` as a mathematical mechanism demonstration with caller-supplied boundaries, and adds the 5th tool `reorganize_scrambled_sentence`.

---

## Free Developer MCP Workbench (Claude, Gemini / Antigravity, VS Code, Cursor & Codex)

> **Scope clarification:** Installing this MCP plugin does **not** alter Claude's, Gemini's, or VS Code's own internal attention weights. Architectural benefits require training or fine-tuning your own model weights with `spin4_transport`. The MCP server is a developer workbench for verifying invariants, auditing configs, running mechanism/reorganizer demos, and generating PyTorch/Triton integration code.

```bash
pip install git+https://github.com/AReCoS-LLC/spin4TransportLLM.git
claude mcp add spin4-transport-llm -- python -m spin4_transport mcp
```
Configs for Claude Desktop, Gemini / Antigravity, VS Code, Cursor, and Codex + downloadable `.zip` live in [`plugin/`](plugin/README.md) and on the [live landing page](https://arecos-llc.github.io/spin4TransportLLM/#plugin).

---

## Verified v0.2.0 Benchmarks (Strict Parameter Parity, Abelian Ablation, Per-Seed Logs)

Reproduce via `python benchmarks/run_all_benchmarks.py` (auto-downloads `Xenova/gpt2` tokenizer & `TinyStories` via Hugging Face Hub; pass `--offline` for local cache). Full per-seed results and representative failure examples are committed verbatim in [`benchmarks/results/spin4_benchmarks.json`](benchmarks/results/spin4_benchmarks.json) (Python `3.13.2`, PyTorch `2.16.0+cpu`, `torch.set_num_threads(1)`, 3 seeds).

### 1. Parameter-Matched OOD Syntax + Non-Commutativity Ablation (`N = 360`, 3 Seeds)
| Variant | Params | Unseen ID Mix | OOD Depth-2 Center | **OOD Fronted Clause** |
| :--- | :---: | :---: | :---: | :---: |
| `abs_tx` *(boosted FFN)* | 48,368 | 100.0% ± 0.0% | 80.3% ± 20.8% | **0.0% ± 0.0%** |
| `rope_tx` *(boosted FFN ≥ Spin(4))* | 47,216 | 95.4% ± 6.4% | 79.5% ± 26.2% | 26.0% ± 19.4% |
| `abelian_so2_tx` *(exact param match, commutative only)* | 47,136 | 93.2% ± 7.6% | **88.0% ± 14.5%** | **24.8% ± 14.4%** |
| **`spin4_tx` *(non-commutative $\mathrm{Spin}(4)$)*** | **47,136** | **97.6% ± 3.2%** | 85.0% ± 14.9% | **45.3% ± 21.7% (`1.83×` Abelian)** |

*Isolating non-commutativity:* Adding input-dependent Abelian parameters alone (`abelian_so2_tx`) produced **zero** gain on OOD fronted clauses (`24.8%` vs. `26.0%` RoPE), whereas enabling the 4 non-commutative $\mathrm{Spin}(4)$ cross-planes jumped OOD fronted accuracy to **`45.3%`** (`+20.5 pts`) and lifted ID accuracy (`97.6% ± 3.2%`).

### 2. Parameter-Matched Nested-Clause Distractor Hallucination (`N = 140`, Zero Hard Mask, 3 Seeds)
| Variant | Params | Unseen ID Exact / Halluc. | OOD Long-Clause Exact | OOD Long-Clause Halluc. |
| :--- | :---: | :---: | :---: | :---: |
| `abs_tx` | 46,112 | 100.0% / 0.0% | 32.2% ± 10.8% | 57.6% ± 5.4% |
| `rope_tx` *(boosted FFN ≥ Spin(4))* | 44,960 | 99.7% / 0.0% | 37.5% ± 14.9% | 56.1% ± 7.6% |
| **`abelian_so2_tx` *(exact param match, commutative)*** | **44,880** | **100.0% / 0.0%** | **48.9% ± 7.0%** | **48.1% ± 4.4%** |
| `spin4_tx` *(non-commutative $\mathrm{Spin}(4)$)* | 44,880 | 100.0% / 0.0% | 44.7% ± 4.8% | 54.5% ± 4.6% |

*Honest ablation finding:* On Bench 2 (inserted distractor clause with fixed outer SVO order), **both** data-dependent transport variants (`abelian_so2_tx` `48.9%` and `spin4_tx` `44.7%`) outperform fixed-frequency `rope_tx` (`37.5%`), with `abelian_so2_tx` edging out `spin4_tx` — showing that simple distractor skipping benefits primarily from **data-dependent phase gating**, whereas **unseen clause reordering (`Bench 1 Fronted`) specifically requires non-commutativity**.

### 3. Real Open-Domain `TinyStories` with Standard GPT-2 BPE Tokenizer (20k BPE Tokens, 3 Seeds)
| Variant | Params | Best Val PPL | Ep 2 | Ep 6 | Ep 12 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `abs_tx` | 91,040 | 53.36 ± 0.09 | 269.38 | 76.87 | 53.36 |
| `rope_tx` *(boosted FFN ≥ Spin(4))* | 89,888 | **42.41 ± 1.16** | **205.47** | **52.15** | 42.77 |
| `abelian_so2_tx` *(exact param match)* | 89,808 | 42.70 ± 0.03 | 218.13 | 53.43 | **42.70** |
| `spin4_tx` *(non-commutative $\mathrm{Spin}(4)$)* | 89,808 | 43.95 ± 0.16 | 212.40 | 53.37 | 43.95 |

### 4. SDPA CPU Latency, GPT-2 768d Warm-Start & Honest Boundaries
- **CPU SDPA Latency (`B=16, T=64, D=128, H=4`, 1-thread CPU):** `Spin(4)` dropped `−46.6%` from v0.1.0 (`592.96 ms → 316.45 ms`, now `5.12×` RoPE's `61.77 ms`). GPU deployment requires the Triton/CUDA fused kernel (`triton_kernel.py` forward provided; fused backward + 124M GPU scaling run via `benchmarks/gpu_scaling_124m.py` is the next hardware milestone).
- **GPT-2 124M (`d=768, H=12`) Warm-Start Fidelity:** `Spin4FrameTransportAttention.from_rope_weights(...)` reproduces exact RoPE outputs to **`3.33e-16`** max abs error in FP64.
- **Honest scope:** These are small-scale CPU experiments (`45k–91k` params, 3 seeds) demonstrating **promising gains on selected structural-generalization tasks**, not yet large-model pretraining superiority. For an immediately deployable deterministic engineering/physics verifier around existing LLMs, see **[`orthogAndphysGuardLLM`](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM)**.

---

## Commercial Licensing (Paid Architectural Evaluation for Model-Training Teams)

`spin4TransportLLM` is dual-licensed by **[AReCoS LLC](https://arecos.net)** (`AGPL-3.0-only OR Commercial`). Full terms and defined deliverables are in [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).

| Track | Scope | Licensing |
| :--- | :--- | :---: |
| **Open-Source / Academic** | GNU AGPL-3.0 (`LICENSE`), PyTorch SDK, Triton reference kernel, MCP Workbench & Benchmarks | **Free** |
| **Paid Architectural Evaluation Pilot** | Defined deliverables & go/no-go GPU scaling benchmark (`RoPE` vs `Abelian` vs `Spin(4)`) on your corpus | **[Contact `info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20Paid%20Architectural%20Evaluation%20Pilot)** |
| **Commercial / Enterprise License** | Closed-source pretraining/serving, IP/patent coverage & fused Triton/CUDA backward+forward kernel | **[Contact `info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20Commercial%20Enterprise%20License)** |

---

*Copyright (c) 2026 Ahmed Hussein (AReCoS LLC).*
