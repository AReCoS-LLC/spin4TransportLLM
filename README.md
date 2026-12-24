# Spin(4) Transport LLM (`spin4TransportLLM` v0.1.0)

**Non-Commutative Clifford $\mathrm{Spin}(4) \cong \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R \to \mathrm{SO}(4)$ Frame-Transport Attention — a zero-inversion, RoPE-initialized drop-in generalization of Abelian $\mathrm{SO}(2)$ RoPE built to lower structural hallucinations and improve out-of-distribution syntactic generalization alongside standard Transformers.**

*Ships with a pure-PyTorch SDK (`spin4_transport`), O(log T) associative dual-quaternion parallel prefix scan, automated mathematical invariant tests, reproducible CPU benchmarks, and a **free universal MCP plugin** for Claude Code, Claude Desktop, Gemini / Antigravity, VS Code, Cursor, and Codex.*

Developed by **Ahmed Hussein — [AReCoS LLC](https://arecos.net)** (`info@arecos.net`).

[![CI](https://github.com/AReCoS-LLC/spin4TransportLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/AReCoS-LLC/spin4TransportLLM/actions/workflows/ci.yml)
[![Dual License: AGPL-3.0 OR Commercial](https://img.shields.io/badge/license-AGPL--3.0%20OR%20Commercial-1F4E9E.svg)](COMMERCIAL_LICENSE.md)
[![Interactive Demo & Plugin](https://img.shields.io/badge/Live%20Studio-GitHub%20Pages-0F766E.svg)](https://arecos-llc.github.io/spin4TransportLLM/)
[![Free MCP Plugin](https://img.shields.io/badge/Free%20Plugin-Claude%20%7C%20Gemini%20%7C%20VS%20Code-14212A.svg)](plugin/README.md)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)

![Spin(4) Transport LLM Overview](docs/banner.png)

---

## 30-Second Install & Drop-In PyTorch Usage

```bash
git clone https://github.com/AReCoS-LLC/spin4TransportLLM.git
cd spin4TransportLLM
pip install -e .
```

```python
import torch
from spin4_transport import Spin4TransformerBlock

# Drop-in replacement for a standard RoPE Transformer block:
#   - Step-0 mathematically identical to RoPE (SO(2) x SO(2) subset SO(4), < 1e-11 FP64)
#   - Zero matrix inversion (dual-quaternion Spin(4) ~= SU(2)_L x SU(2)_R)
#   - Exact isometry (0% residual norm erasure) & zero FFN shrinkage
block = Spin4TransformerBlock(d_model=768, n_heads=12, d_ff=3072, causal=True, bivector_rank=16)

x = torch.randn(2, 128, 768)
y = block(x)
```

Verify every mathematical invariant locally in one command:
```bash
python -m spin4_transport verify
python checks/publish_gate.py
```

---

## Free Universal MCP Plugin (Claude, Gemini / Antigravity, VS Code, Cursor & Codex)

Install the package once (`pip install git+https://github.com/AReCoS-LLC/spin4TransportLLM.git`) and connect the zero-dependency JSON-RPC 2.0 `stdio` MCP server (`python -m spin4_transport mcp`, supporting both `Content-Length` and newline framing):

- **Claude Code (1-command):**
  ```bash
  claude mcp add spin4-transport-llm -- python -m spin4_transport mcp
  ```
- **Claude Desktop / Gemini / Antigravity / VS Code / Cursor / Codex:** Ready-to-copy JSON configs, agent `SKILL.md`, and downloadable `.zip` bundle live in [`plugin/`](plugin/README.md) and on the [live landing page](https://arecos-llc.github.io/spin4TransportLLM/#plugin).

| Free MCP Tool | Capability |
| :--- | :--- |
| `verify_spin4_invariants` | Live FP64 proofs of $\mathrm{SO}(4)$ isometry, $\det=+1$, clause cancellation, non-commutativity, and step-0 RoPE equivalence. |
| `audit_rope_to_spin4` | Exact parameter overhead (`< 0.3%` at 8B scale) and zero-FFN-shrinkage migration report for any Transformer config. |
| `simulate_clause_transport` | Contrasts Abelian $\mathrm{SO}(2)$ RoPE linear drift vs. non-commutative $\mathrm{Spin}(4)$ clause push/pop isolation on any English sentence. |
| `generate_dropin_snippet` | Emits clean, ready-to-train `Spin4TransformerBlock` PyTorch code. |

---

## Mathematical Formulation (First Principles, Zero Matrix Inversion)

Standard RoPE rotates pairs of coordinates in 2D Abelian $\mathrm{SO}(2)$ planes strictly by linear token index $m$. Because $\mathrm{SO}(2)$ is commutative, linear phase cannot push into a nested clause and cancel back cleanly on exit.

`spin4TransportLLM` generalizes RoPE to the exact double cover $\mathrm{Spin}(4) \cong \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R \xrightarrow{2:1} \mathrm{SO}(4)$:
1. **Rational Cayley unit quaternions (zero `linalg.solve`):** Given 6 input-dependent Clifford bivector generators $(\mathbf{u}_{L,t}, \mathbf{u}_{R,t}) \in \mathbb{R}^3 \times \mathbb{R}^3$ per 4D block,
   $$q(\mathbf{u}) = \frac{(1,\, u_1,\, u_2,\, u_3)}{\sqrt{1 + \|\mathbf{u}\|^2}} \in S^3 \cong \mathrm{SU}(2), \qquad R_{(q_L, q_R)}(v) = q_L \, v \, \bar{q}_R \in \mathrm{SO}(4).$$
2. **Exact isometry & clause push/pop cancellation:** $\|R(v)\|_2 = \|v\|_2$ identically (zero residual erasure) and $q(\mathbf{u}) q(-\mathbf{u}) = (1,0,0,0)$ identically.
3. **Associative $O(\log T)$ parallel prefix scan:** Cumulative frames $U_{L,t} = \prod_{k \le t} q_{L,k},\; U_{R,t} = \prod_{k \le t} q_{R,k}$ produce purely relative attention scores $\langle U_i q_i,\, U_j k_j \rangle = q_i^T (U_i^T U_j) k_j$.
4. **Exact step-0 RoPE inclusion ($\mathrm{SO}(2) \times \mathrm{SO}(2) \subset \mathrm{SO}(4)$):** Setting $W_{\text{up}} = 0$ and initializing $u_{L,1}^{(0)} = \tan((\omega_{2m+1}+\omega_{2m})/2),\; u_{R,1}^{(0)} = \tan((\omega_{2m+1}-\omega_{2m})/2)$ makes step 0 mathematically identical to standard RoPE (`< 1e-11` FP64 error).

---

## Verified Reproducible Benchmarks (Zero Oracle, 3 Seeds, CPU)

All metrics below match [`benchmarks/results/spin4_benchmarks.json`](benchmarks/results/spin4_benchmarks.json) verbatim (`python benchmarks/run_all_benchmarks.py`, Python `3.13.2`, PyTorch `2.16.0+cpu`, `torch.set_num_threads(1)`).

### 1. No-Shortcut English Role-Swap, Relative Clauses, Depth-2 & Fronted-Clause OOD
| Regime | Variant | Params | Unseen ID Mix | OOD Depth-2 Center | **OOD Fronted Clause** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `N = 120` | `abs_tx` | 45,264 | 99.0% ± 1.4% | 73.7% ± 34.8% | 10.2% ± 14.4% |
| `N = 120` | `rope_tx` ($\mathrm{SO}(2)$) | 44,112 | 72.2% ± 7.4% | 38.8% ± 8.2% | 45.8% ± 5.9% |
| `N = 120` | **`spin4_tx` (Zero Oracle)** | 47,136 | **86.7% ± 18.9%** | **54.7% ± 31.4%** | 22.5% ± 21.9% |
| `N = 360` | `abs_tx` | 45,264 | 100.0% ± 0.0% | 76.5% ± 24.3% | **0.0% ± 0.0%** |
| `N = 360` | `rope_tx` ($\mathrm{SO}(2)$) | 44,112 | 93.6% ± 6.1% | 65.2% ± 25.9% | 25.2% ± 10.2% |
| `N = 360` | **`spin4_tx` (Zero Oracle)** | 47,136 | 88.4% ± 16.3% | 46.0% ± 15.7% | **57.5% ± 10.1% (`2.28×` RoPE)** |

### 2. Scarce-Data Nested-Clause Distractor Hallucination (Zero Hard Mask)
| Regime | Variant | Params | Unseen ID Exact / Halluc. | **OOD Long-Clause Exact** | **OOD Long-Clause Halluc.** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `N = 60` | `abs_tx` | 43,008 | 87.1% / 4.9% | 31.8% ± 14.4% | 61.4% ± 8.9% |
| `N = 60` | `rope_tx` ($\mathrm{SO}(2)$) | 41,856 | 83.9% / 3.2% | 25.0% ± 9.8% | 63.6% ± 8.9% |
| `N = 60` | **`spin4_tx` (Zero Oracle)** | 44,880 | 74.7% / 7.5% | **32.6% ± 11.3%** | **61.0% ± 11.2%** |
| `N = 140` | `abs_tx` | 43,008 | 100.0% / 0.0% | 36.7% ± 12.9% | 55.3% ± 3.9% |
| `N = 140` | `rope_tx` ($\mathrm{SO}(2)$) | 41,856 | 100.0% / 0.0% | 25.0% ± 12.3% | 66.7% ± 7.8% |
| `N = 140` | **`spin4_tx` (Zero Oracle)** | 44,880 | 99.7% / 0.0% | **52.7% ± 19.7% (`2.1×` RoPE)** | **41.3% ± 12.8% (`−25.4 pts`)** |

### 3. Real Open-Domain English (`TinyStories`, `V = 1024`, `<UNK> = 1.74%` train / `8.97%` val, Zero Oracle)
| Variant | Params | Best Val PPL | Ep 2 | Ep 4 | Ep 6 | Ep 8 | Ep 12 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `abs_tx` | 137,088 | 45.55 ± 0.91 | 129.61 | 64.59 | 48.38 | 45.55 | 56.30 |
| `rope_tx` ($\mathrm{SO}(2)$) | 135,936 | **36.63 ± 0.24** | 70.45 | 43.09 | 36.63 | 37.89 | 53.69 |
| **`spin4_tx` (Zero Oracle)** | 138,960 | 37.84 ± 0.27 | 71.18 | 43.57 | 37.84 | 39.97 | 56.83 |

### 4. Honest Operating Boundaries & Roadmap
- **Open-domain perplexity:** On 16k real `TinyStories` tokens, `spin4_tx` cuts perplexity by `−16.9%` vs `abs_tx` (`37.84` vs `45.55`) and tracks `rope_tx` within `0.48–0.73` PPL early in training, while `rope_tx` edges ahead by `1.21` PPL at peak epoch 6.
- **Scope of hallucination reduction:** `Spin(4)` reduces *syntactic and nested-clause distractor hallucinations* inside neural attention; it does **not** by itself verify factual world knowledge or physical conservation laws. For deterministic engineering/physics verification around existing LLMs, see our companion repo **[`orthogAndphysGuardLLM`](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM)**.
- **Eager PyTorch throughput:** On 1-thread CPU (`B=16, T=64, D=128, H=4`), the eager Python `Spin(4)` block runs in `592.96 ms` vs `75.74 ms` for `RoPE` (`169.02 ms` for a naive `4×4` Cayley solve alone). Fused Triton/CUDA kernels and 124M+ GPU scaling curves are the primary production engineering milestone.

---

## Commercial & Enterprise Licensing

`spin4TransportLLM` is dual-licensed by **[AReCoS LLC](https://arecos.net)** (`AGPL-3.0-only OR Commercial`). Full terms are in [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).

| Track | Scope | Licensing |
| :--- | :--- | :---: |
| **Open-Source / Academic Evaluation** | GNU AGPL-3.0 (`LICENSE`), PyTorch SDK, Free MCP Plugin & Benchmarks | **Free** |
| **Enterprise Evaluation Pilot** | Scoped NDA GPU evaluation, HF / TorchTitan wiring & joint OOD benchmark | **[Contact `info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20Enterprise%20Evaluation%20Pilot)** |
| **Commercial / Enterprise License** | Closed-source pretraining, proprietary APIs/serving, IP/patent coverage & custom CUDA/Triton roadmap | **[Contact `info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20Commercial%20Enterprise%20License)** |

---

*Copyright (c) 2026 Ahmed Hussein (AReCoS LLC).*
