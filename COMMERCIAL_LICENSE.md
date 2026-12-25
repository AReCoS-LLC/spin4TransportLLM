# AReCoS LLC Commercial & Enterprise License Agreement

**Effective Software:** `spin4TransportLLM` (`spin4-transport-llm` v0.5.0 — Two Independent Product Paths: **Path A: Orthogonal LLM Wrappers** for teams deploying existing pretrained LLMs without retraining, and **Path B: Clifford $\mathrm{Spin}(4) \cong \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R \to \mathrm{SO}(4)$ Paired Unit-Quaternion Frame-Transport Attention** for model-training teams)  
**Licensor:** AReCoS LLC (Ahmed Hussein) · [https://arecos.net](https://arecos.net) · [`info@arecos.net`](mailto:info@arecos.net)  
**License Model:** Dual License — `AGPL-3.0-only OR Commercial`

---

## 1. Two Independent Commercial Licensing Paths

### Path A — Orthogonal LLM Wrappers (Zero Retraining · Deployable Today Around Existing LLMs)
Designed for engineering, industrial, clinical, and enterprise teams deploying **existing pretrained LLMs** (HuggingFace `transformers`, ONNX Runtime, vLLM, or custom logit pipelines) without retraining model weights:
- **Closed-Loop & Taha–Gauss Fisher-Rao Least-Curvature Subspace Filter (`subspace_filter.py`):** Exact Gram-Schmidt + Fisher-metric Leray-Helmholtz Band-Pass/Notch `LogitsProcessor` for domain focus with minimal unrelated-task distortion and zero high-Q ringing.
- **Closed-Vocabulary Clifford $\mathrm{Cl}(N,0)$ Schema Reorganizer & Curation CLI (`reorganizer.py`):** Configurable JSON domain rule packs (`examples/hvac_domain_rules.json`), semantic-role preservation, and audit-ready JSON/Markdown batch curation reports for structured domain schemas *(strictly scoped to closed-vocabulary schemas, not open-domain English grammar)*.

| Wrapper Track | Scope & Deliverables | Licensing |
| :--- | :--- | :---: |
| **Open-Source / Evaluation** | GNU AGPL-3.0 (`LICENSE`), complete Python SDK, sample HVAC JSON rule pack, CLI, and 7-tool developer MCP workbench. | **Free (AGPL-3.0)** |
| **Commercial Wrapper License** | Closed-source API/SaaS/on-prem deployment free of AGPL-3.0, custom domain rule packs, Fisher-Rao filter calibration on your pretrained model, and support SLA. | **[Contact `info@arecos.net`](mailto:info@arecos.net?subject=AReCoS%20Orthogonal%20LLM%20Wrappers%20Commercial%20License)** |

---

### Path B — $\mathrm{Spin}(4)$ Frame-Transport Attention Architecture (For Foundation-Model & Training Teams)
Designed specifically for teams **training, continually pretraining, or fine-tuning their own Transformer weights** using paired unit quaternions $(q_L, q_R) \in \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R \to \mathrm{SO}(4)$ *(distinct from rigid-body $\mathrm{SE}(3)$ dual quaternions)*:

| Architecture Track | Scope & Concrete Deliverables | Licensing |
| :--- | :--- | :---: |
| **Open-Source / Academic** | GNU AGPL-3.0 (`LICENSE`), PyTorch `Spin4FrameTransportAttention` / `Spin4TransformerBlock`, direct-sum hybrid `n_spin4_heads`, $O(1)$ `Spin4KVCache`, exact $\mathrm{SU}(2)$ Lie-algebra adjoint backward pass, arbitrary-length (`T > 2048 -> 128K+`) Triton forward/backward kernels (verified live on NVIDIA Tesla T4 GPU: `1.76e-06` fwd / `1.72e-05` bwd FP32 parity, 5-model 124M WikiText-2 convergence), and `benchmarks/gpu_scaling_124m.py`. | **Free (AGPL-3.0)** |
| **Paid Architectural Evaluation Pilot** | (1) Mutual NDA + RoPE-to-$\mathrm{Spin}(4)$ warm-start wiring (`3.33e-16` FP64 step-0 parity) into Megatron, TorchTitan, or Hugging Face; (2) Strict parameter-matched GPU scaling comparison (`RoPE` vs. `Abelian SO(2)` vs. `Spin(4)` + Taha–Hertz least-curvature); (3) Go/no-go report on tokens-to-loss, OOD structural benchmarks, and measured GPU throughput. | **[Contact `info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20Paid%20Architectural%20Evaluation%20Pilot)** |
| **Commercial / Enterprise Architecture License** | Closed-source pretraining, proprietary fine-tuning, API serving, IP/patent coverage, and custom Triton/CUDA kernel optimization. | **[Contact `info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20Commercial%20Enterprise%20License)** |

---

## 2. Companion Engineering Verification Product by AReCoS LLC

- **Deterministic Engineering & Physics Verification (`orthogAndphysGuardLLM`):** 5-stage deterministic verifier with 32 governing physical laws, 7D SI dimensional algebra, Clifford `Cl(N,0)` same-unit component-role swap detection, CoolProp thermodynamics, REST API, and 5 MCP tools — [github.com/AReCoS-LLC/orthogAndphysGuardLLM](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM).

---

## 3. Contact for Licensing, NDAs & Custom Pilots

- **Email:** [`info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20Commercial%20License%20Inquiry)
- **Web:** [https://arecos.net](https://arecos.net)

---

*Copyright (c) 2026 Ahmed Hussein (AReCoS LLC). All rights reserved.*
