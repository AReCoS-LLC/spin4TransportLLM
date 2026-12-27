# AReCoS LLC Commercial & Enterprise License Agreement

**Effective Software:** `spin4TransportLLM` (`spin4-transport-llm` v0.7.0 — Two Independent Product Paths: **Path A: Orthogonal LLM Wrappers** for teams deploying existing pretrained LLMs without retraining, and **Path B: Control-Theoretic Non-Commutative Clifford $\mathrm{Spin}(4) \cong \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R \to \mathrm{SO}(4)$ Paired Unit-Quaternion Frame-Transport Attention** with Surjective $\mathrm{SU}(2)$ Exponential Mapping, Delay-Robust Multi-Timescale LQR–OBLTR Dynamics, Strictly Isolated Sub-Subdomain Plant Banks, and Zero-Frame-Storage GPU SRAM GQA Recompute)  
**Patent Status:** **Patent Pending — U.S. Provisional Application No. 64/235,057 (Filed December 26, 2026, Ahmed Hussein)**  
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
| **Open-Source / Academic** | GNU AGPL-3.0 (`LICENSE`), PyTorch `Spin4FrameTransportAttention` / `Spin4TransformerBlock` / `Spin4SubdomainTreeAttention` / `hf_adapter` (`Qwen2` & `Gemma2`), Surjective `Exp-Spin(4)` ($A_5$ $100\%/99.7\%/89.7\%/54.0\%$), delay-robust multi-timescale LQR–OBLTR & PID servos, preallocated/paged `Spin4KVCache`, zero-frame-storage fused GPU SRAM MHA/GQA Triton kernels (measured on NVIDIA L4 against our own earlier frame-storing version, not against RoPE: `9.19×` faster / `−55.6%` VRAM MHA; `8.35×` faster / `−47.8%` VRAM GQA `G=7`), and complete GPU suites. | **Free (AGPL-3.0)** |
| **Paid Architectural Evaluation Pilot** | (1) Mutual NDA + zero-spike RoPE-to-$\mathrm{Spin}(4)$ warm-start wiring (`<1e-12` FP64 step-0 parity) into `Qwen2`, `Gemma2`, `Llama`, Megatron, or TorchTitan; (2) Strict parameter-matched GPU benchmark comparing `RoPE` / `Q+V LoRA` vs. `Spin(4)` LQR–OBLTR & isolated `Spin4SubdomainTree`; (3) Go/no-go engineering report on OOD reasoning, zero-forgetting multi-domain isolation, and measured GPU throughput. | **[Contact `info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20Paid%20Architectural%20Evaluation%20Pilot)** |
| **Commercial / Enterprise Architecture License** | Closed-source pretraining, proprietary fine-tuning, API serving, commercial patent license under **U.S. Provisional Application No. 64/235,057** (and subsequent non-provisional/PCT filings), and custom Triton/CUDA kernel optimization. | **[Contact `info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20Commercial%20Enterprise%20License)** |

---

## 2. Companion Engineering Verification Product by AReCoS LLC

- **Deterministic Engineering & Physics Verification (`orthogAndphysGuardLLM`):** 5-stage deterministic verifier with 32 governing physical laws, 7D SI dimensional algebra, Clifford `Cl(N,0)` same-unit component-role swap detection, CoolProp thermodynamics, REST API, and 5 MCP tools — [github.com/AReCoS-LLC/orthogAndphysGuardLLM](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM).

---

## 3. Contact for Licensing, NDAs & Custom Pilots

- **Email:** [`info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20Commercial%20License%20Inquiry)
- **Web:** [https://arecos.net](https://arecos.net)

---

*Copyright (c) 2026 Ahmed Hussein (AReCoS LLC). All rights reserved.*
