# Spin(4) Transport LLM (`spin4TransportLLM` — Apache-2.0)

**Surjective $\mathrm{Spin}(4) \cong \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R \to \mathrm{SO}(4)$ frame-transport attention for formal state tracking and long-context sequence modeling — a drop-in, exactly RoPE-warm-started positional transport with fused Triton SRAM kernels, evaluated against official `FLA 0.6.2` PaTH, RoPE, YaRN, ALiBi, NoPE, and DeltaNet under preregistered tests.**

Developed by **Ahmed Hussein — [AReCoS LLC](https://arecos.net)** (`info@arecos.net`).  
**License:** **Apache License, Version 2.0 (`LICENSE`)** — permissive open-source license for research, pretraining, and commercial deployment.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-1F4E9E.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25667835.svg)](https://doi.org/10.5281/zenodo.25667835)
[![CI](https://github.com/AReCoS-LLC/spin4TransportLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/AReCoS-LLC/spin4TransportLLM/actions/workflows/ci.yml)
[![v0.8.3 Paper PDF](https://img.shields.io/badge/v0.8.3%20Paper-Spin4ControlLLM__ArXiv__2026-B42318.svg)](paper/Spin4ControlLLM_ArXiv_2026.pdf)
[![Colab v0.7.0 L4 GPU Suite](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AReCoS-LLC/spin4TransportLLM/blob/main/notebooks/spin4_v070_qwen_and_control_colab.ipynb)
[![Interactive Studio & Plugin](https://img.shields.io/badge/Live%20Studio-GitHub%20Pages-0F766E.svg)](https://arecos-llc.github.io/spin4TransportLLM/)
[![Free 7-Tool MCP](https://img.shields.io/badge/Free%20MCP-Claude%20%7C%20Gemini%20%7C%20VS%20Code-14212A.svg)](plugin/README.md)

---

## Latest Verified Results (`v0.9.3`–`v0.9.5` & `Item 4/4b`, NVIDIA L4)

> **Scale Disclosure:** All `v0.9.0`–`v0.9.5` real-Python models are `29.94M` total parameters (`19.30M` tied vocab/LM head `50,257 × 384` + `10.64M` non-embedding 6-layer Transformer body) trained on `100M` tokens (`codeparrot-clean`, permissive SPDX filter, SHA-256 locked splits). Do not extrapolate these results to production-scale foundation models without larger-scale testing.
>
> **In Progress (`v0.9.6`):** Full `n = 8` evaluation of `FoX-Spin(4)` (`Exp-Spin(4)` + scalar forgetting gate) and its parameter-matched `Pure FoX` (`nope_forget`) control is currently in progress; no `n = 8` claims are made until both runs complete and pass independent statistical audit.

### 1. Real-Python 8-Seed Baselines & Stage-1 Ablations (`v0.9.0`–`v0.9.5`)
Raw JSONs: [`v090_phase_a_real_code.json`](benchmarks/results/v090_phase_a_real_code.json), [`v092_gated_decoupled_exp_spin4.json`](benchmarks/results/v092_gated_decoupled_exp_spin4.json), [`v093_item1_missing_baselines.json`](benchmarks/results/v093_item1_missing_baselines.json), [`v094_aggregate.json`](benchmarks/results/v094_aggregate.json), [`v095_aggregate.json`](benchmarks/results/v095_aggregate.json).

| Arm | Seeds (`n`) | `1×` PPL | `4× d≥3` Delim | `4×` AST Scope | Train `tok/s` | Status / Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v090_rope_cold` (`6/6` RoPE) | 8 | `4.370` | `14.94%` | `9.05%` | `71.3k` | Archived baseline |
| `v093_nope` (`6/6` NoPE) | 8 | `5.545` | `26.27%` | `13.28%` | `74.6k` | Archived baseline |
| `v093_rope_yarn` (Zero-Shot YaRN) | 8 | **`4.291`** | `57.54%` | `36.41%` | `71.8k` | Archived baseline |
| `v092_exp_spin4` (`r=16`, no conv) | 8 | `4.5069` | `65.04%` | `36.71%` | `60.2k` | Best prior `n=8` `Exp-Spin(4)` |
| `v093_alibi` (`6/6` ALiBi) | 8 | `4.336` | `65.64%` | `36.52%` | `71.5k` | Matches/beats `v0.9.2` |
| **`v093_fla_path_conv` (Official `FLA 0.6.2`)** | **8** | `4.3035` | **`66.47%`** | **`39.19%`** | `59.3k` | **Best `n=8` real-code baseline** |
| `v094_so4_ms_iso_conv` (`π/32` clocks) | 3 | `4.4504` | `46.71%` | `25.25%` | `45.4k` | Stopped on 3-seed gate (`π/32` slow-clock `4×` collapse; confirmed `2.18×` delimiter gate selectivity) |
| `v094_pin4_ms_iso_conv` (Hard-STE `Pin(4)`) | 3 | `10.5364` | `37.05%` | `12.48%` | `44.9k` | **Permanently retired** (disconnected $O(4)$ flips scramble prefix products under SGD) |
| `v095_so4_uniform_conv_r16` (`LR=1.5e-3`) | 3 | `4.6456` | `64.70%` | `37.14%` | `49.8k` | Stopped on locked 3-seed gate |
| `v095_so4_uniform_conv_r64` (`LR=1.0e-3`) | 3 | `4.4019` | `64.24%` | `37.98%` | `49.7k` | Stopped on locked 3-seed gate (`-0.105` PPL and `+1.27 pp` scope vs `v0.9.2`; `+1.46 pp` scope vs `ALiBi`) |

### 2. Long-Context `32K` Triton Systems & Fused `T=1` Decode (`Item 4 + Item 4b`, NVIDIA L4 BF16)
Raw JSONs: [`item4_longctx_systems_l4.json`](benchmarks/results/item4_longctx_systems_l4.json), [`item4b_decode_l4.json`](benchmarks/results/item4b_decode_l4.json), [`v094_parity_gate.json`](benchmarks/results/v094_parity_gate.json).
- **Triton SRAM Recompute Parity (`15/15` PASS):** `<= 2.08e-5` fwd / `<= 2.82e-6` rel bwd; fused `T=1` decode `<= 1.86e-6` vs FP64.
- **`T = 32,768` Prefill & Train (`6L, d=384`):** Chunked `Exp-Spin(4)` reaches **`151.5k tok/s`** prefill (**`+47.8%`** faster than official `FLA 0.6.2 PaTH +conv` `102.5k`, `86.4%` of `RoPE+FA` `175.4k`) and **`40.9k tok/s`** fwd+bwd (**`+50.5%`** faster than `FLA-PaTH +conv` `27.2k`, `88.1%` of `RoPE+FA` `46.4k`).
- **Fused `T = 1` KV-Cache Decode (`64` steps, `18,432 B` `O(1)` transport state):** Runs at **`6.19 / 6.25 / 6.20 ms/tok`** across `2K / 8K / 32K` — a **`3.6×` speedup** over prior eager `Exp-Spin(4)` decode (`22.3 ms/tok`) and `9%–13%` faster than eager `RoPE+FA` (`6.89 / 6.88 / 7.13 ms/tok`), whereas `FLA 0.6.2 PaTH` reports `unsupported_kv_cache`. *Honest caveats:* comparison is against eager-RoPE decode (not CUDA-graphed FlashInfer), and `32K` transient workspace peak VRAM is `+47.8%` (`1,421` vs `962 MiB`).

### 3. Standalone Zero-OOD Conformal Detector (`Module B v2`)
Raw JSON: [`modb_v2_summary.json`](benchmarks/results/modb_v2_summary.json). While the continual adapter-bank product was **permanently closed** on `Qwen2.5-1.5B-Instruct` (`n = 5`, length-shifted `python_scope` caused `100%` conformal fallback), the standalone **`ConformalStageAPPCACertificate`** (`stageA` shared-subspace removal + OAS-PPCA) outperformed Lee et al. (2018) OAS-Mahalanobis by **`+90.0 pp`** on stripped-header `TruthfulQA-30` (`96.67%` vs `6.67%`) and **`+46.7 pp`** on hard same-format OOD (`80.00%` vs `33.33%`), with `100%` `WT2` fallback and `97.5%` Top-1 across the 4 non-shifted NLP domains.

---

## Earlier Preregistered Milestone (`v0.8.3`)

Current paper: **[Surjective Spin(4) Frame-Transport Attention for Formal State Tracking (`paper/Spin4ControlLLM_ArXiv_2026.pdf`)](paper/Spin4ControlLLM_ArXiv_2026.pdf)** · Preregistration: [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) · Raw JSONs: [`v081_part2_fair_baselines_5seed.json`](benchmarks/results/v081_part2_fair_baselines_5seed.json), [`v083_dyck3_20seed_and_sanity.json`](benchmarks/results/v083_dyck3_20seed_and_sanity.json)

| Finding | Setup | Result (from the raw JSONs) |
| :--- | :--- | :--- |
| **1. Dyck-3 vs. tuned baselines (v0.8.1)** | 5 seeds, 9 reimplemented baselines, per-model LR sweep, parameter parity, FLOP matching, 53-test Holm | Preregistered outcome **Row 3**: Exp-Spin(4) `94.7%` vs. PaTH (no conv) `86.8%` — significant before but not after multiplicity correction (`p_Holm,53 = 0.704`). Holm-significant leads over DeltaProduct, Gated DeltaNet, Neg-Eig DeltaNet and RoPE (`p_Holm,53 ≤ 0.015`). |
| **2. Dyck-3 tiebreaker vs. PaTH (v0.8.3)** | Single preregistered comparison (`m = 1`), 20 new seeds, 500 items/length, wider LR grid (both chose interior `1.2e-2`) | **Row 2 confirmed on 2-layer Dyck-3 (~41k params):** `96.68% [94.78, 98.58]` vs. `85.11% [84.01, 86.21]` out-of-distribution, 19/20 seeds, paired `t = 9.59`, `p = 1.0e-8`, exact permutation `p = 5.7e-6`. |
| **3. Control layer (v0.8.1)** | Matched-parameter ablation on MQAR and noisy-filler Dyck-3 | **Falsified:** a non-control 1-pole exponential decay reaches `100.0%` on MQAR (matching 1-scale LQR–OBLTR `99.9%`); static transport `73.9%` beats every fixed-Riccati controller (`63.9–71.0%`) on noisy-filler Dyck-3. The 4-state LQR–OBLTR attention scan is retired. |
| **4. Odd permutations** | $S_5$ swaps | Pure $\mathrm{SO}(4)$ ($\det = +1$) cannot represent odd permutations: `21.5–22.8%` out-of-distribution. |

> **Scope and limitations (v0.8.3):** All baselines are our own PyTorch reimplementations (official `flash-linear-attention` kernels were not used). The confirmed result covers 2-layer formal stack tracking at ~41k parameters and does **not** imply language-modelling superiority. Part 2 $A_5$/$S_5$ baseline comparisons are withdrawn (baselines did not fit in-distribution); v0.8.3 sanity checks found no evidence of an implementation bug. Two secondary deviations from the preregistration are disclosed in [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md).

> **Earlier sections are historical.** The v0.7.0-and-earlier sections below are exploratory results. Their claims about the LQR–OBLTR control layer, the Path A wrappers and "lower hallucination" are superseded or withdrawn; see the table above and the [superseded notice for the earlier preprint](paper/notice/Record3_Superseded_Notice.pdf).

## Historical: v0.7.0 — Control-Theoretic Surjective `Spin(4)` + Live NVIDIA L4 GPU (Exploratory, Superseded)

Full paper: **[Control-Theoretic Non-Commutative Geometric Attention (`paper/Spin4ControlLLM_ArXiv_2026.pdf`)](paper/Spin4ControlLLM_ArXiv_2026.pdf)** · Raw JSONs: [`v070_phase2_a5_exp_spin4_benchmarks.json`](benchmarks/results/v070_phase2_a5_exp_spin4_benchmarks.json), [`gpu_v070_qwen_and_control_results.json`](benchmarks/results/gpu_v070_qwen_and_control_results.json), [`gpu_v070_phase2_qwen_tree_and_longctx.json`](benchmarks/results/gpu_v070_phase2_qwen_tree_and_longctx.json), [`gpu_v070_pathA_qwen25_1p5b_instruct.json`](benchmarks/results/gpu_v070_pathA_qwen25_1p5b_instruct.json).

| v0.7.0 Verified Pillar | Hardware / Parity | Measured Result (numbers from raw JSONs) |
| :--- | :--- | :--- |
| **1. Surjective `Exp-Spin(4)` Non-Solvable $A_5 \subset \mathrm{SO}(4)$** | 3 seeds, strict param parity (`10.4k–11.1k` p) | Resolves the $\mathrm{Spin}(4) \to \mathrm{SO}(4)$ double-cover hemisphere obstruction (`q_0 > 0` Cayley stalls at `71.3%` ID / `25.7%` OOD). **Surjective `Exp-Spin(4)` (`10,352` p — fewest of 7 models!) hits `100.0%` ID / `99.7%` $2\times$ / `89.7%` $4\times$ / `54.0%` $8\times$ OOD (`81.1 ± 4.8%` mean OOD)** vs. flat `~20%` chance for RoPE (`20.5%`), ALiBi (`18.6%`), NoPE (`19.9%`), our own selective diagonal SSM (a Mamba-style analog, not a released Mamba model; `19.8%`), and Abelian $\mathrm{SO}(2)$ (`20.2%`). |
| **2. Dirac Interaction Picture & Delay-Robust Multi-Scale LQR–OBLTR** | FP64 exact $2\times 2$ CARE/FARE & $z^{-d}$ (`d = 0..128`) | $U_t = V_t R_{\mathrm{RoPE}}(t)$ cuts $T{=}4096$ 4D holonomy drift **`141×`** (`0.9593 → 0.0068`, exact $|\Delta\mathrm{CE}_0| = 0$). Multi-Scale Head Bank ($\Delta t_h = \Delta t / S_h$) holds invariant $\mathrm{PM} = 66.95^\circ$, $\mathrm{GM} = 15.88\;\mathrm{dB}$, strictly Schur-stable across **all $d = 0\dots 128$ tokens** ($\rho(128) = 0.99967 < 1$); discrete Smith predictor restores $\rho = 0.5159$ across $d_{\mathrm{nom}} = 0..32$. |
| **3. Zero-Frame-Storage Fused Triton SRAM GQA/MHA** | **NVIDIA L4** (`Triton 3.8.0`, `PyTorch 2.14.1+cu130`) | Omits cumulative $(U_L, U_R)$ from HBM via $\bar{U}_{t-1} = q_t \bar{U}_t$: **MHA `9.19×` faster than our own earlier frame-storing version (`7.67 → 0.83 ms`), `−55.6%` peak VRAM (`157.5 → 70.0 MiB`)**; **`Qwen2.5` GQA $G{=}7$: `8.35×` faster (`7.70 → 0.92 ms`), `−47.8%` peak VRAM (`136.4 → 71.2 MiB`), `0.0` fwd err**. That earlier version ran its backward pass in unfused PyTorch, so these are combined gains from kernel fusion and recomputation, **not speedups over RoPE**. Brings 124M Fast Sparse `Spin(4)` to **`17,803.2 tok/s` (`1.053×` RoPE step time — `5.3%` slower, `+1.27%` VRAM)**; unfused PyTorch-LTI OBLTR runs `5,369.7 tok/s` (`3.49×` RoPE step time). |
| **4. Frozen-Base `Qwen2.5-0.5B-Instruct` & Isolated `Spin4SubdomainTree`** | **NVIDIA L4**, 6 swap layers (`95.3k` active p vs. `101.4k` Q+V LoRA) | **OOD Triple-Nested Depth-3 (3 seeds):** `Spin(4)-LQR-OBLTR` `98.89 ± 0.79%` (WT2 `19.68`) and Q+V LoRA `97.22 ± 3.93%` (WT2 `20.00`) are **within seed-to-seed spread**; Zero-Shot `13.3%`. **At Depth-2, LoRA is better: `100.0%` vs. `77.2 ± 21.7%`.** **3-Domain Tree (`Coding`, `SciQ`, `PubMedQA`; one seed, small test sets):** Causal Thin-SVD router hits **`100.0%` domain / `100.0%` neutral WT2 fallback**; the Isolated Tree averages `51.7%`, above Seq. LoRA (`45.0%`) and **below Pooled LoRA (`55.0%`, `304k` p, the best average)**. It has the best PubMedQA score (`60.0%` vs. Seq. LoRA `15.0%` & Pooled LoRA `47.5%`), zero forgetting by construction and stock `20.09` WT2 PPL, but scores below the unadapted model on SciQ (`60.0%` vs. `65.0%`) (Seq. LoRA drifts `6.42` / `23.31` WT2; Naive Blend `41.7%`). Synthetic 4-plant tree: `97.2 ± 1.0%` vs. `95.9%` equal-step monolithic; GPT-2 124M zero-tag routing: `100.0%` domain / `91.7%` exact leaf. |
| **5. `1K–8K` Prompt Injection, KV-Cache Scaling & Path A `Qwen2.5-1.5B`** | **NVIDIA L4**, $T = 512..8192$ & $V = 151{,}936$ | **Prompt Injection (`1K / 4K`):** Zero-Shot `6.25% / 0.0%`, Q+V LoRA `100.0% / 100.0%` (`0.0%` hijack at both lengths), **Multi-Scale OBLTR `100.0%` (`0.0%` hijack) / `62.5%` (`6.25%` hijack)**. **KV-Cache (`512..8192`):** constant **`2,048 B`** transport/ctrl state (`2,056×` smaller than `4.21 MB` full KV at `8K`), flat preallocated TPOT `8.68–8.81 ms` (about **`11×` slower than RoPE's `0.77–0.78 ms`**). **Path A `Qwen2.5-1.5B-Instruct` (zero retraining):** `SciQ-150` `86.67% → 88.00%` (2 more questions right), `TruthfulQA-80` `26.25% → 27.50%` (1 more) (`no accuracy regression on either question set`, WT2 KL cut `−96.0%`). |

> **Honest Scope Boundaries & Limitations (v0.7.0):**
> - **Unfused LTI Scan Speed:** Pure sparse `Spin(4)` runs at **`1.053×` RoPE step time (`5.3%` slower)** via our fused Triton SRAM kernel, whereas the $4\times 4$ LQR–OBLTR parallel scan currently executes in eager PyTorch (`3.49×` RoPE step time; fusing the $4\times 4$ LTI scan into Triton SRAM is our top systems priority).
> - **Bimodal Depth-2 Variance & RoPE Positional Half:** On `Qwen2.5-0.5B` Depth-2 Long, `Spin(4)-LQR-OBLTR` averaged `77.2 ± 21.7%` (Seeds 11 & 33 hit `95.0%` & `90.0%`, Seed 22 `46.7%`), well below Q+V LoRA's `100.0%`. On extreme $d{=}64$ D1 and $D{=}4,6$ Dyck-3, retaining RoPE on 50% of channels trails monotonic ALiBi (`40.8%` D1; **`53.1% / 42.6%` D4/D6, mean `47.9%`** on Dyck-3 vs. RoPE `31.5%`, Diag-SSM `11.6%`, `Spin(4)` `28.2%`).
> - **Short-$T$ Option-A Long-Context Drift & OOD Fallback:** Training Option-A cumulative scan at short $T{=}180$ causes $O(\sqrt{T})$ Lévy-area drift on `4K–8K` LITM (`72.2% → 5.6% → 0.0%`) and MQAR (`25.0% → 0.0%`), directly motivating **Option-B Direct Smooth Rotor** ($V_t = \exp(\theta_t)$) for long-context sweeps. On Part 4B, `TruthfulQA-30` scored above $\tau_{\mathrm{root}}$ (`0.0%` fallback, `16.7%` TQA vs. `33.3%` for the unadapted model), motivating broader OOD negative calibration.
> - **Decode Latency & Evaluation Size:** Single-token decoding is about `11×` slower than RoPE because the controller step runs in eager PyTorch. Language-model results use at most three seeds and small test sets, so no significance is claimed for differences of a few points.

---

> **Mathematical Distinction:** $\mathrm{Spin}(4) \cong \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R \to \mathrm{SO}(4)$ uses a **pair of independent unit quaternions** $(q_L, q_R) \in S^3 \times S^3$ covering 4D rotations — mathematically distinct from conventional rigid-body $\mathrm{SE}(3)$ dual quaternions ($\mathbb{H} + \varepsilon \mathbb{H},\; \varepsilon^2 = 0$).
>
> **Strict Separation of the Two Tracks:** This repository contains two independent components that should be evaluated and deployed separately:
> - **Path A — Zero-Retraining Wrappers** ([`reorganizer.py`](python/spin4_transport/reorganizer.py), [`subspace_filter.py`](python/spin4_transport/subspace_filter.py)): operate externally around frozen pretrained LLMs (no weight edits, no attention replacement).
> - **Path B — Trainable $\mathrm{Spin}(4)$ Frame-Transport Attention** ([`spin4.py`](python/spin4_transport/spin4.py), [`attention.py`](python/spin4_transport/attention.py), [`triton_kernel.py`](python/spin4_transport/triton_kernel.py)): a trainable attention module for custom pretraining or RoPE continual warm-start.
>
> **Published 124M NVIDIA Tesla T4 GPU Baseline ([`benchmarks/results/gpu_124m_benchmarks.json`](benchmarks/results/gpu_124m_benchmarks.json)):** At `B=8, T=256` (`400` steps = `819.2k` WikiText-2 BPE tokens, FP16 AMP + FP32 Lie-algebra frames, `torch.compile=False`, wall clock includes 4 validation passes), each model's quality paired strictly with its own resource usage is:
> - **`alibi_tx`:** `500.83` PPL (`CE 6.2163`) · `2,634.5 tok/s` (`1.01×` slower than RoPE / `−1.4%` throughput) · `3,913.3 MiB` peak allocated GPU memory (`+0.02%`)
> - **`abelian_so2_tx`:** `553.19` PPL (`CE 6.3157`) · `1,773.8 tok/s` (`1.51×` slower / `−33.6%` throughput) · `4,461.8 MiB` (`+14.0%`)
> - **`rope_tx` (baseline):** `557.90` PPL (`CE 6.3242`) · `2,672.1 tok/s` (`1.00×` baseline) · `3,912.5 MiB` peak allocated GPU memory
> - **`spin4_tx` (unregularized):** `574.75` PPL (`CE 6.3539`) · `1,768.0 tok/s` (`1.51×` slower / `−33.8%` throughput) · `4,460.9 MiB` (`+14.0%` more GPU memory)
> - **`spin4_taha_curv` (with curvature regularization, separate curvature pass in v0.4.0):** `560.91` PPL (`CE 6.3296`) · `1,699.5 tok/s` (`1.57×` slower / `−36.4%` throughput) · `4,859.7 MiB` (`+24.2%` more GPU memory)
> - **Isolated single-layer Triton vs. full-model distinction:** In isolation (`B=4, H=12, d=768, T=256, fp16`), the fused Triton `Spin(4)` layer (`17.429 ms`, `170.3 MiB`) is `7.16×` slower than RoPE (`2.436 ms`, `53.1 MiB`), while full 124M training amortizes transport across FFN/LM-head compute (`1.51×`–`1.57×` slower overall). Triton FP32 parity vs. eager autograd: `1.76e-06` fwd / `1.72e-05` bwd.
>
> **Complexity, KV-Cache & Quantization Clarity:**
> - **Transport state vs. complete KV cache:** Storing the cumulative frame `(U_L, U_R)` adds only a constant-size `O(B · L · H_kv · N_b · 8)` FP32 transport state (`8` floats per head-block), but **does NOT make the complete KV cache constant-size** — full attention KV storage still grows linearly as `O(B · L · H_kv · T · d_h)` (identical to standard Transformers).
> - **Transport scan vs. full attention:** The $\mathrm{Spin}(4)$ prefix scan is `O(T)` work / `O(log T)` parallel depth, whereas full causal SDPA attention remains `O(T^2 · d_h)`.
> - **Supported layouts & quantization limits:** Requires `head_dim % 4 == 0` (supports MHA and GQA/MQA via `n_kv_heads`, plus direct-sum hybrid `n_spin4_heads`). Linear QKV/output/FFN weights can use FP16/BF16/INT8/INT4, while the low-rank Lie-algebra generator (`gen_t`) and cumulative unit-quaternion frames `(U_L, U_R)` must remain in FP32 to prevent unit-norm drift and `GradScaler` overflow at long contexts.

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

# 4. Direct-sum Hybrid Spin(4) + RoPE heads (50% lower scan cost, +32 pts on 6.8x extrapolation!)
hybrid = Spin4TransformerBlock(d_model=768, n_heads=12, d_ff=3072, causal=True, n_spin4_heads=6)

# 5. Preallocated or block-paged Spin4KVCache (constant transport state, O(T) KV cache, -98.3% copy traffic, <1e-12 FP64 parity!)
y_prefill, kv_cache = hybrid(x_prompt, use_cache=True, cache_storage="preallocated", max_cache_len=2048)
y_next, kv_cache = hybrid(x_next_tok, kv_cache=kv_cache, use_cache=True)
# Supports GQA/MQA via n_kv_heads and zero-cat online-softmax cache_storage="paged"

# 6. 3-Line HuggingFace Qwen2 / Llama / Google Gemma-2 Adapter (Zero Weight Edits, <1e-12 FP64 Step-0 Parity!)
from spin4_transport import attach_spin4_adapter, attach_spin4_subdomain_tree
attach_spin4_adapter(hf_model, layers=[-6, -5, -4, -3, -2, -1], dynamics="lqr_obltr", option_b_direct=True)
# Handles Gemma-2 non-square heads (hidden_size != n_heads * head_dim), query_pre_attn_scalar,
# attn_logit_softcapping, and alternating sliding-window layers; swap in attach_spin4_subdomain_tree(...)
# for exact 0.00% catastrophic forgetting across isolated sub-subdomain leaves!
```

**Interactive CPU Demo & 7B / Gemma-2 A100 Scale-Up:**
- **HuggingFace Space / Local Gradio Lab (`demo/hf_space_app.py`):** Explore the Surjective `Exp-Spin(4)` vs. Cayley hemisphere trap, 2×2 convex-blend catastrophic instability (`λ = +4`), and $z^{-d}$ delay/Smith-predictor lab live on CPU (`pip install -r demo/requirements.txt && python demo/hf_space_app.py`).
- **7B / Google Gemma-2 Option-B Direct Rotor A100 Notebook:** [`notebooks/spin4_v070_7b_gemma_a100_colab.ipynb`](notebooks/spin4_v070_7b_gemma_a100_colab.ipynb) (`benchmarks/gpu_v070_7b_gemma_scaleup.py`, offline `--mock-dry-run` verified to `< 1.4e-15` FP64 step-0 parity on both `Qwen2` and `Gemma-2`!).

Verify every mathematical invariant, MCP check, and browser JS test locally (full reproduction guide & outside-team protocol in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)):
```bash
python -m spin4_transport verify
python checks/publish_gate.py
```

---

## What's New in v0.6.0 (Systems Profiling, Preallocated/Paged KV-Cache, Equal-Compute Efficiency & Reproducibility)

All v0.6.0 systems evaluations run from one versioned config ([`benchmarks/configs/systems_eval_v060.json`](benchmarks/configs/systems_eval_v060.json)) using [`benchmarks/sys_metrics.py`](benchmarks/sys_metrics.py) (process-tree RSS including worker processes, CUDA `allocated`/`reserved` MiB, component memory breakdown, median/p95 latency, deployment cost, and explicit `triton_*` vs. `pytorch_*_fallback` dispatch telemetry). Full reproduction commands, architecture/quantization limits, and an outside-team independent replication protocol live in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) and [`notebooks/spin4_v060_full_systems_colab.ipynb`](notebooks/spin4_v060_full_systems_colab.ipynb).

### 1. Profiling Before Optimizing — Curvature Fusion, Preallocated/Paged `Spin4KVCache` & 8K Numerical Drift ([`v060_kvcache_profile_and_8k_drift.json`](benchmarks/results/v060_kvcache_profile_and_8k_drift.json))
- **Curvature Fusion Profiler (`B=4, T=128`):** Fusing Taha–Hertz curvature via `return_curvature=True` reduces block fwd+bwd median step latency from `401.94 ms` (`152.54 MiB` CPU alloc) to **`328.78 ms`** (`148.29 MiB`, **`1.22×` faster**).
- **KV-Cache Copy Elimination (`B=4, P=256, G=64`, 4-layer GQA `H=8, H_kv=4`):** Switching from legacy `torch.cat` (`520` allocations, `292.50 MiB` copied) to default **`storage="preallocated"`** (`8` allocations, `5.00 MiB` copied) or **`storage="paged"`** (`40` pages, `5.00 MiB` copied, online-softmax `_paged_sdpa`) cuts decode copy traffic by **`−98.3%`** (`65×` fewer allocations for preallocated) with identical `< 1.4e-06` FP32 (`< 1e-12` FP64) parity vs. full prefill.
- **Constant Transport State vs. $O(T)$ Complete KV Cache & Capacity Limits:** Across `T = 128 → 512 → 1024 → 2048`, full KV cache grows strictly linearly (`0.50 → 2.00 → 4.00 → 8.00 MiB`) while cumulative transport state stays constant (`0.0039 MiB` for `spin4_gqa`, `0.0020 MiB` for `hybrid_spin4_rope_gqa`). At `T >= 4096–8192`, eager CPU $O(T^2)$ SDPA hits the host RAM ceiling (`1.0–4.0 GiB` dense scores/softmax), demonstrating why CUDA FlashAttention/Triton is required for `>= 8K` full attention.
- **Long-Context Numerical Drift (`T = 128 .. 8192`):** FP32 Lie accumulation bounds unit-quaternion norm drift at **`1.19e-07`** (1 ULP) and `Q`-isometry drift at **`1.43e-06`** (`2.25e-05` vs. FP64) all the way through `T = 8,192`. Under `BF16 Q/K + FP32 Lie`, error stays bounded by BF16 mantissa precision (`1.51e-02` isometry, `2.34e-02` vs. FP64) with zero cumulative explosion.

### 2. Strictly Separated Overhead: Path A Wrappers vs. Path B Isolated Transport / Single Layer / Complete 124M Model ([`v060_layer_vs_fullmodel_and_wrappers.json`](benchmarks/results/v060_layer_vs_fullmodel_and_wrappers.json))
- **Path A1 (`Cl(N,0)` Reorganizer):** `248.6 µs` median (`508.4 µs` p95), `216.3 MiB` process RSS.
- **Path A2 (Subspace Filters on Pretrained ONNX LLMs, `V=50,257`):** Live subspace memory is **`6.13 MiB`**. Incremental per-token filter overhead on top of base decode step:
  - `Xenova/gpt2` (124M, base p50 `164.03 ms`): **`+5.29 ms` (`+3.2%`)** Euclidean closed-loop · **`+7.41 ms` (`+4.5%`)** Taha–Gauss Fisher–Rao.
  - `Xenova/distilgpt2` (82M, base p50 `107.95 ms`): **`+4.61 ms` (`+4.3%`)** Euclidean closed-loop · **`+5.55 ms` (`+5.1%`)** Taha–Gauss Fisher–Rao.
- **Path B (`pytorch_cpu_fallback`, `B=2, T=128, H=12, Dh=64`):** Isolated `Spin(4)` transport is **`21.71×`** slower than RoPE (`430.97` vs. `19.85 ms`; hybrid `9.28×`), single 124M-width layer is `2.52×–4.04×` slower (`1,121.6–1,797.7 ms` vs. `445.3 ms`), and a complete 12-layer 124M AdamW step (`473 MiB` weights, `473 MiB` grads, `946 MiB` optimizer states, `2,339.9–2,510.7 MiB` peak RSS) adds only **`31.5 MiB`** saved FP32 transport buffers (`15.8 MiB` hybrid) and amortizes to `1.19×–1.27×` on CPU.

### 3. Multi-Seed Equal-Token vs. Equal-Compute Training (`153.6k` TinyStories BPE Tokens, 3 Seeds, `pytorch_cpu_fallback`, [`v060_equal_token_vs_equal_compute.json`](benchmarks/results/v060_equal_token_vs_equal_compute.json))
| Model Variant | Params | Equal-Token Val PPL | Equal-Compute Val PPL ($\le$ RoPE time) | Pure Train `tok/s` (Slowdown vs. RoPE) | Time to `PPL <= 45` | Peak Train RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `alibi_tx` | 134,934 | **28.77 ± 0.90** | 29.31 ± 0.47 | **9,910.7** (`0.82×`) | **7.54 s** (`3/3`) | 361.5 MiB |
| `rope_tx` *(baseline)* | 134,934 | 29.10 ± 1.02 | **29.10 ± 1.02** | 8,103.0 (`1.00×`) | 9.95 s (`3/3`) | **357.3 MiB** |
| `abelian_so2_tx` | 134,884 | 29.11 ± 0.89 | 84.71 ± 15.28 | 2,678.4 (`3.03×`) | 28.83 s (`3/3`) | 370.1 MiB |
| `hybrid_spin4_rope` | 131,908 | 29.17 ± 0.99 | 75.19 ± 23.88 | 3,208.5 (`2.53×`) | 24.94 s (`3/3`) | 404.8 MiB |
| **`spin4_taha_curv` *(fused)*** | 134,884 | 29.29 ± **0.77** | 87.88 ± 26.18 | 2,642.8 (`3.07×`) | 29.86 s (`3/3`) | 402.3 MiB |
| `spin4_tx` *(unregularized)* | 134,884 | 29.46 ± 0.85 | 85.09 ± 14.08 | 2,633.1 (`3.08×`) | 31.00 s (`3/3`) | 382.3 MiB |

*Honest equal-compute takeaway:* At equal tokens (`153.6k`), all six models match within `0.7` PPL (with fused `spin4_taha_curv` matching unregularized `spin4_tx` speed and achieving the tightest seed variance `±0.77`), whereas at equal wall-clock compute on `pytorch_cpu_fallback`, `RoPE` and `ALiBi` decisively win general-language training speed (`2.53×–3.08×` faster). This motivates pairing GPU Triton kernels (`1.51×` at 124M on T4) with zero-spike `RoPE -> Spin(4)` continual warm-start so standard RoPE speed handles bulk pretraining.

### 4. Extended Public Path A Evaluation & Unrelated Capability Preservation ([`v060_pathA_extended_public.json`](benchmarks/results/v060_pathA_extended_public.json))
| Model / Public Domain (`80` pass., `150` SciQ MCQA, `50` WT2, `80` TruthfulQA-MC1) | Raw In-PPL → NwCG / TahaCG | WT2 Neutral: Raw / AO → NwCG (`KL Drop`) | **TruthfulQA-80 MC1 (Unrelated)** | **SciQ-150 MCQA** |
| :--- | :---: | :---: | :---: | :---: |
| `Xenova/gpt2` / `SciQ` (`lam*=1.64`) | 37.37 → 37.44 / **37.34** | 88.44 / 96.24 → **89.19 (`−95.6%`)** | Raw `30.0%` → **NwCG `30.0%` / Taha `30.0%`** | Raw `44.7%` → **Taha `45.3%`** |
| `Xenova/gpt2` / `PubMedQA` (`lam*=1.74`) | 49.65 → **49.61** / 49.68 | 88.44 / 102.87 → **89.50 (`−95.4%`)** | Raw `30.0%` → **NwCG `31.2%` / Taha `30.0%`** | — |
| `Xenova/distilgpt2` / `SciQ` (`lam*=2.22`) | 53.05 → 53.11 / **52.99** | 126.64 / 136.74 → **127.92 (`−93.5%`)** | Raw `30.0%` → **NwCG `32.5%` / Taha `32.5%`** | Raw `45.3%` → **NwCG/Taha `47.3%`** |
| `Xenova/distilgpt2` / `PubMedQA` (`lam*=2.30`) | 77.44 → **77.31** / 77.76 | 126.64 / 139.82 → **128.56 (`−89.5%`)** | Raw `30.0%` → **NwCG `31.2%` / Taha `31.2%`** | — |

*(Note on offline eval-harness RAM vs. live serving RAM: caching `1,130` full FP64 `(T, 50257)` logit sequences in RAM for fast multi-config sweeps peaked at `7,803.8 MiB` RSS; actual live serving uses `502.8 MiB` model load RSS + **`6.13 MiB`** subspace RAM!)*

---

## What's Included from v0.5.0 (Production Kernels, Zero-Spike Continual Warm-Start & Public QA Benchmarks)

1. **Arbitrary-Length Multi-Block Chunked Triton Kernels (`T > 2048 -> 128K+`) & $O(1)$ `Spin4KVCache` ([`triton_kernel.py`](python/spin4_transport/triton_kernel.py), [`attention.py`](python/spin4_transport/attention.py)):** Extends fused SRAM Triton forward & backward beyond single-block `T <= 2048` via exact 2-pass $\mathrm{SU}(2)$ associative chunked scanning ($U_{cB+j} = O_c U^{\mathrm{loc}}_{c,j}$) and pure additive reverse block-cumsum backward ($< 10^{-12}$ FP64 parity across ragged chunk boundaries). Adds exact $O(1)$-frame incremental `Spin4KVCache` decoding (8 FP32 floats per head-block, $< 10^{-12}$ FP64 parity), zero-duplicate `return_curvature=True` training, and 1-line **HuggingFace + vLLM** `LogitsProcessor` wrappers (`as_torch_logits_processor`, `as_vllm_logits_processor`).
2. **Direct-Sum Hybrid $\mathrm{Spin}(4)^{H_s}\oplus\mathrm{SO}(2)^{H-H_s}$ Heads & Zero-Spike `RoPE -> Spin(4)` Continual Warm-Start Proof ([`run_ruler_and_warmstart_suite.py`](benchmarks/run_ruler_and_warmstart_suite.py), [`v050_ruler_warmstart_benchmarks.json`](benchmarks/results/v050_ruler_warmstart_benchmarks.json)):** Evaluates six strictly parameter-matched models across RULER-style `3.4×–6.8×` length extrapolation (`T <= 50 -> 170 -> 342`), zero-shot OOD nested lexical scope shadowing (`D2-Outer` / `D2-Middle`), and identical-compute continual pretraining from a pretrained RoPE checkpoint (`|ΔCE_0| = 5.96e-08`, zero loss spike!):
   - **Continual Warm-Start Breakthrough (R3):** `warmstart_spin4_taha` retains **`99.0%`** base accuracy (beating `continued_rope` `98.2%`) while jumping to **`72.7%` on OOD Depth-2 Outer** (`+17.5 pts` vs. Continued RoPE `55.2%`, `+24.0 pts` vs. Warm-Start Abelian `48.7%`) and **`77.8% ± 4.6%` on OOD Depth-2 Middle** (`+28.0 pts` vs. Continued RoPE `49.8%`, `+20.5 pts` vs. Warm-Start Abelian `57.3%`). `warmstart_hybrid_spin4_rope` achieves **`99.7%`** base retention and `68.0% ± 3.3%` Depth-2 Middle.
   - **Honest Extrapolation Tradeoff (R1 & R2):** Fixed baselines lead pure flat-distractor extrapolation (`ALiBi` `98.8% / 96.3%`, `RoPE` `85.3% / 82.7%`) yet suffer catastrophic one-sided collapse on zero-shot nested scope (`RoPE` `9.8%` D2-Outer; `ALiBi` `4.7%` D2-Middle). Direct-sum `hybrid_spin4_rope` (`H_s=1` Spin4 + `2` RoPE heads, *fewer* params `41,480 < 42,414`) more than doubles `Spin(4)`'s `6.8×` extrapolation (`28.2% -> 60.2%`, `+32.0 pts`) and lifts long-inner scope to `63.3%`.
3. **Real Public Enterprise Benchmarks (`allenai/sciq`, `qiaojin/PubMedQA`, `Salesforce/wikitext`) & Zero-Leakage Convex Newton Gain Calibration ([`run_public_qa_pathA_benchmark.py`](benchmarks/run_public_qa_pathA_benchmark.py), [`v050_public_qa_pathA_benchmarks.json`](benchmarks/results/v050_public_qa_pathA_benchmarks.json)):** Introduces `calibrate_optimal_gain_newton()` in [`subspace_filter.py`](python/spin4_transport/subspace_filter.py) (exact closed-form second-order convex Newton step on disjoint anchor tokens, zero test peeking). On `Xenova/gpt2` (124M) and `Xenova/distilgpt2` (82M), Newton calibration automatically detects broad Wikipedia-adjacent `SciQ` (`lam* = 0.00`, eliminating PPL overshoot!) while setting gentle optimal gains on cohesive clinical `PubMedQA` (`lam* = 1.28 / 0.66`), slashing WikiText-2 neutral KL by **−95.9% to −100.0%** and lifting `DistilGPT-2` zero-shot `SciQ` 4-way MCQA from `35.0%` to **`38.3%`** under Fisher–Rao Taha–Gauss filtering.
4. **Current Paper PDF:** See [`paper/Spin4ControlLLM_ArXiv_2026.pdf`](paper/Spin4ControlLLM_ArXiv_2026.pdf) for the current preregistered paper and derivations (the earlier v0.6.0 companion preprint is superseded).

### Milestone 5A — RULER `6.8×` Extrapolation, Nested Lexical Scope & Zero-Spike Continual Warm-Start (3 Seeds)
| Model / Warm-Start Branch | Params / $\|\Delta\mathrm{CE}_0\|$ | R1 `2×` ($T{\le}170$) | R1 `4×` ($T{\le}342$) | R2 D2-Out | R2 D2-Mid | R2 Long-In |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rope_tx` ($\ge$ Spin(4)) | 42,414 | 85.3% ± 2.1% | 82.7% ± 3.6% | 9.8% ± 9.0% | **80.7% ± 15.5%** | 47.0% ± 5.1% |
| `alibi_tx` ($\ge$ Spin(4)) | 42,414 | **98.8% ± 1.6%** | **96.3% ± 3.6%** | **90.7% ± 13.2%** | 4.7% ± 6.6% | **95.5% ± 6.4%** |
| `abelian_so2_tx` (exact) | 42,344 | 28.7% ± 3.1% | 32.0% ± 10.2% | 59.7% ± 19.7% | 67.5% ± 22.7% | 51.7% ± 4.9% |
| `spin4_tx` (non-comm.) | 42,344 | 39.8% ± 4.2% | 28.2% ± 1.7% | 48.7% ± 11.8% | 59.5% ± 12.1% | 42.7% ± 11.4% |
| `spin4_taha_curv` ($\lambda_c{=}0.02$) | 42,344 | 44.7% ± 8.8% | 33.5% ± 5.3% | 47.0% ± 5.6% | 47.8% ± 24.4% | 41.5% ± 10.2% |
| **`hybrid_spin4_rope` ($H_s{=}1$)** | **41,480** | 60.5% ± 12.8% | 60.2% ± 13.5% | 30.0% ± 26.8% | 79.3% ± 14.2% | 63.3% ± 4.7% |
| *R3 Continual Warm-Start (+100 steps):* | $\|\Delta\mathrm{CE}_0\|$ | **Base Retention** | **R3 D2-Out** | **R3 D2-Mid** | **R3 Long-In** | **Mean D2** |
| `continued_rope` | `0.00` | 98.2% ± 1.4% | 55.2% ± 14.1% | 49.8% ± 12.5% | 52.5% ± 4.3% | 52.5% |
| `warmstart_abelian` | `5.96e-08` | 98.7% ± 1.6% | 48.7% ± 10.4% | 57.3% ± 5.9% | **65.0% ± 1.9%** | 53.0% |
| `warmstart_hybrid_spin4_rope` | `5.96e-08` | **99.7% ± 0.5%** | 56.5% ± 5.3% | 68.0% ± 3.3% | 44.7% ± 6.8% | 62.3% |
| **`warmstart_spin4_taha`** | **`5.96e-08`** | **99.0% ± 0.4%** | **72.7% ± 17.6%** | **77.8% ± 4.6%** | 45.2% ± 10.5% | **75.3%** |

### Milestone 5B — Public Enterprise Path A Benchmarks (`SciQ`, `PubMedQA`, `WikiText-2`; Zero Retraining)
| Model / Dataset ($d'$, $\lambda^\ast_{\mathrm{Newton}}$) | Raw In-PPL / Beam | Lam4.5 CG In-PPL / Beam | Newton CG In-PPL / Beam | Taha CG In-PPL | WT2 Neutral: Raw / AO → NwCG | SciQ MCQA-60 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GPT-2` / `SciQ` (`0.95`, $\lambda^\ast{=}0.00$) | 39.03 / 292 | 41.66 / 243 | **39.03** / 292 | 39.11 | 108.3 / 127.0 → **108.3 (−100% KL)** | 35.0% (all) |
| `GPT-2` / `PubMedQA` (`2.26`, $\lambda^\ast{=}1.28$) | 47.49 / 320 | 53.22 / 209 | 47.92 / 287 | **47.73** | 108.3 / 129.2 → **110.0 (−95.9% KL)** | — |
| `DistilGPT-2` / `SciQ` (`0.88`, $\lambda^\ast{=}0.00$) | 52.27 / 271 | 56.86 / 223 | **52.27** / 271 | 52.60 | 149.8 / 182.1 → **149.8 (−100% KL)** | **38.3% Taha** (raw 35.0%) |
| `DistilGPT-2` / `PubMedQA` (`1.84`, $\lambda^\ast{=}0.66$) | 73.90 / 274 | 84.83 / 175 | **74.04** / 260 | 74.43 | 149.8 / 185.5 → **151.0 (−99.1% KL)** | — |

---

## What's Included from v0.4.0 (Zero-Oracle Topic Gate, ALiBi Linguistic Suite & Negation Scope Safety)

1. **Zero-Oracle Leave-One-Out Fisher LDA Topic-Gate Router ([`subspace_filter.py`](python/spin4_transport/subspace_filter.py), [`v040_topic_gate_benchmarks.json`](benchmarks/results/v040_topic_gate_benchmarks.json)):** Eliminates always-on Band-Pass degradation on unrelated neutral-English prose purely from the orthogonal energy-ratio log-$F$-statistic between $U_{\text{top}}$ and $U_{\text{syn}}$ (zero dictionaries, zero oracle, zero test-set peeking). On real pretrained `Xenova/gpt2` (124M) across 3 domains, full-prefix prompt gates cleanly separate in-topic (`0.89–0.99`) from all 8 unrelated neutral sentences (`0.004–0.249`, LOO $d'=2.39\text{–}2.98$). Causal prefix gating slashes unrelated-prose KL divergence by **−84.7% to −90.4%** (Euclidean) and **−85.1% to −91.5%** (Taha–Gauss), restoring neutral-4 PPL from `116.05–175.44` to **`98.97–103.76`** (raw `91.36`) while preserving in-topic PPL gains (`−13.2%` Thermo, `−7.9%` Aerospace), `−58.3%` to `−82.6%` beam narrowing, and `0.00–0.08` repetition.
2. **4-Task BLiMP/SyntaxGym Linguistic Generalization Suite + ALiBi Baseline ([`run_linguistic_suite.py`](benchmarks/run_linguistic_suite.py), [`linguistic_suite_benchmarks.json`](benchmarks/results/linguistic_suite_benchmarks.json)):** Adds exact Press et al. (2022) `alibi_slopes` / `build_alibi_bias` in [`attention.py`](python/spin4_transport/attention.py) and evaluates 5 parameter-matched models (`RoPE`, `ALiBi`, `Abelian SO(2)`, `Spin(4)`, `Spin(4) + Taha Curvature`, 3 seeds, `torch.set_num_threads(1)`). **Honest tradeoffs:** fixed monotone biases win flat 3-attractor agreement (`99.3%` vs `81.3–83.7%`) and `ALiBi` leads depth-2 nesting (`93.5%`, while Taha curvature lifts `Spin(4)` `64.0% → 82.7%`) yet collapses on unseen clause reordering (`3.2% / 22.5%`); non-commutative `Spin(4)` wins **deep embedded negation scope (`99.2% ± 0.9%`)** and **both unseen clause-reordering splits (`63.2% / 67.8%`, `+21.2 / +23.6 pts` over exact-param Abelian)**.
3. **Real 124M-Parameter NVIDIA Tesla T4 WikiText-2 Convergence ([`gpu_124m_benchmarks.json`](benchmarks/results/gpu_124m_benchmarks.json)):** With GPT-2 `std=0.02` tied-embedding initialization + FP32 Lie-algebra AMP frames + cosine LR (`6e-4 → 6e-5`), all five 124M models converged cleanly across 400 steps (`819.2k` WikiText-2 BPE tokens, `B=8, T=256`, zero overflow): `alibi_tx` `500.83` PPL (`2,634.5 tok/s`, `1.01×` slower, `3,913.3 MiB`), `abelian_so2_tx` `553.19` PPL (`1,773.8 tok/s`, `1.51×` slower, `4,461.8 MiB`), `rope_tx` `557.90` PPL (`2,672.1 tok/s`, `1.00×`, `3,912.5 MiB`), **`spin4_taha_curv` `560.91` PPL** (`1,699.5 tok/s`, `1.57×` slower / `−36.4%` throughput, `4,859.7 MiB` / `+24.2%` GPU memory under the separate curvature pass), and `spin4_tx` `574.75` PPL (`1,768.0 tok/s`, `1.51×` slower / `−33.8%` throughput, `4,460.9 MiB` / `+14.0%` GPU memory).
4. **Negation Preservation & Scope Safety ([`reorganizer.py`](python/spin4_transport/reorganizer.py) + browser JS sync):** Preserves `not`, `never`, and `no` verbatim (exact cardinality invariant), runs do-support auxiliary/verb agreement rotors (`"John do not drinks the water"` → `"John does not drink the water"`), and blocks silent polarity flips (`"no dog cat chased"`, `"pump the water no sends to the tank"` → `AMBIGUOUS_CANDIDATES` / `FLAG_NEGATION_SCOPE_AMBIGUOUS_DISAMBIGUATE_WITH_LLM`).

### Milestone 4A — Causal Zero-Oracle Topic Gate on Real `GPT-2` (124M, Raw Unrel-4 PPL = `91.36`)
| Domain (LOO $d'$) | Mode | In-Topic PPL / Beam | Unrel-4 PPL (KL nats) | Unrel-8 PPL | KL Drop vs. Always-On |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Thermo / HVAC-R** (`2.50`) | Always-On Euc $\lambda{=}5$ | 153.18 / 208.0 | 116.05 (`0.102`) | 137.26 | — |
| **Thermo / HVAC-R** (`2.50`) | **Causal-Gated Euc $\lambda{=}5$** | **156.83 (`−13.2%`)** / 253.7 | **98.97 (`0.016`)** | **117.56** | **−84.7%** |
| **Thermo / HVAC-R** (`2.50`) | Causal-Gated Taha–Gauss | 157.57 (`−12.8%`) / 239.6 | 100.95 (`0.017`) | 118.93 | **−85.1%** |
| **Aerospace / Control** (`2.98`) | Always-On Euc $\lambda{=}5$ | 434.36 / 243.4 | 137.19 (`0.176`) | 166.37 | — |
| **Aerospace / Control** (`2.98`) | **Causal-Gated Euc $\lambda{=}5$** | **444.06 (`−7.9%`)** / 321.9 | **99.16 (`0.017`)** | **120.68** | **−90.4%** |
| **Aerospace / Control** (`2.98`) | Causal-Gated Taha–Gauss | 461.03 (`−4.4%`) / 298.4 | 101.73 (`0.023`) | 123.33 | **−91.5%** |
| **Biomedical / Clinical** (`2.39`) | Always-On Euc $\lambda{=}5$ | 55.88 / 118.0 | 136.59 (`0.188`) | 153.16 | — |
| **Biomedical / Clinical** (`2.39`) | **Causal-Gated Euc $\lambda{=}5$** | **55.47** / 157.3 (`−68.5%`) | **100.06 (`0.022`)** | **117.45** | **−88.1%** |
| **Biomedical / Clinical** (`2.39`) | Causal-Gated Taha–Gauss | 56.29 / 137.5 (`−72.5%`) | 103.76 (`0.031`) | 121.21 | **−89.2%** |

### Milestone 4B — BLiMP / SyntaxGym Linguistic Suite (OOD %, 3 Seeds, Strict Parameter Parity)
| Model | L1 OOD 3-Attr | L2 OOD Deep | L2 OOD Front | L3 OOD Depth-2 | L4 OOD Front | L4 Front+PP+Rel |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rope_tx` ($\ge$ Spin(4)) | **99.3% ± 0.2%** | 82.7% ± 23.1% | **50.0% ± 0.0%** | 77.5% ± 13.5% | 53.2% ± 24.0% | 60.0% ± 29.2% |
| `alibi_tx` ($\ge$ Spin(4)) | **99.3% ± 0.9%** | 87.7% ± 12.8% | 34.4% ± 24.4% | **93.5% ± 3.6%** | 3.2% ± 4.5% | 22.5% ± 5.3% |
| `abelian_so2_tx` (exact) | 83.7% ± 8.6% | 90.2% ± 13.8% | 16.7% ± 23.6% | 76.5% ± 15.1% | 42.0% ± 14.1% | 44.2% ± 8.3% |
| **`spin4_tx` (non-comm.)** | 81.3% ± 5.4% | **99.2% ± 0.9%** | 5.7% ± 8.0% | 64.0% ± 25.8% | **63.2% ± 32.0%** | **67.8% ± 29.6%** |
| `spin4_taha_curv` ($\lambda_c{=}0.02$) | 82.2% ± 16.0% | 95.1% ± 6.9% | 14.6% ± 17.4% | 82.7% ± 22.1% | 37.2% ± 19.3% | 49.3% ± 25.0% |

### Milestone 4B (GPU) — Live 124M-Parameter NVIDIA Tesla T4 WikiText-2 Scaling (`B=8, T=256`, `819.2k` BPE Tokens)
| 124M Model (Tesla T4, FP16 AMP + FP32 Lie Frames, `compile=False`) | Params | Step 0 PPL | Step 100 | Step 200 | Step 300 | **Step 400 PPL (`CE`)** | Throughput (Slowdown vs. RoPE) | Peak Allocated GPU Memory |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `alibi_tx` *(ALiBi)* | 123.62M | 58,402.9 | **907.23** | **652.23** | **541.55** | **500.83 (`6.2163`)** | 2,634.5 tok/s (`1.01×` slower / `−1.4%`) | 3,913.3 MiB (`+0.02%`) |
| `abelian_so2_tx` *(commutative)* | 124.00M | 58,222.3 | 1,026.98 | 721.68 | 605.67 | 553.19 (`6.3157`) | 1,773.8 tok/s (`1.51×` slower / `−33.6%`) | 4,461.8 MiB (`+14.0%`) |
| `rope_tx` *(standard RoPE)* | 123.62M | 57,995.3 | 1,073.20 | 742.60 | 614.67 | 557.90 (`6.3242`) | **2,672.1 tok/s (`1.00×` baseline)** | **3,912.5 MiB (`+0.0%`)** |
| **`spin4_taha_curv` *(Spin(4)+Taha, separate curv. pass)*** | 124.00M | 58,222.3 | 1,040.38 | 723.92 | 609.90 | **560.91 (`6.3296`)** | 1,699.5 tok/s (`1.57×` slower / `−36.4%`) | 4,859.7 MiB (`+24.2%`) |
| `spin4_tx` *(unregularized Spin(4))* | 124.00M | 58,222.3 | 1,043.64 | 754.78 | 633.03 | 574.75 (`6.3539`) | 1,768.0 tok/s (`1.51×` slower / `−33.8%`) | 4,460.9 MiB (`+14.0%`) |

---

## What's Included from v0.3.0 (3-Track Focus Release)

1. **Closed-Loop Control-Theory Orthogonal Band-Pass & Notch Filter ([`subspace_filter.py`](python/spin4_transport/subspace_filter.py)):** Works directly around *any* pretrained LLM (`OrthogonalSubspaceFilter.as_torch_logits_processor()`, zero retraining). Decomposes vocabulary logits into strictly mutually orthogonal Syntax, Target-Topic, and Distractor subspaces (`||U_i^T U_j||_F <= 2.90e-16`), and adds entropy-margin gain scheduling + viscoelastic passband damping to eliminate open-loop high-Q repetition ringing across **3 independent domains on real pretrained GPT-2 124M**.
2. **Enterprise Clifford $\mathrm{Cl}(N,0)$ Input Reorganizer & Batch Curation CLI ([`reorganizer.py`](python/spin4_transport/reorganizer.py), [`examples/hvac_domain_rules.json`](examples/hvac_domain_rules.json)):** Adds configurable JSON domain rule packs (`from_rules_file`, `save_rules`, `merge_rules_file`), proper-noun + morphological POS inference (`"Maryam morning wakes up in the"` → `"Maryam wakes up in the morning"`), explicit Agent $\leftrightarrow$ Patient semantic-role swap protection (`100%` safe, zero silent flips), audit-ready JSON + Markdown batch curation reports (`python -m spin4_transport curate --input ... --rules ... --md-out ...`), and a **110-sentence benchmark vs. 3 conventional baselines**.
3. **Exact $\mathrm{SU}(2)$ Lie-Algebra Adjoint Reverse-Cumsum Backward Pass ([`triton_kernel.py`](python/spin4_transport/triton_kernel.py)):** Replaces $O(\log T)$ Hillis-Steele tree autograd with a pure additive reverse `cumsum` over $\mathfrak{su}(2) \cong \mathbb{R}^3$ (`1.24e-14` FP64 parity vs. eager autograd, `−25.7%` CPU transport fwd+bwd latency, zero saved tree intermediates, and a complete single-pass SRAM Triton backward kernel `_spin4_fused_bwd_kernel`).
4. **7-Tool Universal MCP Workbench ([`mcp_server.py`](python/spin4_transport/mcp_server.py)):** Adds `curate_corpus_batch` and `verify_subspace_filter_decoupling` alongside strict FP64 threshold verification (`VERIFIED`/`FAILED`).

---

## Verified v0.3.0 Wrapper-Suite & Lie-Adjoint Benchmarks

Reproduce via `python benchmarks/run_wrapper_benchmarks.py` (pass `--offline` for local GPT-2 cache). Raw JSON committed verbatim in [`benchmarks/results/wrapper_benchmarks.json`](benchmarks/results/wrapper_benchmarks.json).

### Bench W1 — Clifford $\mathrm{Cl}(N,0)$ Reorganizer vs. 3 Conventional Baselines (110 Multi-Category Sentences)
| Method | Valid Preserved | Scrambled Recovery | Role-Swap Safe | Garbage Recall | Out-of-Scope False Garbage ($\downarrow$) | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pos_slot_unconstrained` *(coarse POS)* | 100.0% | 48.6% | 0.0% | 30.0% | 95.0% | 447.3 µs |
| `bigram_markov_reranker` *(statistical LM)* | 95.0% | 97.1% | 0.0% | 50.0% | 50.0% | 22,599.8 µs |
| `naive_perm_filter` *(O(n!) brute force)* | 90.0% | 88.6% | 0.0% | 100.0% | 100.0% | 34,292.7 µs |
| **`clifford_cln0_reorganizer` *(AReCoS v0.4.0)*** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **183.6 µs (`187×` faster)** |

### Bench W2 — Real Pretrained `GPT-2` (124M, Zero Retraining) 3-Domain Closed-Loop Band-Pass & Notch Filter
| Domain *(Gram-Schmidt $\|U_i^\top U_j\|_F$)* | Raw GPT-2 PPL / Beam / Rep12 | Open-Loop $\lambda=7$ PPL / Rep12 *(Ringing)* | Best Closed-Loop PPL / Beam | Closed-Loop $\lambda=8$ Beam / Rep12 |
| :--- | :---: | :---: | :---: | :---: |
| **Thermo / HVAC-R** (`2.90e-16`) | 180.62 / 607.7 / 0.14 | 192.14 / **0.69** (*"temperature of the..."*) | **153.18 (`−15.2%`)** / 208.0 | **98.0 (`−83.9%`)** / **0.03** |
| **Aerospace / Control** (`2.28e-16`) | 482.25 / 824.1 / 0.14 | 563.99 / **0.64** (*"rate of the rate..."*) | **431.17 (`−10.6%`)** / 390.7 | **126.2 (`−84.7%`)** / **0.06** |
| **Biomedical / Clinical** (`2.54e-16`) | 54.46 / 499.9 / 0.14 | 79.05 / **0.75** (*"level of the level..."*) | **53.45 (`−1.9%`)** / 205.8 | **60.7 (`−87.9%`)** / **0.03** |

*Sample neutral prompt (`"The performance dropped sharply because the"`):* Raw GPT-2 outputs `"government was forced to make a decision..."`, Open-Loop $\lambda=7$ collapses into `"temperature of the temperature..."`, while **Closed-Loop $\lambda=8$** generates fluent domain continuations (**`"ratio of the temperature to humidity was..."`** on Thermo/HVAC and **`"rate of the velocity change was so high..."`** on Aerospace/Control) with **zero retraining**.

### Bench W3 — Exact $\mathrm{SU}(2)$ Lie-Algebra Adjoint Backward Verification & Speedup
- **FP64 Gradient Parity vs. Eager PyTorch Autograd:** `gen = 1.24e-14`, `q4 = 8.88e-16`, `k4 = 8.88e-16` (**`VERIFIED`**, passes `torch.autograd.gradcheck`).
- **CPU 1-Thread Transport Fwd+Bwd (`B=4, H=4, d=64, T=128`):** `104.82 ms → 77.90 ms` (**`25.7% faster`** with zero prefix-tree intermediate storage; full single-pass SRAM Triton backward kernel `_spin4_fused_bwd_kernel` included for CUDA).

---

## What's Included from v0.2.0

1. **Saddle-Free Bounded Lie-Algebra Residual (`attention.py`):** Replaced `F.silu` with $\text{gen}_t = \mathbf{b}_{\text{RoPE}} + \alpha \tanh(W_{\text{up}}(W_{\text{down}} x_t))$ (`W_down` orthonormal, `W_up = 0`, $\tanh'(0)=1$), eliminating the v0.1.0 Depth-2 regression (`46.0% → 85.0%`) while preserving `< 1e-11` FP64 step-0 RoPE equivalence.
2. **Strict Parameter-Matched Non-Commutativity Ablation (`abelian_only=True`):** Isolates the 4 non-commutative $\mathrm{Spin}(4)$ cross-planes from extra learned parameters (`47,136` vs `47,136` params) while boosting `rope_tx` FFN width so `rope_tx` has $\ge$ `spin4_tx` parameters.
3. **Fused Triton GPU Kernel & 124M GPU Scaling Harness:** [`python/spin4_transport/triton_kernel.py`](python/spin4_transport/triton_kernel.py) implements single-pass GPU SRAM `tl.associative_scan` paired unit-quaternion transport (with batched PyTorch fallback that cut CPU SDPA latency by `−46.6%`, `593 ms → 316 ms`); [`benchmarks/gpu_scaling_124m.py`](benchmarks/gpu_scaling_124m.py) runs GPT-2 124M BF16/`torch.compile` scaling curves with the real 50,257-token GPT-2 BPE tokenizer.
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

## Open-Source License (Apache-2.0) & Companion Engineering Suite

`spin4TransportLLM` is released by **[AReCoS LLC](https://arecos.net)** under the permissive **[Apache License, Version 2.0](LICENSE)** for free academic, research, pretraining, and commercial deployment.

| Track | Scope | Access |
| :--- | :--- | :---: |
| **Open-Source (`Apache-2.0`)** | Full PyTorch SDK, chunked Triton SRAM & `T=1` decode kernels, MCP Workbench, and all raw JSON benchmarks (`LICENSE`) | **Free (Apache-2.0)** |
| **Custom GPU Pilots & Kernel R&D** | Joint GPU scaling evaluations (`RoPE` vs `FLA-PaTH` vs `Spin(4)`) and custom FlashAttention / Triton kernel engineering | **[Contact `info@arecos.net`](mailto:info@arecos.net?subject=Spin4TransportLLM%20GPU%20Pilot)** |
| **Companion Product: `orthogAndphysGuardLLM`** | Deterministic 7D SI physical-law verification and gain-scheduled Kalman slow memory governance (separately hosted & licensed) | **[`AReCoS-LLC/orthogAndphysGuardLLM`](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM)** |

---

## Cite the Papers

- **Current Paper (`v0.8.3`):** [Surjective Spin(4) Frame-Transport Attention for Formal State Tracking: SO(4) Geometry, Fair Baseline Comparisons, and Control Ablations](paper/Spin4ControlLLM_ArXiv_2026.pdf) — **Concept DOI (all versions): [10.5281/zenodo.25667835](https://doi.org/10.5281/zenodo.25667835)** · **This Version (`v0.8.3` / v2) DOI: [10.5281/zenodo.25703677](https://doi.org/10.5281/zenodo.25703677)**. *(The earlier Dec 24, 2026 companion preprint, DOI `10.5281/zenodo.25616980`, is superseded; see [`paper/notice/Record3_Superseded_Notice.pdf`](paper/notice/Record3_Superseded_Notice.pdf).)*

```bibtex
@misc{hussein2026spin4control,
  author    = {Hussein, Ahmed},
  title     = {{Surjective Spin(4) Frame-Transport Attention for Formal State Tracking: SO(4) Geometry, Fair Baseline Comparisons, and Control Ablations}},
  year      = {2026},
  month     = dec,
  version   = {v0.8.3},
  doi       = {10.5281/zenodo.25703677},
  url       = {https://doi.org/10.5281/zenodo.25703677},
  note      = {Concept DOI (all versions): 10.5281/zenodo.25667835. License: Apache-2.0. Code: https://github.com/AReCoS-LLC/spin4TransportLLM}
}
```

---

*Copyright (c) 2026 Ahmed Hussein (AReCoS LLC).*
