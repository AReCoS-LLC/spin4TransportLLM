# Reproducibility, Architecture Support & Independent Replication Protocol (`v0.6.0`)

This document provides the complete versioned configurations, exact commands, hardware/software disclosure requirements, architectural constraints, and pre-registered outside-team reproduction protocol for **`spin4TransportLLM` (`v0.6.0`)**.

Path A (**Zero-Retraining Orthogonal LLM Wrappers**) and Path B (**Trainable Paired Unit-Quaternion $\mathrm{Spin}(4)$ Attention Architecture**) are strictly separated in code, telemetry, benchmarks, and replication criteria.

---

## 1. Versioned Configuration & Artifact Index

| Asset | Path | Purpose |
|---|---|---|
| Master v0.6.0 Eval Config | [`benchmarks/configs/systems_eval_v060.json`](benchmarks/configs/systems_eval_v060.json) | Exact hyperparameters, seeds, batch sizes, concurrency levels, context lengths, and dataset split sizes for Suites 6A–6D |
| Telemetry & Memory Harness | [`benchmarks/sys_metrics.py`](benchmarks/sys_metrics.py) | Cross-platform process-tree RSS (including child worker processes), CUDA `allocated` vs. `reserved` MiB, component memory breakdown, latency p50/p95, deployment cost, and environment/dispatch disclosure |
| Suite 6A (Profiling, KV-Cache, Concurrency & 8K Drift) | [`benchmarks/profile_and_bench_kvcache.py`](benchmarks/profile_and_bench_kvcache.py) | Curvature profiler (separate vs. fused), KV-cache storage A/B (`cat` vs. `preallocated` vs. `paged`), concurrency (`B = 1, 4, 8`), context scaling & OOM probe (`T = 128..8192`), and 8K numerical drift |
| Suite 6B (Layer vs. Full-Model & Wrapper Overhead) | [`benchmarks/bench_layer_vs_fullmodel.py`](benchmarks/bench_layer_vs_fullmodel.py) | Strictly separated Path A wrapper overhead (`Cl(N,0)` + Orthogonal/Taha–Gauss filters on `GPT-2` / `DistilGPT-2`) vs. Path B isolated transport, isolated single layer, and complete 12-layer 124M model |
| Suite 6C (Multi-Seed Equal-Token vs. Equal-Compute) | [`benchmarks/bench_equal_token_vs_equal_compute.py`](benchmarks/bench_equal_token_vs_equal_compute.py) | 3-seed extended TinyStories BPE training across all 6 Path B models (`rope_tx`, `alibi_tx`, `abelian_so2_tx`, `spin4_tx`, `spin4_taha_curv`, `hybrid_spin4_rope`) under equal-token AND equal-wall-clock-compute budgets |
| Suite 6D (Extended Path A Public Evaluation) | [`benchmarks/bench_pathA_extended_public.py`](benchmarks/bench_pathA_extended_public.py) | Larger disjoint public splits: `allenai/sciq` (`80` passages + `150` MCQA), `qiaojin/PubMedQA` (`80` abstracts), `Salesforce/wikitext` (`50` neutral), and `truthfulqa/truthful_qa` (`80` MC1 unrelated capability preservation); supports local ONNX (`GPT-2` / `DistilGPT-2`) and `--hf-model Qwen/Qwen2.5-1.5B-Instruct` |
| Unified CUDA GPU Colab Notebook | [`notebooks/spin4_v060_full_systems_colab.ipynb`](notebooks/spin4_v060_full_systems_colab.ipynb) | Runs Suites 6A, 6B, extended multi-seed 124M `gpu_scaling_124m.py`, and Suite 6D on `Qwen/Qwen2.5-1.5B-Instruct` on T4/L4/A100 GPUs |
| Pre-Publish Integrity Gate (`P1–P4`) | [`checks/publish_gate.py`](checks/publish_gate.py) | Runs all Python unit tests (`P1`), Node.js browser engine checks (`P2`), raw JSON schema & invariant checks (`P3`), and claim/manifest checks (`P4`) |

---

## 2. Exact Reproduction Commands

### Environment Setup (Python 3.9+ / PyTorch 2.0+)
```bash
git clone https://github.com/AReCoS-LLC/spin4TransportLLM.git
cd spin4TransportLLM
git checkout v0.6.0   # or pinned commit SHA from JSON `environment.git_commit`
pip install --no-build-isolation --no-deps -e .
pip install numpy torch tokenizers huggingface_hub pyarrow onnxruntime
# Optional for GPU HF instruction models & Triton:
# pip install transformers accelerate triton
```

### Verification & Unit Tests (`P1–P4`)
```bash
# Run full Python unit test suite (including FP64 KV-cache parity, GQA, chunk boundaries, T=4096 drift, RSS monitor)
PYTHONPATH=python python -u -m unittest discover -s tests -v

# Run full pre-publish gate (P1 Python tests, P2 Node.js browser math, P3 JSON invariants, P4 claim/manifest hygiene)
python checks/publish_gate.py
```

### Reproducing All v0.6.0 Benchmark Suites (CPU or CUDA GPU)
```bash
# Suite 6A: Curvature profiling, KV-cache (cat vs preallocated vs paged), B=1/4/8 concurrency, T=128..8192 capacity & drift
PYTHONPATH=python python -u benchmarks/profile_and_bench_kvcache.py \
  --config benchmarks/configs/systems_eval_v060.json \
  --output benchmarks/results/v060_kvcache_profile_and_8k_drift.json

# Suite 6B: Strictly separated Path A wrapper incremental overhead vs Path B isolated transport / layer / complete 124M model
PYTHONPATH=python python -u benchmarks/bench_layer_vs_fullmodel.py \
  --config benchmarks/configs/systems_eval_v060.json \
  --output benchmarks/results/v060_layer_vs_fullmodel_and_wrappers.json

# Suite 6C: 3-seed extended TinyStories BPE equal-token vs equal-compute training across all 6 Path B models
PYTHONPATH=python python -u benchmarks/bench_equal_token_vs_equal_compute.py \
  --config benchmarks/configs/systems_eval_v060.json \
  --output benchmarks/results/v060_equal_token_vs_equal_compute.json

# Suite 6D (CPU ONNX): Extended Path A public evaluation on Xenova/gpt2 & Xenova/distilgpt2 (+ TruthfulQA-80 preservation)
PYTHONPATH=python python -u benchmarks/bench_pathA_extended_public.py \
  --config benchmarks/configs/systems_eval_v060.json \
  --output benchmarks/results/v060_pathA_extended_public.json

# Suite 6D (CUDA GPU Instruction Model): Qwen2.5-1.5B-Instruct on the exact same 4 public datasets
PYTHONPATH=python python -u benchmarks/bench_pathA_extended_public.py \
  --config benchmarks/configs/systems_eval_v060.json \
  --hf-model Qwen/Qwen2.5-1.5B-Instruct \
  --output benchmarks/results/gpu_v060_pathA_qwen25_1p5b_instruct.json

# Extended 124M Multi-Seed GPU Scaling (T4/L4/A100, equal-token + equal-compute + allocated/reserved VRAM)
PYTHONPATH=python python -u benchmarks/gpu_scaling_124m.py \
  --amp --steps 1200 --eval-every 150 --seq-len 256 --batch-size 8 \
  --seeds 11,22 --variants rope_tx,alibi_tx,abelian_so2_tx,spin4_tx,spin4_taha_curv,hybrid_spin4_rope \
  --out benchmarks/results/gpu_v060_124m_extended_multiseed.json
```

### Rebuilding Paper Figures & Preprint PDF
```bash
python paper/generate_figures.py
cd paper && pdflatex -interaction=nonstopmode Spin4TransportLLM_Preprint_2026.tex && pdflatex -interaction=nonstopmode Spin4TransportLLM_Preprint_2026.tex
```

---

## 3. Mandatory Reporting & Methodology Disclosure Checklist

Every published JSON generated by `v0.6.0` automatically records:
1. **Software, Hardware & Pinning:** `git_commit`, `git_dirty`, OS, Python, PyTorch, NumPy, Triton, ONNX Runtime, CPU thread count, CUDA version, GPU model, total VRAM, and PyTorch SDPA backend flags (`flash_sdp_enabled`, `mem_efficient_sdp_enabled`, `math_sdp_enabled`).
2. **Explicit Kernel Dispatch Telemetry:** `get_last_dispatch_backend()` records the exact execution path actually invoked on every run (`triton_single_block_sram`, `triton_chunked_512`, `pytorch_cuda_fallback`, or `pytorch_cpu_fallback`) — never conflating fallback runs with Triton runs.
3. **Timing Discipline:** Warm-up trials, repeated timed trials (`median`, `mean`, `std`, `p95` ms), explicit `torch.cuda.synchronize()` around GPU measurements, and strict separation of pure training time (`pure_train_s`) from validation overhead (`validation_overhead_s`).
4. **Memory Transparency:** Process-tree system RAM (`phase_peak_tree_rss_mib`, summing parent + any descendant worker processes) across loading, data preparation, training, and inference; CUDA `allocated_mib` / `max_allocated_mib` separately from `reserved_mib` / `max_reserved_mib`; and explicit component breakdown (`weights_and_buffers_mib`, `gradients_mib`, `optimizer_states_mib`, `transport_buffers_and_state_mib`, `kv_cache_allocated_mib` / `kv_cache_active_mib`, and residual `activations_and_workspace_est_mib`).

---

## 4. Supported Architectures, Head Layouts, Complexity & Quantization Limits

| Dimension | Specification & Honest Constraints |
|---|---|
| **Path A (Wrappers) Compatibility** | Any autoregressive causal LM exposing next-token logits (`HuggingFace transformers`, `vLLM`, `ONNX Runtime`, custom PyTorch). Zero weight modification, zero retraining. Subspace memory scales linearly with vocabulary size `V`: `~4–12 MiB` FP64 for `V = 50,257` (`~12–36 MiB` for `V = 151,936`). |
| **Path B Head Dimension** | Requires `head_dim % 4 == 0` (each 4D block receives an exact `Spin(4) ≅ SU(2)_L × SU(2)_R → SO(4)` paired unit-quaternion rotation, distinct from `SE(3)` dual quaternions). Standard LLM head dims (`64, 96, 128, 256`) satisfy this natively. |
| **MHA / GQA / MQA Support** | Fully supported via `n_kv_heads` (`1 <= n_kv_heads <= n_heads`, `n_heads % n_kv_heads == 0`). All query heads sharing a KV group share one `(U_L, U_R)` frame so relative transport `U_i^T U_j` cancels identically and prefix-scan work scales with `n_kv_heads`. |
| **Direct-Sum Hybrid Heads** | Supported via `n_spin4_heads` (`1 <= n_spin4_heads <= n_kv_heads`): the first `n_spin4_heads` KV groups use non-commutative `Spin(4)` transport while the remaining `n_kv_heads - n_spin4_heads` KV groups use standard `SO(2)` RoPE. |
| **Transport State vs. Complete KV Cache** | **Critical distinction:** The cumulative transport frame state `(U_L, U_R)` in `Spin4KVCache` is **constant-size in sequence length `T`** (`O(B · L · H_spin4_kv · (D_h/4) · 8)` FP32 floats). This does **NOT** make the complete KV cache constant-size: stored `K, V` tensors still grow linearly as **`O(B · L · H_kv · T · D_h)`**. Default `storage="preallocated"` and `storage="paged"` (`page_size=64` online-softmax `_paged_sdpa`) eliminate repeated `torch.cat` copying (`O(G)` vs. `O(G·P + G²)`). |
| **Scan Complexity vs. Full Attention** | The `Spin(4)` parallel prefix scan costs **`O(T)` work and `O(log T)` parallel depth**. Full causal attention (`scaled_dot_product_attention`) remains **`O(T² · D_h)`** (or block-sparse/FlashAttention memory `O(T)` with `O(T²)` FLOPs). |
| **Hardware & Precision / Quantization Limits** | Linear projections (`Q, K, V, O, FFN`) support `FP32`, `BF16`, `FP16` (with `GradScaler`), and weight-only `INT8`/`INT4` quantization. **Hard numerical requirement:** Lie-algebra bivector generators `u_L, u_R` and cumulative unit-quaternion frames `(U_L, U_R)` **MUST accumulate in `FP32`** (or `FP64` for verification). Quantizing cumulative quaternion products directly to `FP16`/`INT8` induces unit-norm drift over long contexts (`T >= 2048`) and is unsupported. Triton kernels require NVIDIA CUDA GPUs with Triton installed; CPU and non-Triton environments automatically execute and report `pytorch_cpu_fallback` / `pytorch_cuda_fallback`. |

---

## 5. Outside-Team Independent Reproduction Protocol & Pre-Registered Success Criteria

To validate practical reliability independently of AReCoS LLC's internal runs, an external engineering team should execute the following two-track protocol on a fresh machine/container from a clean `git clone` of tag `v0.6.0` and log all raw JSON outputs plus `environment` disclosures without code edits:

### Track 1 — Path A Zero-Retraining Wrapper Verification (CPU or Single GPU, ~15 min)
1. **Run:** `benchmarks/bench_pathA_extended_public.py` on `Xenova/gpt2` (CPU) and/or `Qwen/Qwen2.5-1.5B-Instruct` (GPU) using `benchmarks/configs/systems_eval_v060.json`.
2. **Pre-Registered Pass Criteria:**
   - **Exact Gram-Schmidt Orthogonality:** `||U_syn^T U_top||_F <= 1e-12` across every domain and model (`status == "VERIFIED"`).
   - **Neutral-Prose KL Recovery:** Newton + causal-gated filtering reduces WikiText-2 neutral-prose KL divergence relative to fixed always-on (`lam=4.5`) by **`>= 85%`** across all evaluated domains.
   - **Unrelated Capability Preservation:** `TruthfulQA` MC1 accuracy under Newton + causal-gated filtering stays within **`<= 2.5` percentage points** of raw baseline (zero catastrophic general-knowledge regression).
   - **Low Wrapper Overhead:** Incremental per-token filter overhead stays `< 15%` of base CPU step time (or `< 1.5 ms/token` on GPU) with subspace RAM `< 50 MiB`.

### Track 2 — Path B Architecture, KV-Cache, Warm-Start & GPU Parity Verification (CPU + 1× NVIDIA GPU, ~30–60 min)
1. **Run:** `python -u -m unittest discover -s tests -v`, `benchmarks/profile_and_bench_kvcache.py`, `benchmarks/run_v050_ruler_warmstart_suite.py`, and (on CUDA GPU) `notebooks/spin4_v060_full_systems_colab.ipynb`.
2. **Pre-Registered Pass Criteria:**
   - **Exact Mathematical & Cache Parity:** All unit tests pass (`100%`), including FP64 KV-cache parity `< 1e-12` across `cat`, `preallocated`, and `paged` backends, GQA warm-start parity `< 1e-11`, and ragged chunk boundaries (`T = 1, 511, 512, 513, 1025`) `< 1e-11`.
   - **KV-Cache Copy Reduction:** `preallocated` and `paged` storage cut total decode byte copies by **`>= 75%`** compared to legacy `torch.cat` at `prefill=256, decode=64` with zero parity loss.
   - **Long-Context Numerical Stability (`T = 8192`):** FP32 cumulative unit-quaternion norm drift `< 1e-5` and `Q`-isometry drift `< 1e-4` through `T = 8192`.
   - **Zero-Spike `RoPE -> Spin(4)` Warm-Start:** Step-0 cross-entropy delta `|ΔCE_0| <= 1e-5` in FP32 (`<= 1e-11` in FP64), retaining `>= 98%` base-task accuracy while outperforming continued `RoPE` by **`>= +10` percentage points** mean Depth-2 nested-scope accuracy.
   - **CUDA Triton Dispatch & Honest Resource Pairing (GPU track):** `backend.forward` reports `triton_single_block_sram` (`T <= 2048`) or `triton_chunked_512` (`T > 2048`), Triton FP32 parity `< 1e-4` (fwd) / `< 1e-3` (bwd), and every reported model pairs its own quality metric directly with its measured `allocated`/`reserved` VRAM, `tok/s`, and slowdown ratio vs. `RoPE`.
