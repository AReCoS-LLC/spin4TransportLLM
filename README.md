# `FoX-Spin(4)` (`spin4TransportLLM`)

**Non-Commutative `SO(4)` Frame-Transport Attention with Scalar Forgetting Gate — Pure-Triton FlashAttention-2 (`O(T)` Memory to `32K`)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Triton: Pure-Triton FA2](https://img.shields.io/badge/Kernel-Pure--Triton_FA2_%2B_Split--K_Decode-0F766E.svg)](python/spin4_transport/forget_flash_attn.py)
[![Scale: 30M From-Scratch + 1.5B Uptraining](https://img.shields.io/badge/Verified-30M_n%3D8_%2B_Qwen2.5--1.5B-1F4E9E.svg)](#empirical-results)

**License:** **Apache License, Version 2.0 (`LICENSE`)** — permissive open-source license for research, pretraining, and commercial deployment.

---

## Why `FoX-Spin(4)`?

Standard positional encodings and modern gated-attention variants each solve only **one half** of long-context state tracking:

1. **Scalar forgetting (`FoX`, Lin et al. ICLR 2025)** decays stale context via a 1D cumulative log-gate $-(A_i - A_j)$, which excels at resetting across topic/function boundaries — **but a 1D scalar cannot track non-commutative nested structure** (e.g., `[ ( {` vs. `{ ( [` or nested AST scopes).
2. **Pure orthogonal transport (`SO(4)` / `Spin(4)`)** tracks non-commutative nested state via data-dependent 4D rotations $U_t \in SO(4)$ — **but because $\det(U_t) \equiv +1$ preserves norms forever, stale past context leaks once orthogonal axes fill up.**
3. **Householder reflection transport (`PaTH`, Yang et al. 2025)** mixes rotation and erasure via $I - \beta w w^\top$, **but breaks orthogonality ($M^{-1} \ne M^\top$)**, preventing standard FlashAttention factorability and costing `~17–20%` throughput at `32K`.

**`FoX-Spin(4)` combines both orthogonal mechanisms cleanly in a single FlashAttention-factorable score:**

$$S_{i,j} = \frac{(U_i q_i)^\top (U_j k_j)}{\sqrt{d}} - (A_i - A_j), \qquad j \le i$$

- **Non-commutative `SO(4)` frame transport:** $U_t = \prod_{u=1}^t \exp(\Delta \Omega_u) \in SO(4)$ parameterized surjectively via paired unit quaternions $\mathrm{Spin}(4) \cong \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R$, with causal depthwise `conv1d(k=4)` and token-selective boundary gating.
- **FP32 cumulative scalar forgetting gate:** $A_t = \sum_{u=1}^t \mathrm{softplus}(g_u) \ge 0$ kept strictly in FP32 inside SRAM tiles so $-(A_i - A_j) \le 0$ never overflows `exp` up to `T = 32,768+`.
- **Exact zero-atomic Triton backward:** By softmax row-shift invariance, $\frac{\partial \mathcal{L}}{\partial A_i} = -\sum_{j \le i} dS_{i,j} \equiv 0$; only $\frac{\partial \mathcal{L}}{\partial A_j} = +\sum_{i \ge j} dS_{i,j}$ is non-zero and accumulates directly in registers inside the `K/V` outer loop with zero extra HBM passes.
- **Zero external kernel dependencies:** Standalone pure-Triton FlashAttention-2 + Split-K `T = 1` FlashDecoding kernel (no `fla` / `flash-attn` dependency required).

---

## Empirical Results

### 1. From-Scratch `30M` Real-Python `2 × 2` Causal Factorial (`n = 8` Matched Seeds, `100M` Tokens/Seed, `NVIDIA L4`)

Every arm is parameter-matched (`10.64M` non-embedding body / `29.94M` total), trained on identical SHA-256-locked permissive Python shards (`T = 512` train → `2048` `4×` extrapolation) with per-model LR sweeps:

| Architecture (`n = 8` seeds) | `Spin(4)` | Forget Gate | `1×` Val PPL ($\downarrow$) | `4× d>=3` Delim ($\uparrow$) | `4×` AST Scope ($\uparrow$) | Statistical Comparison |
|---|:---:|:---:|---:|---:|---:|---|
| `NoPE` | No | No | `5.5451` | `26.27%` | `13.28%` | Baseline |
| `RoPE + YaRN` | No | No | `4.4920` | `57.54%` | `28.90%` | Loses `8/8` to `FoX-Spin(4)` |
| `ALiBi` | No | No | `4.3357` | `65.64%` | `36.52%` | Loses `8/8` on `4× d>=3` & `4×` scope |
| `Exp-Spin(4)` only (`v0.9.2`) | Yes | No | `4.5069` | `65.04%` | `36.71%` | Loses `8/8` to `FoX-Spin(4)` |
| `Pure FoX` only (`nope_forget`) | No | Yes | `4.4021` | `65.74%` | `38.00%` | **Loses `8/8` to `FoX-Spin(4)` on all 3 metrics** |
| Official `FLA 0.6.2 PaTH +conv` | — | — | `4.3035` | `66.47%` | `39.19%` | Prior `#1` baseline |
| **`FoX-Spin(4)` (Ours)** | **Yes** | **Yes** | **`4.2979`** | **`67.18%`** | **`40.21%`** | **`#1` overall — beats `Pure FoX` `8/8` (`p_perm = 0.00781`) & `FLA-PaTH +conv` `7/8` on `4×` scope (`p_t = 0.0215`, `p_perm = 0.0391`)** |

**Key takeaway (Super-Additive Synergy):** Neither `Spin(4)` alone (`4.507 / 65.04% / 36.71%`) nor `Pure FoX` alone (`4.402 / 65.74% / 38.00%`) beats `FLA 0.6.2 PaTH +conv`. Combining them in **`FoX-Spin(4)`** beats `Pure FoX` **`8/8` seeds across all 3 metrics** (`-0.1042` PPL `p = 8.0×10⁻⁵`, `+1.44 pp` `4× d>=3` `p = 5.3×10⁻⁵`, `+2.21 pp` `4×` scope `p = 0.00374`) and outperforms `FLA-PaTH +conv` on `4×` AST scope (`+1.02 pp`, `7/8`, `p_t = 0.0215`).

---

### 2. Pure-Triton `32K` Systems Benchmark (`30M` & `Qwen2.5-1.5B` Production Width, `NVIDIA L4` BF16)

All kernels pass strict CUDA FP32 (`<= 1e-5` fwd, `<= 5e-5` bwd) and BF16 (`<= 2e-2`) parity against FP64 dense references across MHA, GQA (`G = 3, 6`), `D_h = 64, 128`, Split-K `T = 1` FlashDecoding (`64..8192`), and end-to-end KV-cache equivalence (`3.7×10⁻⁷` max abs err), with **zero OOM up to `T = 32,768` on a single `22.6 GiB` L4**:

| Scale & Metric (`T = 32,768`, `B = 1`, `NVIDIA L4`) | `RoPE + FA2` (cuDNN) | `FLA 0.6.2 PaTH +conv` | `Pure FoX` (Triton) | **`FoX-Spin(4)` (Triton)** | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **`30M` Prefill `32K`** (`tok/s` / VRAM) | `183.6k` / `3.57 GiB` | `102.5k` | `146.5k` / `3.57 GiB` | **`123.2k` / `3.52 GiB`** | **`+20.2%` faster than `FLA-PaTH +conv`** |
| **`30M` Train `32K`** (`tok/s` / VRAM) | `47.9k` / `15.89 GiB` | `27.2k` | `36.5k` / `15.87 GiB` | **`31.8k` / `18.02 GiB`** | **`+17.1%` faster than `FLA-PaTH +conv`** |
| **`1.5B` (`28L, GQA G=6, D_h=128`) Prefill `32K`** | `8,852` / `8.22 GiB` | — | `6,308` / `8.25 GiB` | **`6,070` / `8.04 GiB`** | **`Spin(4)` adds only `3.8%` compute; *lower* VRAM than `RoPE+FA2`** |
| **`1.5B` (`28L, GQA G=6, D_h=128`) Train `32K`** | `2,067` / `9.71 GiB` | — | `1,486` / `9.91 GiB` | **`1,423` / `10.32 GiB`** | **`Spin(4)` adds only `4.2%` compute & `+4.1%` VRAM** |
| **`1.5B` `T = 1` Decode TPOT (`2K / 8K / 32K`)** | `28.2 / 28.3 / 28.2 ms` | — | `26.7 / 26.4 / 26.9 ms` | **`39.4 / 40.3 / 39.3 ms`** | **Flat `O(1)` across `16×` length (`316.7 KiB` state across 28L)** |

---

### 3. Production-Scale `Qwen2.5-1.5B` Attention-Swap Uptraining (`NVIDIA A100-40GB`)

Replacing native RoPE across all 28 layers of `Qwen/Qwen2.5-1.5B` (`1.54B` params, `GQA G = 6`, `D_h = 128`) with identity-initialized **`FoX-Spin(4)`** vs. **`Pure FoX`** (`0.0` exact step-0 logit difference, `+0.24%` params, `+36 MiB` VRAM), uptrained at `T = 2048` on disjoint Python repositories and evaluated zero-shot at **`2K (1×) / 8K (4×) / 16K (8×)`**:

#### Phase 2 Canary (`20M` Tokens/Arm — Verified; Full `100M`-Token Phase 3 In Progress)

| Metric (`Qwen2.5-1.5B`, `20M` tokens @ `T = 2048`) | `Pure FoX` (`NoPE + FoX`) | **`FoX-Spin(4)` (`SO(4) + FoX`)** | `Native RoPE` *(18T pretrained ref)* | **`FoX-Spin(4)` vs. `Pure FoX`** |
|---|---:|---:|---:|---|
| **Held-Out Python PPL (`2K / 8K / 16K`)** | `6.11 / 41.37 / 64.96` | **`3.02 / 3.27 / 4.00`** | `2.70 / 2.40 / 2.44` | **`2.0× / 12.6× / 16.3×` better** |
| **Multi-Key NIAH Exact Match `2K` (`n = 50`)** | `0.0%` | **`44.0%`** | `92.0%` | **`+44.0 pp`** |
| **Python AST `d >= 3` (`2K / 8K / 16K`)** | `62.3% / 38.2% / 31.9%` | **`78.1% / 75.2% / 73.4%`** | `80.5% / 80.3% / 80.1%` | **`+15.7 / +37.0 / +41.5 pp`** |
| **Python AST Scope (`2K / 8K / 16K`)** | `65.4% / 42.6% / 39.7%` | **`79.4% / 73.4% / 72.5%`** | `82.4% / 82.0% / 81.3%` | **`+14.0 / +30.8 / +32.9 pp`** |

*Note: `Native RoPE` starts from 18 Trillion tokens of RoPE pretraining, whereas both `Pure FoX` and `FoX-Spin(4)` start from bit-identical step-0 NoPE (`loss = 9.2525`). Full `100M`-token Phase 3 results will be added right before the public v1.0 release.*

---

## Quickstart

```bash
pip install -e .
pytest tests/ -q
```

### Drop-In `FoX-Spin(4)` Attention Layer

```python
import torch
from spin4_transport import Spin4FrameTransportAttention

attn = Spin4FrameTransportAttention(
    d_model=512,
    n_heads=8,
    causal=True,
    bivector_rank=64,
    boundary_gate=True,
    interaction_picture=True,
    zero_carrier_structural=True,
    map_type="exp",
    gen_conv_kernel_size=4,
    use_forget_gate=True,
    forget_gate_bias=-4.0,
).cuda()

x = torch.randn(2, 4096, 512, device="cuda", dtype=torch.bfloat16)
y = attn(x)  # Uses pure-Triton FlashAttention-2 + FP32 forget gate (O(T) memory)
```

### Standalone Pure-Triton FlashAttention-2 + FP32 Forget-Gate Kernel

```python
from spin4_transport import compute_forget_cumsum, fused_forget_flash_attention

# q: (B, H_q, T, D_h), k/v: (B, H_kv, T, D_h), A_fg: (B, H_q, T) FP32 cumulative decay >= 0
out = fused_forget_flash_attention(q, k, v, A_fg, causal=True)
```

---

## Honest Scope & Limitations

- **From-scratch pretraining scale:** Full multi-seed from-scratch pretraining is verified at `30M` parameters (`100M` tokens/seed, `n = 8` seeds). At `1.5B` scale (`Qwen2.5-1.5B`), we provide `32K` Triton systems benchmarks and attention-swap uptraining (`20M` canary verified, `100M` full run in progress), not `20B–100B`-token from-scratch pretraining.
- **Decode launch overhead:** At `B = 1` eager PyTorch decode on `1.5B`, `FoX-Spin(4)` (`39.3 ms/tok`) is flat `O(1)` across `2K–32K` but ~`11 ms` slower than cuDNN RoPE (`28.2 ms/tok`) due to per-layer Python kernel-launch overhead (eliminable via CUDA Graphs / `torch.compile`).
- **Community scaling invitation:** Everything in this repository — PyTorch modules, pure-Triton forward/backward/decode kernels, and benchmark harnesses — is released under **Apache-2.0** so researchers with H100/TPU clusters can evaluate `1B–7B` from-scratch pretraining directly.

---

## Citation & Preprint

An updated Zenodo preprint consolidating the full `30M` `2 × 2` factorial, `32K` pure-Triton systems suite, and `Qwen2.5-1.5B` uptraining results will be published alongside the v1.0 release.

```bibtex
@software{hussein2027foxspin4,
  author  = {Hussein, Ahmed},
  title   = {{FoX-Spin(4): Non-Commutative SO(4) Frame-Transport Attention with Scalar Forgetting Gate}},
  year    = {2027},
  license = {Apache-2.0},
  url     = {https://github.com/AReCoS-LLC/spin4TransportLLM}
}
```
