# `FoX-Spin(4)` (`spin4TransportLLM`)

**Non-Commutative `SO(4)` Frame-Transport Attention with Scalar Forgetting Gate — Pure-Triton FlashAttention-2 (`O(T)` Memory to `32K`)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Triton: Pure-Triton FA2](https://img.shields.io/badge/Kernel-Pure--Triton_FA2_%2B_Split--K_Decode-0F766E.svg)](python/spin4_transport/forget_flash_attn.py)
[![Scale: 30M From-Scratch + 1.5B Uptraining](https://img.shields.io/badge/Verified-30M_n%3D8_%2B_Qwen2.5--1.5B-1F4E9E.svg)](#empirical-results)

**License:** **Apache License, Version 2.0 (`LICENSE`)** — permissive open-source license for research, pretraining, and commercial deployment.
**Preprint PDF:** [`paper/FoX_Spin4_Preprint_2027.pdf`](paper/FoX_Spin4_Preprint_2027.pdf)

<p align="center">
  <img src="docs/assets/fox_spin4_scaling_figure.png" alt="FoX-Spin(4) 3-Panel Scaling Figure: 30M 2x2 Factorial, Qwen2.5-1.5B Length Extrapolation, and 32K Pure-Triton Systems Scaling" width="100%" />
</p>

---

## Why `FoX-Spin(4)`?

Standard positional encodings and modern gated-attention variants each solve only **one half** of long-context state tracking:

1. **Scalar forgetting (`FoX`, Lin et al. ICLR 2025)** decays stale context via a 1D cumulative log-gate $-(A_i - A_j)$, which excels at resetting across topic/function boundaries — **but a 1D scalar cannot track non-commutative nested structure** (e.g., `[ ( {` vs. `{ ( [` or nested AST scopes).
2. **Pure orthogonal transport (`SO(4)` / `Spin(4)`)** tracks non-commutative nested state via data-dependent 4D rotations $U_t \in SO(4)$ — **but because $\det(U_t) \equiv +1$ preserves norms forever, stale past context leaks once orthogonal axes fill up.**
3. **Householder reflection transport (`PaTH`, Yang et al. 2025)** mixes rotation and erasure via $I - \beta w w^\top$, **but its factors are not orthogonal ($M^{-1} \ne M^\top$)**, so the transform cannot be folded into a one-time rotation of `Q`/`K` and needs its own blockwise kernel; at `32K` it runs `17–20%` slower than `FoX-Spin(4)`.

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
| `NoPE` | No | No | `5.5451` | `26.27%` | `13.28%` | Loses `8/8` on all 3 metrics |
| `RoPE + YaRN` | No | No | `4.2909` | `57.54%` | `36.41%` | Loses `8/8` on `4× d>=3` & `4×` scope; `1×` PPL tied (`4/8`, `p_t = 0.557`) |
| `ALiBi` | No | No | `4.3357` | `65.64%` | `36.52%` | Loses `8/8` on `4× d>=3` & `4×` scope (`7/8` on PPL) |
| `Exp-Spin(4)` only (`v0.9.2`) | Yes | No | `4.5069` | `65.04%` | `36.71%` | Loses `8/8` to `FoX-Spin(4)` |
| `Pure FoX` only (`nope_forget`) | No | Yes | `4.4021` | `65.74%` | `38.00%` | **Loses `8/8` to `FoX-Spin(4)` on all 3 metrics** |
| Official `FLA 0.6.2 PaTH +conv` | — | — | `4.3035` | `66.47%` | `39.19%` | Loses `7/8` on `4×` scope; `1×` PPL and `4× d>=3` not significant |
| **`FoX-Spin(4)` (Ours)** | **Yes** | **Yes** | **`4.2979`** | **`67.18%`** | **`40.21%`** | **`#1` on both `4×` structural metrics — beats `Pure FoX` `8/8` (`p_perm = 0.00781`) & `FLA-PaTH +conv` `7/8` on `4×` scope (`p_t = 0.0215`, `p_perm = 0.0391`)** |

**Key takeaway (strict complementarity):** Neither `Spin(4)` alone (`4.507 / 65.04% / 36.71%`) nor `Pure FoX` alone (`4.402 / 65.74% / 38.00%`) beats `FLA 0.6.2 PaTH +conv`. Combining them in **`FoX-Spin(4)`** beats `Pure FoX` **`8/8` seeds across all 3 metrics** (`-0.1042` PPL `p = 8.0×10⁻⁵`, `+1.44 pp` `4× d>=3` `p = 5.3×10⁻⁵`, `+2.21 pp` `4×` scope `p = 0.00374`) and outperforms `FLA-PaTH +conv` on `4×` AST scope (`+1.02 pp`, `7/8`, `p_t = 0.0215`). It also beats `Spin(4)` alone `8/8` on all 3 metrics. On `1×` PPL, `FoX-Spin(4)`, `RoPE + YaRN` (numerically lowest, `4.2909`) and `PaTH +conv` are statistically tied. This is complementarity, not factorial super-additivity: relative to `NoPE`, the two mechanisms' gains overlap, so the additive interaction is negative.

---

### 2. Pure-Triton `32K` Systems Benchmark (`30M` & `Qwen2.5-1.5B` Production Width, `NVIDIA L4` BF16)

All kernels pass strict CUDA FP32 (`<= 1e-5` fwd, `<= 5e-5` bwd) and BF16 (`<= 2e-2`) parity against FP64 dense references across MHA, GQA (`G = 3, 6`), `D_h = 64, 128`, Split-K `T = 1` FlashDecoding (`64..8192`), and end-to-end KV-cache equivalence (`3.7×10⁻⁷` max abs err), with **zero OOM up to `T = 32,768` on a single L4 (`22,563 MiB` = `22.0 GiB` usable)**. Memory is in GiB (`1024 MiB`):

| Scale & Metric (`T = 32,768`, `B = 1`, `NVIDIA L4`) | `RoPE + FA2` (PyTorch SDPA) | `FLA 0.6.2 PaTH +conv` | `Pure FoX` (Triton) | **`FoX-Spin(4)` (Triton)** | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **`30M` Prefill `32K`** (`tok/s` / VRAM) | `183.6k` / `3.48 GiB` | `102.5k` / `3.48 GiB` | `146.5k` / `3.48 GiB` | **`123.2k` / `3.44 GiB`** | **`+20.2%` faster than `FLA-PaTH +conv`** |
| **`30M` Train `32K`** (`tok/s` / VRAM) | `47.9k` / `15.51 GiB` | `27.2k` / `16.06 GiB` | `36.5k` / `15.50 GiB` | **`31.8k` / `17.60 GiB`** | **`+17.1%` faster than `FLA-PaTH +conv`** |
| **`1.5B` (`28L, GQA G=6, D_h=128`) Prefill `32K`** | `8,852` / `8.03 GiB` | — | `6,308` / `8.05 GiB` | **`6,070` / `7.85 GiB`** | **`Spin(4)` costs only `3.8%` throughput vs. `Pure FoX`; *lower* VRAM than `RoPE+FA2`** |
| **`1.5B` (`28L, GQA G=6, D_h=128`) Train `32K`** | `2,067` / `9.48 GiB` | — | `1,486` / `9.68 GiB` | **`1,423` / `10.08 GiB`** | **`Spin(4)` costs only `4.2%` throughput & `+4.1%` VRAM vs. `Pure FoX`** |
| **`1.5B` `T = 1` Decode TPOT (`2K / 8K / 32K`)** | `28.2 / 28.3 / 28.2 ms` | — | `26.7 / 26.4 / 26.9 ms` | **`39.4 / 40.3 / 39.3 ms`** | **Flat across `16×` length; `O(1)` transport state of `316,736 B` (`309.3 KiB`) across 28L** |

---

### 3. Production-Scale `Qwen2.5-1.5B` Attention-Swap Uptraining (`NVIDIA A100`, `100M` Tokens/Arm)

Replacing native RoPE across all 28 layers of `Qwen/Qwen2.5-1.5B` (`1.54B` params, `GQA G = 6`, `D_h = 128`) with identity-initialized **`FoX-Spin(4)`** vs. **`Pure FoX`** (`0.0` exact step-0 logit difference, `+0.24%` params, `+36 MiB` VRAM), uptrained for `100M` tokens (`1,525` steps, `1` clean epoch across `22,770` unique permissive Python repos, `0` repo overlap) at `T = 2048` and evaluated zero-shot at **`2K (1×) / 8K (4×) / 16K (8×)`**:

| Metric (`Qwen2.5-1.5B`, `100M` tokens @ `T = 2048`) | `Pure FoX` (`NoPE + FoX`) | **`FoX-Spin(4)` (`SO(4) + FoX`)** | `Native RoPE` *(18T Pretrained Ceiling)* | **`FoX-Spin(4)` vs. `Pure FoX`** |
|---|---:|---:|---:|---|
| **Held-Out Python PPL (`2K / 8K / 16K`)** | `3.06 / 6.30 / 6.53` | **`2.77 / 2.56 / 2.76`** | `2.61 / 2.36 / 2.35` | **ZERO `2K→16K` drop · `2.46× / 2.36×` better at `8K/16K`** |
| **Python AST `d >= 3` (`2K / 8K / 16K`)** | `77.9% / 65.7% / 64.0%` | **`80.1% / 79.6% / 78.5%`** | `80.9% / 80.8% / 80.6%` | **`+2.2 / +14.0 / +14.5 pp`** *(within `0.8–2.1 pp` of 18T RoPE!)* |
| **Python AST Scope (`2K / 8K / 16K`)** | `79.7% / 63.9% / 60.1%` | **`81.5% / 78.3% / 77.6%`** | `85.7% / 83.4% / 82.9%` | **`+1.8 / +14.4 / +17.5 pp`** |
| **Multi-Key NIAH Exact (`2K / 8K / 16K`, `n = 50`)** | `78% / 0% / 0%` *(tok: `89/4/12%`)* | **`84% / 16% / 2%`** *(tok: `91/53/16%`)* | `90% / 80% / 98%` | **`+6 / +16 / +2 pp` exact (`+49 pp` token acc at `8K`)** |

*Note: `Native RoPE` starts from 18 Trillion tokens of native `32K` RoPE pretraining, whereas both `Pure FoX` and `FoX-Spin(4)` start from bit-identical step-0 NoPE (`loss = 9.2525`). At the `20M`-token Canary checkpoint (`qwen1p5b_canary_*.json`), `FoX-Spin(4)` already outperformed `100M`-token `Pure FoX` (`3.02 / 3.27 / 4.00` vs. `3.06 / 6.30 / 6.53` PPL).*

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

- **From-scratch pretraining scale:** Full multi-seed from-scratch pretraining is verified at `30M` parameters (`100M` tokens/seed, `n = 8` seeds). At `1.5B` scale (`Qwen2.5-1.5B`), we provide `32K` Triton systems benchmarks and `100M`-token attention-swap uptraining (`2K / 8K / 16K`), where `8K/16K` exact-match NIAH (`16% / 2%`) still trails the `18T`-pretrained native `32K` RoPE ceiling (`80% / 98%`) despite cleanly beating `Pure FoX` (`0% / 0%`). From-scratch `1B–7B` pretraining on `20B–100B+` tokens remains open for community H100/TPU evaluation.
- **Decode launch overhead:** At `B = 1` eager PyTorch decode on `1.5B`, `FoX-Spin(4)` (`39.3 ms/tok`) is flat `O(1)` across `2K–32K` but ~`11 ms` slower than RoPE with PyTorch SDPA (`28.2 ms/tok`) due to per-layer Python kernel-launch overhead (eliminable via CUDA Graphs / `torch.compile`).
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
