# Preregistration — Part 6 (`v0.9.2`): Gated-Step Decoupled All-6 Zero-Carrier `Exp-Spin(4)` vs. Official `FLA 0.6.2 PaTH`

- **Date Locked:** 2026-12-29 (committed on local branch `feat/v092-gated-decoupled-exp-spin4` BEFORE any `v0.9.2` GPU run)
- **Status:** LOCKED PRE-EXECUTION CONTRACT (Strictly local / IP-hold — do not push until owner review)
- **Motivation from Completed `v0.9.1` (`CLOSED_GAP_SUB_PATH`, `n = 8`, `a3f5208` / `d9c276b`):**
  - In `v0.9.1`, `6/6` zero-RoPE fused Triton SRAM `Exp-Spin(4)` jumped **`+27.00 pp`** over `v0.9.0` Hybrid (`33.59% -> 60.59%`, `8/8` wins, `p_t = 5.97e-6`), beat `RoPE` by **`+45.65 pp`** (`8/8` wins), closed **`83.2%`** of the gap to official `FLA 0.6.2 PaTH` (`66.06%`), AND **beat `FLA-PaTH` on BOTH training (`65.6k` vs. `59.4k`, `+10.4%`) and inference (`158.2k` vs. `140.3k`, `+12.8%`) throughput**.
  - However, because `v0.9.1`'s 2-point `biv_lr_scale in {0.25, 1.0}` sweep pinned `lr_backbone` down **`4.2x`** to `6.0e-4` (vs. `2.5e-3` for `RoPE` & `FLA-PaTH`) just to keep `lr_biv = 1.5e-4` stable, `1x` PPL rose to `4.7789` (`1.0936x`, missing No-Harm), with an **`r = -0.8977` (`p = 0.00248`, `-2.92 pp` per `+0.10` PPL)** cross-seed correlation explaining the remaining `-5.47 pp` `4x` deficit.
  - Furthermore, unlike `FLA-PaTH` (which uses a sparse per-head step gate $\beta_t = 2\sigma(w_\beta^\top x_t - 2.0)$ so filler tokens collapse cleanly to $H_t \approx I$), `v0.9.1` ran ungated (`boundary_gate=False`), forcing rank-16 projections to zero all `576` bivector coordinates on every filler token.

---

## 1. First-Principles Mathematical Upgrade (Zero Patches)
1. **Continuous-Time Lie-Group Step-Size Discretization (`boundary_gate=True`, `boundary_gate_bias=2.0`):**
   - Models $\dot{U}(t) = \Omega(t)\,U(t) \implies U_t = \exp(\Delta t_t\,\hat{\Omega}_t)\,U_{t-1}$ with per-head scalar step-size gate $\Delta t_t = \sigma(w_g^\top x_t - 2.0) \in (0, 1)$ (`g_0 = 0.1192` at step 0, exact analog of `PaTH`'s $\beta_t = 2\sigma(w_\beta^\top x_t - 2.0)$).
   - Preserves `gate_proj.weight = 0`, `gate_proj.bias = -2.0` at step 0 (verified in unit tests; zero random phase perturbation, exact NoPE equivalence `< 1e-12` FP64 at step 0, non-zero gradients on `biv_up` at step 0 and `gate_proj` by step 1).
   - Reduces step-1 multiplicative curvature by `~70x` while allowing filler tokens to emit $\Delta t_t \to 0 \implies R_t = \exp(0) = I$ (zero holonomy drift at `4x`!) and structural delimiters/scopes to open $\Delta t_t \to 1$ (full surjective $\mathrm{SO}(4)$ coverage up to $\pi$).
2. **Properly Decoupled Lie-Algebra LR Conditioning Grid (Strictly Validation-Selected on `val.bin`):**
   - `lr_backbone in {6e-4, 1.0e-3, 1.5e-3, 2.5e-3, 4.0e-3}` (5 points — guarantees `1.0e-3`, `1.5e-3`, and `2.5e-3` are strictly interior)
   - × `biv_lr_scale in {0.06, 0.20, 0.60}` (3 log-spaced ratios covering `lr_biv = 1.5e-4, 5.0e-4, 1.5e-3` at `lr_backbone = 2.5e-3`).
   - `gate_proj` trains at `lr_backbone` (matching `PaTH`'s `beta_proj`); `biv_down` & `biv_up` train at `lr_backbone * biv_lr_scale`, strictly preserved under cosine decay.

## 2. Locked Dataset, Parity Gate, Parameter Parity & Protocol
- **Exact Cached Shards from `v0.9.0` (`MyDrive/spin4_v090_phaseA/data/`):** Hard SHA-256 verified against `benchmarks/results/v090_phase_a_real_code.json` before running any stage.
- **Mandatory Pre-Training CUDA Parity Gate:** `bench_v092_gated_expspin4.py --parity-only` MUST pass fused Triton SRAM `Exp-Spin(4)` (`triton_single_block_sram_recompute_exp` & `triton_gqa_sram_recompute_exp`) against FP64 PyTorch across `T in {16, 64, 512, 2048}`.
- **Exact Parameter Parity (`d_ff = 1513`):** **`29,936,922` parameters** (`-102` params / `-0.00034%` vs. `rope_only` `29,937,024`; `-3,582` params / `-0.012%` vs. official `FLA-PaTH` `29,940,504` — strictly fewer parameters than BOTH baselines!).
- **Training Budget:** Identical to `v0.9.0` / `v0.9.1`: `15` sweep points × `15M` tok (`225M` tok) + `8` confirmatory seeds (`101..108`) × `100M` tok (`800M` tok) = `1.025B` tokens (`~4.5` L4 GPU-hrs, `$0` extra spend).

## 3. Locked Confirmatory Decision Table (`m = 1` vs. Archived `FLA 0.6.2 PaTH`)
- **Primary Safety (No-Harm):** Held-out `1x` test PPL one-sided 95% non-inferiority vs. archived `v0.9.0` `rope_only` (`4.3695`, margin $\Delta\mathrm{CE} \le \ln(1.01) = 0.0099503$ nats, $\alpha = 0.05$).
- **Primary Confirmatory Comparison (`m = 1`):** `all6_gated_exp_spin4_zc` vs. archived 8-seed official `FLA 0.6.2 PaTH` (`66.06% [65.10, 67.02]`) on `4x d >= 3` (paired Student-$t$ + exact $2^8 = 256$ sign-flip permutation).
- **Secondary Diagnostics:** Paired comparisons vs. archived `v0.9.1` ungated `all6_exp_spin4_zc` (`60.59%`, `4.7789` PPL), `v0.9.0` Hybrid (`33.59%`), `RoPE` (`14.94%`), `4x` AST scope, and fused Triton train/inference `tok/s`.
- **Locked Verdicts (Identical Bars to `v0.9.1`):**
  - **`BEAT_PATH`:** `v0.9.2 > FLA-PaTH` (`p_t < 0.05`, perm `p < 0.05`, non-overlapping 95% CIs) **AND** No-Harm PASS → flagship Module A engine ready for scale / patent non-provisional centerpiece!
  - **`TIE_PATH`:** Within `±2.0 pp` of `FLA-PaTH` (`diff_ci95_low >= -3.5 pp`) **AND** No-Harm PASS → commercially competitive / faster-than-PaTH attention engine!
  - **`CLOSED_GAP_SUB_PATH`:** Beats `v0.9.0` Hybrid (`> 5 pp`, `p < 0.05`) and RoPE, but trails `FLA-PaTH` beyond `-2 pp` or misses No-Harm → isolate Factor 3 (`Pin(4)` $\det = -1$) or pivot full compute to Module B (`Run B1`).
  - **`STOP`:** No meaningful lift over `v0.9.0` Hybrid → close Module A real-code scaling honestly.
