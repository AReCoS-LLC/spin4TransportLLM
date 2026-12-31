# Preregistration — Part 5 (`v0.9.1`): All-6 Zero-Carrier Surjective `Exp-Spin(4)` vs. Official `FLA 0.6.2 PaTH` on Real Python Code

- **Date Locked:** 2026-12-29 (committed on local branch `feat/v091-all6-zerocarrier-exp-spin4` BEFORE any `v0.9.1` GPU run)
- **Status:** LOCKED PRE-EXECUTION CONTRACT (Strictly local / IP-hold — do not push until owner review)
- **Motivation from Completed `v0.9.0` (`PARTIAL`, `n = 8`, `ba3c4de`):**
  - In `v0.9.0`, `hybrid_exp_spin4` (`2` Spin(4) + `4` RoPE, with static RoPE carrier on all 6 heads and a single global LR `1.0e-3`) beat `rope_only` on `8/8` seeds (`33.59%` vs. `14.94%`, `+18.64 pp`, `p_Holm = 0.00113`), **but** lost `0/8` (`-32.47 pp`) to official `FLA 0.6.2 PaTH` (`66.06% [65.10, 67.02]`, `4.3769` PPL), which had **0/6 static RoPE heads** and a fused Triton kernel.
  - This experiment tests the **exact apples-to-apples head-to-head comparison** on the identical cached `codeparrot-clean` dataset: **`6/6` zero-RoPE surjective `Exp-Spin(4)`** (with fused Triton SRAM `exp` recompute and validation-selected Lie-algebra LR conditioning) vs. our archived 8-seed **`6/6` official `FLA 0.6.2 PaTH`** baseline.

---

## 1. Locked Dataset & Provenance Invariant
- **Exact Cached Shards from `v0.9.0` (`MyDrive/spin4_v090_phaseA/data/`):**
  - `train.bin` (`120,134,484` tokens, SHA-256 `96762435a2cce4bdbf22908ae1030090029e3239e6d9df4ffb46aecb77f6db08`)
  - `val.bin` (`6,000,830` tokens, SHA-256 `bb979aa6018374a37914373a114aebe37d10c31213228c1c20b36c6e8c53355c`)
  - `test.bin` (`6,001,337` tokens, SHA-256 `be46226d91dcb945fa68f8e79b2e7d52422fce5e2cba254fc89f33f4e9dbc9b8`)
  - `test_code_files.jsonl` (`500` held-out repo-disjoint `>= 2048`-token Python files → `18,209` `4×` `d>=3` probes, `903` `4×` scope probes).
- Harness hard-asserts exact SHA-256 equality against `benchmarks/results/v090_phase_a_real_code.json` before running any stage.

## 2. Mandatory Pre-Training Kernel Parity Gate
- `python benchmarks/bench_v091_all6_zerocarrier_exp_spin4.py --parity-only` MUST pass on CUDA before any training step:
  - Tests both MHA (`G = 1`) and GQA (`G = 6`) fused Triton SRAM `Exp-Spin(4)` recompute kernels (`Spin4RecomputeTransportFunction` / `Spin4GQARecomputeTransportFunction` with `map_type="exp"`) against exact FP64 PyTorch across `T in {16, 64, 512, 2048}` (exercising small-angle Taylor `< 1e-4`, equator `pi/2`, and near-`pi` angles).
  - Hard assertions: `_LAST_DISPATCH_BACKEND == "triton_*_exp"`, fwd `max_abs <= 2e-4`, `rel_l2 <= 2e-4`, `d_qk <= 2e-4`, `d_gen <= 1.5e-3` (`T <= 512`) / `6.0e-3` (`T = 2048`), `rel_l2 <= 2e-4`. Zero silent fallbacks.

## 3. Locked Model, Parameter Parity & Hyperparameters
- **Model (`all6_exp_spin4_zc`):** `6` layers, `d_model = 384`, `n_heads = 6`, `n_spin4_heads = 6` (`0` RoPE heads), `spin4_block_fraction = 1.0`, `interaction_picture = True`, `zero_carrier_structural = True`, `map_type = "exp"`, `max_bivector_delta = pi`, `bivector_rank = 16`, `recompute_backward = True`, **`d_ff = 1516` → exact `29,936,904` parameters** (`-0.0004%` vs. `rope_only` `29,937,024`; `-0.012%` vs. official `FLA-PaTH` `29,940,504` — strictly fewer parameters than both baselines).
- **Training Budget:** Identical to `v0.9.0` — `100M` tokens/seed (`3,052` steps × `64 × 512` effective batch), AdamW (`betas=(0.9, 0.95)`, `wd=0.1`, zero WD on 1D/LN/bias), 5% linear warmup + cosine decay to `0.1 × lr`, exact same per-seed batch RNG (`seed * 100003 + 7`), `n = 8` seeds `(101..108)`.
- **Validation LR & Conditioning Sweep (strictly on `val.bin`, zero test touch):**
  - Grid: `lr_backbone in {3e-4, 6e-4, 1e-3, 1.5e-3, 2.5e-3, 4e-3}` × `biv_lr_scale in {0.25, 1.0}` (`12` points × `15M` tokens = `180M` tokens).
  - Cosine schedule strictly preserves `pg["lr"] = base_lr * pg["lr_scale"]` on every step.
  - Selected `lr_backbone` must be strictly interior (`not in {3e-4, 4e-3}`); if pinned at an edge, expand the grid before running seeds.

## 4. Locked Metrics, Statistics (`m = 1`) & Decision Table
- **Primary Safety (No-Harm):** Held-out `1×` test PPL (`T = 512`) one-sided paired $t$ non-inferiority test vs. archived `v0.9.0` `rope_only` (`4.3695`, margin $\Delta\mathrm{CE} \le \ln(1.01) = 0.0099503$ nats, $\alpha = 0.05$). Also report `1×` PPL vs. archived `FLA-PaTH` (`4.3769`).
- **Primary Confirmatory Comparison (`m = 1`, no Holm penalty):** `all6_exp_spin4_zc` vs. archived 8-seed official `FLA 0.6.2 PaTH` (`66.06% [65.10, 67.02]`) on `4×` real-code closing-delimiter/dedent accuracy (`T = 2048`, `d >= 3`), using paired Student-$t$ AND exact $2^8 = 256$ sign-flip permutation (`p_min = 0.0078125`).
- **Secondary Diagnostics:** `all6` vs. `RoPE` and vs. `v0.9.0 Hybrid`, per-depth `1×/2×/4×` curves, `4×` AST scope resolution, and fused Triton throughput (`tok/s`) & peak VRAM vs. `FLA-PaTH` (`59.4k` train / `140.3k` inf tok/s).
- **Locked Decision Table:**
  - **`BEAT_PATH`:** `all6 > FLA-PaTH` (`p_t < 0.05`, exact perm `p < 0.05`, non-overlapping 95% CIs) **AND** passes No-Harm vs. RoPE → **GO** to next scale / Phase B design!
  - **`TIE_PATH`:** Within `±2.0 pp` of `FLA-PaTH` (`diff_ci95_low >= -3.5 pp`) **AND** passes No-Harm vs. RoPE → competitive attention layer; evaluate speed/GQA trade-off.
  - **`CLOSED_GAP_SUB_PATH`:** Beats `v0.9.0 Hybrid` by `> 5 pp` (`p_t < 0.05`, perm `p < 0.05`) and beats `RoPE`, **but** still trails `FLA-PaTH` beyond `-2 pp` (or misses No-Harm) → isolates Factor 3 (`SO(4)^{16}` block-diagonal vs. full-$d_h$ / `Pin(4)` mirror dynamics).
  - **`STOP`:** Does not improve meaningfully over `v0.9.0 Hybrid` → close real-code attention scaling honestly; keep `Spin(4)` scoped to formal state tracking (Step A `CONFIRM`) and focus on Module B (`0%`-forgetting domain bank) + Module C1 (`Orthog-PhysGuard`).

## 5. Compute & Cost Estimate (Free First — \$0 Paid Spend)
- **Tokens:** `180M` (validation sweep) + `800M` (`8` seeds × `100M`) = **`980M` tokens total** (only `37%` of `v0.9.0`'s `2.67B` tokens because all 3 baselines + shards are already cached!).
- **Hardware & Wall Time:** Existing Google Colab Pro+ **NVIDIA L4** (`bfloat16`, fused Triton SRAM `Exp-Spin(4)` kernel, ~`55k–68k` train tok/s):
  - Parity gate: `< 1 min`
  - Validation sweep (`12 × 15M`): `~45–55 min`
  - Confirmatory 8 seeds (`8 × 100M`): `~3.3–4.0 hrs`
  - **Total:** **`~4.2–5.0` L4 GPU-hours** in one resumable session on Colab Pro+ → **\$0 additional spend**.
