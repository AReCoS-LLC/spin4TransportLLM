# Handoff: Pure Apache-2.0 Release Staging (`Module A` + `Stage-A OAS-PPCA` Only — `v0.9.0`–`v0.9.6`)

- **Branch:** `release/apache-2.0-module-a` (branched directly from `origin/main` `174ccb2`; LOCAL ONLY — **DO NOT PUSH** until owner lifts freeze and Lead Monitor Gate (A) zero-leak audit approves).
- **License:** Pure **Apache License, Version 2.0 (`LICENSE`)** across all tracked source, tests, docs, and benchmarks.
- **Strict Scope Separation:** Contains **ONLY** `Module A` (`Exp-Spin(4)`, chunked SRAM Triton & fused `T=1` decode kernels, `v0.9.0`–`v0.9.6` harnesses & results) and `Stage-A OAS-PPCA` (`ConformalStageAPPCACertificate`). All external engineering verification and slow memory governance components live separately in `AReCoS-LLC/orthogAndphysGuardLLM`.
- **In Progress (`v0.9.6`):** Full `n = 8` evaluation of `FoX-Spin(4)` (`v096_so4_forget_gate`) and its matched `Pure FoX` (`nope_forget`) control are running on Colab L4; results will be added only after both complete and pass independent statistical audit.
- **Scale Disclosure:** All `v0.9.0`–`v0.9.5` real-Python models are `29.94M` total parameters (`19.30M` tied vocab/LM head `50,257 x 384` + `10.64M` 6-layer Transformer body) trained on `100M` tokens (`codeparrot-clean`, SHA-256 locked splits).
- **Last Updated:** 2026-12-31

## Verified Archived Results (`benchmarks/results/`)

1. **Real-Python 8-Seed Baselines (`v0.9.0`–`v0.9.3`):**
   - `v090_rope_cold`: `4.370` `1x` PPL | `14.94%` `4x d>=3` | `9.05%` `4x` AST scope (`71.3k tok/s`)
   - `v093_nope`: `5.545` `1x` PPL | `26.27%` `4x d>=3` | `13.28%` `4x` AST scope (`74.6k tok/s`)
   - `v093_rope_yarn`: `4.291` `1x` PPL | `57.54%` `4x d>=3` | `36.41%` `4x` AST scope (`71.8k tok/s`)
   - `v092_exp_spin4` (`r=16`, no conv): `4.5069` `1x` PPL | `65.04%` `4x d>=3` | `36.71%` `4x` AST scope (`60.2k tok/s`)
   - `v093_alibi`: `4.336` `1x` PPL | `65.64%` `4x d>=3` | `36.52%` `4x` AST scope (`71.5k tok/s`)
   - `v093_fla_path_conv` (Official `FLA 0.6.2`): `4.3035` `1x` PPL | `66.47%` `4x d>=3` | `39.19%` `4x` AST scope (`59.3k tok/s`)
2. **Stage-1 Quality Ablations (`v0.9.4`–`v0.9.5`, `s101..s103`):**
   - `v094_so4_ms_iso_conv`: `4.4504` PPL | `46.71%` `4x d>=3` | `25.25%` `4x` scope (`2.18x` delimiter gate selectivity; `pi/32` slow-clock `4x` collapse -> stopped on 3-seed gate).
   - `v094_pin4_ms_iso_conv`: `10.5364` PPL | `37.05%` `4x d>=3` | `12.48%` `4x` scope (Hard-STE `Pin(4)` permanently retired).
   - `v095_so4_uniform_conv_r16`: `4.6456` PPL | `64.70%` `4x d>=3` | `37.14%` `4x` scope (stopped on 3-seed gate).
   - `v095_so4_uniform_conv_r64`: `4.4019` PPL (`-0.105` vs `v0.9.2`) | `64.24%` `4x d>=3` | `37.98%` `4x` scope (`+1.27 pp` vs `v0.9.2`, `+1.46 pp` vs `ALiBi`; stopped on locked 3-seed gate).
3. **Long-Context `32K` Systems & Fused `T=1` Decode (`Item 4 + Item 4b`, NVIDIA L4 BF16):**
   - `15/15` Triton SRAM recompute & `T=1` decode parity PASS (`<= 2.08e-5` fwd, `<= 2.82e-6` rel bwd, `<= 1.86e-6` `T=1`).
   - `T = 32,768` prefill `151.5k tok/s` (`+47.8%` vs `FLA-PaTH +conv` `102.5k`) and fwd+bwd `40.9k tok/s` (`+50.5%` vs `FLA-PaTH +conv` `27.2k`).
   - 1-launch fused `T=1` KV-cache decode: `6.19 / 6.25 / 6.20 ms/tok` across `2K / 8K / 32K` (`3.6x` speedup vs prior `22.3 ms` eager, `18,432 B` `O(1)` state; eager-RoPE baseline `6.89 / 6.88 / 7.13 ms/tok`; `+47.8%` transient workspace peak VRAM at `32K`).
4. **Module B v2 (`modb_v2_summary.json`, `Qwen/Qwen2.5-1.5B-Instruct`, `n = 5`):**
   - Continual adapter-bank product permanently closed (`PERMANENTLY_CLOSE_MODULE_B` due to low `seq_lora` forgetting `2.50 pp` and length-shifted `python_scope` conformal fallback).
   - Standalone `ConformalStageAPPCACertificate` preserved (`+90.0 pp` over Lee et al. 2018 OAS-Mahalanobis on stripped-header `TruthfulQA-30`: `96.67%` vs `6.67%`; `80.00%` vs `33.33%` on hard same-format OOD; `100%` `WT2` fallback; `97.5%` Top-1 on the 4 non-shifted NLP domains).
