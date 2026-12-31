# Pre-Registration: `v0.9.4` Module A Make-or-Break (`SO(4)` vs. `Pin(4)` + Causal `conv1d` + Multi-Scale Isotropic + Gate Diagnostics + `$S_5$` Proof) & `Item 4b` Fused Decode

- **Status:** LOCKED BEFORE ANY GPU RUN (`2026-12-30`, STRICT LOCAL IP HOLD — ZERO `git push`)
- **Base Commit:** `37cae8d` (Gate-B audited `v0.9.3` 32-seed + `Item 4` + `Module B Run B1`)
- **Primary Reference Baselines (Identical SHA-256 `v0.9.0` Real-Code Shards, `n = 8`, `10.64M` Non-Embedding Body / `29.94M` Total):**
  - `v093_alibi`: `1x PPL = 4.3360`, `4x d>=3 = 65.64%`, `4x AST Scope = 36.52%`
  - `v093_fla_path_conv`: `1x PPL = 4.3030`, `4x d>=3 = 66.47%`, `4x AST Scope = 39.19%`
  - `v092_exp_spin4`: `1x PPL = 4.5070`, `4x d>=3 = 65.04%`, `4x AST Scope = 36.71%`

---

## 1. Scientific Hypotheses & Two Surgical Arms

Why `v0.9.2` lost to `ALiBi` (`-0.60 pp` `4x d>=3`, `+0.171` PPL) and `FLA-PaTH +conv` (`-1.43 pp` `4x d>=3`, `-2.48 pp` `4x` AST scope, `+0.203` PPL):
1. **Flat `pi` tangent cap across all 16 blocks + diagonal $\sqrt{3}\pi = 5.44 > \pi$ wrapping:** Coordinate-wise `pi * tanh(v)` wraps past the $S^3$ antipode (`pi`) on diagonal bivectors and causes BCH random-walk phase saturation across long contexts. Fixed cleanly via `multiscale_angular_spectrum` (`omega_max = pi -> omega_min = pi / 32`) + $SO(3)$-equivariant `isotropic_ball_squash`.
2. **Missing local `n`-gram generator context vs. `FLA-PaTH +conv`:** `FLA-PaTH +conv` gained `-0.074` PPL over `path_noconv` from causal depthwise `shortconv`. Adding causal depthwise `gen_conv` (`k = 4`, exact identity impulse init `[0,0,0,1]`) on the generator input restores apples-to-apples parity while preserving exact step-0 geometry.
3. **Unrefuted `v0.9.2` `gate_bias ~ -2.0` shrinker hypothesis:** Every `v0.9.4` seed logs exact `compute_gate_selectivity_diagnostics` (`gate_mean`, `gate_std`, `gate_p10/p50/p90`, `gate_delim_mean`, `gate_filler_mean`, `gate_delim_vs_filler_ratio`) across all 6 layers on held-out Python files.
4. **Mirror Dynamics (`det = -1`):** Pure `SO(4)` cannot represent odd permutations in 1 layer. Arm 2 enables exact associative `Pin(4) -> O(4)` reflections via our fused SRAM recompute kernel (`fused_pin4_transport_qk_recompute`, exact semidirect-product Lie-algebra + parity STE reverse-cumsum adjoint).

### Parameter-Matched Arms (`<= 0.002%` vs. `29,937,024` RoPE)
1. **`v094_so4_ms_iso_conv`:** `d_ff = 1511`, `multiscale_omega_min = pi / 32`, `isotropic_squash = True`, `gen_conv_kernel_size = 4`, `boundary_gate = True`, `use_pin4 = False` (`29,936,910` total params, `10,638,222` body).
2. **`v094_pin4_ms_iso_conv`:** `d_ff = 1509`, identical + `use_pin4 = True`, `pin4_parity_bias = 0.5`, `pin4_temperature = 1.0` (`29,937,474` total params, `10,638,786` body).

---

## 2. Locked Mandatory Gates (Zero Moving Goalposts)

### Gate 0 — Pre-Training Parity Gate (`--parity-only`, Mandatory PASS Before Training)
- Verify exact forward & backward CUDA Triton parity (`max_fwd_err < 5e-4`, `rel_bwd_err < 5e-4` vs FP64) for:
  1. `Exp-Spin(4)` single-block & chunked recompute,
  2. `Pin(4) -> O(4)` fused SRAM recompute (`T in {64, 512, 2048}`, mixed `p_hard in {+1, -1}`),
  3. `Item 4b` 1-launch fused `T = 1` decode step (`max_err < 1e-4` vs FP64 across MHA & GQA).

### Gate 1 — Fast 1-Layer `$S_5$` Odd-Permutation SGD Proof (`n = 5` Seeds)
- Train 1-layer `SO(4)` vs. `Pin(4)` vs. `FLA-PaTH` on the `$S_5$` group word problem (`L = 16`, train/test split with balanced even & odd targets).
- Report overall, **EVEN-permutation**, and **ODD-permutation** test accuracy + learned `parity_neg_fraction`.
- Directly proves or falsifies whether `Pin(4)` STE learns $\det = -1$ mirrors via gradient descent!

### Gate 2 — Compute-Saving 2-Stage Real-Code Promotion Rule (Locked!)
- **Stage 1 (Fast 3-Seed Gate):** Interior LR sweep (`lr_backbone in {1.0e-3, 1.5e-3, 2.5e-3}`, `biv_lr_scale in {0.20, 0.50, 1.00}`) + `n = 3` seeds (`s101, s102, s103`) per arm on exact SHA-256 cached `v0.9.0` shards (`100M` tok/seed).
- **Hard Promotion Bar to Stage 2 (`s104..s108`, Full `n = 8`):**
  - Promote an arm **ONLY** if its 3-seed mean beats `ALiBi` cleanly:
    - **`4x` AST Scope `> 37.5%`** **AND** **`1x` Test PPL `< 4.40`**.
  - **KILL** any arm that fails either threshold on 3 seeds (zero wasted L4 hours!).
- **Final `n = 8` Win Bar (Phase 2, if promoted):**
  - Beat `ALiBi` decisively: **`4x` AST Scope `>= 39.0%`** AND **`1x` Test PPL `<= 4.34`** (`p < 0.05` paired vs `ALiBi`), while retaining **`+45%..+50%` `T = 32,768` speed win** over `FLA-PaTH +conv`.

---

## 3. `Item 4b` — Fused `T = 1` Decode Parity & L4 Benchmark
- Verify `fused_spin4_decode_step` reduces `exp_spin4_chunked` KV-cache decode TPOT on L4 (`T = 2K, 8K, 32K`, `64` decode steps, `B = 1`, `6` layers, `d = 384`) from the prior eager `22.3 ms/tok` (`3.3x` slower than `RoPE+FA` `6.8 ms/tok`) cleanly toward `RoPE+FA` parity while preserving exact `O(1)` transport state (`18,432 B`) and `< 1e-4` numerical parity.
