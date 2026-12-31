# Pre-Registration: `v0.9.5` Module A Final First-Principles Quality Ablation (Uniform `SO(4)` + Fast Causal `conv1d` + Generator Rank `r = 16` vs. `r = 64`)

- **Status:** LOCKED BEFORE ANY GPU RUN (`2026-12-31`, STRICT LOCAL IP HOLD — ZERO `git push`)
- **Prior Verified Findings Driving `v0.9.5`:**
  1. `v0.9.2` uniform `SO(4)` (`omega = pi`, `tanh`, `bivector_rank = 16`, NO `gen_conv`): `65.04%` `4x d>=3`, `36.71%` `4x` AST scope, `4.507` `1x` PPL, `60.2k tok/s`, `12.3 GiB` VRAM — zero `4x` extrapolation collapse.
  2. `v0.9.4` Arm 1 (`multiscale_omega_min = pi/32` + `isotropic_ball_squash` + `gen_conv`): settled the gate-bias mystery (`2.18x` delimiter-vs-filler selectivity, `3.4–3.9x` in L0/1/4), improved `1x` PPL (`4.450`, `s102 = 4.371`), **but** `multiscale_omega_min = pi/32` created slow RoPE-like position clocks that collapsed `4x` (`46.71%` `4x d>=3`, `25.25%` `4x` scope), and `isotropic_ball_squash` cost `-15k tok/s` and `+2.1 GiB`.
  3. `v0.9.4` Arm 2 (hard-STE `Pin(4)` `det = +-1`): decisively falsified (`1x PPL = 10.5364`, `4x scope = 12.48%`, `p_neg = 0.240`) and permanently retired.

---

## 1. Two Parameter-Matched Smooth `SO(4)` Arms (`<= 0.002%` vs. `29,937,024` RoPE)

Both arms restore uniform `omega = pi` (`multiscale_omega_min = None`), clean `tanh` squashing (`isotropic_squash = False`, restoring `~60k tok/s` & `~12.4 GiB` VRAM), causal depthwise `gen_conv` (`k = 4`, exact identity impulse init `[0,0,0,1]`), and `boundary_gate = True` (`bias = -2.0`) with full delimiter-vs-filler diagnostics:

1. **`v095_so4_uniform_conv_r16`:** `bivector_rank = 16`, `d_ff = 1511` (`29,936,910` total params / `10,638,222` non-embedding body, `-0.0004%` vs. RoPE). Isolates causal `conv1d` cleanly on top of `v0.9.2`'s flat-extrapolating uniform `SO(4)`.
2. **`v095_so4_uniform_conv_r64`:** `bivector_rank = 64`, `d_ff = 1451` (`29,936,550` total params / `10,637,862` non-embedding body, `-0.0016%` vs. RoPE). Tests removing the `36:1` Lie-algebra generator bottleneck (`576` output channels compressed through `r = 16` vs. `FLA-PaTH`'s full-rank `384 -> 384` `w_proj`).

---

## 2. Locked Sweep Grid, Promotion Rule & Final Module A Stop Rule

- **Validation LR Sweep (`15M` tok/pt, exact SHA-256 cached `v0.9.0` shards):**
  - `lr_backbone in (1.0e-3, 1.5e-3, 2.5e-3)` × `biv_lr_scale in (0.15, 0.25, 0.50)`.
- **Stage 1 (`s101..s103`, `100M` tok/seed) Promotion Gate to Stage 2 (`s104..s108`, `n = 8`):**
  - Promote an arm **ONLY** if its 3-seed mean passes **ALL THREE** thresholds:
    1. **`4x` AST Scope `> 37.5%`** (beating `ALiBi`'s `36.52%`),
    2. **`1x` Test PPL `< 4.40`** (closing the `1x` PPL gap to `ALiBi` `4.336` / `FLA-PaTH +conv` `4.303`), AND
    3. **`4x d>=3 >= 64.5%`** (confirming zero `4x` extrapolation collapse!).
- **Hard Stop Rule:** If BOTH `v0.9.5` arms fail the 3-seed gate, Module A quality search is **officially closed** (preserving Module A's verified `Item 4 + 4b` end-to-end systems moat while reporting its exact quality ceiling honestly), and execution proceeds directly to our final remaining module test (**`Module B v2`**).
