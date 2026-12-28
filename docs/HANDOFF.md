# Handoff: Audit 2 Fixes (All 8 P0s) + Pre-Registered `v0.8.3` 20-Seed Dyck-3 Tiebreaker & $A_5$/$S_5$ Sanity Reproduction Complete

- **Branch:** `feat/v080-path-deltanet-statetracking` (LOCAL ONLY — NOTHING pushed; `README.md` and `docs/index.html` untouched pending third independent review and owner approval)
- **Verified Clean Commit of Part 2 (`v0.8.1`):** `317459aa7c3eef45910a4bb22ab8f23a64caa8b1` (`git_dirty = False`, NVIDIA L4 GPU)
- **Verified Clean Commit of `v0.8.3` Tiebreaker & Sanity Suite:** `a7cf58b07992d04482f956d3d5736f750d1db7c1` (`git_dirty = False`, NVIDIA L4 GPU, `2,419.8 s` / `40.3 min`)
- **Last Updated:** 2026-12-27

## 1. Part 2 (`v0.8.1`, 5 Seeds, `m = 53` Global Holm) — Preregistered Outcome: ROW 3
- Under the locked 5-seed Part 2 protocol (`v081_part2_fair_baselines_5seed.json`), the **preregistered outcome was Row 3 (`ROW_3_NO_ADVANTAGE_STOP`)** because `Exp-Spin(4)` (`94.7%`) vs. `PaTH (no conv)` (`86.8%`, `p_raw = 0.0393`, `4/5` seeds) failed global 53-test Holm correction (`p_Holm,53 = 0.7041`), and the MQAR controller ablation failed.
- **Control layer cleanly falsified (KEEP):** Non-control 1-pole EMA (`spin4_exp_decay_zc`, exact `+64p`) hit `100.0% [99.9, 100.0]` on MQAR (`5/5` seeds), matching 1-scale LQR-OBLTR (`99.9%`) and PID (`99.9%`) and beating MS-OBLTR (`86.7%`); on noisy-filler Dyck-3 static `Exp-Spin(4)` (`73.9%`) beat all 8 Riccati configs (`63.9%–71.0%`, `rho = -0.381, p = 0.360`). Stop investing in the `4x4` LQR-OBLTR scan.
- **Part 2 $A_5$/$S_5$ baseline comparisons WITHDRAWN** (baselines failed to fit ID).

## 2. Pre-Registered `v0.8.3` Tiebreaker & Sanity Reproduction (`benchmarks/results/v083_dyck3_20seed_and_sanity.json`)
1. **`D20` Decisive 20-Seed Dyck-3 Tiebreaker (`m = 1`, Disjoint Seeds `101..120`, `500` Eval Items/Length, Wider LR Grid `{1e-3..1.6e-2}`) — `ROW_2_DYCK3_GEOMETRY_CONFIRMED`:**
   - **LR Selection (held-out ID validation `seed=9999`):** BOTH `Exp-Spin(4)` and `PaTH (no conv)` selected the identical interior optimum **`1.2e-2`** (both degraded at `1.6e-2`, resolving the Part 2 `8e-3` ceiling).
   - **In-Distribution Fit:** `Exp-Spin(4)` `100.00%`, `PaTH (no conv)` `99.99%`.
   - **OOD Pop-Restore Mean (`D4` + `D6`):**
     - `Exp-Spin(4)` (`41,232` p): **`96.68% [94.78, 98.58]`** (boot `[94.76, 98.17]`; `D4 = 98.84%`, **`D6 = 94.52% [91.74, 97.30]`**)
     - `PaTH (no conv)` (`41,656` p): **`85.11% [84.01, 86.21]`** (boot `[84.10, 86.09]`; `D4 = 92.46%`, **`D6 = 77.76% [76.33, 79.20]`**)
   - **Paired Statistical Tests (`n = 20`):** `mean_diff = +11.569 pp` (`+16.758 pp` on `D6`), **`19/20` wins** (sole loss on seed `105`: `83.5%` vs `87.3%`), **non-overlapping 95% CIs**, paired `t = 9.5918`, **`p_t = 1.026e-08`**, exact $2^{20} = 1{,}048{,}576$ sign-flip permutation **`p_perm_exact = 6e-06`**.
   - **Final Overall Decision Table Row:** **Row 2 (Dyck-3 `SO(4)` geometry advantage confirmed; inner `4x4` Riccati control layer rejected)**.
2. **`S0-1` 1-Layer `Neg-Eig DeltaNet` $S_5$ $2\times 2$ Sanity Factorial (3 seeds `11, 22, 33`, `lr=4e-3`):**
   - `no_conv, 1200 st`: **`ID = 100.0% [100.0, 100.0]`**, **`OOD = 82.3% [74.9, 89.6]`** (reproduces `v0.8.0` — zero implementation bug!).
   - `no_conv, 500 st`: `ID = 93.0%`, `OOD = 68.7%`.
   - `conv=4, 1200 st`: `ID = 95.0%`, `OOD = 61.0%`.
   - `conv=4, 500 st` (Part 2 setting): **`ID = 25.5%`**, **`OOD = 20.6%`** — causally proves the Part 2 collapse came from the interaction of `conv=4` + `500` steps.
3. **`S0-2` Siems et al. (`arXiv:2502.10297v2` §5.1/C.1) `DeltaProduct` $A_5$ Sanity Check (`no_conv, no_fg, 2000 st`):**
   - `S0-2a` (`DeltaProduct n_h=2, 1L, 12H x dh=32 -> d=384, wd=1e-6, lr=1e-3, bs=128`): **`ID = 81.5%` (`96.0%` all-step acc!)**, `OOD = 22.3%` — proves `DeltaProductBlock` is bug-free and learns $A_5$ in 1 layer (Siems et al. train for ~195k steps).
   - `S0-2b` (`d=32, 2000 st, 3 seeds`): `Exp-Spin(4)` `99.8%` ID / `80.4% [69.8, 91.1]` OOD vs. `DeltaProduct h2` `43.5%` ID / `20.8%` OOD, `DeltaProduct h3` `66.3%` ID / `23.1%` OOD, `2L PaTH no-conv` `27.2%` ID / `20.4%` OOD. Only faster compact-regime convergence is noted; asymptotic full-ID $A_5$ parity remains open.

## 3. Exploratory `v0.8.2` Pilot (Excluded from Paper Abstract & Conclusion)
- `S1` `O(4)->SO(5)` failed $S_5$ (`20.4%` OOD, `25.4%` ID) and hurt $A_5$ (`55.2%` vs. `84.2%`).
- `S2-A` staged assembly is a synthetic linear-regression toy (not an LM); monolithic `10%` single-domain $R^2$ suggests it is handicapped.
- `S2-B` Kalman revision retains less than plain GD (`56.0%` vs `64.0%`), with `53.2%` 1-shot noise immunity.
