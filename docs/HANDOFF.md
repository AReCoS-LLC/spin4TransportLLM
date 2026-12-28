# Handoff: Audit 2 & Audit 3 Fixes + Pre-Registered `v0.8.3` 20-Seed Dyck-3 Tiebreaker & $A_5$/$S_5$ Sanity Checks Complete

- **Branch:** `feat/v080-path-deltanet-statetracking` (LOCAL ONLY — NOTHING pushed; `README.md` and `docs/index.html` untouched pending final owner approval)
- **Verified Clean Commit of Part 2 (`v0.8.1`):** `317459aa7c3eef45910a4bb22ab8f23a64caa8b1` (`git_dirty = False`, NVIDIA L4 GPU)
- **Verified Clean Commit of `v0.8.3` Tiebreaker & Sanity Suite:** `a7cf58b07992d04482f956d3d5736f750d1db7c1` (Part 3 committed `2026-12-27 19:45:09 EST` in the same commit as the harness and Audit 2 paper fixes, 7 minutes before the run started at `19:52:45 EST` / `2026-12-28T00:52:45Z`; `git_dirty = False`, NVIDIA L4 GPU, `2,419.8 s` / `40.3 min`)
- **Last Updated:** 2026-12-27

## 1. Part 2 (`v0.8.1`, 5 Seeds, `m = 53` Global Holm) — Preregistered Outcome: ROW 3
- Under the locked 5-seed Part 2 protocol (`v081_part2_fair_baselines_5seed.json`), the **preregistered outcome was Row 3 (`ROW_3_NO_ADVANTAGE_STOP`)** because `Exp-Spin(4)` (`94.7%`) vs. `PaTH (no conv)` (`86.8%`, `p_raw = 0.0393`, `4/5` seeds) failed global 53-test Holm correction (`p_Holm,53 = 0.7041`), and the MQAR controller ablation failed.
- **Control layer cleanly falsified (KEEP):** Non-control 1-pole EMA (`spin4_exp_decay_zc`, exact `+64p`) hit `100.0% [99.9, 100.0]` on MQAR (`5/5` seeds), matching 1-scale LQR-OBLTR (`99.9%`) and PID (`99.9%`) and beating MS-OBLTR (`86.7%`); on noisy-filler Dyck-3 static `Exp-Spin(4)` (`73.9%`) beat all 8 Riccati configs (`63.9%–71.0%`, `rho = -0.381, p = 0.360`). Stop investing in the `4x4` LQR-OBLTR scan.
- **Part 2 $A_5$/$S_5$ baseline comparisons WITHDRAWN** (baselines failed to fit ID).

## 2. Pre-Registered `v0.8.3` Tiebreaker & Sanity Checks (`benchmarks/results/v083_dyck3_20seed_and_sanity.json`)
1. **`D20` 20-Seed Dyck-3 Tiebreaker (`m = 1`, Disjoint Seeds `101..120`, `500` Eval Items/Length, Wider LR Grid `{1e-3..1.6e-2}`) — `ROW_2_DYCK3_GEOMETRY_CONFIRMED`:**
   - **LR Selection (held-out ID validation `seed=9999`):** BOTH `Exp-Spin(4)` and `PaTH (no conv)` selected the identical interior optimum **`1.2e-2`** (both degraded at `1.6e-2`, resolving the Part 2 `8e-3` ceiling).
   - **In-Distribution Fit:** `Exp-Spin(4)` `100.00%`, `PaTH (no conv)` `99.99%` (`99.992%`).
   - **OOD Pop-Restore Mean (`D4` + `D6`):**
     - `Exp-Spin(4)` (`41,232` p): **`96.68% [94.78, 98.58]`** (boot `[94.76, 98.17]`; `D4 = 98.84%`, **`D6 = 94.52% [91.74, 97.30]`**)
     - `PaTH (no conv)` (`41,656` p): **`85.11% [84.01, 86.21]`** (boot `[84.10, 86.09]`; `D4 = 92.46%`, **`D6 = 77.76% [76.33, 79.20]`**)
   - **Paired Statistical Tests (`n = 20`):** `mean_diff = +11.569 pp` (`+16.758 pp` on `D6`), **`19/20` wins** (sole loss on seed `105`: `83.5%` vs `87.3%`), **non-overlapping 95% CIs**, paired `t = 9.5918`, **`p_t = 1.026e-08`**, exact $2^{20} = 1{,}048{,}576$ sign-flip permutation **`p_perm_exact = 5.72e-06` (`6e-06` rounded in JSON)**.
   - **Final Overall Decision Table Row:** **Row 2 (confirmed on 2-layer Dyck-3 stack tracking at ~41k parameters; inner `4x4` Riccati control layer rejected)**. Scope note: the Dyck-3 confirmation does not imply language-modeling superiority.
2. **`S0-1` 1-Layer `Neg-Eig DeltaNet` $S_5$ $2\times 2$ Sanity Factorial (3 seeds `11, 22, 33`, `lr=4e-3`):**
   - `no_conv, 1200 st` (`10,290` p): **`ID = 100.0% [100.0, 100.0]`**, **`OOD = 82.3% [74.9, 89.6]`** — no evidence of an implementation bug: `Neg-Eig DeltaNet` re-fits $S_5$ in-distribution (`100%` ID) though with lower OOD than `v0.8.0` (`82.3% [74.9, 89.6]` vs `93.8%`).
   - `no_conv, 500 st` (`10,290` p): `ID = 93.0% [64.0, 100.0]`, `OOD = 68.7% [24.2, 100.0]`.
   - `conv=4, 1200 st` (`10,674` p): `ID = 95.0% [73.5, 100.0]`, `OOD = 61.0% [0.0, 100.0]`.
   - `conv=4, 500 st` (`10,674` p, Part 2 setting): **`ID = 25.5% [9.3, 41.7]`**, **`OOD = 20.6% [18.3, 22.9]`** — is consistent with the combination of short convolution and a 500-step budget slowing convergence (1-layer, 3-seed descriptive factorial; no significance test; Part 2 $S_5$ was 2-layer whereas `S0-1` was 1-layer).
3. **`S0-2` Siems et al. (`arXiv:2502.10297v2` §5.1 / App. C.1) `DeltaProduct` $A_5$ Sanity Check (`no_conv, no_fg, 2000 st`) — Part 3 Deviations Disclosed:**
   - `S0-2a` (`DeltaProduct n_h=2, 1L, 12H x dh=32 -> d=384, 1,345,976 p, wd=1e-6, lr=1e-3, bs=128, 1 seed`): **`ID = 81.5%` (`96.0%` all-step acc)**, `OOD = 22.3%` (`L24 = 26.5%`) — no evidence of an implementation bug: `DeltaProduct` (`n_h=2, d=384`, 1 seed) learns $A_5$ in-distribution (`96.0%` all-step / `81.5%` final) within `2,000` steps (vs. ≈195.3k steps — our calculation: 2M examples × 100 epochs ÷ batch 1024; App. C.1 of `arXiv:2502.10297v2` states epochs, not steps). **Deviation from Part 3:** ran at `bs = 128` rather than `bs = 256` stated in Part 3 §6.2.
   - `S0-2b` (**exploratory**; `d=32, 2000 st, fixed lr=4e-3, 3 seeds`): `Exp-Spin(4)` (`10,032` p) `99.8%` ID / `80.4% [69.8, 91.1]` OOD vs. `DeltaProduct h2` (`12,244` p) `43.5%` ID / `20.8%` OOD, `DeltaProduct h3` (`14,358` p) `66.3%` ID / `23.1%` OOD, `2L PaTH no-conv` (`19,620` p) `27.2%` ID / `20.4%` OOD. **Deviation from Part 3:** used fixed `lr = 4e-3` for every model instead of per-model validation-tuned LR; `S0-2b` is therefore exploratory, supporting faster compact-regime convergence only with no asymptotic expressivity claim.

## 3. Exploratory `v0.8.2` Pilot (Excluded from Paper Abstract & Conclusion)
- `S1` `O(4)->SO(5)` failed $S_5$ (`20.4%` OOD, `25.4%` ID) and hurt $A_5$ (`55.2%` vs. `84.2%`).
- `S2-A` staged assembly is a synthetic linear-regression toy (not an LM); monolithic `10%` single-domain $R^2$ suggests it is handicapped.
- `S2-B` Kalman revision retains less than plain GD (`56.0%` vs `64.0%`), with `53.2%` 1-shot noise immunity.

## 4. Zenodo v2 Drafts & Superseded Notice (Local Only — NOT Uploaded)
- `docs/ZENODO_V2.md`: metadata drafts for **Record 25667836 v2** (`paper/Spin4ControlLLM_ArXiv_2026.pdf` ONLY, version `v0.8.3`) and **Record 25616980 v2** (`paper/notice/Record3_Superseded_Notice.pdf` ONLY, version `v2-superseded`, with `{{SPIN4_CONCEPT_DOI}}` placeholder).
- `paper/notice/Record3_Superseded_Notice.pdf`: one-page Tier A public supersession notice for Zenodo record `25616980`.
- `paper/Spin4TransportLLM_Preprint_2026.pdf`: superseded; see ArXiv paper (`paper/Spin4ControlLLM_ArXiv_2026.pdf`) and Zenodo notice (`paper/notice/Record3_Superseded_Notice.pdf`). Preprint links removed from `README.md`, `docs/index.html`, and `docs/paper/index.html` (file kept in repo, unlinked).
