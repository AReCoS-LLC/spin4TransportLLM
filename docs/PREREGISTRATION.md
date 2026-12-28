# Pre-Registration: Phase 2 Scientific Evaluation & GO/NO-GO GATE 1

- **Repository:** `AReCoS-LLC/spin4TransportLLM`
- **Branch:** `feat/v080-path-deltanet-statetracking`
- **Date Registered:** 2026-12-27 (recorded and committed **before** executing Phase 2 confirmatory runs)
- **Status Separation:**
  - **Exploratory (Historical):** All results from `v0.1.0` through `v0.7.0` (`benchmarks/results/v040_*`, `v050_*`, `v060_*`, `v070_*`, `gpu_v070_*`) are explicitly classified as **exploratory**. They informed architecture design and bug fixes (including the Cayley hemisphere obstruction and zero-carrier decoupling), and their hyperparameters were tuned iteratively.
  - **Confirmatory (Phase 2 — Registered Below):** All Phase 2 benchmarks run on freshly seeded held-out evaluation sets with locked hyperparameters, exact parameter parity (`params(baseline) >= params(spin4_exp)`), `>= 5` independent random seeds (`11, 22, 33, 44, 55`), strict clean-git reproducibility checks, and exact 95% confidence intervals (Student-t across seeds + 10,000-resample bootstrap + Wilson score on pooled held-out items).

---

## 1. Hypotheses Registered Before Execution

### H1 — Depth-1 Algebraic Expressivity Separation ($A_5$ vs. $S_5$)
- **H1a ($A_5$ 1-layer, 6 generators, `|A_5|=60`, OOD $2\times/4\times/8\times$):**
  Surjective `Exp-Spin(4)` ($\mathrm{SO}(4)$, full rank-4 rotation per token) will outperform RoPE, ALiBi, NoPE, Selective Diag-SSM, DeltaNet ($\beta \in (0,1)$), Negative-Eigenvalue DeltaNet ($\beta \in (0,2)$), PaTH Attention ($\beta \in (0,2)$), and Single-Hemisphere Cayley Spin(4) on 1-layer $A_5$ OOD final-position accuracy (`L=24, 48, 96`) with non-overlapping 95% CIs, because every non-identity even permutation in $A_5$ has $\mathrm{rank}(R - I) \ge 2$ (Cartan–Dieudonné rank-1 obstruction for single-layer Householder reflections).
- **H1b ($S_5$ 1-layer swaps/transpositions, `|S_5|=120`, OOD $2\times/4\times/8\times$ — Predicted Spin(4) Limitation):**
  Negative-Eigenvalue DeltaNet and PaTH Attention will outperform pure 1-layer $\mathrm{SO}(4)$ `Exp-Spin(4)` on 1-layer $S_5$ odd-transposition tracking with non-overlapping 95% CIs, because every transposition has $\det = -1$ on the 4D standard simplex irrep and no faithful homomorphism $S_5 \hookrightarrow \mathrm{SO}(4)$ exists.

### H2 — Pushdown Stack & Formal-Language Tracking (Dyck-3 & Parity / Mod-5 Arithmetic)
- **H2a (Formal Dyck-3 Stack-Top Pop-Restore, 2-layer, Train $D \le 3 \to$ OOD $D=4, 6$):**
  Because matched `OPEN`/`CLOSE` brackets act as exact group inverses $R_b R_b^{-1} = I$ in $\mathrm{SO}(4)$, 2-layer `Exp-Spin(4)` will achieve higher OOD pop-restore accuracy at $D=4$ and $D=6$ than RoPE, ALiBi, Diag-SSM, DeltaNet, Neg-Eig DeltaNet, and PaTH Attention at matched parameters.
- **H2b (Parity $\mathbb{Z}_2$ & Modular Arithmetic $\mathbb{Z}_5$, 1-layer, OOD $2\times/4\times/8\times$):**
  `Exp-Spin(4)`, `PaTH`, and `Neg-Eig DeltaNet` should all solve Parity and Mod-5 OOD (whereas RoPE, ALiBi, Diag-SSM, and positive-eigenvalue DeltaNet should fail OOD). We explicitly test whether `Exp-Spin(4)` matches or beats PaTH and Neg-Eig DeltaNet on both.
- **H2c (Synthetic Multi-Query Associative Recall / Delayed-Cue Override, 2-layer, OOD $d=16, 32, 64$):**
  Compare `Exp-Spin(4)` (plain group vs. Multi-Scale LQR-OBLTR) head-to-head against `RoPE`, `ALiBi`, `Diag-SSM`, `DeltaNet`, `Neg-Eig DeltaNet`, and `PaTH` on delayed-cue register override (`d=4..64`) and synthetic MQAR at matched parameters and equal step/compute budgets.

### H3 — Control-Theoretic Predictive Validity (The Distinctive Contribution)
- **H3 (Stability-Margin Correlation Test):**
  Across a controlled sweep of `LQR-OBLTR` controller designs spanning aggressive (low delay margin $DM < 1.5$ tok, $\omega_c \approx 0.64$ rad/tok) through calibrated ($DM \approx 3.6$ tok) to multi-scale delay banks ($DM \in [3.6, 144]$ tok), **continuous/discrete theoretical delay margin (`DM` / max Schur-stable delay $d_{\max}$) will positively correlate (Spearman $\rho > 0$ and Pearson $r > 0$) with observed empirical OOD accuracy at realistic multi-token delays ($d = 16, 32, 64$)** on delayed-cue override and noisy-filler sequence tracking.
  - **Null / Falsification Criterion:** If Spearman $\rho \le 0$ or the stability-tuned controller does not beat an untuned/aggressive controller or plain `Exp-Spin(4)` outside 95% CIs, H3 is **falsified** and reported honestly.

---

## 2. Locked Experimental Protocol

| Setting | Value (Locked Before Runs) |
|---|---|
| Seeds | `5` independent seeds: `(11, 22, 33, 44, 55)` |
| Parameter Parity | Strict: `params(baseline) >= params(spin4_exp)` verified by assertion per task |
| Compute Accounting | Wall-clock seconds/seed, step counts, and analytical FLOPs/step logged per variant; equal-compute (equal wall-clock) comparison reported alongside equal-step comparison |
| Confidence Intervals | Per-seed exact Student-t 95% CI (`df=4`), 10,000-resample percentile bootstrap 95% CI, and pooled exact Wilson 95% CI on held-out items |
| Failure Reporting | All 5 individual seed scores (`min`, `max`, failure seeds) logged in JSON and reported in tables |
| Reproducibility Guard | `collect_environment_disclosure(ROOT, require_clean_git=True, config=cfg)` — fails immediately if `git_commit == "unknown"` or working tree is dirty |
| Workstation Safety | Hard `>= 1.15 GB` free-RAM guard before and during every run; $0 paid cloud/GPU spend |

---

## 3. GO / NO-GO GATE 1 Decision Rule

**GATE 1 PASSES** if and only if **ALL** of the following hold:
1. On at least **one** standard state-tracking or OOD extrapolation benchmark (`A_5`, `S_5`, `Parity`, `Mod-5`, `Dyck-3`, `Delayed-Cue Override`, or `MQAR`), `Exp-Spin(4)` or its control-theoretic `LQR-OBLTR` variant beats **BOTH** `PaTH Attention` and `Neg-Eig DeltaNet` (and `Gated DeltaNet`, `Diag-SSM`, `RoPE`, `ALiBi`) with **non-overlapping 95% confidence intervals** at matched parameters **AND** holds up at equal compute (wall-clock budget).
2. All 5 seeds and any failure seeds are reported transparently, including tasks where `PaTH` or `Neg-Eig DeltaNet` wins (e.g., 1-layer $S_5$ swaps).
3. The control-theoretic stability-margin correlation test (H3) is measured and reported honestly (pass or falsified).

**IF GATE 1 FAILS:** Stop scaling (do NOT proceed to Phase 4 / 1.3B runs or non-provisional patent spend), report the negative/comparative findings transparently, and pivot to an honest analysis paper or redirect effort.

---

# Part 2: Confirmatory Fair-Baseline Rerun (`v0.8.1`) — Registered Before Execution

- **Date Registered:** 2026-12-27 (committed **before** running any Part 2 experiment)
- **Trigger:** Independent adversarial audit of `v0.8.0` returned `CHANGES_REQUESTED`, identifying: (i) structural Cartan–Dieudonné rank-1 handicap of 1-layer PaTH/DeltaNet on $A_5$; (ii) un-tuned fixed LR, omitted short convolutions, legacy sigmoid Gated DeltaNet, and mismatched YaRN `train_max_len`; (iii) sequential reference loops in wall-clock equal-compute timings; (iv) missing non-control matched-parameter damping ablation on MQAR; and (v) H3 falsified/unsupported on D1 (`p = 0.0583 > 0.05`, overlapping static baseline, noisy-filler test omitted).

## 4. Part 2 Hypotheses & Baselines (Locked Before Execution)

1. **P2-H1 (Fair Geometry — Dyck-3 Stack-Top & $A_5$ / $S_5$):**
   - Compare `Exp-Spin(4)` against **DeltaProduct** (Siems et al., NeurIPS 2025, arXiv:2502.10297; `n_h = 2, 3` Householder reflections/token, `allow_neg_eigval=True`, `use_short_conv=True`), **2-layer PaTH** (`use_short_conv=True, conv_size=3`, plus `no_conv` variant on Dyck-3), **faithful paper Gated DeltaNet** (Yang et al., ICLR 2025, `beta in (0, 1)`, Mamba2-style `alpha = exp(-exp(A_log) * softplus(a_proj + dt_bias))`, `use_short_conv=True, conv_size=4`), **Neg-Eig DeltaNet** (`beta in (0, 2)`, `use_short_conv=True, conv_size=4`), **YaRN-RoPE** (with exact per-task `train_max_len`: `16` for Dyck-3, `17` for A5/S5, `36` for MQAR), **ALiBi**, and **RoPE**.
   - **Per-Model LR Tuning:** Every model (including `Spin(4)`) sweeps `LR in {1e-3, 2e-3, 4e-3, 8e-3}` on a dedicated held-out in-distribution validation split (`seed = 999`, strictly disjoint from OOD test sets), selects its best validation LR, and then runs **5 confirmatory seeds `(11, 22, 33, 44, 55)`** at that LR.
   - **Equal Compute:** Reported via **exact analytical FLOP-matched step budgets** (`estimate_block_flops_per_token_seq`, hardware/loop-independent) alongside FLA Triton kernel timing if `flash-linear-attention` is available on L4.
2. **P2-H2 (MQAR Matched-Parameter Control Ablation):**
   - On `mqar_extrap` (`F12 ID`, `F32, F64, F128 OOD`, 5 seeds, per-model tuned LR), compare 5 `Spin(4)` variants: (a) `spin4_exp_zc` (static), (b) `spin4_lqr_obltr_zc` (single-scale LQR-OBLTR, `+64` params), (c) `spin4_pid_zc` (PID), (d) `spin4_ms_obltr_zc` (multi-scale LQR-OBLTR, `+64` params), and (e) `spin4_exp_decay_zc` (**non-control** learned per-head 1-pole EMA + channel gain, **exact `+64` params** matching `spin4_ms_obltr_zc`, zero Riccati/observer/feedback structure).
   - **Falsification Criterion:** If `spin4_ms_obltr_zc` does NOT outperform `spin4_exp_decay_zc` (non-overlapping 95% CIs and Holm-adjusted paired $p < 0.05$), the MQAR gain is attributed to simple exponential smoothing/differencing rather than closed-loop control.
3. **P2-H3 (H3 Control-Margin Retest Without $\det = -1$ Obstruction + Noisy-Filler Test):**
   - Sweep **8** identical-parameter fixed-Riccati LQR-OBLTR configs spanning $\mathrm{DM}_{\max} \in [0.89, 144.2]$ tokens on: (a) **MQAR** (`F32, F64, F128` OOD) and (b) **Noisy-Filler Dyck-3 Stack-Top** (random noise tokens `NOISE_0..7` inserted between brackets: train `0..2`/gap $\to$ OOD `4, 8, 16`/gap at `D4, D6`).
   - Require Spearman $\rho > 0$ with exact two-sided permutation $p < 0.05$ **AND** best stability-tuned config beating both aggressive low-DM config AND static / non-control decay baselines outside 95% CIs.
4. **Statistical Reporting Standard (Part 3):**
   - Exact Student-$t$ 95% CIs (`df = 4`) clipped cleanly to `[0, 100]` (never printing `> 100%`) plus 10,000-resample bootstrap 95% CIs. Pooled Wilson CIs are NOT headlined.
   - Paired per-seed tests (`Spin(4)` vs. each baseline across matched seeds `11..55`) with **Holm–Bonferroni multiplicity adjustment** across all `task x baseline` comparisons.
   - All 5 per-seed scores and every loss reported transparently.

## 5. Locked Part 4 Decision Table (Applied Honestly After Part 2)

| Outcome after Part 2 | Meaning | Next step |
|---|---|---|
| **Row 1:** Dyck-3 still wins vs tuned `DeltaProduct`/`PaTH` (non-overlapping 95% CIs, Holm-significant) **AND** the MQAR gain survives the controller ablation (beats the `+64`-param non-control damping variant) | Real geometric + control contribution | Focused write-up / product proof; then Triton-fuse the LQR scan; then design ~125M LM run (plan only, require explicit approval before any spend) |
| **Row 2:** Dyck-3 holds, **but** MQAR gain does NOT survive the non-control damping ablation | Geometry yes, control angle no | Narrow to $\mathrm{SO}(4)$ vs. reflections geometry only; stop investing in the control layer |
| **Row 3:** Dyck-3 advantage disappears against tuned baselines (`DeltaProduct`/`PaTH`/faithful `Gated DeltaNet`) | No advantage over existing free Apache methods | Write an honest negative/analysis note and **STOP** scaling; zero non-provisional patent spend |

---

# Part 3: Decisive 20-Seed Dyck-3 Tiebreaker & $A_5$/$S_5$ Sanity Reproduction (`v0.8.3`) — Registered Before Execution

- **Date Registered:** 2026-12-27 (committed **before** executing any `v0.8.3` run)
- **Trigger:** Independent second read-only audit of `v0.8.1` returned `CHANGES_REQUESTED` with two decisive findings:
  1. Under the locked 53-test global Holm rule, `v0.8.1` landed in **Row 3** because the decisive Dyck-3 comparison (`Exp-Spin(4)` `94.7%` vs. `PaTH (no conv)` `86.8%`, `p_raw = 0.0393`, `4/5` seeds) adjusted to `p_Holm,53 = 0.7041` (and at `n = 5` seeds, an exact sign-flip permutation test cannot go below `p = 2/2^5 = 0.0625`, while `Exp-Spin(4)` hit the top `8e-3` ceiling of the LR grid).
  2. All Part 2 reflection/Householder baselines failed to fit $A_5$ and $S_5$ in-distribution (`~18–21%` at `L=12`), and the Part 2 pipeline lost `v0.8.0`'s `Neg-Eig DeltaNet` $S_5$ convergence (`93.8%` at 1,200 steps without short conv). All Part 2 $A_5$/$S_5$ baseline comparisons were therefore withdrawn pending sanity reproduction.

## 6. Locked `v0.8.3` Protocol

### 6.1 Primary Confirmatory Tiebreaker (`D20`): `Exp-Spin(4)` vs. `PaTH (no conv)` on 2-Layer Dyck-3 Stack-Top
- **Models (EXACTLY TWO — single comparison, `m = 1`, zero multiplicity inflation):**
  1. `spin4_exp` (2-layer, `d=48, H=4, d_ff=96, bivector_rank=12, zero_carrier=True`, `41,232` params)
  2. `path_attn_noconv` (2-layer, `d=48, H=4, use_short_conv=False`, parity-matched `d_ff` giving `41,656 >= 41,232` params)
- **Wider LR Grid (Re-Swept for BOTH on Disjoint Held-Out Validation Split `seed = 9999`, ID `D3_L16` ONLY, never touches OOD test sets):**
  `LR_GRID = (1e-3, 2e-3, 4e-3, 8e-3, 1.2e-2, 1.6e-2)` at full `steps = 450` (not truncated), selecting LR maximizing validation `ID_D3_L16` pop-restore accuracy (tie-broken by lower validation CE loss).
- **Confirmatory Seeds:** **20 brand-new disjoint seeds** `101..120` (strictly disjoint from Part 2 seeds `11..55`).
- **Evaluation Set Size:** **`eval_n = 500` sequences per length** (`ID_D3_L16`, `OOD_D4_L32`, `OOD_D6_L48`) drawn from a fresh disjoint RNG seed.
- **Primary Endpoint:** Per-seed OOD pop-restore mean `0.5 * (OOD_D4_L32 + OOD_D6_L48)` at equal steps (`450` steps), with analytical FLOP-matched steps reported alongside if step counts differ.
- **Statistical Tests (`m = 1` single primary comparison):**
  - Clipped `[0, 100]` exact 95% Student-$t$ CIs (`df = 19`) + 10,000-resample bootstrap 95% CIs.
  - Two-sided paired Student-$t$ test (`df = 19`) **AND** exact two-sided paired sign-flip permutation test over all $2^{20} = 1{,}048{,}576$ sign vectors (minimum attainable $p = 2/2^{20} = 1.91 \times 10^{-6}$).
- **Locked Decision Rule:**
  - **`ROW_2_DYCK3_GEOMETRY_CONFIRMED`:** `Exp-Spin(4)` mean $>$ `PaTH (no conv)` mean, **95% Student-$t$ CIs are non-overlapping**, **paired $t$-test $p < 0.05$**, **AND exact paired sign-flip permutation $p < 0.05$** (and directionally consistent on FLOP-matched budget).
  - **`ROW_3_STANDS_PERMANENTLY`:** Otherwise, Row 3 stands permanently — stop all Path B attention scaling and zero non-provisional patent spend on Path B.

### 6.2 Mandatory $A_5$ / $S_5$ Sanity Reproduction (`S0`)
1. **`S0-1` Reproduce `v0.8.0` 1-Layer `Neg-Eig DeltaNet` $S_5 \approx 94\%$ & Isolate the Part 2 Drop:**
   - Run a controlled $2 \times 2$ factorial using `Part2LM` (`d=32, H=2, d_ff=64, lr=4e-3`, 3 seeds `11, 22, 33`): `use_short_conv in {False, True}` $\times$ `steps in {500, 1200}`.
   - Verifies whether `Part2LM` reproduces `~94%` at `(no_conv, 1200 steps)` and isolates causally whether short-conv, step count, or a pipeline bug caused the Part 2 `21.0%` collapse.
2. **`S0-2` Reproduce Siems et al. (NeurIPS 2025, `arXiv:2502.10297v2` §5.1 / App. C.1) `DeltaProduct` ($n_h = 2$) on $A_5$ & Check Fair Longer-Step Comparison:**
   - **Faithful Siems et al. sanity check:** Single-layer `DeltaProduct` (`n_h = 2`, `allow_neg_eigval = True`, **`use_forget_gate = False`**, **`use_short_conv = False`**, `n_heads = 12, head_dim = 32` $\to$ `d_model = 384`, `weight_decay = 1e-6`, `lr = 1e-3`, cosine annealing, `bs = 256`, `steps = 2000`, 1 seed) on $A_5$ word tracking (`L=12 -> 24, 48, 96`) to verify our `DeltaProductBlock` implementation is bug-free and solves $A_5$ when configured per Siems et al.
   - **Controlled `d=32` diagnostic (3 seeds `11, 22, 33`, `steps = 2000`):** Test `DeltaProduct (n_h=2, no_conv, no_fg)`, `DeltaProduct (n_h=3, no_conv, no_fg)`, `2-layer PaTH (no_conv)`, and `Exp-Spin(4)` on $A_5$ (with per-model val-tuned LR) to check whether baselines fit ID at `2,000` steps without forget gate / short conv, reporting all ID and OOD results honestly either way.

---

## Deviations from Part 3 (Recorded 2026-12-27 Post-Execution)

The locked Part 3 text above is preserved verbatim without edits. During post-execution audit (Audit 3), two implementation deviations in the secondary `S0-2` sanity checks and one registration-timing detail were identified and are formally disclosed here (the primary confirmatory `D20` 20-seed Dyck-3 tiebreaker had zero protocol deviations):

1. **`S0-2a` Batch Size (`128` vs. `256`):** `benchmarks/bench_v083_dyck3_20seed_and_sanity.py` executed `S0-2a` at `bs = 128` (line 452), whereas §6.2 above and the original script docstring stated `bs = 256` (compared with Siems et al., `arXiv:2502.10297v2` App. C.1: ≈195.3k steps — our calculation: 2M examples × 100 epochs ÷ batch 1024; App. C.1 states epochs, not steps). The script docstring has been corrected to `bs = 128` to match what was actually run.
2. **`S0-2b` Fixed Learning Rate (`4e-3` vs. Per-Model Val-Tuned LR — Reclassified as Exploratory):** `benchmarks/bench_v083_dyck3_20seed_and_sanity.py` ran all four `S0-2b` models (`deltaproduct_h2_1L_clean`, `deltaproduct_h3_1L_clean`, `path_2L_noconv`, `spin4_exp_1L`) at a fixed `lr = 4e-3` rather than per-model validation-tuned LR as stated in §6.2 above. Accordingly, `S0-2b` is strictly classified as **exploratory** (supporting faster compact-regime convergence only, with no asymptotic expressivity claim).
3. **Part 3 Registration Timing:** Part 3 was committed in commit `a7cf58b079` (`2026-12-27 19:45:09 -0500`) alongside the `v0.8.3` harness and the Audit 2 paper edits, 7 minutes before the L4 GPU run started (`2026-12-27 19:52:45 -0500` / `2026-12-28T00:52:45Z`).


