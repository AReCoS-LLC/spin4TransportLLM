# Handoff: Phase 0–2 Scientific Audit & Part 1 P0 Fixes (`v0.8.0` -> `v0.8.1` Part 2 Prep)

- **Branch:** `feat/v080-path-deltanet-statetracking` (LOCAL ONLY — nothing pushed)
- **Verified Clean Commit of v0.8.0 GATE 1 Runs:** `a9384ebc38026f28b9384eef25d444806abf170f` (`git_dirty = False`, NVIDIA L4 GPU)
- **Last Updated:** 2026-12-27

## Independent Audit Status (`v0.8.0`): `CHANGES_REQUESTED` -> Part 1 P0 Fixes Applied, Part 2 Fair-Baseline Rerun Next

All 11 pre-registered `v0.8.0` benchmarks completed on NVIDIA L4 GPU (`5` seeds `11, 22, 33, 44, 55`, strict parameter parity, verified clean-git provenance):
- `benchmarks/results/v080_standard_state_tracking_5seed.json` (`4,588.3s`)
- `benchmarks/results/v080_gate1_control_and_extrap.json` (`3,898.8s`)

### Calibrated Findings (All 9 P0 Audit Fixes Applied)
1. **Strongest Genuine Equal-Step Result — 2-Layer Dyck-3 Stack-Top (`450` steps):** All models fit in-distribution (`~100%`), and `Exp-Spin(4)` leads OOD at **`96.7% [94.5, 98.9]`** (`D6 = 94.4%`) vs. `PaTH` `90.2% [89.4, 91.0]`, `YaRN-RoPE` `84.6% [82.5, 86.6]`, `ALiBi` `80.6%`, `Gated DeltaNet` `79.0%`, `Neg-Eig DeltaNet` `78.7%`, `RoPE` `77.3%`, `Diag-SSM` `68.9%`.
2. **Equal-Wall-Clock Reference PyTorch Check (6 Models Only):** Across the six tested models (`RoPE`, `ALiBi`, `Neg-Eig DeltaNet`, `Gated DeltaNet`, `PaTH`, `Exp-Spin(4)`; `YaRN-RoPE`, positive `DeltaNet`, and `Diag-SSM` were not run there), `Exp-Spin(4)` leads on 2-layer Dyck-3 (`94.3% [89.3, 99.3]` vs. `PaTH 85.9% [83.3, 88.4]`, `ALiBi 81.1%`, `RoPE 79.5%`, `Neg-Eig DeltaNet 69.4%`, `Gated DeltaNet 66.0%`) and 1-layer $A_5$ (`84.1% [79.3, 88.8]` vs. `18.7%–20.1%`). Timings reflect sequential Python loops for `PaTH`/`DeltaNet` vs. parallel scan + SDPA for `Spin(4)`.
3. **1-Layer $A_5$ Structural Caveat:** Single-reflection baselines (`PaTH`, `DeltaNet`) apply one Householder reflection per token while every $A_5$ generator requires `>= 2` (Cartan–Dieudonné), so they fail even at training length `L12` (`~20%`). Fair architecture comparison requires `DeltaProduct` (`n_h = 2, 3`) or 2-layer baselines (Part 2).
4. **Equal-Step 1-Layer Mod-5 ($\mathbb{Z}_5$) & Failed Prediction H2b:** Pre-registered H2b **failed**. `Exp-Spin(4)` did not solve Parity OOD (`74.9% [50.4, 99.5]` vs. `Neg-Eig DeltaNet 83.0% [70.7, 95.4]`, `PaTH 80.1% [63.0, 97.1]`) and on equal-step Mod-5 (`38.6% [32.0, 45.3]` OOD mean) its per-length accuracy is `L12 ID: 100.0%`, `L24 2x: 83.3%`, `L48 4x: 34.1%`, collapsing to chance at `L96 8x: 18.3%` and `L192 16x: 18.8%`.
5. **MQAR Caveat:** Static `spin4_exp_zc` fails even in-distribution (`36.5% [34.0, 39.0]` at `F12`, `32.3% [31.0, 33.6]` OOD); an added `64`-parameter Multi-Scale LQR-OBLTR component rescues this failing variant to `99.7% [99.1, 100.0]`. Attributing this specifically to closed-loop control requires Part 2's 5-variant matched-parameter ablation (including a non-control learned per-head decay baseline).
6. **Pre-Registered Hypothesis H3 — Not Supported / Partly Falsified:** On D1 delayed-cue override, Spearman `rho = +0.8286` has exact permutation `p = 0.0583` (`> 0.05`, not significant); best config `c4` (`DM = 6.81`, `25.4% [22.7, 28.0]`) beats aggressive `c1` (`20.4% [18.8, 22.0]`) but overlaps static `spin4_exp_zc` (`20.7% [17.6, 23.8]`); and the pre-registered noisy-filler test was never run.
7. **Honest Losses ($\det = -1$ Odd Swaps):** 1-layer $S_5$ swaps (`Neg-Eig DeltaNet 93.8%`, `Gated DeltaNet 88.0%`, `PaTH 82.0%` vs. `Exp-Spin(4) 23.8%`) and D1 Delayed-Cue Override (`PaTH 90.7% [74.2, 100.0]` vs. `Spin(4) 20.7%–24.1%`).
8. **Ablations (Dyck-3 Stack-Top):** All rank (`r=4: 97.5% [96.0, 99.1]`, `r=8: 97.8% [94.7, 100.0]`, `r=16: 93.6% [87.4, 99.8]`) and hybrid-fraction (`0.33: 89.4% [83.3, 95.4]`, `0.67: 93.9% [85.8, 100.0]`, `1.00: 95.2% [90.4, 99.9]`) 95% CIs overlap — no ordering is claimed.
9. **Parked Future Spec (`docs/STAGED_BLOCK_ASSEMBLY_SPEC.md`) — Do NOT Build Yet:** Recorded audit caveats for future work: (a) smooth `M = R(I - beta w w^T)` is non-orthogonal for `beta not in {0, 2}` and singular at `beta = 1`; (b) SVD scan saving is `N_gen / (r * scales)` (not `N_gen / r`) when each head uses a different `dt`; (c) Lyapunov bounds apply to a linear state, not nonlinear LM knowledge interference.

## Next Step (Part 2 Decisive Fair-Baseline Rerun)
1. Pre-register Part 2 in `docs/PREREGISTRATION.md` (with the 3-row Part 4 Decision Table) and commit **before** running anything.
2. Implement `DeltaProduct` (`n_h = 2, 3`), 2-layer param-matched baselines, per-model LR sweep `{1e-3, 2e-3, 4e-3, 8e-3}` on held-out validation, faithful `Gated DeltaNet` (`beta in (0,1)`, Mamba2-style `alpha = exp(-exp(A_log) * softplus(a_proj + dt_bias))`), verified FLA short conv1d (`k=3` on PaTH `w`, `k=4` on DeltaNet/GatedDN/DeltaProduct `q,k,v`), exact `YaRN` `train_max_len`, FLA Triton or FLOP-matched equal compute, 5-variant matched-param MQAR controller ablation (including `+64`-param non-control learned per-head exponential decay), H3 retest on MQAR/Dyck-3 (`>= 8` configs) + noisy-filler test, and paired per-seed tests with Holm–Bonferroni correction + clipped `[0, 100]` CIs.
3. Run on free Colab Pro+ NVIDIA L4 GPU (`$0` paid spend), apply the Part 4 Decision Table honestly, finish Part 5 paper tone cleanup, and deliver rebuilt local PDF for a second independent review.
