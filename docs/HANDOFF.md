# Handoff: Part 2 (`v0.8.1`) Audit Fixes (Row 3) + Sanity Reproduction & 20-Seed Dyck-3 Tiebreaker (`v0.8.3`)

- **Branch:** `feat/v080-path-deltanet-statetracking` (LOCAL ONLY — NOTHING pushed; `README.md` and `docs/index.html` untouched pending third independent review and owner approval)
- **Verified Clean Commit of Part 2 (`v0.8.1`) & `v0.8.2` Runs:** `317459aa7c3eef45910a4bb22ab8f23a64caa8b1` (`git_dirty = False`, NVIDIA L4 GPU)
- **Last Updated:** 2026-12-27

## 1. Preregistered Outcome of Part 2 (`v0.8.1`) — ROW 3

- **Preregistered outcome: Row 3 (`ROW_3_NO_ADVANTAGE_STOP` — no established advantage over the strongest tuned baseline, `PaTH`).**
- **Decisive comparison failed:** On 2-layer Dyck-3 stack-top, `Exp-Spin(4)` (`94.7% [89.1, 100.0]`) beat `PaTH (no conv)` (`86.8% [84.9, 88.7]`) on `4/5` seeds (`p_raw = 0.0393`), **but failed global 53-test Holm multiplicity control (`p_Holm,53 = 0.7041`)**. Higher means over `PaTH` with reimplemented conv (`81.9%`, `p_Holm,53 = 0.0896`), `YaRN-RoPE` (`81.3%`, `p_Holm,53 = 0.0768`), and `ALiBi` (`78.7%`, `p_Holm,53 = 0.0549`) were also non-significant.
- **Secondary observations only:** `Exp-Spin(4)` beat reimplemented `DeltaProduct` (`n_h=2`: `68.8%`, `p_Holm,53 = 0.0122`; `n_h=3`: `68.5%`, `p_Holm,53 = 0.0015`), faithful paper `Gated DeltaNet` (`69.7%`, `p_Holm,53 = 0.0143`), `Neg-Eig DeltaNet` (`65.7%`, `p_Holm,53 = 0.0122`), and `RoPE` (`74.0%`, `p_Holm,53 = 0.0133`). Controlled Dyck-3 conv observation (no causal claim): `PaTH (no conv)` `86.8%` vs. `PaTH` with reimplemented `k=3` conv `81.9%`.
- **Part 2 $A_5$/$S_5$ baseline comparisons WITHDRAWN:** Every 1L/2L reflection baseline (`DeltaProduct n_h=2,3`, 2L `PaTH`, `Gated/Neg-Eig DeltaNet`) failed to fit even in-distribution (`~18–21%` at `L=12`), and the Part 2 pipeline lost `v0.8.0`'s `Neg-Eig DeltaNet` $S_5$ convergence (`93.8%` at 1,200 steps without short conv -> `21.0%` in Part 2). Invalid pending sanity reproduction.
- **Control layer cleanly falsified (KEEP):** On MQAR, non-control 1-pole EMA (`spin4_exp_decay_zc`, exact `+64p`) hit `100.0% [99.9, 100.0]` (`5/5` seeds), matching 1-scale LQR-OBLTR (`99.9%`) and PID (`99.9%`) and beating MS-OBLTR (`86.7%`). H3 is mixed/falsified: MQAR `rho = +0.7619`, `p = 0.0368` within LQR family (best `92.5%` < EMA `100.0%`), and Noisy-Filler Dyck-3 `rho = -0.3810`, `p = 0.360` (static `73.9%` beats all 8 Riccati configs `63.9%–71.0%`). Stop investing in the `4x4` LQR-OBLTR scan.
- **Key limitations recorded:** `fla_status.installed = False` (reimplemented baselines, not official FLA kernels); several models hit the `8e-3` LR grid ceiling; with `n=5` seeds exact sign-flip permutation cannot go below `p = 2/2^5 = 0.0625` (all permutation-Holm `p = 1.0`).

## 2. Exploratory `v0.8.2` Pilot (Excluded from Paper Abstract & Conclusion)
- **S1 Isometric `O(4)->SO(5)`:** Failed its own $S_5$ target (`20.4%` OOD, `25.4%` ID ≈ chance) and hurt $A_5$ (`55.2%` vs. `Exp-Spin(4)` `84.2%`). Removed from Conclusion.
- **S2-A Staged Assembly:** Synthetic linear-regression dynamical toy (not an LM); monolithic baseline's `10%` single-domain $R^2$ suggests it is handicapped.
- **S2-B Surgical Belief Revision:** Kalman revision retains *less* than plain GD editing (`56.0%` vs. `64.0%`), with `53.2%` 1-shot noise immunity (`91.2%` vs. `45.2%` revised).

## 3. Next Step (Prescribed under Row 3 + Owner Option 2 Approval)
1. **Sanity reproduction (`v0.8.3`):** Reproduce `v0.8.0`'s 1-layer `Neg-Eig DeltaNet` $S_5$ (`~94%`, 1,200 steps, no conv) and Siems et al. (arXiv:2502.10297) `DeltaProduct` state tracking (no forget gate, sufficient heads/steps) to isolate and fix any root-cause bug before making any $A_5$/$S_5$ claims.
2. **Single pre-registered Dyck-3 tiebreaker (`v0.8.3`, free Colab L4):** `Exp-Spin(4)` vs. `PaTH (no conv)` ONLY, 20 disjoint seeds (`101..120`), `>= 500` eval items/length, wider LR grid re-swept for both (`{1e-3..1.6e-2}`), single comparison (no family inflation). If paired $t$-test & permutation test `p < 0.05` and CIs non-overlapping -> Dyck-3 advantage confirmed; otherwise Row 3 stands permanently and scaling stops.
