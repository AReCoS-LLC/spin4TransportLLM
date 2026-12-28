# Handoff: Part 2 (`v0.8.1`) Confirmatory Fair-Baseline Rerun + Exploratory `v0.8.2` Complete

- **Branch:** `feat/v080-path-deltanet-statetracking` (LOCAL ONLY — NOTHING pushed; `README.md` and `docs/index.html` untouched pending second independent review and owner approval)
- **Verified Clean Commit of Part 2 (`v0.8.1`) & `v0.8.2` Runs:** `317459aa7c3eef45910a4bb22ab8f23a64caa8b1` (`git_dirty = False`, NVIDIA L4 GPU)
- **Last Updated:** 2026-12-27

## 1. Part 2 (`v0.8.1`) Confirmatory Results (`3.48 hrs` L4 GPU — `benchmarks/results/v081_part2_fair_baselines_5seed.json`)

Every model ran a per-model validation LR sweep `{1e-3, 2e-3, 4e-3, 8e-3}` on a disjoint held-out ID split (`seed=999`), followed by 5 confirmatory seeds `(11, 22, 33, 44, 55)`, strict parameter parity, FLOP-matched equal compute, clipped `[0, 100]` 95% Student-$t$ CIs, and global 53-test Holm–Bonferroni multiplicity correction.

### Key Verified Results
1. **`P2.1` 2-Layer Dyck-3 Stack-Top (All 10 Models 100.0% ID; Equal-Step & Equal-FLOP):**
   - `Exp-Spin(4)` (`41,232` p, `lr=8e-3`): **`94.7% [89.1, 100.0]`** (`D6 = 91.8%`) — beats ALL 9 tuned baselines with non-overlapping 95% CIs at both equal steps and equal FLOPs:
     - `PaTH (no conv)`: `86.8% [84.9, 88.7]` (`+7.9 pp`, `4/5` wins, `p_raw=0.0393`, `p_holm_dyck=0.0393`, `p_holm_53=0.7041`)
     - `PaTH (FLA conv k=3)`: `81.9% [79.6, 84.2]` (`+12.8 pp`, `5/5`, `p_raw=0.0041`, `p_holm_53=0.0896`)
     - `YaRN-RoPE (train_max_len=16)`: `81.3% [77.5, 85.1]` (`+13.4 pp`, `5/5`, `p_raw=0.0032`, `p_holm_53=0.0768`)
     - `ALiBi`: `78.7% [77.9, 79.6]` (`+16.0 pp`, `5/5`, `p_raw=0.0021`, `p_holm_53=0.0549`)
     - `RoPE`: `74.0% [70.7, 77.4]` (`+20.7 pp`, `5/5`, `p_holm_53=0.0133`)
     - `Gated DeltaNet (paper, beta in (0,1), Mamba2 alpha, conv=4)`: `69.7% [67.6, 71.8]` (`+25.0 pp`, `5/5`, `p_holm_53=0.0143`)
     - `DeltaProduct (n_h=2, conv=4)`: `68.8% [67.0, 70.6]` (`+25.9 pp`, `5/5`, `p_holm_53=0.0122`)
     - `DeltaProduct (n_h=3, conv=4)`: `68.5% [66.2, 70.8]` (`+26.2 pp`, `5/5`, `p_holm_53=0.0015`)
     - `Neg-Eig DeltaNet (conv=4)`: `65.7% [59.5, 72.0]` (`+29.0 pp`, `5/5`, `p_holm_53=0.0122`)
2. **`P2.2` & `P2.3` Fair 1L `DeltaProduct` + 2L $A_5$ / $S_5$:**
   - **1L $A_5$ (`600` st):** `Exp-Spin(4)` `78.0% [72.0, 84.1]` (`100%` ID) vs. `DeltaProduct (n_h=2,3)` `20.9% / 19.6%` (`p_holm_53 < 0.0005`).
   - **2L $A_5$ (`550` st & Equal-FLOP):** `Exp-Spin(4)` **`85.3% [79.0, 91.6]`** (`100%` ID) vs. all 7 tuned 2L baselines (`PaTH`, `DeltaProduct h2/h3`, `Gated/Neg-Eig DeltaNet`, `RoPE`, `ALiBi`) near `19–21.5%` chance (`p_holm_53 <= 0.0006`; note baselines did not converge ID within 550 steps).
   - **$S_5$ Odd Swaps ($\det=-1$):** Pure `SO(4)` `Exp-Spin(4)` fails OOD (`22.8%` 1L, `21.5%` 2L). **Important finding:** Enabling FLA `short_conv` ($k=3,4$) degraded Householder baselines on exact group homomorphisms (`Neg-Eig DeltaNet` dropped `93.8% -> 21.0%` on $S_5$; `PaTH` dropped `86.8% -> 81.9%` on Dyck-3).
3. **`P2.4` MQAR 5-Variant Matched-Parameter Controller Ablation — CONTROL LAYER FALSIFIED:**
   - **`spin4_exp_decay_zc` (NON-control 1-pole EMA, exact `+64p`):** **`100.0% [99.9, 100.0]`** (`5/5` seeds ~100%)
   - `spin4_lqr_obltr_zc` (1-scale LQR-OBLTR, `+64p`): `99.9% [99.8, 100.0]`
   - `spin4_pid_zc` (PID, `+40p`): `99.9% [99.9, 100.0]`
   - `spin4_ms_obltr_zc` (Multi-scale OBLTR, `+64p`, `lr=8e-3`): `86.7% [74.2, 99.3]` (`0/5` wins vs. 1-pole EMA)
   - `spin4_exp_zc` (static): `33.4% [30.2, 36.7]`
   - External baselines: `ALiBi 100.0%`, `PaTH 99.7%`, `Neg-Eig DN 99.7%`, `Gated DN 90.7%`, `RoPE 86.5%`, `YaRN 72.1%`, `DeltaProduct h2/h3 66.7% / 45.7%`.
4. **`P2.5` H3 Retest (8 Fixed-Riccati Configs):**
   - **MQAR:** Significant positive correlation within LQR family (Spearman `rho=+0.7619`, exact `p=0.0368`, Pearson `r=+0.8944`; `34.2% -> 92.5%`), yet still below non-control 1-pole EMA (`100.0%`).
   - **Noisy-Filler Dyck-3:** **Falsified** (`rho=-0.3810`, `p=0.360`). Plain static `spin4_exp_zc` (`73.9% [65.2, 82.7]`) beat all 8 Riccati configs (`63.9%–71.0%`) and 1-pole EMA (`58.5%`).
5. **`P2.6` Locked Part 4 Decision Table Outcome:**
   - Literal automated 53-test global Holm script output: **`ROW_3_NO_ADVANTAGE_STOP`** (because `PaTH no-conv` `p_raw=0.0393` adjusts to `p_holm_53=0.7041`, and MQAR control ablation failed).
   - Nuanced engineering read (both reported transparently in paper): `SO(4)` geometry beats `DeltaProduct (h2/h3)`, faithful `Gated DeltaNet`, `Neg-Eig DeltaNet`, and `RoPE` with global `p_holm_53 <= 0.014` on Dyck-3 and `<= 0.0006` on 2L $A_5$, and beats `PaTH` with non-overlapping CIs & within-task Holm `p < 0.04` (sits at the **Row 2 / Row 3 boundary**). **Heavy 4-state Riccati LQR-OBLTR attention control is cleanly rejected** — stop investing in fusing the `4x4` LQR-OBLTR scan.

## 2. Separate Exploratory `v0.8.2` Pilot (`benchmarks/results/v082_o4_so5_and_staged_pilot_5seed.json`, `15.2 min` L4 GPU)
- **S1 Isometric `O(4)->SO(5)` Lift:** Exact FP64 orthogonality (`5.22e-15`), `55.2%` on 1L $A_5$ (behind `Exp-Spin(4)` `84.2%`) and `20.4%` on 1L $S_5$ (did not converge in 550 steps — honest negative result on `SO(5)` optimization ease).
- **S2-A Four-Stage Orthogonal Passive Block Assembly (`K=4` linear dynamical domains, `6` bridges):** Verified exact global Lyapunov stability (`lyap_err=3.52e-06`, `max_re_eig=-0.1993 < 0`), `99.5%` single-domain $R^2$, **exact `0.00%` forgetting** (vs. `96.29%` forgetting for sequential MLP), and **`65.0% [62.8, 67.1]` cross-domain $R^2$** vs. `1.5% [0.0, 3.5]` without off-diagonal blocks (`+63.5 pp`; note ground truth is linear passive state-space, so this is a clean dynamical proof-of-concept rather than a nonlinear LM text benchmark).
- **S2-B Surgical Belief Revision (256D feature bank):** `kalman_mirror_nis` achieved `91.2% [83.8, 98.6]` revised accuracy (vs. `45.2%` sequential GD) and `53.2%` 1-shot noise immunity (vs. `43.6%`), with `56.0%` vs. `64.0%` retained accuracy.

## 3. Rebuilt Local PDF Ready for Second Independent Review
- `paper/Spin4ControlLLM_ArXiv_2026.pdf` (14 pages, `875,196 bytes`, **0 Overfull warnings, 0 undefined citations**, synced locally to `docs/paper/Spin4ControlLLM_ArXiv_2026.pdf`, all Part 5 tone revisions applied: narrowed title, exploratory `v0.7.0` moved to Appendix A, Taha–Hertz/PMPG moved to Appendix B, `"breakthrough"` figure renamed to `fig2_delay_and_a5_exploratory.pdf`, zero `"Ours, Fewest Params"` / `"fighter aircraft"` / `"extraordinary fluency"` / `"four barriers"`).
- **Still NOT pushed publicly** and `README.md` / `docs/index.html` untouched pending second review and explicit owner approval.
