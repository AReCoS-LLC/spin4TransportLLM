# Handoff: Phase 0–2 Scientific Audit & GATE 1 Complete (`v0.8.0`)

- **Branch:** `feat/v080-path-deltanet-statetracking`
- **Verified Clean Commit of GATE 1 Runs:** `a9384ebc38026f28b9384eef25d444806abf170f` (`git_dirty = False`, NVIDIA L4 GPU)
- **Last Updated:** 2026-12-27

## GATE 1 Final Verdict: **SCOPED PASS (With Exact Algebraic & Control Boundaries)**

All 11 pre-registered Phase 2 benchmarks completed on NVIDIA L4 GPU (`5` seeds `11, 22, 33, 44, 55`, strict parameter parity `params(baseline) >= params(spin4)`, exact Student-$t$ 95% CIs + Wilson 95% CIs, verified clean-git provenance):
- `benchmarks/results/v080_standard_state_tracking_5seed.json` (`4,588.3s`)
- `benchmarks/results/v080_gate1_control_and_extrap.json` (`3,898.8s`)

### Where `Exp-Spin(4)` / `LQR-OBLTR` Won Cleanly (Non-Overlapping 95% CIs, Including Equal-Compute)
1. **Equal-Compute 1-Layer $A_5$ (`15.0s/sd` budget):** `Exp-Spin(4)` **`84.1% [79.3, 88.8]`** (`793` steps, `L24 = 99.6%`) vs. `ALiBi` `20.1% [17.6, 22.6]` (`2,441` steps), `RoPE` `19.3%` (`2,171` steps), `Neg-Eig DeltaNet` `19.3%`, `PaTH` `19.2%`, `Gated DeltaNet` `18.7%`.
2. **Equal-Compute 2-Layer Dyck-3 Stack-Top Pop-Restore (`10.0s/sd` budget):** `Exp-Spin(4)` **`94.3% [89.3, 99.3]`** (`296` steps) vs. `PaTH` `85.9% [83.3, 88.4]` (`172` steps), `ALiBi` `81.1% [80.5, 81.7]` (`1,265` steps), `RoPE` `79.5% [76.9, 82.0]` (`1,069` steps), `Neg-Eig DeltaNet` `69.4%`, `Gated DeltaNet` `66.0%`.
3. **Equal-Step 1-Layer Mod-5 ($\mathbb{Z}_5$):** `Exp-Spin(4)` **`38.6% [32.0, 45.3]`** (`ID=100%, 2x=83.3%`, `12.6s/sd`) vs. `Neg-Eig DeltaNet` `21.4% [19.7, 23.0]` (`18.0s/sd`), `PaTH` `21.1% [17.4, 24.9]` (`15.3s/sd`), `RoPE`/`ALiBi`/`Diag-SSM` `~19.6%`.
4. **Equal-Step 2-Layer Dyck-3 Stack-Top (`450` steps):** `Exp-Spin(4)` **`96.7% [94.5, 98.9]`** (`D6 = 94.4%`, `15.0s/sd`) vs. `PaTH` `90.2% [89.4, 91.0]` (`D6 = 83.7%`, `25.2s/sd`), `YaRN-RoPE` `84.6% [82.5, 86.6]`, `ALiBi` `80.6%`, `Gated DeltaNet` `79.0%`, `Neg-Eig DeltaNet` `78.7%`, `RoPE` `77.3%`, `Diag-SSM` `68.9%`.
5. **Control-Theory Stabilization on `MQAR` (+64 params):** Static `Exp-Spin(4)` collapsed to **`32.3% [31.0, 33.6]`**; adding Multi-Scale `LQR-OBLTR` (+64 params) jumped accuracy by **+67.4 pts** to **`99.7% [99.1, 100.3]`** (`30.1s/sd`, tying `PaTH` `99.9%` at `36.2s/sd` and `ALiBi` `99.7%` at `2.6s/sd`, beating `RoPE` `89.3%`, `YaRN` `77.0%`, `Neg-Eig DeltaNet` `96.0%`, `Gated DeltaNet` `48.0%`, `Diag-SSM` `12.4%`).
6. **Ablations (Dyck-3 Stack-Top):** Low generator rank (`rank_4` `97.5%`, `rank_8` `97.8%`) outperformed `rank_16` (`93.6%`), supporting low-rank SVD latent LTI scans.

### Where Pure $\mathrm{SO}(4)$ `Spin(4)` Lost Cleanly (Honest Limitations)
1. **1-Layer $S_5$ Odd Swaps:** `Neg-Eig DeltaNet` **`93.8% [91.4, 96.2]`**, `Gated DeltaNet` **`88.0% [81.7, 94.3]`**, `PaTH` **`82.0% [70.5, 93.5]`** vs. `Exp-Spin(4)` **`23.8% [20.2, 27.4]`** (exact $\det = -1$ obstruction of $\mathrm{SO}(4)$).
2. **Delayed-Cue Non-Commutative Register Override (`SWAP_AB/BC`, odd transpositions):** `PaTH` **`90.7% [74.2, 107.3]`**, `ALiBi` `46.4%`, `Neg-Eig DeltaNet` `35.7%`, `YaRN` `31.1%` vs. `Spin(4)` variants **`20.7%–24.1%`** (same $\det = -1$ odd-swap obstruction).
3. **Nested Dyck-3 Outer-Binding Recall:** `PaTH` **`57.5% [44.7, 70.2]`** led; `Exp-Spin(4)` was 2nd at **`46.1% [43.1, 49.1]`** (overlapping CIs with PaTH, beating `ALiBi` `41.6%`, `DeltaNet` `40.9%`, `RoPE` `15.4%`).
4. **H3 Control-Margin Correlation (on `delayed_override`):** Positive rank correlation **Spearman $\rho = +0.8286$ (exact permutation $p = 0.0583$), Pearson $r = +0.7426$**, moving from `20.4%` (`DM=0.89`) to `25.4%` (`DM=6.81`) and `24.9%` (`DM=144.2`) — directionally supportive but borderline $p$ and small absolute spread due to the odd-swap obstruction on that task.

## Next Step
- Update local `paper/Spin4ControlLLM_ArXiv_2026.tex` & rebuild `paper/Spin4ControlLLM_ArXiv_2026.pdf` (Tier B LaTeX, plain calibrated language, zero superlatives, full 5-seed GATE 1 tables + verified prior-art citations + honest losses) for independent Claude review BEFORE any public push.
