# Handoff: Phase 0–2 Scientific Audit & GATE 1 Evaluation (`v0.8.0`)

- **Branch:** `feat/v080-path-deltanet-statetracking` (branched from `origin/main` @ `7670202`)
- **Last Updated:** 2026-12-27

## Progress Checklist

### Phase 0 — Foundations (`DONE`)
- [x] **0.1 Reproducibility metadata & strict git guard:** `benchmarks/sys_metrics.py` now records exact `git_commit`, `git_dirty`, `config_hash_sha256`, hardware, and library versions, raising `TypeError`/`RuntimeError` on invalid paths, `"unknown"` commits, or dirty working trees (`require_clean_git=True`). Fixed legacy `bench_a5_exp_spin4_frontier.py` bug.
- [x] **0.2 Single-command reproduction & lockfile:** Added `benchmarks/reproduce.py` and pinned `requirements-lock.txt`.
- [x] **0.3 Preregistration & Exploratory vs. Confirmatory separation:** Published `docs/PREREGISTRATION.md` BEFORE executing Phase 2 confirmatory runs.
- [x] **0.4 Data leakage audit:** Completed and documented in `docs/LEAKAGE_AND_STABILITY_AUDIT.md`.
- [x] **0.5 Independent SciPy stability verification:** Added `tests/test_stability_independent_scipy.py` verifying CARE, FARE, DARE, ZOH `expm`, Bode margins, Doyle-Stein LTR, multi-scale Riccati scaling, Smith predictor, and PID Hurwitz stability against `scipy.linalg` (16/16 passed).
- [x] **0.6 Path A vs. Path B decoupling:** Moved Path A single-source-of-truth into standalone zero-PyTorch `python/spin4_wrappers/` + `packages/spin4-wrappers/pyproject.toml`, verified by `tests/test_pathA_decoupling.py`.

### Phase 1 — Related Work & Closest Baselines (`DONE`)
- [x] **1.1 & 1.2 Live-verified related-work survey:** Published `docs/RELATED_WORK_SURVEY.md` covering all 18 verified papers (RoPE, xPos, YaRN/NTK, LieRE, ComRoPE, STRING, PaTH, DeltaNet, Neg-Eig Linear RNNs, Gated DeltaNet, RWKV-7, Mamba/Mamba-2, FoX, Merrill et al., Liu et al., Quaternion/Clifford networks) with honest strengths and disadvantages.
- [x] **1.3 Baselines in harness:** Implemented and FP64-verified (`< 1e-13` parity, strict zero-future-leak causality) `PaTHAttentionBlock`, `DeltaNetBlock`, `NegEigDeltaNetBlock`, `GatedDeltaNetBlock`, `StandardCausalAttentionBlock` (`rope`, `yarn_rope`, `alibi`, `nope`), and analytical FLOPs estimator in `benchmarks/baselines_frontier.py` + `tests/test_frontier_baselines.py`.

### Phase 2 — Small-Scale Scientific Test & GO/NO-GO GATE 1 (`IN PROGRESS`)
- [ ] **2.1** 5-seed state tracking (`Parity`, `Mod-5`, `A_5`, `S_5` swaps, `Dyck-3` pushdown stack-top) with 95% CIs & parameter/FLOPs/wall-clock parity.
- [ ] **2.2** 5-seed synthetic long-context extrapolation (`Delayed-Cue Override` & `MQAR`) against `RoPE`, `YaRN-RoPE`, `ALiBi`, `Diag-SSM`, `DeltaNet`, `Neg-Eig DeltaNet`, `Gated DeltaNet`, `PaTH`, `Spin(4)`.
- [ ] **2.3** Equal wall-clock compute check on winning tasks + full 5-seed & failure-seed disclosure.
- [ ] **2.4** Ablations (`Cayley vs Exp`, generator rank, hybrid fraction, `static vs PID vs LQR-OBLTR vs Multi-Scale OBLTR`, curvature reg).
- [ ] **2.5** Control-theoretic predictive validity test: Spearman/Pearson correlation between theoretical delay margin (`DM`) and empirical OOD delayed-cue accuracy across 6 controller configs.
- [ ] **GATE 1 Report:** Deliver GO/NO-GO decision with 95% CIs before touching Phases 3–9.
