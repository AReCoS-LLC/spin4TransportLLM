# Phase 0 Audit: Data Leakage, Exploratory vs. Confirmatory Separation & Independent SciPy Stability Verification

- **Date:** 2026-12-27
- **Branch:** `feat/v080-path-deltanet-statetracking`

---

## 1. Data Leakage & Evaluation Hygiene Audit (Phase 0.4)

| Module / Script | Calibration / Training Data | Held-Out Eval Data | Leakage Finding | Required Action |
|---|---|---|---|---|
| `python/spin4_transport/subspace_filter.py` (`_calibrate_topic_gate_loo`, `calibrate_optimal_gain_newton`) | Strictly anchor logit profiles (`M_syn`, `M_top`) using leave-one-out Fisher LDA | Never accessed inside filter calibration | **No direct test leakage** in code | Keep LOO strictly on anchors |
| `benchmarks/bench_pathA_extended_public.py` | SciQ: `train` split (`16` anchors); PubMedQA: `pqa_labeled/train[:16]`; WikiText-2: `validation[:14]` | SciQ: `test` split (`80` pass, `150` MCQA); PubMedQA: `train[16:96]`; WikiText-2: `validation[14:64]`; TruthfulQA: `validation[:80]` | **No overlap** between anchor and eval slices, **BUT** (1) WikiText-2 anchors and eval both came from `validation` instead of `train` vs `validation`, (2) sample sizes (50–150) are small with no 95% CIs, and (3) hyperparameters (`syntax_rank=6`, `topic_rank=8`, `gamma=0.008`) were tuned iteratively across v0.4–v0.7 runs on these splits | Classify all v0.4–v0.7 Path A runs as **exploratory**; in future confirmatory Path A evals draw WikiText-2 anchors strictly from `train`, grow eval sets to `>=500` items where available, and report Wilson 95% CIs |
| `benchmarks/gpu_v070_qwen_and_control_suite.py` (Part 4B Subdomain Tree) | Router `tau_root` calibrated via LOO on training prefixes (`24`/domain + neutral train) only | Held-out eval prompts per domain (`20–40`/domain) | **No direct train/eval overlap** in router or leaf weights, **BUT** sample sizes (`20–40`/domain) are too small for statistically significant claims without Wilson CIs, and hyperparameters were tuned during v0.7 development | Classify as **exploratory**; add Wilson 95% CIs and grow eval sets before making confirmatory claims |
| `benchmarks/bench_realistic_delay_and_frontier_a5_dyck.py` & `bench_a5_exp_spin4_frontier.py` | Online fresh sampling / disjoint RNG seeds (`7000+sd`, `8000+sd`, `9000+sd`) | Disjoint RNG seeds (`7100+d`, `8100+L`, `9100+D`, `8888`) | **No data leakage**; **HOWEVER**, `bench_a5_exp_spin4_frontier.py` had a bug calling `collect_environment_disclosure(torch.device("cpu"))` resulting in `git_commit: "unknown"`, and only ran 3 seeds without PaTH/DeltaNet baselines | Fixed `collect_environment_disclosure` to raise `TypeError` on non-Path input and fail on `unknown`/dirty git; Phase 2 runs fresh preregistered 5-seed suite with 95% CIs |
| `benchmarks/gpu_scaling_124m.py` | 400 steps (~0.8M tokens) WikiText-2 | WikiText-2 val | No leakage, but **severely undertrained** (PPL 500+, Spin4 lost to RoPE 574.8 vs 557.9 and ALiBi 500.8) | Classify strictly as an undertrained smoke test; never cite as language-modeling proof |

---

## 2. Independent SciPy Stability Audit (Phase 0.5)

Implemented in [test_stability_independent_scipy.py](file:///C:/repos_Thermal/spin4TransportLLM/tests/test_stability_independent_scipy.py), re-deriving and verifying every stability claim directly against `scipy.linalg` (`solve_continuous_are`, `solve_discrete_are`, `expm`, `eigvals`, `solve`):
1. **2×2 CARE (`solve_care_2x2_exact`)** vs. `scipy.linalg.solve_continuous_are`: exact parity `< 1e-12` across 6 parameter regimes (`zeta in [0, 2.0]`), strictly Hurwitz closed-loop poles.
2. **2×2 FARE / Doyle-Stein OBLTR (`solve_fare_2x2_obltr_exact`)** vs. `scipy.linalg.solve_continuous_are`: exact parity `< 1e-11` relative across 6 regimes (`q_ltr in [0, 1000]`), strictly Hurwitz observer poles.
3. **Van Loan ZOH Discretization (`zoh_discretize_batch`)** vs. `scipy.linalg.expm`: exact parity `< 1e-14`.
4. **Bode Phase/Gain/Delay Margins & Doyle-Stein LTR Recovery (`verify_obltr_margins`)** vs. independent matrix resolvent `(sI - M)^{-1}`: LQR phase margin $\ge 60^\circ$, infinite upper GM, exact agreement (`< 0.05 deg` PM, `< 0.05 dB` GM, `< 0.02 tok` DM), and monotonic LTR error decay as $q_{\mathrm{LTR}} \to 10^6$.
5. **Multi-Timescale Riccati Dimensional Scaling (`multiscale_realistic_delay_audit`) & Smith Predictor (`smith_predictor_delay_audit`)** vs. `scipy.linalg.solve_discrete_are` + `scipy.linalg.eigvals`: exact DARE parity `< 1e-12`, exact invariant `PM_S(0) == PM_0(0)`, exact `DM_S == S * DM_0`, Schur stability at `d = 128` for `S = 40`, and exact finite-spectrum assignment across `d_nom = 0..32`.
6. **Realizable PID (`LieAlgebraPIDController`)**: unconditional cubic Hurwitz stability verified across 25 randomized positive `(kp, ki, kd, nd, gamma_i)` combinations.

---

## 3. Path A vs. Path B Decoupling (Phase 0.6)

- **Path A (Zero-Retraining Inference Wrappers):** Isolated into its own standalone zero-PyTorch package `python/spin4_wrappers/` (`subspace_filter.py`, `reorganizer.py`) with an independent package manifest `packages/spin4-wrappers/pyproject.toml` (`dependencies = ["numpy>=1.24"]`, zero `torch` or Path B imports).
- **Path B (Spin(4) Architecture & Control Dynamics):** Lives in `python/spin4_transport/` (`spin4.py`, `attention.py`, `control_dynamics.py`, `triton_kernel.py`, `subdomain_tree.py`, `hf_adapter.py`). Backwards-compatible re-export shims remain in `spin4_transport/{subspace_filter,reorganizer}.py` so existing imports keep working without code duplication.
