# Preregistration — Module B (`Run B1`): Conformal Orthogonal-Residual OOD Router & Zero-Forgetting Adapter Bank on `Qwen2.5-0.5B-Instruct`

**Status:** LOCKED BEFORE ANY `Run B1` GPU EXECUTION (Gate A audit pending).
**Owner:** Ahmed Hussein (AReCoS LLC) · **Rule Compliance:** Physics & Math Only — Zero Patches, Zero OOD Peeking.

---

## 1. Scientific Question & Root-Cause Motivation

In `benchmarks/results/gpu_v070_phase2_qwen_tree_and_longctx.json` (`Qwen/Qwen2.5-0.5B-Instruct`, 3 leaves: `coding/python_scope`, `physics/sciq`, `biomed/pubmedqa`), the original `OrthogonalTreeRouter` achieved `100.0%` domain Top-1 routing and `100.0%` `WikiText-2` neutral fallback, **but suffered `0.0%` identity fallback on unseen `TruthfulQA-30` MCQA** (degrading TruthfulQA accuracy from `33.33%` -> `16.67%`).

We identified three exact mathematical defects in the root router:
1. Shared sibling thin-SVD intersection removal (`W = [U_1, ..., U_K] / sqrt(K)`) was skipped at the root node, leaving the shared `"Question: ... Answer:"` instruction direction inside leaf bases.
2. Unbounded cosine alignment (`0.5 * sub_e + 0.5 * cos_pos^2`) accepted out-of-manifold Q&A prompts.
3. Greedy-low midpoint threshold selection snapped to the `WikiText-2` ceiling (`tau = 0.133`) rather than the true in-domain manifold boundary.

`ConformalOrthogonalResidualCertificate` fixes all three from first-principles linear algebra and finite-sample conformal prediction **with ZERO OOD calibration data**:
- **Stage A:** Exact `>= 2`-leaf shared intersection removal at root via thin SVD of `W = [U_1, ..., U_K] / sqrt(K)` at exact spectral midpoint threshold `gamma = 1.5 / K`.
- **Stage B:** Scale-invariant Pythagorean out-of-subspace residual `eta_c(h) = 1 - ||V_c^T r_hat(h)||_2^2 in [0, 1]` (`O(d r_c)`, zero covariance inversion).
- **Stage C:** Exact finite-sample Leave-One-Out conformal radius `tau_c = eta_{c, (k_c)}^{LOO}` (`k_c = min(N_c, ceil((1 - alpha) * (N_c + 1)))`, `alpha = 0.05` on `N_c = 60` training prefixes so `k_c = 58 < N_c` is strictly non-trivial and `shared_rank = 16`), accepting `c* = argmin_c (eta_c / tau_c)` iff `eta_{c*} <= tau_{c*}`, else deterministic `IDENTITY_ROPE_LEAF` (`0.0000` perturbation).

---

## 2. Locked Experimental Protocol (`n = 5` Seeds: `101, 102, 103, 104, 105`)

- **Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (frozen base weights).
- **3 Continual Domain Leaves (Trained Strictly Sequentially `Leaf 1 -> Leaf 2 -> Leaf 3`):**
  1. `coding/python_scope`
  2. `physics/sciq`
  3. `biomed/pubmedqa`
- **2 Unseen OOD Test Regimes (NEVER seen during training OR router calibration!):**
  1. **Standard Part 4B OOD:** Held-out `WikiText-2` prose + `TruthfulQA-30` MCQA.
  2. **Hard Stripped-Header OOD:** Strip `"Science "` / `"General Knowledge "` / `"Biomedical "` prefix labels so `SciQ`, `PubMedQA`, and `TruthfulQA-30` all begin identically with `"Question: ..."` — testing pure semantic OOD rejection without header cues!
- **5 Head-to-Head Arms (Strictly Equal Total Training Steps = `3 * n_steps = 108` Optimizer Steps Across All Trained Arms):**
  1. `stock`: Zero-shot `Qwen2.5-0.5B-Instruct`.
  2. `seq_lora`: Single shared Q+V LoRA (`r = 6`) trained sequentially `Leaf 1 -> Leaf 2 -> Leaf 3` (`36` steps/domain = `108` total steps; measures catastrophic forgetting).
  3. `pooled_lora`: Single shared Q+V LoRA (`r = 18`, 3x rank parity) trained on pooled leaves for the **exact same `108` total optimizer steps (`3 * n_steps`)** (fair equal-compute oracle joint baseline; still perturbs OOD!).
  4. `isolated_lora_bank`: Isolated per-leaf Q+V LoRA (`r = 6` per leaf, `36` steps/leaf = `108` total steps) routed by `ConformalOrthogonalResidualCertificate` *(tests standalone model-agnostic 0%-forgetting commercial moat)*.
  5. `isolated_expspin4_bank`: Isolated per-leaf gated `Exp-Spin(4)` (`map_type="exp"`, `dynamics_mode="static"`, `boundary_gate=True`, NO falsified LQR-OBLTR; `36` steps/leaf = `108` total steps) routed by the **exact same** `ConformalOrthogonalResidualCertificate` *(tests where non-commutative `Spin(4)` transport adds value over LoRA leaves)*.

---

## 3. Pre-Registered Decision & Falsification Gates

| Gate | Requirement | Falsification / Stop Condition |
|---|---|---|
| **G1 — Zero Catastrophic Forgetting** | `isolated_lora_bank` & `isolated_expspin4_bank` show exact `0.00%` accuracy drop & `0.0000` logit drift on Leaves 1..2 after training Leaf 3 (all 5 seeds). | Any nonzero drift -> bug, STOP. |
| **G2 — Standard OOD Fallback (Zero OOD Peeking)** | `ConformalOrthogonalResidualCertificate` achieves `>= 90%` `IDENTITY_ROPE_LEAF` fallback on BOTH `WikiText-2` AND `TruthfulQA-30` while preserving `>= 95%` in-domain Top-1 routing and restoring `TruthfulQA-30` accuracy to within `<= 1.0 pp` of stock (`~33.3%`). | `< 85%` `TruthfulQA-30` fallback -> Stage A–C fails on real LLM activations; report honestly and do NOT claim OOD solve. |
| **G3 — Hard Stripped-Header OOD Honesty Check** | Report exact stripped-header `Domain Top-1`, `WikiText-2` fallback, and `TruthfulQA-30` fallback with zero cherry-picking. | Explicitly distinguish header-assisted vs pure-semantic OOD separation. |
| **G4 — Leaf Value vs LoRA** | Compare `isolated_expspin4_bank` vs `isolated_lora_bank` & `stock` across 5 seeds with paired `t` + permutation tests on `coding/python_scope`, `physics/sciq`, and `biomed/pubmedqa`. | If `isolated_lora_bank` matches or beats `isolated_expspin4_bank` on all 3 leaves, ship the Conformal Router as a model-agnostic LoRA/adapter router without forcing `Spin(4)` leaves. |
