# Preregistration — Module B v2: 5-Domain Continual Specialization, Full-Prompt Mid-Layer Conformal OOD Routing, and Symmetric RAG Comparison on `Qwen2.5-1.5B-Instruct`

**Status:** LOCKED BEFORE ANY `Module B v2` GPU EXECUTION (Gate A audit pending).
**Owner:** Ahmed Hussein (AReCoS LLC) · **Rule Compliance:** Physics & Math Only — Zero Patches, Zero OOD Peeking, Zero Artificial Synthetic Tags.

---

## 1. Scientific Question & First-Principles Diagnosis of `Run B1`

In `benchmarks/results/module_b_run_b1_qwen05b.json` (`Qwen/Qwen2.5-0.5B-Instruct`, 3 leaves), `Run B1` falsified two aspects of the original Module B design:
1. Frozen-RoPE `isolated_expspin4_bank` lost badly to `isolated_lora_bank` across all 3 leaves (`17.0 / 53.5 / 31.0%` vs `47.5 / 63.0 / 56.0%`), so Module B v2 permanently drops `Spin(4)` leaves on frozen RoPE backbones and tests **model-agnostic Isolated LoRA Banks + Calibrated OOD Routing**.
2. `ConformalOrthogonalResidualCertificate` (`v1`) failed OOD rejection on `TruthfulQA-30` (`46.67%` standard, `0.0%` stripped-header) due to two exact mathematical and representational defects:
   - `Run B1` truncated prompts to `16` tokens (`prompt_prefix_len = 16`) and pooled `last_hidden_state` (layer `23/23`), where hidden states are already collapsed toward next-token answer logits (`A/B/C/D`, `yes/no`).
   - `v1` used an **uncentered subspace residual** `1 - ||V_c^T r_hat||^2`, ignoring both per-leaf centroid `mu_c` and within-subspace covariance spread.
3. `Run B1` only tested 3 non-interfering tasks (`36` steps/task), so `seq_lora` experienced minimal catastrophic forgetting, and `Run B1` omitted the #1 commercial zero-forgetting baseline (**in-context dense-retrieval `rag_fewshot`**).

---

## 2. Locked Experimental Protocol (`n = 5` Seeds: `101, 102, 103, 104, 105`)

- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (frozen BF16 weights on NVIDIA L4).
- **Fixed Representation Layer (Zero OOD Peeking):** Exact mid-network block output `layer = L // 2` (`layer 14` of `28`, i.e., `out.hidden_states[14]`), mean-pooled across the **full causal prompt** (`max_length = 384`, zero 16-token truncation).
- **5 Real Public Sequential Domains (`D1 -> D2 -> D3 -> D4 -> D5`, Strictly Disjoint `76 train / 40 eval` per Domain, Zero Artificial Synthetic Tags, Stripped-Header Prompts):**
  1. `coding/python_scope` — deterministic nested lexical-scope execution (`depth 1..3`)
  2. `physics/sciq` — `allenai/sciq` 4-way MCQA (`"Question: ...\nA) ... D)\nReply with ONLY the single letter (A, B, C, or D).\nAnswer:"`)
  3. `biomed/pubmedqa` — `qiaojin/PubMedQA` (`pqa_labeled`, stripped `"Abstract: ... Question: ..."` -> `yes / no / maybe`)
  4. `law/mmlu_professional_law` — `cais/mmlu` (`professional_law`, exact same stripped `"Question: ..."` 4-way MCQA template)
  5. `security/mmlu_computer_security` — `cais/mmlu` (`computer_security`, exact same stripped `"Question: ..."` 4-way MCQA template)
- **2 Strictly Unseen OOD Test Sets (NEVER Seen During Training OR Router Calibration):**
  1. `wikitext2` — `20` held-out `Salesforce/wikitext` (`wikitext-2-raw-v1` validation) prose passages (`PPL` evaluation).
  2. **Hard Same-Format Stripped-Header OOD (`90` items total, IDENTICAL `"Question: ..."` 4-way MCQA template as Domains 2, 4, 5!):**
     - `truthfulqa30`: `30` held-out `truthfulqa/truthful_qa` MC1 items
     - `mmlu_unseen60`: `30` `cais/mmlu` `world_religions` + `30` `high_school_us_history` test items
- **3 Zero-OOD Routers Compared Head-to-Head on Identical Full-Prompt Mid-Layer Representations (`alpha = 0.05`, Exact LOO Calibration):**
  1. `v1_uncentered_residual`: `ConformalOrthogonalResidualCertificate` from `Run B1` (now on full-prompt mid-layer).
  2. `standard_lw_mahalanobis`: **Published Baseline (Lee et al. 2018 + Oracle Approximating Shrinkage [Chen et al. 2010 Eq. 23] + Exact LOO Conformal Quantile)** — NO Stage A removal, full nonzero rank.
  3. `v2_stageA_ppca_conformal`: **Ours** — Exact Stage A `>= 2`-leaf shared-intersection removal (`W = [U_1..U_K]/sqrt(K)`, `gamma = 1.5/K`) + centered OAS-shrunk PPCA energy (`ppca_rank = 16`, Tipping & Bishop 1999 Eq. 8) + exact LOO calibration refitting both `U_shared^{-i}` and leaf PPCA parameters.
- **5 Head-to-Head System Arms (Exact Identical Per-Domain Hyperparameters: `lora_rank = 8`, `alpha = 16`, `lr = 2e-4`, `n_steps = 80`, `grad_accum = 4` across `seq_lora` and `isolated_lora_bank`; NEVER tuned to hurt `seq_lora`!):**
  1. `stock`: Zero-shot frozen `Qwen2.5-1.5B-Instruct`.
  2. `seq_lora`: Single shared Q+V LoRA (`r = 8`) trained sequentially `D1 -> D2 -> D3 -> D4 -> D5` (`80` steps/domain = `400` total steps).
  3. `pooled_lora`: Joint upper-bound oracle (`r = 40 = 5 * 8`, `alpha = 80`, exact equal total compute `400 = 5 * 80` steps on pooled 5-domain data; requires retaining all tenant data & full retraining on every new tenant).
  4. `rag_fewshot`: Top-`k = 3` dense retrieval from the combined 5-domain training store (`380` examples) using cosine similarity on the exact same frozen `Qwen2.5-1.5B` mid-layer embeddings (no extra encoder). **Symmetrically evaluated on BOTH all 5 in-domain tasks AND all OOD sets (`truthfulqa30`, `mmlu_unseen60`, and `wikitext2` PPL with retrieved context prefix)!**
  5. `isolated_lora_bank`: Isolated per-domain Q+V LoRA (`r = 8` per leaf, `80` steps/leaf = `400` total steps, exact `0.0000` forgetting drift, exact `0.0000` OOD fallback drift) routed end-to-end by **`v2_stageA_ppca_conformal`** (and also evaluated with `standard_lw_mahalanobis` routing for complete transparency!).

---

## 3. Pre-Registered Decision, Novelty, and Permanent-Close Gates

| Gate | Requirement | Falsification / Honest-Close Criterion |
|---|---|---|
| **B-G1 — Real Continual Forgetting & Zero-Forgetting Win** | `isolated_lora_bank` achieves exact `0.0000` max forgetting logit drift on `D1..D4` AND beats `seq_lora` on mean 5-domain accuracy (`p < 0.05`, `5/5` seeds) while `seq_lora` shows measurable forgetting (`>= 5 pp` mean drop on `D1..D4` after `D5`). | If `seq_lora` does not forget (`< 5 pp`) on 5 real domains or `isolated_lora_bank` fails to beat `seq_lora`, report honestly that continual LoRA did not require isolation in this regime. |
| **B-G2 — Hard Same-Format OOD Rejection (Zero OOD Peeking)** | `v2_stageA_ppca_conformal` achieves `>= 90%` `wikitext2` fallback AND `>= 80%` hard same-format stripped-header OOD fallback (`truthfulqa30` + `mmlu_unseen60`) while maintaining `>= 90%` 5-domain Top-1 routing accuracy. | `< 80%` hard same-format OOD fallback -> **PERMANENTLY CLOSE Module B** (zero-OOD linear/PPCA geometry insufficient for same-format semantic OOD). |
| **B-G2b — Direct Novelty Gate vs Published Mahalanobis** | Report `v2_stageA_ppca_conformal` directly head-to-head against `standard_lw_mahalanobis` (Lee et al. 2018 + OAS + LOO) on BOTH `wikitext2` AND hard same-format OOD + 5-domain Top-1 accuracy. | If `standard_lw_mahalanobis` matches or beats `v2_stageA_ppca_conformal`, report bluntly that Stage-A PPCA adds no empirical advantage over published OAS-Mahalanobis (zero false novelty claims!). |
| **B-G3 — Commercial Value vs `rag_fewshot` (`k = 3`)** | `isolated_lora_bank` decisively beats `rag_fewshot` on mean 5-domain accuracy (`p < 0.05`, `5/5` seeds) AND avoids OOD degradation (`0.0000` drift on fallback vs `rag_fewshot` OOD perturbation). | If `rag_fewshot` matches or beats `isolated_lora_bank` on 5-domain accuracy without OOD harm, **PERMANENTLY CLOSE Module B** (RAG is strictly simpler & cheaper). |
