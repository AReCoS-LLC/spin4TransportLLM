# Pre-Registration Part 7 (`v0.9.3` — Item 1 Missing-Baselines Audit on Identical Cached Real-Code Shards)

**Status:** LOCKED BEFORE ANY GPU EXECUTION (Awaiting Lead Monitor Gate A Approval — STRICT LOCAL / IP HOLD, DO NOT PUSH).
**Branch:** `feat/v093-item1-missing-baselines` (branched cleanly from audited `v0.9.2` commit `301a272`).
**Scale Disclosure:** `29.94M` total parameters = `19.30M` tied GPT-2 BPE vocab/LM head (`50,257 x 384`, 64.5%) + **`10.64M` non-embedding Transformer body** trained on `100M` real Python tokens per seed (identical to `v0.9.0`–`v0.9.2`).

---

## 1. Scientific Purpose (Mandatory Gate Before Any Further Architecture Changes)

Because `v0.9.1` and `v0.9.2` (`all6_gated_exp_spin4_zc`, `65.04%` `4x d>=3`, `36.71%` `4x` Scope, `4.5069` `1x` PPL) initialize at exact **NoPE** (`zero_carrier_structural=True`, `biv_up=0`), we have NOT yet isolated:
1. How much of the `+50.10 pp` jump over cold vanilla `RoPE` (`14.94%`) is **simply removing RoPE (`NoPE`)** vs. **`Exp-Spin(4)` non-commutative transport**,
2. How `v0.9.2` compares against **modern long-context positional baselines (`RoPE + YaRN` and `ALiBi`)** rather than cold-extrapolated vanilla RoPE, and
3. How `v0.9.2` compares against **Official `FLA 0.6.2 PaTH` with its actual NeurIPS 2025 default `use_w_shortconv=True`** (`conv_size=3`), not just `path_noconv`.

No new Module A architectures (`Pin(4)`, multi-scale Lie-algebra frequency spectra) and no Module B GPU runs will launch until this Item 1 baseline audit finishes and locks its verdict.

---

## 2. Locked 4 Baseline Arms (Exact Parameter Parity & Identical Cached Shards)

All 4 arms reuse the **exact SHA-256-verified cached `v0.9.0` `codeparrot-clean` shards** (`train = 120.13M`, `val = 6.00M`, `test = 6.00M` tok; `500` held-out long files `>= 2048` tok; `n = 18,209` `4x d>=3` probes, `n = 903` `4x` AST scope probes), identical `100M` tok/seed budget (`3,052` steps, effective batch `64 x 512 = 32,768` tok/step), identical AdamW (`betas=(0.9, 0.95)`, `wd=0.1` zero-WD on norms/biases/1D, `clip=1.0`, 5% linear warmup + cosine to `0.1x`), and identical **`n = 8` confirmatory seeds (`101..108`)**:

| Arm Key | Specification | `d_ff` | Total Params (`10.64M` body) | Spread vs. RoPE (`29,937,024`) |
|---|---|---:|---:|---:|
| **`nope`** | 6-layer causal SDPA, **zero positional encoding** | `1536` | `29,937,024` | `0.000%` |
| **`rope_yarn`** | 6-layer RoPE trained at `T=512`; evaluated with exact **Peng et al. (ICLR 2024) YaRN** NTK-by-parts (`beta_fast=32, beta_slow=1`) + attention temperature `mscale = 0.1 ln(s) + 1` at `s = T/512 in {1, 2, 4}` (strict zero-`2048` training exposure!) | `1536` | `29,937,024` | `0.000%` |
| **`alibi`** | 6-layer **Press et al. (ICLR 2022) ALiBi** exact geometric head slopes for `H=6` (`2^-2, 2^-4, 2^-6, 2^-8, 2^-1, 2^-3`) | `1536` | `29,937,024` | `0.000%` |
| **`fla_path_conv`** | 6-layer **Official `FLA 0.6.2` `PaTHAttention(..., use_w_shortconv=True)`** (default `conv_size=3`, `bt_proj.bias = -2.0`, zero silent fallback on CUDA) | `1340` | `~29,938,188` | `<= 0.015%` |

### Per-Arm Validation LR Sweep (Locked Before Seeds)
- Every arm runs a full **6-point LR sweep** on `seed = 9999` (`15M` tokens, `458` steps) over:
  $$\mathrm{lr\_max} \in \{3\times 10^{-4},\; 6\times 10^{-4},\; 1.0\times 10^{-3},\; 1.5\times 10^{-3},\; 2.5\times 10^{-3},\; 4.0\times 10^{-3}\}$$
  selecting the lowest `1x` validation perplexity on the held-out `val` shard. Boundary optima must be explicitly disclosed.

### Systems & Length-Scaling Disclosure (Logged Per Seed)
- Every seed logs: `train_tok_per_s`, `train_peak_vram_mib`, `inference_tok_per_s` (`B=8, T=512` prefill, matching `v0.9.0`–`v0.9.2`), **AND `prefill_2048_tok_per_s` (`B=2, T=2048`) + `eval_peak_vram_mib`** so long-context prefill cost is tracked apples-to-apples across all baselines.

---

## 3. Pre-Registered Kill / Pass Gate (Zero Softened Criteria)

1. **Primary Scientific Validity Gate — Archived `v0.9.2` `all6_gated_exp_spin4_zc` vs. `NoPE` (`n = 8` paired seeds `101..108`):**
   - **`PASS_NOPE_GATE`:** `v0.9.2` beats `NoPE` by **`>= +5.0 pp`** mean difference on `4x d>=3` (`p_perm < 0.05`) **AND** beats `NoPE` on `4x` AST scope (`mean_diff > 0`, `p_perm < 0.05`).
   - **`MARGINAL_OVER_NOPE`:** `v0.9.2` beats `NoPE` (`p_perm < 0.05`) by less than `+5.0 pp` on `4x d>=3`, OR beats on `4x d>=3` while tying/losing on `4x` scope.
   - **`FAIL_NOPE_GATE` (STOP SCALING `Exp-Spin(4)`):** `NoPE` matches or beats `v0.9.2` on `4x d>=3` (`p_perm >= 0.05` or `mean_diff <= 0`), proving removing RoPE—not `Exp-Spin(4)` transport—drove the `+50 pp` gain!
2. **Secondary Calibration Comparisons (Reported Fully With Paired `t`, Exact $2^8$ Perm `p`, 95% CI, Wins/Losses):**
   - `v0.9.2` vs. `rope_yarn` (`4x d>=3`, `4x` scope, `1x` PPL)
   - `v0.9.2` vs. `alibi` (`4x d>=3`, `4x` scope, `1x` PPL)
   - `v0.9.2` vs. `fla_path_conv` (`4x d>=3`, `4x` scope, `1x` PPL, train/prefill tok/s, peak VRAM)
   - `fla_path_conv` vs. archived `path_noconv` (`v0.9.0`)

---

## 4. Resumable Compute Plan (Zero Paid Spend — Existing Colab Pro+ L4)
- Saved per-seed to `MyDrive/spin4_v090_phaseA/runs_v093/` (resumable, skips completed JSONs).
- **Batch 1 (~7.5 L4 hrs):** `nope` + `fla_path_conv` (immediately answers the two highest-leverage Gate questions!).
- **Batch 2 (~7.0 L4 hrs):** `rope_yarn` + `alibi` + final `--stage aggregate` -> `v093_item1_missing_baselines.json`.
