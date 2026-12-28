# Preregistration — Step A (`v0.8.4`): Official-Kernel FLA-PaTH Rerun of the 20-Seed Dyck-3 Tiebreaker

- **Branch:** `feat/v084-fla-path-dyck3-tiebreaker` (branched from `origin/main` at `f1409b1`)
- **Date Registered:** 2026-12-27 (committed **before** any GPU execution; ZERO GPU runs executed, USD 0 spent)
- **Why This Run Is Needed:** Every `v0.8.x` baseline (`v0.8.0`, `v0.8.1`, `v0.8.3`) used our own PyTorch reimplementation (`fla_status.installed = False`). Before scaling `Exp-Spin(4)` to real code (`v0.9.0` Step B), we verify whether the confirmed `v0.8.3` Row 2 Dyck-3 result holds against the **official `flash-linear-attention` (FLA) `PaTHAttention` Triton kernel** (`fla.layers.path_attn.PaTHAttention` / `fla.ops.path_attn.parallel.parallel_path_attn`).

---

## 1. Verified Official FLA API & Geometry Alignment (Zero Patches)

Direct inspection of `fla-org/flash-linear-attention` (`fla/layers/path_attn.py` and `fla/ops/path_attn/parallel.py`) establishes two exact requirements:
1. **Official Layer & Kernel:**
   - Layer: `fla.layers.path_attn.PaTHAttention(hidden_size, num_heads, num_kv_heads=None, use_forget_gate=False, use_qk_norm=False, layer_idx=None, use_low_rank_w=False, use_w_shortconv=..., conv_size=3, conv_bias=False)`
   - Kernel: `fla.ops.path_attn.parallel.parallel_path_attn(q, k, v, w, beta, g=None, scale=None, cu_seqlens=None, use_cache=False)` with `[B, T, H, K]` tensor layout, `w = l2_norm(w, output_dtype=torch.float32)`, and `beta = bt_proj(x).float().sigmoid() * 2`.
2. **Hard Kernel Constraint (`head_dim in {16, 32, 64, 128}`):**
   - `parallel_path_attn` asserts `q.shape[-1] in [16, 32, 64, 128]`. In `v0.8.3`, Dyck-3 used `d_model = 48, n_heads = 4` (`head_dim = 12`), which FLA's Triton kernel rejects.
   - Setting **`d_model = 48, n_heads = 3` (`head_dim = 16`)** satisfies FLA's exact Triton kernel requirement (`16 in {16, 32, 64, 128}`), preserves `head_dim = 16 % 4 == 0` for `Exp-Spin(4)` (`3 heads x 4 blocks/head = 12` 4D Spin(4) blocks, identical total block count to `4 x 3 = 12`), and preserves **`Exp-Spin(4)`'s exact `41,232` parameter count** to the single parameter.
   - **Zero Silent Fallbacks:** `bench_v084_fla_path_dyck3_tiebreaker.py` verifies `fla_status.installed == True` and pins `fla.__version__` + package metadata/commit in every output JSON; if `fla` is missing or fails to import, confirmatory execution aborts immediately.

---

## 2. Mandatory Pre-Training Parity Gate (Run FIRST Before Any Training)

Before training a single step, `run_fla_parity_check` copies exact identical weights (`q_proj, k_proj, v_proj, w_proj, bt_proj, o_proj`) between our PyTorch `PaTHAttentionBlock` (`use_short_conv=False`) and official FLA `PaTHAttention` (`use_low_rank_w=False, use_w_shortconv=False, use_forget_gate=False, use_qk_norm=False`) at `d_model = 48, n_heads = 3, head_dim = 16` on fixed random inputs at `T in {16, 32, 48, 64}` (both forward output and backward gradients `dq, dk, dv, dw, dbeta`), and also checks `parallel_path_attn` directly against our FP64 `path_attention_exact` reference:

- **Mathematical Tolerance Justification (Identical in Code & Preregistration):** Inside `fla/ops/path_attn/parallel.py` (`ParallelPATHAttentionFunction.forward`), FLA casts inter-chunk Householder factors to FP16 (`w_fp16 = w.to(torch.float16)`, `w2_fp16 = w2.to(torch.float16)`, unit roundoff $\epsilon_{\mathrm{fp16}} = 2^{-10} \approx 9.77 \times 10^{-4}$) and evaluates Triton Tensor Core matmuls in `q.dtype` (`float16` or `bfloat16`, where $\epsilon_{\mathrm{bf16}} = 2^{-7} = 7.81 \times 10^{-3}$). Comparing official FLA `parallel_path_attn` against our exact FP64 `path_attention_exact` reference on fixed random inputs at `T in {16, 32, 48, 64}`:
  - **`float16` kernel (always executed on CUDA):** forward max abs diff `<= 5.0e-3`, forward relative L2 error `<= 5.0e-3`, backward grad max abs diff `<= 1.5e-2`.
  - **`bfloat16` kernel (executed when `torch.cuda.is_bf16_supported()`, e.g., L4/A100):** forward max abs diff `<= 2.0e-2`, forward relative L2 error `<= 1.5e-2`, backward grad max abs diff `<= 5.0e-2`.
  - **Full Block Weight-Copy Parity (`T = 48`, matched autocast dtype):** `<= 1.0e-2` (`float16`) or `<= 2.5e-2` (`bfloat16`), relative L2 error `<= 1.5e-2`.
- **Hard Abort Rule:** If parity fails or shows a systematic mathematical discrepancy (sign, transpose, scaling, or normalization difference), **STOP immediately**, diagnose the exact mathematical difference, and do **not** run confirmatory training.

---

## 3. Locked Confirmatory Protocol (`m = 1`, Matching `v0.8.3` Exactly)

- **Task:** 2-layer Dyck-3 stack-top tracking (`ID_D3_L16 -> OOD_D4_L32, OOD_D6_L48`), identical generator, curriculum (`max_d = 2` for first 30% of steps, `max_d = 3` thereafter), `steps = 450`, `batch_size = 64`, `eval_n = 500` items/length, `val_rng = 999901`, `eval_rng = 888801`, `AdamW` with zero weight decay on norms/biases/RoPE buffers.
- **Models (2 layers, `d_model = 48`, `n_heads = 3`, `head_dim = 16`, strict parameter parity `params(FLA-PaTH) >= params(Exp-Spin(4))`):**

| Model Key | Role | Configuration | `d_ff` | Exact Params | Delta vs. `spin4_exp` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `spin4_exp` | Confirmatory Primary | 2L `Exp-Spin(4)` (`bivector_rank=12, zero_carrier=True, map_type="exp"`) | `96` | `41,232` | `0` (`0.00%`) |
| `fla_path_noconv` | Confirmatory Primary (`m = 1`) | 2L official `fla.layers.path_attn.PaTHAttention` (`use_low_rank_w=False, use_w_shortconv=False, use_forget_gate=False, use_qk_norm=False`) | `87` | `41,364` | `+132` (`+0.32%`) |
| `fla_path_conv` | **Secondary Descriptive Arm** (excluded from `m = 1`) | 2L official `fla.layers.path_attn.PaTHAttention` (`use_low_rank_w=False, use_w_shortconv=True, conv_size=3, conv_bias=False, use_forget_gate=False, use_qk_norm=False`) | `86` | `41,458` | `+226` (`+0.55%`) |

- **Validation LR Selection:** Disjoint held-out ID validation split (`seed = 9999`, `ID_D3_L16` ONLY, full `450` steps), grid `LR_GRID = {1e-3, 2e-3, 4e-3, 8e-3, 1.2e-2, 1.6e-2}` swept per model.
- **Confirmatory Seeds:** `n = 20` seeds `101..120` (identical seed list to `v0.8.3`).
- **Primary Endpoint (`m = 1`):** Per-seed OOD pop-restore mean `0.5 * (OOD_D4_L32 + OOD_D6_L48)` for `spin4_exp` vs. `fla_path_noconv`.
- **Statistics:** Clipped `[0, 100]` 95% Student-$t$ CIs (`df = 19`) + 10,000-resample bootstrap 95% CIs; two-sided paired Student-$t$ test (`df = 19`), paired difference 95% CI, AND exact two-sided $2^{20} = 1{,}048{,}576$ sign-flip permutation test.

---

## 4. Locked Step A Decision Table

| Outcome | Exact Statistical Criterion (`spin4_exp` vs. `fla_path_noconv`, `m = 1`) | Mandatory Action |
| :--- | :--- | :--- |
| **`CONFIRM`** | `mean(spin4_exp) > mean(fla_path_noconv)`, paired Student-$t$ `p < 0.05`, exact $2^{20}$ sign-flip permutation `p < 0.05`, AND 95% CI of paired difference excludes `0` (`diff_ci95_low > 0`) | Row 2 confirmed with official FLA Triton kernel; clear to proceed to Step B (`v0.9.0` Phase A) using validated FLA-PaTH. |
| **`ATTENUATED`** | `mean(spin4_exp) > mean(fla_path_noconv)` but paired `p >= 0.05` (either $t$ or exact permutation) OR paired diff 95% CI includes `0` | Report transparently as the corrected official-kernel result; downgrade Row 2 claim accordingly. |
| **`REVERSED`** | `mean(fla_path_noconv) >= mean(spin4_exp)` | **Retract the Row 2 claim** in `README.md`, landing page, and paper immediately. |

---

## 5. Compute & Cost Estimate (Before Any GPU Time — Zero Paid Spend Without Approval)

- **Workload:**
  - Pre-training parity check (`T in {16, 32, 48, 64}`, forward + backward): `< 15 seconds`.
  - LR sweep: `3` models $\times$ `6` LRs $\times$ `450` steps at `~41k` params (`B=64, L=16`): `~3–5 minutes` on NVIDIA L4.
  - Confirmatory 20 seeds: `3` models $\times$ `20` seeds $\times$ `450` steps + `eval_n=500` (`L=16, 32, 48`): `~12–18 minutes` on NVIDIA L4 (`v0.8.3` took `40.3 min` total including much heavier `S0-2a` `d=384` and `S0-2b` `2,000`-step runs; `D20` alone was `~11 min` on L4).
  - **Total Estimated GPU Time:** **`~15–25 minutes` (`~0.25–0.42` L4 GPU-hours)**.

| Option | Where It Runs | Est. Wall Time | Direct Cost | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Option 1 (Recommended — Free First)** | **Google Colab Free / Existing Colab L4** (pip install pinned `flash-linear-attention` + Triton) | `~15–25 min` | **USD 0** | Single short session; zero paid spend. |
| **Option 2 (Paid Cloud — Requires Explicit Approval)** | On-demand `1x L4` (`~USD 0.80/hr`) | `~20 min` | `~USD 0.25–0.35` | Do NOT spend without Ahmed's explicit OK. |

**Status:** Awaiting Ahmed's approval to run Step A on Option 1 (Free Colab L4, USD 0).
