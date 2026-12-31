# Compute & Cost Estimate: `v0.9.0` Phase A (Real Python Code, ~30M Hybrid `Exp-Spin(4)` + RoPE)

- **Status:** Proposal awaiting owner approval — **ZERO GPU runs executed, \$0 spent.**
- **Preregistration:** `docs/PREREGISTRATION.md` Part 4 (§7, locked on `feat/v090-code-structure-hybrid-heads`).

---

## 1. Workload Sizing (Exact Numbers)

- **Models (3 confirmatory + 1 optional exploratory):**
  - `rope_only`: `29,937,024` params (`6L, d=384, H=6, d_ff=1536`)
  - `hybrid_exp_spin4`: `29,936,952` params (`n_spin4_heads=2`, `d_ff=1524`, `Spin4RecomputeTransportFunction` / `pytorch_cuda_recompute_exp`; note current fused Triton SRAM kernels in `triton_kernel.py` are `map_type="cayley"` only)
  - `path_noconv`: `29,940,504` params (`d_ff=1342`, exact compact-WY block Householder kernel, `C=64`)
  - *(Optional exploratory)* `hybrid_exp_spin4_ema`: `29,937,048` params (`dynamics_mode="exp_decay"`)
- **Per-Model Validation LR Sweep (6 LRs × 15M tokens = 90M tokens/model):**
  - 3 confirmatory models × 90M tokens = **270M tokens** (+90M if exploratory EMA included).
- **Confirmatory Training (`n = 8` seeds × 100M tokens = 800M tokens/model):**
  - 3 confirmatory models × 800M tokens = **2.40B tokens** (+800M if exploratory EMA included).
- **Held-Out Evaluation (`N=2,000` PPL chunks + `N=500` code files at `T=512, 1024, 2048`):**
  - Forward-only (~15M tokens total across all 24 checkpoints) $\approx 0.2\text{--}0.4$ GPU-hours total.
- **Total Confirmatory Training Tokens:** **2.67B tokens** (3.56B if optional exploratory EMA is included).

---

## 2. Throughput, GPU-Hours & Cost Options (Free Resources First)

Estimated sustained BF16/FP16 AMP training throughput at `~30M` params (`B=16 × 4 grad_accum = 64, T=512`):
- **NVIDIA L4 (24 GB VRAM, Colab Free/Pro or GCP):**
  - `rope_only`: ~`85k tok/s` $\implies$ `100M` tok $\approx 0.33\text{ h}$/seed; 8 seeds + LR sweep $\approx 3.0\text{ h}$.
  - `hybrid_exp_spin4` (`map_type="exp"` PyTorch CUDA recompute at 2/6 heads, ~`1.3–1.6×` RoPE): ~`55k–65k tok/s` $\implies$ `100M` tok $\approx 0.43\text{--}0.51\text{ h}$/seed; 8 seeds + LR sweep $\approx 3.8\text{--}4.5\text{ h}$.
  - `path_noconv` (official FLA `PaTHAttention` if Step A validates it, ~`1.25×` RoPE; or compact-WY `C=64` PyTorch FP32, ~`1.8–2.2×` RoPE): ~`40k–68k tok/s` $\implies$ `100M` tok $\approx 0.41\text{--}0.70\text{ h}$/seed; 8 seeds + LR sweep $\approx 3.7\text{--}6.2\text{ h}$.
  - **Total Confirmatory (3 models, 8 seeds + LR sweep + eval):** **`~11.0–14.2` L4 GPU-hours** (+`4.2 h` if optional exploratory EMA included).
- **NVIDIA A100 40GB / 80GB (2.5–3× faster than L4):**
  - **Total Confirmatory (3 models, 8 seeds + LR sweep + eval):** **`~3.8–5.0` A100 GPU-hours** (+`1.2 h` if optional EMA).

| Execution Option | Hardware & Where It Runs | Est. Wall Time (3 Models, 8 Seeds) | Estimated Direct Cost | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Option 1 (Recommended — Free First)** | **Google Colab Free / Existing Colab L4** (checkpointed per seed to Google Drive; split into 3–4 sessions of ~3 h each) | `~10.5–13.0` L4 GPU-hrs | **\$0** (free tier / existing quota) | Zero paid spend; resumable per-seed JSON/checkpoint design prevents session loss. |
| **Option 2 (Free Academic / Kaggle Backup)** | **Kaggle Free T4×2 (30 hrs/wk free)** or **Lightning.ai Free GPU credits** | `~22–28` T4 GPU-hrs (DDP across 2×T4 $\approx 13\text{ h}$ wall) | **\$0** | Free weekly quota; slower than L4 because T4 lacks native BF16 tensor cores. |
| **Option 3 (Paid Cloud — Requires Explicit Owner Approval)** | **On-demand 1× L4** (~`\$0.70–\$0.85/hr`) or **1× A100-40GB** (~`\$1.30–\$1.90/hr` on Modal / Lambda / RunPod) | `~12 h` (L4) or `~4.5 h` (A100) | **`\$6–\$10`** (A100/L4) | Single uninterrupted run; **do NOT spend without Ahmed's explicit approval.** |

---

## 3. Recommended Staged Execution Plan (On Owner Approval)

1. **Step A (Free L4, ~1.2 hrs, \$0):** Run the 3-model LR sweep (`90M` tokens/model) first and verify all 3 selected LRs are strictly interior (and measure exact live L4 `tok/s` for all 3 models).
2. **Step B (Free L4, ~9–11 hrs across 3 resumable sessions, \$0):** Run the `n = 8` confirmatory seeds (`101..108`) with per-seed checkpointing and automatic JSON archiving (`git_commit`, `git_dirty=False`, hardware, seeds, configs).
3. **Step C (Evaluate Locked Decision Table):** Compute one-sided no-harm test (`1.01×` PPL), `m = 2` Holm paired $t$ & exact $2^8$ permutation tests at `4×` (`T = 2048, d >= 3`), and apply `GO-A` / `PARTIAL` / `STOP` honestly before any README/paper update or Phase B proposal.
