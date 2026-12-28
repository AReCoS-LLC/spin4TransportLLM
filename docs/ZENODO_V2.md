# Zenodo v2 Metadata Drafts (Prepare Only — DO NOT UPLOAD UNTIL OWNER APPROVAL)

Publish **Record 25667836 v2 FIRST** to obtain/confirm its concept DOI, then replace `{{SPIN4_CONCEPT_DOI}}` in `paper/notice/Record3_Superseded_Notice.tex` (rebuild PDF) and in Record 25616980 v2 below before uploading Record 25616980 v2.

---

## Record 25667836 v2

- **Target Zenodo Record:** `https://zenodo.org/records/25667836` (New version `v2` superseding `v1` published Dec 26, 2026)
- **File to Upload (ONE file ONLY):** `paper/Spin4ControlLLM_ArXiv_2026.pdf` *(same file as v1; do **NOT** upload `paper/Spin4TransportLLM_Preprint_2026.pdf`)*
- **Version:** `v0.8.3`
- **Changelog:** `v2 supersedes v1: v1 contains claims withdrawn here (control-layer necessity, A5 superiority over weak baselines).`
- **Status:** Draft prepared locally for Ahmed's review — **not uploaded**

### Title

`Surjective Spin(4) Frame-Transport Attention for Formal State Tracking: Preregistered Baseline Comparisons and a Falsified Control Layer`

### Description

**v2 supersedes v1:** v1 contains claims withdrawn here (control-layer necessity, $A_5$ superiority over weak baselines).

This paper studies causal attention whose positional transport is a learned, non-commutative rotation in $\mathrm{Spin}(4) \to \mathrm{SO}(4)$ and evaluates whether continuous-time closed-loop control (`LQR-OBLTR` / `PID`) improves sequence extrapolation over simpler exponential damping or static transport under pre-registered testing on NVIDIA L4 GPU hardware (`v0.8.1` at commit `317459aa7c` and `v0.8.3` at commit `a7cf58b079`, both `git_dirty=False`).

1. **Row 3 (`v0.8.1`, 5 seeds, $m=53$ global Holm) $\to$ Row 2 (`v0.8.3`, 20 seeds, $m=1$) on 2-Layer Dyck-3 Stack Tracking (~41k parameters):**
   - In the initial 5-seed multi-task fair-baseline comparison (`v0.8.1`, per-model validation-tuned LR, strict parameter parity, FLOP-matched compute, clipped $[0,100]$ 95% Student-$t$ CIs, global 53-test Holm correction), the preregistered outcome was **Row 3 (no established advantage over `PaTH`)**: `Exp-Spin(4)` ($94.7\%$ $[89.1, 100.0]$) beat `PaTH (no conv)` ($86.8\%$ $[84.9, 88.7]$, $4/5$ seeds, $p_{\mathrm{raw}}=0.039$) before multiplicity adjustment but failed global Holm ($p_{\mathrm{Holm},53}=0.704$), with non-significant higher means than `PaTH` conv ($81.9\%$, $p_{\mathrm{Holm},53}=0.090$), `YaRN-RoPE` ($81.3\%$, $0.077$), and `ALiBi` ($78.7\%$, $0.055$), and secondary wins over `DeltaProduct` ($n_h=2$: $68.8\%$, $p_{\mathrm{Holm},53}=0.012$; $n_h=3$: $68.5\%$, $0.0015$), faithful paper `Gated DeltaNet` ($69.7\%$, $0.014$), `Neg-Eig DeltaNet` ($65.7\%$, $0.012$), and `RoPE` ($74.0\%$, $0.013$).
   - In the pre-registered single-comparison 20-seed follow-up tiebreaker (`v0.8.3`, $m=1$, disjoint seeds `101..120`, 500 items/length, wider LR grid $\{10^{-3}\dots 1.6\times 10^{-2}\}$), both models selected interior $\mathrm{LR}=1.2\times 10^{-2}$ and fit $\ge 99.99\%$ ID (`Exp-Spin(4)` $100.00\%$ vs. `PaTH (no conv)` $99.99\%$). `Exp-Spin(4)` ($41{,}232$ params) beat `PaTH (no conv)` ($41{,}656$ params) on **19/20 seeds** (sole loss on seed 105: $83.5\%$ vs. $87.3\%$), achieving **$96.68\%$ $[94.78, 98.58]$** (OOD $D6$: $94.52\%$ $[91.74, 97.30]$) vs. **$85.11\%$ $[84.01, 86.21]$** (OOD $D6$: $77.76\%$ $[76.33, 79.20]$; $+11.57$ pp OOD, $+16.76$ pp on $D6$, paired $t=9.5918$, $p_t=1.03\times 10^{-8}$, exact $2^{20}$ sign-flip permutation $p=5.7\times 10^{-6}$, rounded $6\times 10^{-6}$ in JSON). This confirms **Row 2 on 2-layer Dyck-3 stack tracking at ~41k parameters**.

2. **Inner 4-State Riccati Control Layer Falsified:**
   - On MQAR ($F12 \to F32, F64, F128$), a matched-parameter non-control 1-pole exponential moving average (`spin4_exp_decay_zc`, exact $+64$ parameters, $16\times$ fewer scan FLOPs) achieved **$100.0\%$ $[99.9, 100.0]$** across all 5 seeds—matching 1-scale LQR-OBLTR ($99.9\%$) and PID ($99.9\%$) and outperforming multi-scale LQR-OBLTR ($86.7\%$ at its validation-selected LR).
   - On noisy-filler Dyck-3, static `Exp-Spin(4)` ($73.9\%$) beat all 8 fixed-Riccati LQR-OBLTR designs ($63.9\%\text{--}71.0\%$, Spearman $\rho=-0.381$, $p=0.360$) and 1-pole EMA ($58.5\%$). The inner $4\times 4$ LQR-OBLTR attention scan is rejected and retired from further investment.

3. **Withdrawn Comparisons, Structural Limitations & Scope:**
   - **Part 2 $A_5$/$S_5$ baseline comparisons are withdrawn** because reflection/Householder baselines failed to fit in-distribution ($\approx 18\text{--}21\%$ at $L=12$) under the Part 2 setup. Follow-up `v0.8.3` sanity checks find no evidence of an implementation bug (`Neg-Eig DeltaNet` re-fits $S_5$ at $100\%$ ID though with lower OOD than `v0.8.0`, $82.3\%$ $[74.9, 89.6]$ vs. $93.8\%$; 1-layer 3-seed descriptive factorial is consistent with short convolution plus 500 steps slowing convergence; `DeltaProduct` $n_h=2, d=384$, 1 seed, `bs=128` learns $A_5$ at $96.0\%$ all-step / $81.5\%$ final ID within 2,000 steps vs. App. C.1, `arXiv:2502.10297v2`: 2M examples, `bs=1024`, 100 epochs $\approx 195.3\text{k}$ steps). Two Part 3 deviations (`S0-2a` `bs=128` vs. `256`; exploratory fixed-LR `S0-2b`) are disclosed.
   - **Odd-permutation boundary:** Pure $\mathrm{SO}(4)$ ($\det=+1$) fails on odd-permutation $S_5$ swaps ($21.5\%\text{--}22.8\%$ OOD).
   - **Reimplemented baselines:** Because `flash-linear-attention` kernels were not installed (`fla_status.installed=False`), all `PaTH`, `DeltaNet`, `Gated DeltaNet`, and `DeltaProduct` baselines use our own PyTorch reimplementations rather than official FLA kernels.
   - **Small-scale scope:** The confirmed Dyck-3 result applies specifically to 2-layer formal stack tracking at ~41k parameters and does not imply general language-modeling superiority. The 124M WikiText-2 run ($300\text{--}400$ steps, PPL $>500$) is an undertrained systems smoke test, and the frozen-`Qwen2.5` runs are exploratory.

- **Patent Pending:** U.S. Provisional Application No. 64/235,057 (Filed December 26, 2026, Ahmed Hussein).
- **Code, raw JSON benchmarks, preregistration, and unit tests:** https://github.com/AReCoS-LLC/spin4TransportLLM (AGPL-3.0-only or commercial license).

---

## Record 25616980 v2

- **Target Zenodo Record:** `https://zenodo.org/records/25616980` (Predecessor record, v1 published Dec 24, 2026; upload AFTER Record 25667836 v2 is published and `{{SPIN4_CONCEPT_DOI}}` is filled in)
- **File to Upload (ONE file ONLY):** `paper/notice/Record3_Superseded_Notice.pdf`
- **Version:** `v2-superseded`
- **Status:** Draft prepared locally for Ahmed's review — **not uploaded**

### Title

`Orthogonal Subspace Wrappers and Non-Commutative Spin(4) Frame-Transport Attention (Superseded — see Spin(4) Formal State Tracking, v0.8.3)`

### Description

SUPERSEDED: The Spin(4) frame-transport results in this record are superseded by the preregistered evaluation in *Surjective Spin(4) Frame-Transport Attention for Formal State Tracking* (DOI: `{{SPIN4_CONCEPT_DOI}}`). Specifically, the v1 "lower-hallucination language models" title claim is withdrawn because synthetic distractor testing showed no reduction (`Spin(4)` 54.5% OOD distractor error vs. Abelian `SO(2)` 48.1% and RoPE 56.1%), early Path A reorganizer baseline comparisons are withdrawn and GPT-2 subspace filter claims remain unvalidated/unpreregistered, and early Path B OOD and curvature step-count numbers are superseded while the control-theoretic attention framing is not supported after a matched-parameter 1-pole EMA matched or beat the LQR-OBLTR control layer on MQAR and static transport beat all tested controllers on noisy-filler Dyck-3. Core double-precision mathematical identities verified by the repository unit tests (step-0 RoPE warm-start inclusion and the exact `SU(2)` reverse-cumsum adjoint backward pass) remain valid.

The original v1 description and file remain available as version 1.

Code and current results: https://github.com/AReCoS-LLC/spin4TransportLLM
