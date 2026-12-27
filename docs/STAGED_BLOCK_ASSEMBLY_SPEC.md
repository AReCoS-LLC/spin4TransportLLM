# Staged Orthogonal Continual Learning & Block-Assembled $\mathrm{Pin}(4)$ Dynamics

**Status:** Design Specification & Pre-Registered Evaluation Protocol (`v0.9.0` Candidate — Pending GATE 1 Completion)  
**Author:** Ahmed Hussein (AReCoS LLC)  
**Scope:** Formulates an alternative to one-shot monolithic LLM pretraining — partitioning a large corpus into orthogonal domain/subdomain portions, training Lyapunov-certified diagonal blocks independently, assembling cross-domain interactions via passive off-diagonal coupling blocks, and enabling continual belief revision via a fast mirror error-tracking subsystem.

---

## 1. Core Thesis ("Small Portions $\to$ Large System")

Standard LLM pretraining ingests a massive multi-domain corpus ($10^9$–$10^{13}$ tokens) inside a single monolithic parameter matrix in one pass. That paradigm creates three structural bottlenecks:
1. **Compute barrier:** Requires massive synchronous clusters to train everything simultaneously.
2. **Catastrophic forgetting:** Adding a new domain or subdomain overwrites previously learned representations unless the entire historical corpus is replayed.
3. **Inability to revise wrong beliefs:** Frozen post-training weights cannot selectively correct erroneous facts without full retraining or brittle prompt injection.

**Staged Orthogonal Block Assembly** replaces monolithic training with four mathematically decoupled stages over the **same total token budget** (e.g., $100\text{M}$ tokens in pilot; $1\text{B}$ tokens at scale), then compares the assembled system head-to-head against monolithic training and modular baselines at **equal total data and equal total GPU-hours**.

---

## 2. Governing Mathematical Equations

### 2.1 Mirror-Extended $\mathrm{Pin}(4) \to \mathrm{O}(4)$ Transport (Closing the 1-Layer $S_5$ Gap)

Pure $\mathrm{Spin}(4) \cong \mathrm{SU}(2)_L \times \mathrm{SU}(2)_R \to \mathrm{SO}(4)$ enforces $\det(R_t) = +1$ everywhere. As proven and confirmed empirically in Phase 2 (`a5_1layer_gens` vs. `s5_1layer_swaps`), $\mathrm{SO}(4)$ solves 1-layer $A_5$ (`79.8%` vs. PaTH `19.9%` / Neg-Eig DeltaNet `21.1%`) and Mod-5 (`38.6%` vs. `21.1%`), **but** is algebraically obstructed on 1-layer $S_5$ odd transpositions (`23.8%` vs. `93.8%`) because every transposition has $\det = -1$.

Adding the **mirror sheet** via quaternion conjugation $\bar{v} = (v_0, -v_1, -v_2, -v_3)$ ($\det = -1$) lifts $\mathrm{Spin}(4)$ to the full orthogonal group $\mathrm{Pin}(4) = \mathrm{Spin}(4) \rtimes \mathbb{Z}_2 \to \mathrm{O}(4)$:

$$T_{(q_L, q_R, +1)}(v) = q_L v \bar{q}_R \in \mathrm{SO}(4), \qquad T_{(q_L, q_R, -1)}(v) = q_L \bar{v} \bar{q}_R \in \mathrm{O}(4)^-.$$

**Exact Associative Semidirect Composition ($O(\log T)$ Parallel Prefix Scan):**  
Using the exact quaternion identity $\overline{q_L v \bar{q}_R} = q_R \bar{v} \bar{q}_L$:

$$(q_{L,2}, q_{R,2}, r_2) \circ (q_{L,1}, q_{R,1}, r_1) = \begin{cases} (q_{L,2} q_{L,1},\; q_{R,2} q_{R,1},\; r_1), & r_2 = +1, \\ (q_{L,2} q_{R,1},\; q_{R,2} q_{L,1},\; -r_1), & r_2 = -1. \end{cases}$$

**Smooth Differentiable Cartan–$\mathrm{Pin}(4)$ Training Parameterization (Zero Straight-Through Patches):**  
Because $\mathrm{O}(4)$ has two disconnected components ($\det = \pm 1$), smooth gradient flow across reflections uses a single unit-axis Householder factor composed with the surjective $\mathrm{Exp\text{-}Spin}(4)$ rotation in $\mathbb{R}^{4 \times 4}$:

$$M_t = R(q_{L,t}, q_{R,t})\,\bigl(I_4 - \beta_t \hat{w}_t \hat{w}_t^\top\bigr), \qquad \|\hat{w}_t\|_2 = 1,\quad \beta_t = 2\sigma(u_\beta^\top h_t + b_\beta) \in (0, 2).$$

- At $\beta_t \to 0$: exact proper rotation $M_t \in \mathrm{SO}(4)$ ($\det = +1$).
- At $\beta_t \to 2$: exact improper orthogonal reflection $M_t \in \mathrm{O}(4)^-$ ($\det = -1$, $M_t^\top M_t = I_4$).
- Exact associative prefix product $U_t = M_t M_{t-1} \cdots M_1$ runs in $O(\log T)$ parallel depth (`64` MACs per $4\times 4$ block) with smooth gradients everywhere.

---

### 2.2 SVD / Low-Rank Latent-Coordinate LTI Dynamics (Exact $6\times\text{–}24\times$ Scan Reduction)

In `v0.7.0`, the $4\times 4$ continuous-time LQR–OBLTR scan runs independently on all $N_{\text{gen}} = 6 H N_b$ expanded Lie-algebra channels (`96–384` channels/layer), causing a $3.49\times$ eager PyTorch slowdown. Because the ZOH LTI operator $\mathcal{L}[\cdot]$ is linear and commutes with linear projections, running the $4\times 4$ LQR–OBLTR scan directly inside the **$r$-dimensional orthogonal SVD / low-rank latent coordinates** $z_t = W_{\text{down}} h_t \in \mathbb{R}^r$ ($r \ll N_{\text{gen}}$):

$$\dot{\xi}(t) = A_{\text{cl}} \xi(t) + B_{\text{cl}} z(t), \qquad \xi_t = A_d \xi_{t-1} + B_d z_t, \qquad \Delta u_t = \delta_{\max} \tanh\!\bigl(W_{\text{up}}(\theta_t - \theta_{t-1})\bigr)$$

reduces LTI scan compute and recurrent state memory by $N_{\text{gen}} / r \approx 6\times\text{–}24\times$ from pure linear algebra prior to Triton kernel fusion.

---

### 2.3 Four-Stage Orthogonal Divide-and-Conquer Assembly

#### Stage 1 — Orthogonal Corpus & Subspace Partitioning
Given a corpus $\mathcal{D}$ of total size $N_{\text{tok}}$ and frozen base prefix representations $H_{0:P}(x) \in \mathbb{R}^{P \times d}$:
1. Extract domain clusters $\{D_1, \dots, D_K\}$ and compute top-$r$ thin-SVD bases $U_i \in \mathbb{R}^{d \times r}$ ($U_i^\top U_i = I_r$).
2. Remove the shared neutral/syntax subspace $U_0$ via re-orthogonalized Gram–Schmidt:
   $$\tilde{U}_i = \operatorname{orth}\!\bigl((I - U_0 U_0^\top) U_i\bigr), \qquad \tilde{U}_i^\top U_0 = 0.$$
3. Measure cross-domain overlap $\mu_{ij} = \|\tilde{U}_i^\top \tilde{U}_j\|_F / r$ to identify orthogonal pairs vs. co-occurring bridge pairs $\mathcal{E} \subset \{1,\dots,K\}^2$.

#### Stage 2 — Independent Diagonal Domain Learners ($A_{ii}, B_{ii}$)
Each domain $i \in \{1,\dots,K\}$ is trained independently on its own data portion $D_i$ ($\approx N_{\text{tok}} / K$ tokens) with a strictly Hurwitz continuous-time state-space module certified by its exact Lyapunov / CARE matrix $P_i = P_i^\top \succ 0$:

$$\dot{x}_i = A_{ii} x_i + B_{ii} u_i, \qquad A_{ii}^\top P_i + P_i A_{ii} = -Q_i \prec 0.$$

Once trained and certified, $(A_{ii}, B_{ii}, P_i)$ is **locked** during Stage 2–4 training of other domains $\implies$ **exact 0.0% catastrophic forgetting** on single-domain queries.

#### Stage 3 — Recursive Subdomain Branching ($A_{i,s}$)
Within domain $i$, decompose residual prefix energy orthogonal to $\tilde{U}_i$ into subdomains $s \in \{1,\dots,S_i\}$ with bases $U_{i,s} \perp (\operatorname{span}(U_0) \oplus \operatorname{span}(\tilde{U}_i))$. Each subdomain leaf inherits the parent domain's locked dynamics plus an orthogonal residual controller whose output vanishes identically outside $U_{i,s}$.

#### Stage 4 — Passive / Skew-Symmetric Off-Diagonal Cross-Domain Assembly ($A_{ij}$, $i \ne j$)
Assemble the $K$-domain interconnected block-matrix system:

$$\dot{x}_i = A_{ii} x_i + \sum_{j \in \mathcal{N}(i)} g_i g_j\, A_{ij} x_j + B_{ii} u_i, \qquad i = 1, \dots, K,$$

where $g_i \in [0, 1]$ is the causal subspace-energy domain gate, and off-diagonal blocks are parameterized unconditionally via unconstrained matrices $G_{ij} \in \mathbb{R}^{n_i \times n_j}$ to enforce **energy-preserving skew-symmetric interconnection**:

$$A_{ij} = P_i^{-1} G_{ij}, \qquad A_{ji} = -P_j^{-1} G_{ij}^\top \quad \Longrightarrow \quad P_i A_{ij} + A_{ji}^\top P_j = 0.$$

**Theorem (Unconditional Global Stability & Zero Single-Domain Regression):**  
Let $V(x) = \sum_{i=1}^K x_i^\top P_i x_i > 0$. Along any unforced trajectory ($u = 0$) for any active gate vector $g \in [0, 1]^K$ and any off-diagonal parameters $G_{ij}$:

$$\dot{V}(x) = \sum_{i=1}^K x_i^\top \bigl(A_{ii}^\top P_i + P_i A_{ii}\bigr) x_i + 2 \sum_{i < j} g_i g_j\, x_i^\top \underbrace{\bigl(P_i A_{ij} + A_{ji}^\top P_j\bigr)}_{=\,0} x_j = -\sum_{i=1}^K x_i^\top Q_i x_i < 0.$$

- **Global asymptotic stability** holds unconditionally for arbitrary coupling strengths $G_{ij}$.
- **Zero single-domain interference:** When only domain $i$ is active ($g_j = 0$ for $j \ne i$), all off-diagonal terms vanish identically, preserving single-domain behavior exactly.
- **Scaling to large $K$:** Rather than dense $O(K^2)$ pairs, off-diagonal blocks are populated sparsely only for co-occurring domain pairs $(i, j) \in \mathcal{E}$ or routed through a shared low-dimensional hub state $x_0$ with skew-symmetric hub couplings $(A_{i0}, A_{0i})$, giving **$O(K)$ scaling**.

Only the sparse off-diagonal blocks $G_{ij}$ are trained in Stage 4 on small, targeted **cross-domain bridging jobs** (e.g., *Python + Thermodynamics*, *Math + Biomedicine*).

---

### 2.4 Fast Mirror Error-Tracking Subsystem & Kalman Covariance Belief Revision

To allow the assembled system to **evolve and correct wrong beliefs over time** without erasing verified knowledge:

1. **Fast Mirror / Innovation Observer ($\dot{x}_{m,i}$):**
   $$\dot{x}_{m,i} = A_{m,i} x_{m,i} + B_{m,i} u_i + L_{m,i} e_t, \qquad e_t = y_t - \hat{y}_t.$$
   Transient one-shot noise produces zero-mean innovation $e_t$ and is rejected by the low-pass observer.

2. **Kalman / RLS Covariance-Protected Consolidation ($\Sigma_i \succ 0$):**
   Each domain module maintains a low-rank error covariance matrix $\Sigma_i$ over its active subspace coordinates $\phi_t$:
   $$K_t = \Sigma_{i,t-1} \phi_t \bigl(\phi_t^\top \Sigma_{i,t-1} \phi_t + R_{\text{obs}}\bigr)^{-1}, \qquad \Sigma_{i,t} = (I - K_t \phi_t^\top) \Sigma_{i,t-1}.$$
   - **Verified knowledge** ($\Sigma_i$ small) $\implies K_t \to 0$ (protected against noise/forgetting).
   - **New / uncertain knowledge** ($\Sigma_i$ large) $\implies K_t$ large (fast acquisition).

3. **Targeted Contradiction Detection & Lyapunov-Certified Core Revision:**
   When repeated verified evidence contradicts an existing belief, the Normalized Innovation Squared (NIS) statistic
   $$\nu_t = e_t^\top S_t^{-1} e_t > \tau_{\chi^2}$$
   triggers **targeted covariance inflation** $\Sigma_i \leftarrow \Sigma_i + \gamma_{\text{rev}} v_e v_e^\top$ strictly along the contradicted subspace direction $v_e$. Core dynamics $A_{ii}$ consolidate via a **Lyapunov-certified perturbation**:
   $$\Delta A_{ii} = P_i^{-1}(S_i - \Delta M_i), \qquad S_i^\top = -S_i,\quad \Delta M_i \succeq 0,$$
   ensuring $(A_{ii} + \Delta A_{ii})^\top P_i + P_i(A_{ii} + \Delta A_{ii}) = -Q_i - 2\Delta M_i \preceq -Q_i \prec 0$ — old eigenvalues update smoothly without ever crossing the stability boundary or erasing orthogonal verified knowledge.

---

## 3. Honest Prior-Art Positioning

| Prior Work | What It Does | What This Architecture Adds | Where We Could Still Lose |
|---|---|---|---|
| **Branch-Train-Merge (BTM, Li et al. 2022) & Branch-Train-MiX (BTX, Sukhbaatar et al., Meta FAIR 2024)** | Splits corpus into domains, trains independent domain LMs in parallel, merges into MoE + joint fine-tuning. | Enforces orthogonal subspaces + Lyapunov-certified passive off-diagonal blocks ($P_i A_{ij} = -A_{ji}^\top P_j$) so single-domain accuracy has 0% drift without expensive joint retraining, plus surgical belief revision. | BTX has proven 7B+ LLM scaling; joint fine-tuning may still achieve higher cross-domain fluency than sparse off-diagonal coupling. |
| **LoRA-Hub / AdapterSoup / Arrow Routing (2023–2025)** | Trains independent domain LoRAs and composes them by linear weighting or routing. | Dynamical state-space interconnection with stability guarantees + NIS-triggered Kalman belief revision (vs. static additive weight averaging). | LoRA adapters are simpler, mature in vLLM/PEFT, and have negligible routing overhead. |
| **EWC / Online Continual Learning & Titans / Test-Time Training (2024–2025)** | Protects important weights via Fisher information or updates fast weights online. | Combines orthogonal hierarchical domain/subdomain trees with exact Lyapunov stability certificates and passive cross-domain coupling. | Fast-weight / TTT architectures avoid discrete domain partitioning altogether. |

---

## 4. Pre-Registered Staged Lifecycle Benchmark Protocol

Rather than competing solely on monolithic one-shot perplexity, we evaluate the **full continual-learning lifecycle** on **identical total data and identical total GPU-hours** (`>= 5` seeds, `>= 500` eval items per domain where available, exact 95% Wilson & Student-$t$ CIs):

### 4.1 Scale Ladder (Strictly Gated — Zero Paid Spend Without Approval)
- **Pilot Scale (Free Colab L4 / Local):** `4` real public domains (`Code/Python`, `Physics/SciQ`, `Biomed/PubMedQA`, `General/WikiText-2`) × `2` subdomains each + `6` held-out cross-domain synthesis splits + `50` controlled belief-revision facts (warm-started on open 0.5B–1.5B backbone OR 50M–100M token from-scratch staged run).
- **1B-Token Scale (ONLY if Pilot Gate Passes & Compute Grant Approved):** `1B` total tokens partitioned orthogonally into `K = 4..8` domains, compared directly against monolithic 1B-token training on the exact same corpus.

### 4.2 Mandatory Baselines (Matched Total Tokens, Parameters & GPU-Hours)
1. **Monolithic Joint Training:** Standard single-pass training on all domains shuffled together (`RoPE`, `PaTH`, `Gated DeltaNet`).
2. **Branch-Train-Merge / BTX:** Independent domain training followed by MoE/weight assembly.
3. **Sequential LoRA & Routed Multi-LoRA (with/without EWC/Replay).**
4. **Frozen Base + RAG** (mandatory baseline for belief revision and cross-domain QA!).
5. **Staged Orthogonal Block-Assembled `Pin(4)` + Mirror Consolidation (Ours).**

### 4.3 Five Mandatory Evaluation Metrics (All Reported With 95% CIs)
1. **Single-Domain Accuracy & PPL** across all $K$ domains and subdomains.
2. **Backward Transfer / Forgetting:** Exact accuracy change & max logit drift on Domain 1 after Domains $2..K$ and cross-domain bridges are added.
3. **Cross-Domain Synthesis Accuracy:** Held-out multi-domain prompts requiring simultaneous knowledge from Domain $i$ AND Domain $j$ (the primary test of off-diagonal blocks $A_{ij}$!).
4. **Surgical Belief Revision:** (a) Accuracy on newly corrected facts, (b) zero-drift retention on unrelated verified facts, and (c) immunity to 1-shot noisy/false statements.
5. **Total Cumulative GPU-Hours:** Initial build + adding 1 new domain + bridging 2 domains + correcting 50 wrong facts.

### 4.4 Pilot GO / NO-GO Gate
Advance from Pilot to 1B-token staged training **if and only if**:
1. Single-domain accuracy matches or beats Monolithic Joint Training and BTM at equal total GPU-hours with **0% backward forgetting**;
2. Off-diagonal blocks $A_{ij}$ beat **both** hard single-leaf routing **and** naive weight averaging on **cross-domain synthesis** with non-overlapping 95% CIs; AND
3. Kalman/mirror belief revision beats Sequential LoRA and matches or beats RAG on **revision accuracy + unrelated-fact retention** without stability violations.
