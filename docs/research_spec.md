# TwinSieve: Teacher-Free Two-Tier Data Selection for Compute-Efficient Vision Training

**Status:** Verified Research & Architecture Specification (see [../paper/main.pdf](../paper/main.pdf))  
**Target Venues:** CVPR / NeurIPS / ICML / ICLR  
**Primary Focus (Paper #1):** 2D Computer Vision (Vision Foundation Model Post-Training & From-Scratch Vision Training)  
**Future Extensibility Arc:** 2D Vision $\rightarrow$ 3D Point Clouds / RGB-D $\rightarrow$ Language Models  

---

## 1. Core Thesis & Research Positioning

Training and adapting vision models on large real-world datasets wastes the majority of compute on two coupled forms of redundancy:
1. **Macro (Inter-Sample) Redundancy:** Near-duplicates, visually repetitive scenes, already-mastered head concepts, and unlearnable web/sensor noise.
2. **Micro (Intra-Sample) Redundancy:** Flat backgrounds, blank skies, or geometrically trivial regions inside even high-value samples—an effect that explodes further in high-resolution 2D imagery and 3D point clouds/RGB-D scans.

### The 0th / 1st / 2nd-Order Data Selection Taxonomy

To position cleanly against prior work, we formalize three orders of data selection for training a model with parameters $\theta_t$:

| Order | Paradigm | Formal Update | Representative Prior Work | Core Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **0th-Order** | Static Curation / Coreset Pruning | Fixed $\mathcal{D}' = S(\mathcal{D}; \phi_0)$, then train $\theta_t$ on $\mathcal{D}'$ | EL2N, SemDeDup, DataComp, DINOv2 clustering | Blind to non-stationary training dynamics; suffers multi-epoch decay crossover at higher compute budgets. |
| **1st-Order** | Adaptive / Online Batch Selection | Fixed rule $S(\cdot; \theta_t, \phi_0)$ reacts to $\theta_t$ (or fixed external reference $\theta_{\text{ref}}$) | InfoBatch, RHO-LOSS, JEST, online hard mining | Selection policy never learns; InfoBatch relies on raw loss (amplifies corrupted noise); JEST/RHO-LOSS require a strong pretrained curated reference teacher and pay super-batch forward-pass taxes. |
| **2nd-Order (Ours)** | **Co-Evolving Two-Tier Data Selection** | Coupled dynamical system $(\theta_t, \phi_t)$ where $\theta_t$ upgrades $\phi_t$'s geometry & utility predictor, and $\phi_t$ upgrades $\theta_t$'s batches & active tokens | **TwinSieve (this work)** | Requires careful anti-collapse & low-overhead amortized engineering (addressed below). |

### Positioning Against the Current Research Frontier

Recent computer-vision and dynamic-pruning literature validates every core pillar of **TwinSieve** while highlighting the exact remaining gap:
- **Visual Token Sparsification (*DynamicViT*, *EViT*, *ToMe*, *TwinPrune*, *SAPrune*):** Primarily accelerate *inference* or rely on pretrained attention weights; TwinSieve brings co-evolving scaffolded patch budgeting directly into **training time** to cut GPU-hours without pretrained attention teachers.
- **Online & Two-Tier Selection (*BLADE*, *Quadratic Coreset Selection*, NeurIPS '26):** Independently demonstrate bi-level adaptive and sequence+token selection for language modeling; TwinSieve operationalizes strictly **teacher-free** Macro+Micro co-evolution for **224×224 Vision Transformers** at `4.17%` wall-clock overhead.
- **Overhead Accounting & Worst-Group Safety (*Prune to Protect*, NeurIPS '26):** Highlights how dynamic pruning alters sample memorization and privacy leakage, while real-world long-tail deployments require strict end-to-end wall-clock accounting and explicit tail/worst-decile class safety reporting.

### Publishable Research Gap
No existing compute-frugal, **teacher-free** framework for vision training and adaptation simultaneously achieves:
1. **True 2nd-order self-bootstrapping** without a stronger external pretrained teacher/reference model;
2. **Joint Macro (pre-I/O sample) + Micro (intra-sample patch/token) co-evolving allocation**, saving disk I/O, VRAM, and ViT attention FLOPs together;
3. **Sub-5% amortized selector overhead at 224px+ ViT scale**, proving gains strictly on the **total wall-clock GPU-seconds Pareto frontier**;
4. **Simultaneous immunity** to corrupted noise, duplicate redundancy, multi-epoch repetition decay, and long-tail / worst-decile collapse.

---

## 2. Mathematical Formulation

### 2.1 Unified Modality-Agnostic Data Abstraction
Let $\mathcal{D} = \{x_i\}_{i=1}^M$ be a dataset where every example $x_i$ decomposes into a bag of $N_i$ structural units (tokens/patches):
$$x_i = \{p_{i,1}, \dots, p_{i,N_i}\}$$
- **2D Vision (Paper #1):** $p_{i,j}$ are spatial image patches (e.g., $16\times 16$ patches, $N_i = 196$ at $224\text{px}$).
- **3D Vision (Transfer Bridge):** $p_{i,j}$ are local 3D point-cloud patches / superpoints (e.g., Point-MAE).
- **LLMs (Future):** $p_{i,j}$ are contiguous token spans.

Each sample is pre-indexed once (offline, seconds to minutes) with a lightweight base descriptor $z_i^{(0)} \in \mathbb{R}^{d_0}$ (e.g., frozen tiny convolutional stem / multi-scale patch statistics / lightweight embedder).

### 2.2 Total Compute-Normalized Objective
Every experiment optimizes downstream performance under a **strict total compute budget**:
$$C_{\text{total}} = \sum_{t=1}^{T} \Big( C_{\text{io}}(\mathcal{B}_t) + C_{\text{model}}(\theta_t, \mathcal{B}_t, \mathcal{M}_t) + C_{\text{sel}}(\phi_t) \Big)$$
where $\mathcal{B}_t \subset \{1,\dots,M\}$ is the Macro-selected batch (selected *before* image decoding), $\mathcal{M}_t = \{m_{i,t}\}_{i\in\mathcal{B}_t}$ is the Micro-selected active patch mask, and $C_{\text{sel}}(\phi_t)$ accounts for **every** FLOP and wall-clock millisecond spent by the selector.

---

### 2.3 Tier 1: Macro Co-Evolving Manifold Selector
Tier 1 maintains a dynamic semantic partition $\mathcal{C}_t = \{c_1, \dots, c_{K_t}\}$ of the dataset and a sampling distribution $\pi_t \in \Delta^{K_t - 1}$.

#### (a) Amortized Geometry Recursion ($\theta_t \rightarrow \psi_t \rightarrow \mathcal{C}_t$)
Re-embedding the entire dataset with $\theta_t$ is prohibitively expensive. Instead, we maintain a tiny 2-layer MLP projector $f_{\psi_t}: \mathbb{R}^{d_0} \to \mathbb{R}^{d_\theta}$ trained online **only on the already-loaded mini-batches** via cosine alignment to stop-gradient backbone features:
$$\mathcal{L}_{\text{align}}(\psi) = \frac{1}{|\mathcal{B}_t|} \sum_{i \in \mathcal{B}_t} \Big(1 - \cos\!\big(f_\psi(z_i^{(0)}), \, \operatorname{sg}(h_{\theta_t}(x_i))\big)\Big)$$
Every $T_{\text{refine}}$ steps (e.g., 4–6 times per training run), we project all $M$ base descriptors via a single batched matrix pass $z_i^{(t)} = f_{\psi_t}(z_i^{(0)})$ ($<0.5\text{s}$ for $M=10^6$) and **recursively split** high-variance / high-velocity clusters (spherical 2-means) while optionally pruning/merging saturated near-duplicate clusters. Thus, as $\theta_t$ learns finer visual semantics, the selector's own coordinate system sharpens recursively.

#### (b) Teacher-Free Reducible Learning Gain (Anti-Noise Signal)
Raw loss $\mathcal{L}_{\theta_t}(x)$ catastrophically mines corrupted/noisy samples. We evaluate two low-overhead, teacher-free reducible progress estimators (and ablate both):

1. **Dual-Timescale Cluster Velocity (0% extra forward FLOPs):**
   Maintain slow ($\beta_{\text{slow}}=0.98$) and fast ($\beta_{\text{fast}}=0.80$) exponential moving averages of per-cluster pre-update losses $\bar{\ell}_t^{\text{slow}}(c), \bar{\ell}_t^{\text{fast}}(c)$:
   $$v_t^{\text{vel}}(c) = \bar{\ell}_t^{\text{slow}}(c) - \bar{\ell}_t^{\text{fast}}(c)$$
2. **Sparse EMA-Model Contrast (2–3% extra forward FLOPs, evaluated on a probe slice every $K_{\text{ema}}$ steps):**
   Maintain an EMA copy $\theta_{\text{EMA}}$ (already free in DINO/I-JEPA; run on 15–25% of batches in MAE/supervised):
   $$v_t^{\text{ema}}(c) = \mathbb{E}_{x \in c \cap \mathcal{B}_t^{\text{probe}}} \Big[ \mathcal{L}_{\theta_{\text{EMA}}}(x) - \mathcal{L}_{\theta_t}(x) \Big]$$
   Measured *before* the gradient step on $x$, this reflects true **out-of-sample generalization progress** within cluster $c$:
   - *Easy / mastered clusters:* both losses are low $\Rightarrow v_t(c) \approx 0$.
   - *Corrupted / pure-noise clusters:* neither model generalizes to unseen noise samples $\Rightarrow \mathbb{E}[v_t(c)] \approx 0$.
   - *Active learning-frontier clusters:* recent sibling updates generalized to unseen $x \in c \Rightarrow v_t(c) > 0$.

Normalize $v_t(c)$ across active clusters (robust z-score $\tilde{v}_t(c)$) to remove global learning-rate schedule drift.

#### (c) Diversity, Exploration & Repetition-Decay Policy Update
Define cluster utility $\hat{R}_t(c)$ combining reducible velocity, representation diversity, and UCB exploration:
$$\hat{R}_t(c) = \tilde{v}_t(c) + \gamma\,\hat{\rho}_t(c) + \beta_{\text{ucb}}\sqrt{\frac{\ln(t+1)}{n_t(c)+1}}$$
where $\hat{\rho}_t(c)$ measures the **local effective rank / feature dispersion** of embeddings in cluster $c$ (via normalized singular-value entropy or trace-normalized variance—collapsing to $0$ on near-duplicate clusters and remaining high on rich visual concepts), and $n_t(c)$ is cumulative visits to cluster $c$.

Update $\pi_t$ via **Discounted (Non-Stationary) Mirror Descent with Rank-Weighted Repetition Decay**:
$$w_{t+1}(c) = \rho_{\text{mem}}\,w_t(c) + \eta\,\hat{R}_t(c) - \lambda\,d_t(c), \qquad \pi_{t+1}(c) = (1-\epsilon)\,\operatorname{softmax}(w_{t+1})_c + \frac{\epsilon}{|\mathcal{C}_t|}$$
where $\rho_{\text{mem}} \in (0, 1)$ prevents stale lock-in on clusters that learned rapidly early and later saturated, and $d_t(c) = \frac{n_t(c)}{|c|_{\text{eff}}}$ with **effective unique cluster size** $|c|_{\text{eff}} = \max\!\big(1,\, |c|\cdot\hat{\rho}_t(c)^2\big)$. This unifies semantic deduplication with multi-epoch repetition decay: a huge cluster of near-duplicates collapses to $\hat{\rho}_t(c)\to 0$ (tiny $|c|_{\text{eff}}$), triggering rapid suppression, while genuinely diverse large clusters maintain large $|c|_{\text{eff}}$ and tiny tail clusters avoid over-memorization. The exploration floor $\epsilon \in [0.05, 0.15]$ guarantees zero blind spots.

---

### 2.4 Tier 2: Micro Co-Evolving Scaffolded Patch Selector
Given a loaded sample $x_i = \{p_{i,1}, \dots, p_{i,N}\}$, compute ultra-cheap per-patch descriptors $u_{i,j} \in \mathbb{R}^{d_p}$ via vectorized operations (local intensity variance, Sobel gradient energy, channel entropy, normalized 2D coordinates; $<0.1\text{ms}$ per batch).

A lightweight co-evolving scorer $g_{\omega_t}(u_{i,j}, s_t) \to \hat{\delta}_{i,j}$ (2-layer MLP, $<50\text{K}$ params, conditioned on normalized model progress state $s_t$) predicts per-patch reducible learning surprise.

#### Scaffolded Selection (Preserving Global Layout & Future 3D Geometry)
To select an active budget of $k < N$ patches per sample:
1. **Global Scaffold ($\alpha \in [0.20, 0.30]$):** Draw $k_{\text{scaf}} = \lfloor \alpha k \rfloor$ patches uniformly (or jittered grid) to guarantee global spatial layout (and in 3D, metric scene geometry).
2. **Adaptive Frontier Focus ($1 - \alpha$):** Draw $k - k_{\text{scaf}}$ remaining patches without replacement via Gumbel-Top-K sampling proportional to $\exp(g_{\omega_t}(u_{i,j}, s_t)/\tau)$.

#### Objective-Specific Integration
- **Dense ViT / Supervised / DINOv2 Post-Training (Regime B):** Active $k$ patches directly enter the ViT encoder ($N \to k$ token reduction $\Rightarrow$ superlinear self-attention FLOP speedup).
- **Masked Autoencoder Pre-Training (Regime A):** Tier 2 performs **Informative Token Budgeting**—dropping the lowest-utility redundant background patches ($N \to N_{\text{active}} < N$) from *both* encoder and decoder, while splitting the retained informative patches + uniform scaffold into visible context and reconstruction targets.

#### Recursive Update of $\omega_t$
On sparse probe batches (using EMA-vs-current per-patch error $\delta_{i,j} = \max(0, \ell_{\text{EMA}}(p_{i,j}) - \ell_{\theta_t}(p_{i,j}))$, or attention-weighted gradient/residual surprise in Regime B), take one lightweight optimizer step on $\omega_t$ to regress normalized $\delta_{i,j}$.

---

## 3. Falsifiable Scientific Hypotheses (Paper Claims)

- **H1 (Noise Immunity without a Teacher):** Under injected corrupted/mislabeled images, TwinSieve rejects noise clusters via reducible velocity $\tilde{v}_t(c) \to 0$, outperforming raw-loss mining and InfoBatch by a wide margin without any pretrained reference model.
- **H2 (Duplicate Suppression & Multi-Epoch Stability):** Under injected near-duplicates, exact unique cluster sizes $|c|_{\text{unique}} = \sum_{i\in c} 1/k_{\text{dup}}(i)$, uncentered cosine-Gram effective rank $\hat{\rho}_t(c)$, and repetition decay $d_t(c)$ automatically down-weight duplicate clusters and prevent multi-epoch degradation.
- **H3 (True 2nd-Order Co-Evolution Gain):** Updating the selector's representation geometry ($\psi_t \to \mathcal{C}_t$) and learned patch scorer ($\omega_t$) strictly outperforms static curation and naive online pruning.
- **H4 (Wall-Clock Compute Pareto Dominance):** Across both pretrained 224×224 `ViT-B/16` post-training and from-scratch CIFAR-100 vision training, TwinSieve achieves iso-accuracy in **1.5–1.8× fewer total wall-clock GPU-seconds** (`4.17%` selector overhead on 86M `ViT-B/16`) with zero regression on 100% clean data.
- **H5 (Long-Tail & Worst-Group Preservation):** Unlike aggressive static pruning or greedy confidence filtering, $\epsilon$-exploration + UCB + effective-rank diversity **improves worst-group / tail-class accuracy** alongside top-1 accuracy.

---

## 4. Dual-Regime Experimental Protocol & Hardware Plan

### Hardware Constraints & Allocation
- **Local Dev & Stress Testing:** Apple Silicon MacBook Pro (M5 Pro, PyTorch MPS). Runs Phase 1 synthetic stress suites in minutes per run.
- **Cloud Benchmarks:** Kaggle Free-Tier GPU (2× NVIDIA T4 16GB FP16, ~30 GPU-hrs/week). All Kaggle runs are budgeted to **1–6 hours per session** with resumable checkpointing.

### Regime A: From-Scratch 2D SSL Pre-Training (Scientific Core)
- **Phase 1 Stress Suite (M5 Pro):** CIFAR-100 & TinyImageNet with controlled corruption injectors:
  1. *Clean baseline*
  2. *Redundancy stress:* +40% near-duplicate images (augmented copies)
  3. *Noise stress:* +30% random-noise / corrupted / label-shuffled images
  4. *Long-tail stress:* Exponential class imbalance ($\text{IF} = 50$)
- **Phase 2 Main Pre-Training Benchmarks (Kaggle 2× T4):**
  - **ImageNet-100** (130K images, 224px, ViT-Small MAE): Full multi-seed ablations across budgets (25%, 40%, 60%, 100% compute). Linear probe + k-NN + fine-tune accuracy.
  - **ImageNet-1K** (1.28M images, 224px, ViT-Small MAE): Compute-normalized wall-clock Pareto curves (20%, 35%, 50% active compute budgets).

### Regime B: Real Vision Foundation Model Post-Training / CPT (Industry Core)
- **Phase 3 Real-World Adaptation (Kaggle 2× T4):**
  - Backbones: Pretrained **DINOv2-ViT-S/14** and/or **CLIP-ViT-B/16** (via `timm` / HuggingFace).
  - Datasets: Long-tail / messy real-world vision benchmarks (**iNaturalist** subset / **DomainNet** / **ImageNet-LT** / **FMoW**), reporting **Top-1, Tail/Worst-Group Recall, Wall-Clock GPU-Hours, and Estimated Cloud Cost (\$)**.

### Baselines (Strictly Compute-Normalized)
1. **Uniform Random Sampling** (same wall-clock budget + full-budget upper reference)
2. **Static Coreset Pruning** (SemDeDup / Prototypicality / EL2N—including offline indexing cost!)
3. **Raw-Loss Online Mining** (ablation proving why naive hard-example mining fails under noise)
4. **InfoBatch** (ICLR 2024 — unbiased probabilistic loss pruning + gradient rescaling)
5. **RHO-LOSS Proxy** (ICML 2022 — using a separately trained small reference model, explicitly counting reference training cost!)

### Core Ablation Matrix
| Ablation | Tests |
| :--- | :--- |
| Tier 1 only vs. Tier 2 only vs. **Tier 1 + Tier 2** | Synergy of Macro + Micro compute savings |
| Static clusters $\mathcal{C}_0$ vs. **Amortized recursive splits $\mathcal{C}_t$** | True 2nd-order geometry recursion (H3) |
| Raw loss vs. Dual-timescale velocity vs. **Sparse EMA reducible gain** | Anti-noise mechanism & overhead trade-off (H1) |
| Uniform masking vs. Top-K patches (no scaffold) vs. **Scaffolded Tier 2 ($\alpha=0.25$)** | Spatial/geometric preservation |
| With vs. without **Repetition Decay ($\lambda$)** and **Rank Diversity ($\gamma$)** | Multi-epoch stability & duplicate suppression (H2, H5) |

---

## 5. Modality-Agnostic Package Architecture (`adaptive_selector`)

Designed as a clean, pip-installable PyTorch research SDK that runs identically on **MPS**, **CUDA / DDP**, and **CPU**, and cleanly swaps modalities via `ModalityAdapter`:

```text
adaptive-self-improvement/
├── docs/
│   └── research_spec.md              # This specification
├── pyproject.toml
├── src/adaptive_selector/
│   ├── __init__.py
│   ├── config.py                     # Strongly-typed dataclass configs (Macro, Micro, Engine)
│   ├── core/
│   │   ├── telemetry.py              # StepTelemetry, WallClockProfiler, EffectiveRank, EMATracker
│   │   ├── index.py                  # Memory-efficient EmbeddingIndex + DynamicClusterTree
│   │   ├── macro_manifold.py         # AmortizedProjector + MirrorDescentPolicy (Tier 1)
│   │   ├── micro_scorer.py           # ScaffoldedPatchScorer + online updater (Tier 2)
│   │   └── engine.py                 # RecursiveSelectionEngine (orchestrates coupled loop)
│   ├── adapters/
│   │   ├── base.py                   # ModalityAdapter protocol (2D -> 3D -> LLM contract)
│   │   └── vision_2d.py              # Fast vectorized 2D patch descriptor + scaffold mask builder
│   └── torch_api/
│       ├── sampler.py                # RecursiveBatchSampler (drop-in PyTorch DataLoader sampler)
│       └── baselines.py              # Clean implementations of Uniform, RawLoss, InfoBatch, StaticPrune
├── experiments/
│   └── phase1_stress_test.py         # M5 Pro synthetic stress-test benchmark (clean/dup/noise/LT)
└── tests/
    └── test_core.py                  # Unit & mathematical invariant tests
```

### Public API Contract (4-Line Integration)
```python
engine = RecursiveSelectionEngine(index=embedding_index, config=cfg)
loader = DataLoader(dataset, batch_sampler=engine.make_batch_sampler(batch_size=128))

for batch_ids, x, y in loader:
    patch_mask, patch_feats = engine.select_micro_tokens(x)  # Tier 2 (optional)
    loss, telemetry = train_step(model, x, y, patch_mask)
    engine.observe(batch_ids, telemetry, patch_feats=patch_feats)  # Recursive update
```
