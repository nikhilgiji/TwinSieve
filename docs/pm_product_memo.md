# Product & Research Memo: TwinSieve — Teacher-Free Two-Tier Data Selection for Vision Training

**Audience:** Vision AI / Physical-AI Leaders, Data-Centric AI Platforms, and ML Infrastructure PMs  
**Author:** Nikhil Giji (`nikhilgiji3@gmail.com`)  
**Formatted 3-Page PDF:** [TwinSieve_Product_Strategy_Memo.pdf](TwinSieve_Product_Strategy_Memo.pdf) | **Technical Paper:** [../paper/main.pdf](../paper/main.pdf)  
**Interactive Dashboard:** [../demo/twinsieve_dashboard.html](../demo/twinsieve_dashboard.html)

---

## Page 1 — The Customer Pain & Honest Compute Economics

### The Problem in Real-World Vision Training & Post-Training
While frontier labs invest hundreds of millions into custom pre-training stacks, thousands of computer-vision, physical-AI, and enterprise ML teams run foundation-model adaptation and domain training jobs every week on **messy, uncurated visual datasets**:
- **Macro (Inter-Image) Redundancy & Corruption:** Robotics video streams, autonomous-vehicle logs, medical scans, geospatial imagery, and customer uploads routinely mix **10×–100× long-tail imbalance**, **15–50% near-duplicate frames**, and corrupted or mislabeled images.
- **Micro (Intra-Image) Spatial Redundancy:** Even inside high-value images, **50–85% of spatial patches** depict flat sky, road asphalt, water, or uniform walls that contribute minimal gradient signal while imposing quadratic `O(N^2 d)` self-attention FLOPs in Vision Transformers.

### Why Existing Training Pipelines Leave GPU Dollars on the Table
1. **Uniform Random Training (Default):** Burns GPU-hours and disk I/O equally on exact duplicates, already-mastered head classes, uniform background patches, and unlearnable noise.
2. **Static Offline Curation (e.g., SemDeDup / DataComp Heuristics):** Adds offline pipeline friction, ignores non-stationary training dynamics, and degrades over extended compute budgets due to multi-epoch repetition decay.
3. **Existing Online Selectors Break on Real Customer Data:** Raw-loss hard mining and **InfoBatch (ICLR '24)** retain high-loss examples—meaning *corrupted uploads get actively amplified* while rare tail classes starve. Reference-model methods (**RHO-LOSS**, **JEST**) require an *already-strong teacher trained on clean in-domain data*, which teams entering a new vertical do not have.

### Honest Calibration: Where ROI Is Immediate (and Where We Do Not Overclaim)
- **Managed VFM Post-Training & Vertical Vision (1–64 GPUs):** *Immediate SDK & Platform Fit.* Drop-in 4-line PyTorch integration cuts wasted images and redundant background patches for **1.5–1.8× faster wall-clock convergence** (or higher accuracy + safer worst-decile recall at fixed cloud spend), while surfacing noisy/redundant uploads before teams waste annotation budgets.
- **Frontier 10,000-GPU Pre-Training Clusters:** *Algorithmic Influence (No Overclaiming).* Custom C++/JAX megaclusters prioritize strict distributed I/O determinism and rarely plug in external Python samplers directly; here, TwinSieve contributes clean, teacher-free primitives (self-EMA reducible velocity + exact deduplicated cluster counts) that internal teams can re-implement natively.

### Why Now? Validated by the 2026 Research Frontier
- "Select-then-train" pruning benchmarks frequently **(1) omit selector compute overhead** from wall-clock accounting and **(2) optimize clean top-1 accuracy**—masking how dynamic pruning reshapes hard-sample memorization (*Prune to Protect*, NeurIPS '26) and silently degrades tail/worst-decile class recall under corruption. Meanwhile, modern visual token pruners (*ToMe*, *TwinPrune*, *SAPrune*) accelerate *inference* rather than *training*.
- **TwinSieve's Product Wedge:** Operationalizes these insights into one **teacher-free, 4-line PyTorch SDK** unifying training-time Macro sample curation and Micro patch budgeting—verified strictly on end-to-end GPU wall-clock seconds (`4.17%` total overhead on 86M `ViT-B/16`) with built-in worst-decile safety guardrails, automated **Data Waste Diagnostics**, and a clean future adapter path to 3D point clouds and language models.

---

## Page 2 — Technical Mechanism & Verified NVIDIA Tesla T4 GPU Benchmarks

### Two-Tier Co-Evolving Selection (Teacher-Free)
1. **Tier 1 — Macro Manifold Sieve (Before Disk/Network I/O):** Globally standardizes gradient-free image descriptors onto the unit hypersphere (eliminating positive-orthant cone anisotropy), computes exact deduplicated cluster sizes `|c|_unique = sum_{i in c} 1 / k_dup(i)` with `O(1)` Gumbel queues, and upgrades manifold geometry via a tiny amortized MLP projector (`ψ_t → C_t`). Sampling probabilities update via **Asymmetric Discounted Non-Stationary Mirror Descent** driven by self-bootstrapped reducible velocity (`L_{EMA} - L_t`), uncentered cosine-Gram effective rank, UCB optimism, and an `ε`-exploration safety floor.
2. **Tier 2 — Micro Scaffolded Patch Sieve (Inside Loaded Batches):** Reserves a **25% stratified uniform spatial scaffold** (guaranteeing global layout coverage) while allocating the remaining 75% of active patches via a co-evolving residual surprise scorer (`g_ω`)—dropping 45% of redundant background patches to cut ViT self-attention FLOPs quadratically (`3.3×` attention cut at `κ = 0.55`).

### Verified Real-World NVIDIA Tesla T4 GPU Vision Benchmarks (3-for-3 Sweep)

#### A. Pretrained 224×224 Vision Foundation Model (`ViT-B/16`, 86M Params, 196 Tokens — 120s T4 FP16)

| Method | Val Top-1 | Tail Acc | Worst-10% | Steps (120s) | Noise % | Dup % | Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform Random | 76.70% | 67.00% | 50.0% | 385 | 16.3% | 19.4% | 0.0% |
| InfoBatch (ICLR '24) | 76.70% | 67.00% | 50.0% | 386 | 16.3% | 19.4% | 0.0% |
| Static SemDeDup | 76.65% | 67.20% | 49.5% | 384 | 15.8% | 16.9% | 0.0% |
| **TwinSieve-Full (Tier 1+2)** | **78.80% (+2.1)** | **71.20% (+4.2)** | **55.0% (+5.0)** | **600 (+56%)** | **0.91% (18×)** | **2.4% (8.1×)** | **4.17%** |

![Pretrained ViT-B/16 Pareto Curve](../demo/twinsieve_vfm_pareto.png)

#### B. Real CIFAR-100 From-Scratch Benchmarks: Messy Stress vs. 100% Clean Zero-Regression (90s T4)

| Method | Stress Top-1 | Stress Tail | Stress Steps | Noise % | Dup % | Clean Top-1 | Clean Steps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform Random | 26.95% | 9.44% | 3,120 | 16.1% | 19.4% | 35.92% | 3,013 |
| Raw-Loss Mining | 20.77% | 10.44% | 2,945 | 49.6% | 2.8% | 24.19% | 2,878 |
| InfoBatch (ICLR '24) | 27.24% | 9.20% | 3,029 | 21.2% | 13.5% | 35.30% | 3,033 |
| Static SemDeDup | 27.08% | 11.56% | 3,023 | 16.1% | 17.1% | 33.99% | 3,021 |
| **TwinSieve-Macro (Tier 1)** | **29.13%** | **13.00%** | 2,812 | **0.73%** | **2.2%** | 34.54% | 2,791 |
| **TwinSieve-Full (Tier 1+2)** | **30.87%** | **13.76%** | **4,005** | **0.50%** | **2.2%** | **37.09%** | **3,955** |

![Real CIFAR-100 Stress Pareto Curve](../demo/twinsieve_cifar100_stress_pareto.png)

#### C. Resolution Scaling & Future Modality Extensibility
- **2D Vision (224px+ ViTs — Verified T4 GPU):** Quadratic attention dominates; Tier-2 overhead amortizes from `17.5%` (32px) down to **`4.17%`** while delivering **`+56%`** real updates and `1.5×` faster convergence.
- **3D Point Clouds & RGB-D (Phase 2 Roadmap):** Swapping only `ModalityAdapter` (surface curvature/normal-variance descriptors + 3D spatial scaffold) targets `10^4–10^5` points/scene with `>80%` flat floor/wall redundancy.
- **Language Models (Future Adaptation):** Same teacher-free two-tier core maps cleanly to lexical-structure sequence deduplication (Tier 1) and active span budgeting (Tier 2); full LLM-scale evaluation is next.

---

## Page 3 — Product Proposal, Monetization & 90-Day Rollout

### Proposed Developer Surface: `adaptive_curation="auto"` + Live Data Waste Audit

```python
job = platform.train.create(
    base_model="vit-b-16",
    dataset="s3://customer-raw-vision-upload",
    compute_budget_usd=250,
    adaptive_curation="auto",      # Enables Tier-1 Macro + Tier-2 Scaffolded Patch Budgeting
    tail_safety_floor=0.08,        # Enforces >=8% exploration & worst-decile safety guardrails
    emit_data_waste_audit=True,    # Exports actionable cluster-level Data Waste Report
)
```

### Three Customer Value Pillars
1. **Zero-Config Wall-Clock Speedup & Better Quality:** Automatic `1.5–1.8×` faster convergence on messy vision uploads with zero regression on 100% clean datasets.
2. **Automated Data Waste & Noise Audit (`engine.export_audit_report()`):** Surfaces exact near-duplicate clusters, near-zero reducible velocity corrupted slices, and high-leverage tail concepts automatically on every run.
3. **Enterprise Worst-Group Safety Guardrails:** Mandatory `ε`-exploration floor, UCB discovery, asymmetric log-weight bounds, and worst-decile telemetry.

### Phased 90-Day MVP Rollout
- **Days 1–30 (Shadow Diagnostics Mode):** Read-only Tier-1 telemetry + *Data Waste & Noise Audit* (`<1%` overhead, zero training risk).
- **Days 31–60 (Opt-In Tier-1 Macro Acceleration):** Live Asymmetric Discounted Mirror Descent + exact deduplicated queues on 1–8 GPU vision jobs (`≥1.3×` wall-clock speedup gate, 0 worst-decile regressions on clean data).
- **Days 61–90 (Tier-2 Patch Budgeting & 3D / LLM Adapters):** Scaffolded Patch Budgeting for 224px+ ViT post-training + next-phase 3D point-cloud and language-model `ModalityAdapter` modules.
