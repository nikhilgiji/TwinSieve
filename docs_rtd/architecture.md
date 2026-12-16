# Architecture

TwinSieve formulates data selection for Vision Transformer training as a coupled two-tier dynamical system `(theta_t, phi_t)` that co-evolves with model parameters under a strict wall-clock budget and requires **no external pretrained teacher model**.

![TwinSieve Closed-Loop Two-Tier Architecture](assets/fig1_architecture.png)

---

## Tier 1: Macro Manifold Sieve (Pre-I/O)

Tier 1 (`MacroManifoldSelector` + `EmbeddingIndex`) operates **before image decoding or disk I/O**, choosing which sample indices enter each mini-batch.

### 1. Global Hyperspherical Geometry & Exact Deduplicated Sizes

Raw gradient-free image descriptors (`d_0 = 118` color, spatial-grid, and edge histograms from `Vision2DPatchAdapter.extract_base_image_descriptor`) lie in the positive orthant and suffer severe cone anisotropy. `EmbeddingIndex` standardizes descriptors globally (zero mean, unit variance) before L2-normalizing onto the unit hypersphere.

Within each spherical k-means cluster `c`, TwinSieve counts near-duplicates (`cos >= dup_cos_thresh`, default `0.985`) and computes the exact unique cluster mass:

```text
|c|_unique = sum_{i in c} (1 / k_dup(i))
```

Inside each cluster, samples are drawn with weight `1 / k_dup(i)` via `O(1)`-amortized Gumbel-max queues, giving every distinct visual concept uniform within-cluster probability regardless of how many duplicate copies exist.

### 2. Amortized Geometry Recursion

When model embeddings are reported in `StepTelemetry.embeddings`, a lightweight 2-layer MLP projector (`theta_t -> psi_t -> C_t`) periodically aligns the indexed manifold with the vision backbone's learned representation space and performs measure-preserving spherical 2-means splits on high-dispersion clusters.

### 3. Asymmetric Discounted Non-Stationary Mirror Descent

Cluster sampling probabilities `p_t(c)` evolve via discounted Mirror Descent using four teacher-free signals:

- **Self-EMA Reducible Learning Velocity:** `v(x) = L_EMA(x) - L_t(x)` evaluated *before* the gradient step on `x`. In expectation, `v(x)` approaches zero on both already-mastered easy samples and unlearnable random-pixel noise, isolating the active learnable frontier.
- **Uncentered Cosine-Gram Effective Rank:** Roy–Vetterli spectral entropy of the uncentered Gram matrix separates near-duplicate clusters (effective rank `< 0.15`) from diverse clusters without mean-centering degeneracy.
- **UCB Optimism & Exploration Floor (`epsilon_explore`):** Prevents premature collapse on rarely visited clusters.
- **Asymmetric Log-Weight Clipping (`[-4.5, +0.75]`):** Allows `~90x` suppression of verified noise/duplicate clusters while strictly capping how aggressively dominant head clusters can crowd out rare tail classes.

---

## Tier 2: Micro Scaffolded Patch Sieve (In-Batch)

Once a mini-batch of images is loaded, Tier 2 (`MicroPatchSelector` + `Vision2DPatchAdapter`) removes redundant flat background tokens prior to Vision Transformer self-attention.

1. **Vectorized Structural Descriptors (`<0.1 ms`):** Extracts 7 gradient-free descriptors per patch (Sobel gradient magnitude, horizontal/vertical edge energy, local contrast, RGB variance, normalized spatial coordinates).
2. **Stratified Spatial Scaffold (`scaffold_ratio = 0.25`):** Reserves 25% of the active token budget on a jittered stratified 2D spatial grid so global scene layout never collapses even on uniform backgrounds.
3. **Co-Evolving Foreground Surprise Selection (`75%` of budget):** A lightweight residual MLP scorer ranks non-scaffold patches via Gumbel-Top-K sampling and updates online from patch-level reducible errors.

Retaining fraction `kappa` of `N` patches cuts quadratic self-attention complexity across all `L` Transformer layers from `O(L N^2 d)` to `O(L kappa^2 N^2 d)` (`3.3x` self-attention reduction at `kappa = 0.55`, while FFN/linear projections scale linearly as `O(L kappa N d^2)`). Both `Vision2DPatchAdapter` and `MicroPatchSelector` also support `selection_mode="random"` (PatchDropout), `selection_mode="static_sobel"`, and `scaffold_mode="2d_grid"` (true 2D tile stratification) alongside V1's `"1d_linear"` mode.

![Qualitative Tier-2 Scaffolded Patch Selection](assets/fig4_micro_qualitative.png)

---

## Automated Data Waste Audit

Calling `engine.export_audit_report()` (or `GET /v1/sessions/{session_id}/audit`) returns a structured cluster-level diagnostic report derived directly from live training telemetry:

- `total_samples_indexed` and `active_clusters`
- `detected_near_duplicate_pct` (fraction of redundant near-duplicate mass)
- `flagged_unlearnable_noise_pct` (fraction in zero-velocity suppressed clusters)
- `high_leverage_frontier_clusters` and per-cluster velocity / effective-rank telemetry
- `wall_clock_profile` (measured selector overhead breakdown from `WallClockProfiler`)

---

## Extending Beyond 2D Vision (`ModalityAdapter`)

All empirical benchmarks in the TwinSieve v1 report evaluate **2D Computer Vision** (`Vision2DPatchAdapter`). However, `RecursiveSelectionEngine` communicates with raw inputs exclusively through the [`ModalityAdapter`](reference/config-adapters.md#adaptive_selector.adapters.base.ModalityAdapter) token-bag contract:

- **`extract_unit_descriptors(batch)`** — returns per-unit gradient-free feature vectors `[B, N, d_u]`.
- **`build_scaffold_indices(batch_size, num_units, num_scaffold, device)`** — returns guaranteed spatial/structural coverage indices.

This enables clean future extensions without modifying the core selection engine:

- **3D Point Clouds & RGB-D Scenes:** Replace `Vision2DPatchAdapter` with local surface-curvature / normal-variance superpoint descriptors plus a 3D voxel-stratified scaffold to drop flat floor/wall points.
- **Language Models (LLMs):** Map Tier 1 to lightweight sequence deduplication/filtering and Tier 2 to active span budgeting (an experimental prototype exists in `adaptive_selector.adapters.text_llm`; full-scale LLM evaluation remains future work).
