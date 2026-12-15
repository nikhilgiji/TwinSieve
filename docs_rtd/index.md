# TwinSieve

**Teacher-Free Two-Tier Data Selection for Compute-Efficient Vision Training.**

TwinSieve (`adaptive-selector`) is an open-source PyTorch SDK and self-hosted FastAPI microservice that co-evolves **pre-I/O sample curation (Tier 1: Macro Manifold Sieve)** and **in-batch visual token budgeting (Tier 2: Micro Scaffolded Patch Sieve)** alongside Vision Transformer training — strictly without any external pretrained teacher model.

![TwinSieve Closed-Loop Two-Tier Architecture](assets/fig1_architecture.png)

## Key Capabilities

- **Tier 1 — Macro Manifold Sieve (Pre-I/O):** Standardizes lightweight gradient-free image descriptors (`d_0 = 118`) onto the unit hypersphere, maintains exact deduplicated cluster sizes `|c|_unique` with `O(1)`-amortized Gumbel queues, and runs Asymmetric Discounted Non-Stationary Mirror Descent driven by self-bootstrapped EMA reducible learning velocity and uncentered cosine-Gram effective rank.
- **Tier 2 — Micro Scaffolded Patch Sieve (In-Batch):** Extracts 7 vectorized gradient-free patch descriptors per patch (`<0.1 ms`) and pairs a mandatory **25% stratified spatial scaffold** with **75% Gumbel-Top-K active surprise patches**, reducing ViT self-attention complexity from `O(L N^2 d)` to `O(L kappa^2 N^2 d)` (`3.3x` at `kappa = 0.55`).
- **Automated Data Waste Audits:** Every training session exposes `engine.export_audit_report()` and `GET /v1/sessions/{session_id}/audit` to report detected near-duplicates, zero-velocity corrupted noise slices, and high-leverage tail clusters at zero extra labeling cost.
- **Dual Integration Mode:** Use directly inside PyTorch via `RecursiveSelectionEngine` + `RecursiveBatchSampler` for zero network latency, or deploy the FastAPI service and call it from any training loop via the zero-dependency `TwinSieveClient`.

## Verified Wall-Clock Results (NVIDIA Tesla T4)

All experiments run under strict end-to-end wall-clock GPU budgets (`seed=42`) with **100% of indexing, clustering, projector, patch scoring, and Mirror Descent time deducted from the training clock**.

| Vision Benchmark Suite | Uniform / InfoBatch | **TwinSieve-Full (Ours)** | Measured Impact |
| :--- | :---: | :---: | :--- |
| **224x224 Pretrained `ViT-B/16` (86M, 120s)** | `76.70%` Top-1 / `50.0%` Worst-10% | **`78.80%` Top-1 / `55.0%` Worst-10%** | `~1.5x` faster (`80.1s` vs `120s`), `+56%` steps, `18x` noise cut, `4.17%` overhead |
| **Real CIFAR-100 Stress (From Scratch, 90s)** | `26.95%` / `27.24%` Top-1 | **`30.87%` Top-1 (`13.76%` Tail)** | `~1.8x` faster (`~51s` vs `90s`), `32x` noise cut, `8.9x` dup cut |
| **100% Clean Balanced CIFAR-100 (90s)** | `35.92%` / `35.30%` Top-1 | **`37.09%` Top-1 (#1 overall)** | `+1.17 pts` vs Uniform, `+31%` steps (zero regression on clean data) |

## Documentation Guide

- **[Quickstart](quickstart.md)** — Install the package, wire TwinSieve into PyTorch in 15 lines, or start the REST API server.
- **[Architecture](architecture.md)** — Mathematical mechanisms behind Tier 1, Tier 2, Data Waste Audits, and the `ModalityAdapter` extension contract.
- **[REST API Reference](rest-api.md)** — Complete `/v1` HTTP endpoints, authentication, request/response schemas, and cURL examples.
- **[Python SDK Reference](python-sdk.md)** — Full auto-generated reference for `TwinSieveClient`, `RecursiveSelectionEngine`, configs, adapters, and schemas.
- **[Benchmarks & Reproducibility](benchmarks.md)** — Full benchmark tables, Pareto plots, Kaggle T4 reproduction steps, and BibTeX citation.
