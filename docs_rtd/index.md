# TwinSieve

**Teacher-Free Two-Tier Data Selection for Compute-Efficient Vision Training.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25288985.svg)](https://doi.org/10.5281/zenodo.25288985)
[![GitHub](https://img.shields.io/badge/GitHub-nikhilgiji%2FTwinSieve-181717.svg)](https://github.com/nikhilgiji/TwinSieve)

TwinSieve (`adaptive-selector`) is an open-source PyTorch SDK and self-hosted FastAPI microservice that coordinates **pre-I/O sample curation (Tier 1: Macro Manifold Sieve)** and **in-batch visual patch budgeting (Tier 2: Micro Patch Sieve)** alongside Vision Transformer training — using an internal lagging exponential moving average ($\theta_{\text{EMA}}$) rather than any external pretrained selection teacher.

![TwinSieve Closed-Loop Two-Tier Architecture](assets/fig1_architecture.png)

---

## Choose Your Integration Path

<div class="grid cards" markdown>

-   **Direct PyTorch SDK**

    Zero network overhead. Attach `RecursiveSelectionEngine` and `RecursiveBatchSampler` directly to your PyTorch `DataLoader` and Vision Transformer forward pass.

    [:octicons-arrow-right-24: PyTorch Integration Guide](guides/pytorch-integration.md)

-   **Self-Hosted REST API (`/v1`)**

    Run `uvicorn adaptive_selector.api.server:app` locally or in Docker and call `/v1/sessions`, `/v1/micro/select-image`, and `/v1/sessions/{id}/audit` from any language or via the zero-dependency `TwinSieveClient`.

    [:octicons-arrow-right-24: REST API Reference](rest-api.md)

-   **Live Data Waste Audits**

    Automatically flag collapsed near-duplicate clusters and zero-velocity corrupted slices from live training telemetry with zero extra annotation cost.

    [:octicons-arrow-right-24: Data Waste Audits Guide](guides/data-waste-audit.md)

-   **Zenodo v1 Technical Report**

    Read the full Preliminary Technical Report (v1, `DOI: 10.5281/zenodo.25288985`) with transparent audit caveats and reproducible Tesla T4 benchmark logs.

    [:octicons-arrow-right-24: Benchmarks & Citation](benchmarks.md)

</div>

---

## Core Architecture at a Glance

| Layer | Component | Runs When | What It Does |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Macro)** | `EmbeddingIndex` + `MacroManifoldSelector` | **Before** disk I/O / image decoding | Globally standardizes lightweight `118`-dim image descriptors onto the unit hypersphere, computes deduplicated cluster mass $|c|_{\text{unique}}$, and runs Asymmetric Discounted Mirror Descent with self-EMA velocity and uncentered cosine-Gram effective rank. |
| **Tier 2 (Micro)** | `Vision2DPatchAdapter` + `MicroPatchSelector` | **In-batch**, before ViT blocks | Physically gathers a subset of `k = round(kappa * N)` visual tokens (preserving full 2D positional embeddings) via `random` (PatchDropout), `static_sobel`, or `learned` scaffolded modes, shortening all Transformer blocks from `N` to `k` tokens. |
| **Diagnostics** | `engine.export_audit_report()` | Anytime during / after training | Emits structured JSON identifying suspected near-duplicate clusters, zero-velocity corrupted clusters, frontier clusters, and wall-clock timings. |

---

## Preliminary V1 Benchmark Snapshot (NVIDIA Tesla T4, `seed=42`)

!!! info "Scope & Audit Transparency"
    All V1 results below are single-seed (`seed=42`) NVIDIA Tesla T4 evaluations on **CIFAR-100-derived configurations** under controlled synthetic corruptions (documented in full in the [Zenodo v1 report](https://doi.org/10.5281/zenodo.25288985) and [Benchmarks](benchmarks.md)). Multi-seed Gate A ablations, human label noise (CIFAR-100N), and native-resolution benchmarks are actively underway for V2.

| CIFAR-100 Configuration (`seed=42`, T4) | Uniform Baseline | **TwinSieve-Full (v1)** | Key Observation |
| :--- | :---: | :---: | :--- |
| **224x224 Pretrained `ViT-B/16` (86M, 120s)** | `76.70%` Top-1 / `50.0%` Worst-10% | **`78.80%` Top-1 / `55.0%` Worst-10%** | `+56%` updates (`600` vs `385`); `76.40%` at `80.1s` (interp. `~85.1s` crossing); `4.17%` selector-step overhead (EMA inside 120s) |
| **From-Scratch CIFAR-100 Stress (90s loop)** | `26.95%` Top-1 / `9.44%` Tail | **`30.87%` Top-1 / `13.76%` Tail** | `32x` synthetic pixel-noise cut; `8.9x` Class-0 dup cut; `+28%` updates |
| **100% Clean Balanced CIFAR-100 (90s loop)** | `35.92%` Top-1 / `38.60%` Tail | **`37.09%` Top-1 / `38.44%` Tail** | `+1.17 pts` Top-1 (`-0.16 pts` Tail); Macro-only dips `-1.38 pts` |
