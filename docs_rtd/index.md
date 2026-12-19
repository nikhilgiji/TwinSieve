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

-   **Zenodo v1.1 Technical Report**

    Read the full Technical Report (v1.1 — Multi-Seed Controlled Audit Edition, `DOI: 10.5281/zenodo.25288985`) covering our preserved v1.0 pilots, 81-run 3-seed Tesla T4 ablations, and verified systems fixes.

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

## Verified Multi-Seed Audit Snapshot (v1.1 — 81 Tesla T4 Runs)

!!! info "Scope & Audit Transparency"
    Version **v1.1** extends our single-seed (`seed=42`) v1.0 pilots with **81 controlled 3-seed (`42, 43, 44`) synchronized CUDA-event runs** on a frozen `45k/5k` split + held-out `10k` test set (charging indexing and separated EMA probe latency inside the budget; full details in [Benchmarks](benchmarks.md) and the [Zenodo v1.1 report](https://doi.org/10.5281/zenodo.25288985)). Human label noise (`CIFAR-100N`), adaptive discrete token buckets, and native `224×224` benchmarks are underway in V2.

| Benchmark Suite (`3 Paired Seeds`, Synchronized T4) | Uniform Baseline | **TwinSieve Winner** | Key Verified Finding |
| :--- | :---: | :---: | :--- |
| **270s `224×224` Pretrained `ViT-B/16` Stress (27 runs)** | `80.34%` Val / `80.29%` Test | **`81.15%` Val / `80.87%` Test (`A1` Macro Full)** | `#1` on Val, Test, Tail (`73.71%`), and AUC (`71.88`); **`20.2×` noise cut** vs noise amplification by `InfoBatch` (`19.9%`) & `FaithfulSemDeDup` (`20.0%`) |
| **120s From-Scratch CIFAR-100 Stress (27 runs)** | `27.41%` Val / `9.87%` Tail | **`30.37%` Val / `14.45%` Tail (`A5` Macro+PatchDrop)** | **`1.72×` faster TTT** (`69.9s` vs `120s`), beating `InfoBatch`, `FaithfulSemDeDup`, `PatchDropout`, and V1's retired learned scorer (`A7`) |
| **120s 100% Clean CIFAR-100 Control (27 runs)** | `36.18%` Val / `37.39%` Test | **`37.93%` Val / `38.99%` Test (`A5` Macro+PatchDrop)** | `+1.75` Val / `+1.60` Test; `A1` Macro Full stays within `-0.38` Val (`+0.10` Test) |
