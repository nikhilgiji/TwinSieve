# TwinSieve: Teacher-Free Two-Tier Data Selection for Compute-Efficient Vision Training

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25288985.svg)](https://doi.org/10.5281/zenodo.25288985)
[![Live Website](https://img.shields.io/badge/Website-GitHub%20Pages-2a5d4b.svg)](https://nikhilgiji.github.io/TwinSieve/)
[![Docs](https://img.shields.io/badge/Docs-Read%20the%20Docs-212121.svg)](https://twinsieve.readthedocs.io/en/latest/)
[![Paper PDF](https://img.shields.io/badge/V1%20Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-28%2F28%20Passing-2a5d4b.svg)](tests/)

**TwinSieve** is a teacher-free, two-tier co-evolving data-selection framework and open-source PyTorch SDK (`adaptive-selector`) that jointly optimizes **pre-I/O sample curation (Tier 1: Macro Sieve)** and **in-batch scaffolded patch budgeting (Tier 2: Micro Sieve)** alongside Vision Transformer training—strictly without any external pretrained teacher model.

<p align="center">
  <img src="paper/media/fig1_architecture.png" alt="TwinSieve Closed-Loop Two-Tier Architecture" width="100%" />
</p>

## Key Artifacts

- **Live Open-Source Website (GitHub Pages):** [`https://nikhilgiji.github.io/TwinSieve/`](https://nikhilgiji.github.io/TwinSieve/) ([index.html](index.html) · [research.html](research.html) · [api.html](api.html))
- **Read the Docs (API & SDK Documentation):** [`https://twinsieve.readthedocs.io/en/latest/`](https://twinsieve.readthedocs.io/en/latest/) ([`.readthedocs.yaml`](.readthedocs.yaml) · [`mkdocs.yml`](mkdocs.yml) · [`docs_rtd/`](docs_rtd/))
- **V1 Archival Technical Report (13-page Zenodo PDF):** [`DOI: 10.5281/zenodo.25288985`](https://doi.org/10.5281/zenodo.25288985) · [paper/main.pdf](paper/main.pdf) ([LaTeX source](paper/main.tex))
- **End-to-End REST API + Python Client SDK:** [`src/adaptive_selector/api/`](src/adaptive_selector/api/) · [`TwinSieveClient`](src/adaptive_selector/client.py) · [`SharedStemEMAWrapper`](src/adaptive_selector/models/shared_stem_ema.py) · [Dockerfile](Dockerfile)
- **Interactive Wall-Clock Benchmark Dashboard:** [demo/twinsieve_dashboard.html](demo/twinsieve_dashboard.html)
- **Kaggle Free-Tier GPU Reproducibility Guide:** [docs/kaggle_quickstart.md](docs/kaggle_quickstart.md)

---

## Multi-Seed Controlled Audit (54 Tesla T4 Runs)

Following our Zenodo V1 technical report, we ran a **54-run, 3-seed synchronized CUDA-event benchmark** (`seeds = 42, 43, 44`, `120s` Tesla T4, frozen `45,000/5,000` train/val split + held-out `10,000` test, charging setup indexing and EMA probe cost strictly inside the wall-clock budget).

| Method (`3 Seeds`, `120s` T4 `CompactPatchViT`) | Stress Val Top-1 | Stress Val Tail | Stress AUC | Stress TTT | Clean Val Top-1 | Clean Test Top-1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0` Uniform Full | `27.41 ± 0.40%` | `9.87 ± 0.80%` | `19.06` | `120.0s` (ref) | `36.18 ± 0.82%` | `37.39%` |
| `B1` InfoBatch | `27.37 ± 0.53%` | `10.11 ± 0.53%` | `18.96` | censored | `35.68 ± 0.57%` | `36.88%` |
| `B2` FaithfulSemDeDup | `28.81 ± 0.45%` | `11.79 ± 0.51%` | `20.57` | `95.1s` | `36.20 ± 0.13%` | `37.25%` |
| `A2` Uniform + PatchDropout | `29.48 ± 0.46%` | `12.43 ± 0.48%` | `21.19` | `87.6s` | **`39.11 ± 0.69%`** | **`40.14%`** |
| **`A5` Macro + PatchDropout** | **`30.37 ± 0.61%`** | **`14.45 ± 0.49%`** | **`22.66`** | **`69.9s (1.72×)`** | `37.93 ± 0.69%` | `38.99%` |
| `A7` Full V1 (Learned Micro) | `29.82 ± 0.27%` | `12.99 ± 0.21%` | `22.23` | `76.0s` | `37.71 ± 0.62%` | `38.79%` |

**Key Audit Findings Driving V2:**
- **Two-tier synergy holds across seeds:** `A5` (`Macro + PatchDropout`) hits Uniform's 120s Stress accuracy in **`69.9s` (`1.72×` faster TTT)** with **`+2.96` pts Top-1** and **`+4.58` pts rare tail-class recall**, beating `InfoBatch`, `FaithfulSemDeDup`, and `PatchDropout` alone (`+0.89` Val / `+2.02` Tail) while improving Clean accuracy (`+1.75` Val / `+1.60` Test).
- **Honest V1 learned-micro audit:** CUDA-event profiling exposed that V1's Sobel+MLP scorer (`A7`) spent `~10.5%` of the budget on per-step scoring and lost to random patch dropping (`-0.55` Stress / `-0.21` Clean).
- **Verified V2 systems optimizations (shipped & unit-tested):**
  - Vectorized Tier-1 `observe()` (`np.bincount` + deferred embedding sync): **`3.16×–4.39×` faster** on CPU.
  - [`SharedStemEMAWrapper`](src/adaptive_selector/models/shared_stem_ema.py) on pretrained `ViT-B/16` (`unfreeze_last_n=4`): **`66.44%` fewer EMA parameters** (`29.02M` vs `86.47M`), **`66.67%` fewer EMA block FLOPs**, exact FP32 match (`3.66e-6` max logit diff).
  - Stage C real-world dataset loaders ([`experiments/stage_c_datasets.py`](experiments/stage_c_datasets.py)): `CIFAR-100N` (real human label noise), native `224×224` `Oxford Flowers-102` & `Food-101`, and 9 isolated corruption regimes.

---

## V1 Archival Baseline Results (Zenodo DOI `10.5281/zenodo.25288985`)

Every benchmark below ran on a single **NVIDIA Tesla T4 GPU** under identical wall-clock seconds, with **100% of indexing, spherical clustering, projector updates, patch scoring, and Mirror Descent overhead deducted from the training clock** (verified JSON logs in [`runs/kaggle_t4_v3/`](runs/kaggle_t4_v3/)).

| Vision Benchmark (Strict Wall-Clock T4 Budget, `seed=42`) | Uniform / InfoBatch Baseline | **TwinSieve-Full (Ours)** | Key Wall-Clock Win |
| :--- | :---: | :---: | :--- |
| **224×224 Pretrained `ViT-B/16` (86M, 196 tokens, 120s)** *(CIFAR-100 upscaled, 16.3% noise, 19.4% dups, 10× LT)* | 76.70% Top-1 / 67.00% Tail / 50.0% Worst-10% | **78.80% Top-1 / 71.20% Tail / 55.0% Worst-10%** | **~1.5× faster** (`80.1s` vs `120s`), **+56% steps** (`600` vs `385`), **18× noise cut**, **8.1× dup cut**, **4.17% overhead** |
| **Real CIFAR-100 Stress (From Scratch, 90s)** *(16.1% noise, 19.4% dups, 10× LT)* | 26.95% / 27.24% Top-1 (`9.44%` / `9.20%` Tail) | **30.87% Top-1 / 13.76% Tail** | **~1.8× faster** (`~51s` vs `90s`), **32× noise cut** (`0.50%`), **8.9× dup cut** (`2.2%`), **+28% steps** |
| **100% Clean Balanced CIFAR-100 (Zero-Regression Check, 90s)** *(0% noise, 0% dups)* | 35.92% / 35.30% Top-1 | **37.09% Top-1 (#1 overall)** | **+1.17 pts over Uniform**, **+31% real steps** (`3,955` vs `3,013`), matching tail (`38.44%`) |

<p align="center">
  <img src="paper/media/fig2_pareto_suites.png" alt="Strict End-to-End Wall-Clock Pareto Curves" width="100%" />
</p>

### Qualitative Tier-2 Scaffolded Patch Selection (224×224, `κ = 0.55`)

Executed directly through [`Vision2DPatchAdapter`](src/adaptive_selector/adapters/vision_2d.py) and [`MicroPatchSelector`](src/adaptive_selector/core/micro_scorer.py), Tier 2 reserves a **25% stratified spatial scaffold (cyan)** to preserve global layout while allocating **75% active foreground surprise patches (amber)** and dropping **45% redundant background patches** prior to ViT self-attention:

<p align="center">
  <img src="paper/media/fig4_micro_qualitative.png" alt="Qualitative Tier-2 Scaffolded Patch Selection" width="88%" />
</p>

---

## How TwinSieve Works

1. **Tier 1 — Macro Manifold Sieve (`MacroManifoldSelector`, pre-I/O):**
   - Globally standardizes lightweight gradient-free image descriptors (`d_0 = 118`) onto the unit hypersphere (eliminating positive-orthant cone anisotropy).
   - Computes **exact deduplicated cluster sizes** `|c|_unique = sum_{i in c} 1 / k_dup(i)` with `O(1)`-amortized Gumbel-max weighted queues.
   - Co-evolves manifold geometry via an amortized 2-layer MLP projector (`θ_t → ψ_t → C_t`) with measure-preserving spherical 2-means splits.
   - Updates sampling probabilities via **Asymmetric Discounted Non-Stationary Mirror Descent** driven by self-bootstrapped reducible learning velocity (`L_{EMA} - L_t`), uncentered cosine-Gram Roy-Vetterli effective rank, UCB optimism, and an `ε`-exploration floor.
2. **Tier 2 — Micro Scaffolded Patch Sieve (`MicroPatchSelector`, in-batch):**
   - Extracts 7 vectorized gradient-free patch descriptors per patch in `<0.1 ms`.
   - Combines a **25% stratified uniform spatial scaffold** with **75% Gumbel-Top-K active surprise patches** from a co-evolving residual scorer, cutting Vision Transformer self-attention complexity from `O(L N^2 d)` to `O(L κ^2 N^2 d)` (`3.3×` attention cut at `κ = 0.55`).
3. **Live Data Waste Diagnostics (`engine.export_audit_report()`):**
   - Turns live training telemetry into an actionable cluster-level audit flagging near-duplicate clusters, zero-velocity corrupted uploads, and high-leverage tail concepts at zero extra labeling cost.

---

## Quick Start

### 1. Install & Run Test Suite

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### 2. Run a Fast Local Stress Benchmark

```bash
python experiments/phase1_stress_test.py --dataset synthetic --budget-sec 12
```

### 3. Reproduce Paper Figures & Interactive Dashboard from Verified T4 Logs

```bash
# Regenerate all 4 CVPR-grade figures (requires local CIFAR-100 for Fig. 4)
python scripts/generate_cvpr_figures.py

# Regenerate the self-contained HTML dashboard
python experiments/build_pm_dashboard.py \
  --inputs runs/kaggle_t4_v3/cifar100_stress.json runs/kaggle_t4_v3/cifar100_clean.json \
  --vfm-glob "runs/kaggle_t4_v3/vfm_*.json" \
  --out demo/twinsieve_dashboard.html
```

### 4. Drop-In PyTorch Integration

```python
from adaptive_selector import (
    EmbeddingIndex, EngineConfig, MacroSelectorConfig, MicroSelectorConfig,
    RecursiveSelectionEngine, Vision2DPatchAdapter,
)

index = EmbeddingIndex(base_desc, initial_clusters=24)
adapter = Vision2DPatchAdapter(patch_size=16)
engine = RecursiveSelectionEngine(
    index=index,
    adapter=adapter,
    config=EngineConfig(
        macro=MacroSelectorConfig(epsilon_explore=0.08),
        micro=MicroSelectorConfig(keep_ratio=0.55, scaffold_ratio=0.25),
    ),
)
sampler = engine.make_batch_sampler(batch_size=64, num_steps=500)
# After training, export actionable cluster-level waste diagnostics:
audit = engine.export_audit_report()
```

### 5. Launch the Open-Source Website & Live REST API

```bash
pip install -e ".[api]"
uvicorn adaptive_selector.api.server:app --host 127.0.0.1 --port 8080 --reload
```

Then open:
- **`http://127.0.0.1:8080/`** — Home & Live Interactive Tier-2 Patch Sieve Studio
- **`http://127.0.0.1:8080/research`** — Research Paper Overview, Figures & BibTeX
- **`http://127.0.0.1:8080/api`** — Open-Source API Reference & Live Tier-1 Macro Playground
- **`http://127.0.0.1:8080/api/docs`** — Interactive OpenAPI / Swagger UI

Call the local or self-hosted API from any script with the zero-dependency `TwinSieveClient`:

```python
from adaptive_selector import TwinSieveClient

client = TwinSieveClient(base_url="http://127.0.0.1:8080")
session = client.create_session(name="vit-b16-run", base_descriptors=base_desc)
batch = client.sample_batch(session["session_id"], batch_size=64)
client.observe(session["session_id"], batch["batch_ids"], losses=step_losses)
audit = client.get_audit_report(session["session_id"])

# Or score active ViT patches for any single image:
patches = client.select_image_patches("web/samples/dolphin.png", keep_ratio=0.55)
```

### 6. Preview or Build Read the Docs Locally

```bash
pip install -e ".[docs]"
mkdocs serve            # Live preview at http://127.0.0.1:8000
mkdocs build --strict   # Static build verification (mirrors readthedocs.org)
```

Optional Docker container for self-hosting the REST API:

```bash
docker build -t twinsieve-api .
docker run -p 8000:8000 -e TWINSIEVE_API_KEY="ts_live_secret" twinsieve-api
```

---

## Future Adaptation: 3D Point Clouds & Language Models

While the empirical benchmarks in this repository and [paper/main.pdf](paper/main.pdf) focus on **2D Computer Vision**, TwinSieve interacts with training examples strictly through the [`ModalityAdapter`](src/adaptive_selector/adapters/base.py) token-bag contract:
- **3D Point Clouds & RGB-D Scenes:** Swap only the adapter to extract local surface-curvature / normal-variance superpoint descriptors paired with a sparse 3D spatial scaffold to preserve metric scene geometry across `>80%` flat floor/wall redundancy.
- **Language Models (LLMs):** Map Tier 1 to lightweight lexical-structure sequence deduplication/filtering and Tier 2 to active span budgeting (prototype adapter available in [`src/adaptive_selector/adapters/text_llm.py`](src/adaptive_selector/adapters/text_llm.py); full billion-parameter LLM evaluation remains future work).

---

## Repository Structure

```text
├── index.html, research.html, api.html  # Open-source 3-page website (Home, Research, API & SDK)
├── web/                                 # Design tokens, live frontend JS, and CIFAR-100 samples
├── .readthedocs.yaml, mkdocs.yml        # Read the Docs build configuration (MkDocs Material + mkdocstrings)
├── docs_rtd/                            # Read the Docs documentation source & figures
├── paper/                               # arXiv-ready LaTeX paper, PDF, and 4 publication figures
├── docs/                                # Architecture specification & Kaggle T4 quickstart
├── demo/                                # Interactive HTML wall-clock benchmark dashboard
├── runs/kaggle_t4_v3/                   # Verified Tesla T4 JSON benchmark logs (reproducibility)
├── src/adaptive_selector/               # Core TwinSieve PyTorch SDK, adapters, client & FastAPI server
├── experiments/                         # Stress tests, ViT-B/16 adaptation, dashboard & plot builders
├── scripts/                             # CVPR figure generator & Kaggle CLI kernel bundler
└── tests/                               # Unit, mathematical-invariant & REST API tests (14/14 passing)
```

## Citation

```bibtex
@misc{giji2026twinsieve,
  title     = {TwinSieve: Teacher-Free Two-Tier Data Selection for Compute-Efficient Vision Training},
  author    = {Giji, Nikhil Francis},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25288985},
  url       = {https://doi.org/10.5281/zenodo.25288985}
}
```
