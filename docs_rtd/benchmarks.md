# Benchmarks & Reproducibility

Every preliminary v1 benchmark below executed on a single **NVIDIA Tesla T4 GPU** (`seed=42`) on **CIFAR-100-derived configurations** under fixed wall-clock budgets. Raw JSON outputs are archived under [`runs/kaggle_t4_v3/`](https://github.com/nikhilgiji/TwinSieve/tree/main/runs/kaggle_t4_v3) and documented in the **Zenodo v1 Technical Report** ([DOI: 10.5281/zenodo.25288985](https://doi.org/10.5281/zenodo.25288985)).

!!! warning "V1 Scope & Audit Caveats"
    - All three V1 suites derive from **CIFAR-100** (`seed=42`) under controlled synthetic corruptions (random-pixel noise & Class-0 Gaussian-jitter duplicates) rather than three independent datasets or organic human label noise.
    - On Suite 1 (`120s` ViT-B/16), `TwinSieve-Full` reaches `76.40%` at `80.1s` (linearly interpolated crossing of Uniform's `76.70%` at `~85.1s`, exact observed match at `120s`); epoch-wise `InfoBatch*` did not finish epoch 1 in `386` steps (`< 476`), and V1 `StaticSemDeDup†` used centroid-distance truncation on unstandardized descriptors.
    - On Suites 2 & 3, shared base descriptor extraction (`index_sec`: `5.84s` Stress / `1.29s` Clean) ran pre-loop outside the `90s` training loop. EMA forward passes are included inside total 120s/90s wall-clock budgets, while `Sel. Ovh.` measures selector steps only.
    - Multi-seed Gate A ablations (adding `FaithfulSemDeDup`, random patch dropping, and a frozen `45k/5k` train/val split) are in active development for V2.

---

## Wall-Clock Pareto Frontiers

![Strict End-to-End Wall-Clock Pareto Curves](assets/fig2_pareto_suites.png)

### Suite 1: 224x224 Pretrained `ViT-B/16` (86M, 196 Tokens, 120s T4)

CIFAR-100 upscaled to `224x224` with `10x` long-tail skew, `16.3%` random-pixel noise, and `19.4%` near-duplicates (FP16 AMP).

| Method | 40s Top-1 | 80s Top-1 | 120s Top-1 | Tail Acc | Worst-10% | Steps | Noise % | Dup % | Sel. Ovh. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform Random | 65.20% | 73.15% | 76.70% | 67.00% | 50.0% | 385 | 16.3% | 19.4% | 0.00% |
| InfoBatch* (ICLR '24) | 65.20% | 73.40% | 76.70% | 67.00% | 50.0% | 386 | 16.3% | 19.4% | 0.00% |
| Static SemDeDup† | 69.00% | 73.60% | 76.65% | 67.20% | 49.5% | 384 | 15.8% | 16.9% | 0.00% |
| **TwinSieve-Full (v1)** | **70.00%** | **76.40%** | **78.80% (+2.1)** | **71.20% (+4.2)** | **55.0% (+5.0)** | **600 (+56%)** | **0.91% (18x)** | **2.4% (8.1x)** | **4.17%** |

### Suite 2: Real CIFAR-100 Stress (From Scratch, 90s T4)

4-layer Patch-ViT trained from scratch (`M = 30,425`, `16.1%` noise, `19.4%` duplicates, `10x` long-tail skew). TwinSieve-Full surpasses 90s of every baseline in `~51s` (`~1.8x` wall-clock speedup).

| Method | Val Top-1 | Tail Acc | Steps (90s) | Noise % | Dup % | Setup | Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform Random | 26.95% | 9.44% | 3,120 | 16.1% | 19.4% | 0.00s | 0.00% |
| Raw-Loss Mining | 20.77% | 10.44% | 2,945 | 49.6% | 2.8% | 0.00s | 0.00% |
| InfoBatch (ICLR '24) | 27.24% | 9.20% | 3,029 | 21.2% | 13.5% | 0.00s | 0.00% |
| Static SemDeDup | 27.08% | 11.56% | 3,023 | 16.1% | 17.1% | 0.17s | 0.00% |
| TwinSieve-Macro (Tier 1) | 29.13% | 13.00% | 2,812 | 0.73% (22x) | 2.2% (8.7x) | 0.35s | 5.44% |
| **TwinSieve-Full (Tier 1+2)** | **30.87% (+3.9)** | **13.76% (+4.3)** | **4,005 (+28%)** | **0.50% (32x)** | **2.2% (8.9x)** | **0.34s** | **17.48%** |

### Suite 3: 100% Clean Balanced CIFAR-100 (Zero-Regression Check, 90s T4)

`M = 50,000`, `0%` noise, `0%` near-duplicates.

| Method | Val Top-1 | Tail Acc | Steps (90s) | Delta vs Uniform |
| :--- | :---: | :---: | :---: | :---: |
| Uniform Random | 35.92% | 38.60% | 3,013 | 0.00 pts |
| Raw-Loss Mining | 24.19% | 24.16% | 2,878 | -11.73 pts |
| InfoBatch (ICLR '24) | 35.30% | 36.80% | 3,033 | -0.62 pts |
| Static SemDeDup | 33.99% | 35.48% | 3,021 | -1.93 pts |
| TwinSieve-Macro (Tier 1) | 34.54% | 35.80% | 2,791 | -1.38 pts |
| **TwinSieve-Full (Tier 1+2)** | **37.09% (#1)** | **38.44%** | **3,955 (+31%)** | **+1.17 pts** |

![Data Waste Rejection and Group Robustness](assets/fig3_diagnostics_robustness.png)

---

## Reproducing Locally or on Free-Tier Kaggle T4

### 1. Run Unit & API Test Suite

```bash
pip install -e ".[api,dev]"
pytest -v
```

### 2. Fast Local Stress Benchmark (CPU / MPS / GPU)

```bash
python experiments/phase1_stress_test.py --dataset synthetic --budget-sec 12
```

### 3. Regenerate Paper Figures & Benchmark Dashboard

```bash
python scripts/generate_cvpr_figures.py

python experiments/build_pm_dashboard.py \
  --inputs runs/kaggle_t4_v3/cifar100_stress.json runs/kaggle_t4_v3/cifar100_clean.json \
  --vfm-glob "runs/kaggle_t4_v3/vfm_*.json" \
  --out demo/twinsieve_dashboard.html
```

For full free-tier Kaggle T4 execution instructions, see [`docs/kaggle_quickstart.md`](https://github.com/nikhilgiji/TwinSieve/blob/main/docs/kaggle_quickstart.md).

---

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
