# Benchmarks & Reproducibility

Every preliminary v1 benchmark below executed on a single **NVIDIA Tesla T4 GPU** (`seed=42`) on **CIFAR-100-derived configurations** under fixed wall-clock budgets. Raw JSON outputs are archived under [`runs/kaggle_t4_v3/`](https://github.com/nikhilgiji/TwinSieve/tree/main/runs/kaggle_t4_v3) and documented in the **Zenodo v1 Technical Report** ([DOI: 10.5281/zenodo.25288985](https://doi.org/10.5281/zenodo.25288985)).

!!! warning "V1 Scope & Audit Caveats"
    - All three V1 suites derive from **CIFAR-100** (`seed=42`) under controlled synthetic corruptions (random-pixel noise & Class-0 Gaussian-jitter duplicates) rather than three independent datasets or organic human label noise.
    - On Suite 1 (`120s` ViT-B/16), `TwinSieve-Full` reaches `76.40%` at `80.1s` (linearly interpolated crossing of Uniform's `76.70%` at `~85.1s`, exact observed match at `120s`); epoch-wise `InfoBatch*` did not finish epoch 1 in `386` steps (`< 476`), and V1 `StaticSemDeDup†` used centroid-distance truncation on unstandardized descriptors.
    - On Suites 2 & 3, shared base descriptor extraction (`index_sec`: `5.84s` Stress / `1.29s` Clean) ran pre-loop outside the `90s` training loop. EMA forward passes are included inside total 120s/90s wall-clock budgets, while `Sel. Ovh.` measures selector steps only.
    - All four v1.0/v1.1 suites below derive from **CIFAR-100** under controlled synthetic corruptions (random-pixel noise & Class-0 Gaussian-jitter duplicates). Version **v1.1** resolves the single-seed, split-leakage, synchronization, and baseline-fidelity caveats via **81 controlled 3-seed runs** below; organic human label noise (`CIFAR-100N`) and native `224×224` benchmarks remain for V2.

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

## Multi-Seed Controlled Audit (81 Synchronized Tesla T4 Runs — v1.1)

Version **v1.1** adds an **81-run, 3-paired-seed synchronized CUDA-event benchmark** (`seeds = 42, 43, 44`, frozen `45,000/5,000` CIFAR-100 split + held-out `10,000` official test split, with descriptor setup & separated EMA probe latency strictly charged inside the wall-clock budget).

![81-Run Multi-Seed Gate A Controlled Ablations](assets/fig5_multiseed_gate_a.png)

### Gate A Suite A: From-Scratch `CompactPatchViT` (54 Runs, `120s` T4, 3 Seeds)

| Method (`3 Seeds`, `120s` T4 `CompactPatchViT`) | Stress Val Top-1 | Stress Val Tail | Stress Test Top-1 | Stress AUC | Stress TTT | Clean Val Top-1 | Clean Test Top-1 | Sel% (Stress) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0` Uniform Full | `27.41 ± 0.40%` | `9.87 ± 0.80%` | `28.83 ± 0.56%` | `19.06` | `120.0s` (ref) | `36.18 ± 0.82%` | `37.39%` | `0.6%` |
| `B1` InfoBatch | `27.37 ± 0.53%` | `10.11 ± 0.53%` | `28.42 ± 0.41%` | `18.96` | censored | `35.68 ± 0.57%` | `37.10%` | `0.8%` |
| `B2` FaithfulSemDeDup | `28.81 ± 0.45%` | `11.79 ± 0.51%` | `30.04 ± 0.51%` | `20.57` | `95.1s` | `36.20 ± 0.13%` | `37.46%` | `1.1%` |
| `A1` Macro Full | `28.73 ± 0.59%` | `11.33 ± 1.66%` | `30.12 ± 0.56%` | `21.07` | `88.5s` | `35.80 ± 0.45%` | `37.49%` | `10.7%` |
| `A2` Uniform + PatchDropout | `29.48 ± 0.46%` | `12.43 ± 0.48%` | `30.27 ± 0.08%` | `21.19` | `87.6s` | **`39.11 ± 0.69%`** | **`40.14%`** | `3.2%` |
| **`A5` Macro + PatchDropout** | **`30.37 ± 0.61%`** | **`14.45 ± 0.49%`** | **`31.33 ± 0.45%`** | **`22.66`** | **`69.9s (1.72×)`** | `37.93 ± 0.69%` | `38.99%` | `15.6%` |
| `A6` Macro + Static Sobel | `28.99 ± 0.63%` | `12.72 ± 0.17%` | `29.65 ± 0.48%` | `21.71` | `86.7s` | `36.65 ± 0.86%` | `37.62%` | `20.7%` |
| `A7` Full V1 (Learned Micro) | `29.82 ± 0.27%` | `12.99 ± 0.21%` | `30.82 ± 0.27%` | `22.23` | `76.0s` | `37.71 ± 0.62%` | `38.79%` | `24.4%` |
| `A7b` Learned Micro (No Aux) | `30.25 ± 0.49%` | `12.99 ± 0.62%` | `30.81 ± 0.41%` | `22.09` | `80.5s` | `37.56 ± 0.25%` | `38.84%` | `24.4%` |

### Gate A Suite B: Pretrained `224×224` `ViT-B/16` Stress (27 Runs, `270s` T4, 3 Seeds)

| Method (`3 Seeds`, `270s` T4 `ViT-B/16`) | `30s` Val | `120s` Val | `270s` Val | `10k` Test | Test Tail | Test W10% | AUC | Noise % | Dup % | EMA Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0` Uniform Full (`100%`) | `59.24%` | `75.31%` | `80.34 ± 0.27%` | `80.29 ± 0.49%` | `72.89%` | `58.87%` | `70.18` | `16.13%` | `19.33%` | `0.00s` |
| `B1` InfoBatch (multi-epoch) | `59.25%` | `74.93%` | `80.32 ± 0.42%` | `80.48 ± 0.27%` | `72.95%` | `58.13%` | `69.93` | `19.92%` | `17.26%` | `0.00s` |
| `B2` FaithfulSemDeDup (`100%`) | `63.59%` | `75.74%` | `80.85 ± 0.33%` | `80.66 ± 0.36%` | `73.56%` | `59.30%` | `71.33` | `20.04%` | **`0.85%`** | `0.00s` |
| **`A1` Macro Full (`100%`)** | `64.15%` | `76.76%` | **`81.15 ± 0.19%`** | **`80.87 ± 0.20%`** | **`73.71%`** | `60.53%` | **`71.88`** | `0.80%` | `2.41%` | `19.05s` |
| `A2` Uniform + PatchDrop (`55%`) | `61.43%` | `75.12%` | `79.91 ± 0.33%` | `79.89 ± 0.36%` | `73.15%` | `58.63%` | `70.33` | `16.13%` | `19.37%` | `0.00s` |
| **`A5` Macro + PatchDrop (`55%`)** | `66.14%` | **`76.93%`** | `80.35 ± 0.35%` | `80.50 ± 0.17%` | `73.67%` | `58.87%` | `71.64` | `0.62%` | `2.48%` | `18.68s` |
| `A6` Macro + Static Sobel (`55%`) | `64.84%` | `76.47%` | `79.67 ± 0.16%` | `79.83 ± 0.13%` | `71.36%` | **`61.20%`** | `71.37` | **`0.60%`** | `2.49%` | `18.43s` |
| `A7` Full V1 Learned (`55%`) | `65.94%` | `76.34%` | `79.64 ± 0.28%` | `80.20 ± 0.07%` | `72.45%` | `58.53%` | `71.70` | `0.62%` | `2.45%` | `18.64s` |
| `A7b` Learned No-Aux (`55%`) | **`66.51%`** | `76.71%` | `79.96 ± 0.26%` | `80.20 ± 0.01%` | `72.47%` | `57.63%` | `71.81` | `0.61%` | `2.43%` | `18.55s` |

!!! note "Key Audit Discoveries & Verified Systems Fixes"
    - **Tier-1 Macro wins across seeds and backbones:** `A5` leads every Stress metric on `CompactPatchViT` (`1.72×` faster TTT, `+4.58` pts Tail), and `A1` finishes `#1` on 270s `ViT-B/16` (`81.15%` Val / `80.87%` Test / `73.71%` Test Tail / `64.00%` Val Worst-10% / `71.88` AUC, `20.2×` noise cut while `InfoBatch` and `FaithfulSemDeDup` amplify noise).
    - **Retirement of V1's learned Sobel+MLP scorer & `~150s` crossover:** On both backbones, `A7`/`A7b` lost to zero-overhead `PatchDropout` (`-0.55` to `-0.71` pts) and is retired. On `ViT-B/16`, fixed 55% token dropping sprints `+6.90` pts ahead at `30s` before hitting a `-0.80` pt ceiling after `150s`.
    - **Verified systems fixes (`28/28` tests passing):** Vectorized Tier-1 `observe()` (`3.16×–4.39×` faster) and [`SharedStemEMAWrapper`](reference/config-adapters.md#sharedstememawrapper) (`66.44%` fewer EMA parameters on `ViT-B/16` at `3.66e-6` max logit diff).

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
