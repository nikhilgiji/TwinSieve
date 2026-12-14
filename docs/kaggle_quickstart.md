# Kaggle Free-Tier GPU CLI Workflow

Push and execute the real-world **TwinSieve** vision benchmark suite directly on Kaggle Free-Tier GPU (NVIDIA Tesla T4) from your local terminal using the official Kaggle CLI.

## 1. Build Self-Contained Kernel Bundle (~80 KB)

Packs `pyproject.toml`, `src/`, `experiments/`, and `tests/` into `kaggle_kernel/` (`enable_gpu: true`, `enable_internet: true`, `is_private: true`):

```bash
.venv/bin/python scripts/build_kaggle_kernel.py --username <your-kaggle-username> --budget-sec 90
```

## 2. Push & Run on Kaggle GPU

```bash
.venv/bin/kaggle kernels push -p kaggle_kernel
```

This runs the verified vision benchmarks under strict end-to-end wall-clock GPU seconds:
1. **Pretrained 224×224 `ViT-B/16` (86M params, 196 tokens, 120s T4 FP16)** — CIFAR-100 upscaled under 10× long-tail skew, near-duplicates, and corrupted uploads.
2. **Real CIFAR-100 Stress (From Scratch, 90s T4)** — 16.1% corrupted noise, 19.4% near-duplicates, 10× long-tail imbalance.
3. **100% Clean Balanced CIFAR-100 (From Scratch, 90s T4)** — Zero-regression check (`0%` noise, `0%` duplicates).

## 3. Monitor Status & Pull Verified Results Back Locally

```bash
# Check run status (QUEUED -> RUNNING -> COMPLETE)
.venv/bin/kaggle kernels status <your-kaggle-username>/resel-adaptive-selector-benchmarks

# Download JSON logs and Pareto plots once COMPLETE
.venv/bin/kaggle kernels output <your-kaggle-username>/resel-adaptive-selector-benchmarks -p runs/kaggle_t4_v3

# Regenerate CVPR figures and interactive HTML dashboard locally
.venv/bin/python scripts/generate_cvpr_figures.py
.venv/bin/python experiments/build_pm_dashboard.py \
  --inputs runs/kaggle_t4_v3/cifar100_stress.json runs/kaggle_t4_v3/cifar100_clean.json \
  --vfm-glob "runs/kaggle_t4_v3/vfm_*.json" \
  --out demo/twinsieve_dashboard.html
open demo/twinsieve_dashboard.html
```
