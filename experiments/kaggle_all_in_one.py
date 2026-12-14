"""All-in-One Kaggle 2x T4 / Local MPS Real-World Proof Suite for ReSel.

Runs the complete bulletproof real-world evidence battery and outputs structured JSON logs
for both the 3-page PM Memo (`docs/pm_product_memo.md`) and the Interactive Dashboard
(`experiments/build_pm_dashboard.py`):

  1. Real CIFAR-100 Stress Benchmark (30% duplicates + 25% noise + 10x long-tail skew)
  2. Real CIFAR-100 Clean Benchmark (0% noise, 0% duplicates -> zero-regression proof!)
  3. Real ViT-MAE Self-Supervised Pre-Training on CIFAR-100 (Regime A SSL proof)
  4. Optional Real LLM LoRA SFT on noisy/duplicated Alpaca (Cross-Modal proof on Kaggle GPU)

Usage on M5 Pro (MPS, ~12 min for Stages 1 & 2):
    python experiments/kaggle_all_in_one.py --budget-sec 90 --skip-llm

Usage on Kaggle Free-Tier T4 GPU (~25 min for full multi-modal battery):
    python experiments/kaggle_all_in_one.py --budget-sec 180 --amp
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}\n", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Run full real-world ReSel V3 GPU benchmark battery.")
    p.add_argument("--budget-sec", type=float, default=90.0, help="Wall-clock seconds per method")
    p.add_argument("--vfm-budget-sec", type=float, default=120.0, help="Wall-clock seconds per method for 224x224 ViT-B/16 VFM")
    p.add_argument("--data-root", type=str, default="data", help="Dataset download cache directory (use /tmp/resel_data on Kaggle)")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--skip-vfm", action="store_true")
    p.add_argument("--skip-llm", action="store_true")
    p.add_argument("--out-dir", type=str, default="runs/portfolio_suite")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    # 1. Real CIFAR-100 Multi-Stress Benchmark (with Cosine LR + RandomCrop + Dropout + Pareto history)
    stress_json = str(out / "cifar100_stress.json")
    run_cmd([
        py, "experiments/phase1_stress_test.py",
        "--dataset", "cifar100",
        "--data-root", args.data_root,
        "--regime", "stress",
        "--budget-sec", str(args.budget_sec),
        "--device", args.device,
        "--out-json", stress_json,
    ])

    # 2. Real CIFAR-100 Clean Zero-Regression Benchmark
    clean_json = str(out / "cifar100_clean.json")
    run_cmd([
        py, "experiments/phase1_stress_test.py",
        "--dataset", "cifar100",
        "--data-root", args.data_root,
        "--regime", "clean",
        "--budget-sec", str(args.budget_sec),
        "--device", args.device,
        "--out-json", clean_json,
    ])

    # Build intermediate dashboard right after Vision Stress + Clean so it always exists
    run_cmd([
        py, "experiments/build_pm_dashboard.py",
        "--inputs", stress_json, clean_json,
        "--out", "demo/resel_dashboard.html",
    ])

    # 3. Real 224x224 Pretrained Vision Foundation Model Post-Training (ViT-B/16, 86M params, 196 tokens)
    if not args.skip_vfm:
        for method in ["uniform", "infobatch", "static_semdedup", "resel_full"]:
            cmd = [
                py, "experiments/phase3_vfm_adapt.py",
                "--dataset", "cifar100_224",
                "--data-root", args.data_root,
                "--method", method,
                "--micro-keep-ratio", "0.55",
                "--budget-sec", str(args.vfm_budget_sec),
                "--eval-every-sec", str(max(30.0, args.vfm_budget_sec / 3.0)),
                "--device", args.device,
                "--out-json", str(out / f"vfm_{method}.json"),
            ]
            if args.amp:
                cmd.append("--amp")
            run_cmd(cmd)

    # 4. Cross-Modal 360M LLM LoRA SFT Proof (native PyTorch LoRA + upgraded TextLLMAdapter)
    if not args.skip_llm:
        for method in ["uniform", "infobatch", "resel_macro"]:
            cmd = [
                py, "experiments/phase4_llm_sft.py",
                "--method", method,
                "--budget-sec", str(max(120.0, args.budget_sec * 1.33)),
                "--device", args.device,
                "--out-json", str(out / f"llm_sft_{method}.json"),
            ]
            if args.amp:
                cmd.append("--amp")
            run_cmd(cmd)

    # 5. Auto-build the Interactive PM Dashboard from verified real-world JSON logs
    dash_cmd = [
        py, "experiments/build_pm_dashboard.py",
        "--inputs", stress_json, clean_json,
        "--out", "demo/resel_dashboard.html",
    ]
    if not args.skip_vfm:
        dash_cmd.extend(["--vfm-glob", str(out / "vfm_*.json")])
    if not args.skip_llm:
        dash_cmd.extend(["--llm-glob", str(out / "llm_sft_*.json")])
    run_cmd(dash_cmd)
    print("\n=== ALL PORTFOLIO ARTIFACTS GENERATED! Open demo/resel_dashboard.html in your browser. ===")


if __name__ == "__main__":
    main()
