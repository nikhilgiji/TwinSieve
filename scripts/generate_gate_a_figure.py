"""Generate publication-grade Figure 5 from the 81-run 3-seed Gate A Tesla T4 JSON logs.

Panel (a): Pretrained 224x224 ViT-B/16 (270s, 3 paired seeds) wall-clock trajectories showing
           the ~150s sparse-to-dense token crossover (A5 leads early by +6.9 pts -> A1 wins at 270s).
Panel (b): From-scratch CompactPatchViT (120s, 3 paired seeds) Stress Val Top-1 & Tail ablation
           showing A5 (Macro + PatchDropout) beating V1's learned scorer (A7/A7b), Sobel (A6),
           PatchDropout alone (A2), FaithfulSemDeDup (B2), InfoBatch (B1), and Uniform (A0).
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VIT_DIR = ROOT / "research" / "results" / "gate_a_focused_vitb16" / "results_gate_a_focused_vitb16"
C100_DIR = ROOT / "research" / "results" / "gate_a_focused_cifar100" / "results_gate_a_focused_cifar100"
OUT_PNG = ROOT / "paper" / "media" / "fig5_multiseed_gate_a.png"


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # ------------------------------------------------------------------
    # Panel (a): 3-seed ViT-B/16 (270s) Sparse-to-Dense Crossover Curve
    # ------------------------------------------------------------------
    vit_by_m = defaultdict(list)
    for f in sorted(glob.glob(str(VIT_DIR / "*.json"))):
        d = json.load(open(f))
        vit_by_m[d["method"]].append(d)

    times = np.array([30, 60, 90, 120, 150, 180, 210, 240, 270], dtype=float)
    series = [
        ("a1_macro_full", "A1: Macro Full (100% tok) — 81.15%", "#1B6B4F", "-", 2.4, "o", 4.5),
        ("a5_macro_random_patch", "A5: Macro + PatchDrop (55%) — 80.35%", "#2563EB", "-", 2.2, "s", 4.2),
        ("b2_faithful_semdedup", "B2: FaithfulSemDeDup (100%) — 80.85%", "#7C3AED", "-.", 1.7, "^", 3.8),
        ("a7_macro_learned_micro", "A7: V1 Learned Micro (55%) — 79.64%", "#D97706", "--", 1.7, "D", 3.5),
        ("a0_uniform_full", "A0: Uniform Full (100%) — 80.34%", "#475569", "--", 1.6, None, 0),
        ("b1_infobatch", "B1: InfoBatch (100%) — 80.32%", "#DC2626", ":", 1.6, None, 0),
    ]

    for key, label, color, ls, lw, marker, ms in series:
        runs = vit_by_m[key]
        mat = np.array([[r["history"][i]["val_top1"] for i in range(len(times))] for r in runs])
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)
        ax1.plot(times, mean, label=label, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=ms)
        ax1.fill_between(times, mean - std, mean + std, color=color, alpha=0.11, linewidth=0)

    # Highlight the ~150s sparse-to-dense crossover
    ax1.axvspan(145, 165, color="#FDE68A", alpha=0.35, zorder=0)
    ax1.axvline(155, color="#B45309", linestyle=":", linewidth=1.2, alpha=0.85)
    ax1.text(
        143,
        69.2,
        "Sparse-to-Dense\nCrossover (~150s)",
        fontsize=8.0,
        fontweight="bold",
        color="#92400E",
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#F59E0B", lw=0.7),
    )

    # Callout annotations
    ax1.annotate(
        "A5 early sprint:\n+6.90 pts vs A0 (30s)",
        xy=(30, 66.14),
        xytext=(52, 60.4),
        fontsize=7.8,
        fontweight="bold",
        color="#1D4ED8",
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#93C5FD", lw=0.7),
    )
    ax1.annotate(
        "A1 #1 overall: 81.15%\n(fixed 55% hits ceiling)",
        xy=(270, 81.15),
        xytext=(172, 81.65),
        fontsize=7.8,
        fontweight="bold",
        color="#14532D",
        arrowprops=dict(arrowstyle="->", color="#1B6B4F", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#6EE7B7", lw=0.7),
    )

    ax1.set_title("(a) Pretrained 224×224 ViT-B/16 (n=3 Seeds, 270s T4 Stress)")
    ax1.set_xlabel("Synchronized Wall-Clock Budget (seconds, setup + EMA inside budget)")
    ax1.set_ylabel("Held-Out Validation Top-1 Accuracy (%)")
    ax1.set_xlim(22, 278)
    ax1.set_ylim(58.0, 83.4)
    ax1.set_xticks(times)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel (b): 3-seed CompactPatchViT (120s Stress) Gate A Ablations
    # ------------------------------------------------------------------
    c100_by_m = defaultdict(list)
    for f in sorted(glob.glob(str(C100_DIR / "*.json"))):
        d = json.load(open(f))
        if d["regime"] == "stress":
            c100_by_m[d["method"]].append(d)

    order = [
        ("a0_uniform_full", "A0\nUniform"),
        ("b1_infobatch", "B1\nInfoBatch"),
        ("b2_faithful_semdedup", "B2\nSemDeDup"),
        ("a1_macro_full", "A1\nMacro"),
        ("a2_uniform_random_patch", "A2\nPatchDrop"),
        ("a6_macro_static_sobel", "A6\nM+Sobel"),
        ("a7_macro_learned_micro", "A7\nV1 Full"),
        ("a7b_macro_learned_no_aux", "A7b\nNo-Aux"),
        ("a5_macro_random_patch", "A5\nM+PatchDrop"),
    ]

    x = np.arange(len(order))
    width = 0.38
    v1_means, v1_stds, vt_means, vt_stds = [], [], [], []
    for key, _ in order:
        rs = c100_by_m[key]
        v1 = [r["val_top1"] for r in rs]
        vt = [r["val_tail_acc"] for r in rs]
        v1_means.append(float(np.mean(v1)))
        v1_stds.append(float(np.std(v1)))
        vt_means.append(float(np.mean(vt)))
        vt_stds.append(float(np.std(vt)))

    colors_top1 = ["#94A3B8"] * (len(order) - 1) + ["#1B6B4F"]
    colors_tail = ["#CBD5E1"] * (len(order) - 1) + ["#2563EB"]
    # Highlight V1 Full (A7) in amber to contrast Gate A failure against A5
    colors_top1[6] = "#F59E0B"
    colors_tail[6] = "#FCD34D"

    b1 = ax2.bar(
        x - width / 2,
        v1_means,
        width,
        yerr=v1_stds,
        capsize=2.5,
        color=colors_top1,
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Val Top-1 (mean ± std)",
    )
    b2 = ax2.bar(
        x + width / 2,
        vt_means,
        width,
        yerr=vt_stds,
        capsize=2.5,
        color=colors_tail,
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Val Tail-25% (mean ± std)",
    )

    # Numeric labels on top of A5 and A7 bars
    for idx_hi, txt_col in [(8, "#14532D"), (6, "#B45309")]:
        ax2.text(
            x[idx_hi] - width / 2,
            v1_means[idx_hi] + v1_stds[idx_hi] + 0.55,
            f"{v1_means[idx_hi]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color=txt_col,
        )
    ax2.text(
        x[8] + width / 2 + 0.05,
        vt_means[8] + vt_stds[8] + 0.65,
        f"{vt_means[8]:.1f}%",
        ha="center",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color="#1D4ED8",
    )

    # Reference dashed line for A0 Uniform Top-1
    ax2.axhline(v1_means[0], color="#475569", linestyle="--", linewidth=1.0, alpha=0.75)
    ax2.text(
        0.02,
        v1_means[0] + 0.9,
        "A0 Uniform (27.41%)",
        fontsize=7.1,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
    )

    ax2.annotate(
        "Gate A Winner: 1.72× faster TTT (69.9s)\nbeats A7 (+0.55) & A2 (+0.89)",
        xy=(8 - width / 2, 32.9),
        xytext=(3.2, 35.4),
        fontsize=7.5,
        fontweight="bold",
        color="#14532D",
        arrowprops=dict(arrowstyle="->", color="#1B6B4F", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#6EE7B7", lw=0.7),
    )

    ax2.set_title("(b) From-Scratch CIFAR-100 Stress (n=3 Seeds, 120s T4)")
    ax2.set_ylabel("Held-Out Validation Accuracy (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=7.3)
    ax2.set_ylim(0, 40.2)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CBD5E1")

    fig.tight_layout(pad=1.3)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
