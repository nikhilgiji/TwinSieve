"""Generate publication-grade CVPR figures for TwinSieve from verified Kaggle T4 V3 logs
and real Vision2DPatchAdapter + MicroPatchSelector execution on CIFAR-100 images."""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_twinsieve")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from adaptive_selector.adapters.vision_2d import Vision2DPatchAdapter
from adaptive_selector.config import MicroSelectorConfig
from adaptive_selector.core.micro_scorer import MicroPatchSelector

RUNS_DIR = ROOT / "runs" / "kaggle_t4_v3"
PAPER_MEDIA = ROOT / "paper" / "media"
DEMO_DIR = ROOT / "demo"
PAPER_MEDIA.mkdir(parents=True, exist_ok=True)
DEMO_DIR.mkdir(parents=True, exist_ok=True)

# Global CVPR publication styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "twinsieve_full": "#1D4ED8",   # Royal Blue (hero)
    "twinsieve_macro": "#059669",  # Emerald (Tier 1 only)
    "uniform": "#475569",          # Slate
    "infobatch": "#D97706",        # Amber
    "static_semdedup": "#7C3AED",  # Violet
    "raw_loss": "#DC2626",         # Crimson
}

LABELS = {
    "resel_full": "TwinSieve-Full (Tier 1+2)",
    "resel_macro": "TwinSieve-Macro (Tier 1)",
    "uniform": "Uniform Random",
    "infobatch": "InfoBatch (ICLR '24)",
    "static_semdedup": "Static SemDeDup",
    "raw_loss": "Raw-Loss Mining",
}


def load_json(name: str) -> dict:
    with open(RUNS_DIR / name, "r") as f:
        return json.load(f)


# =============================================================================
# FIGURE 1: CVPR Teaser & Closed-Loop Architecture Diagram
# =============================================================================
def build_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, title, lines, title_color="#0F172A", lw=1.3, title_size=8.8, body_size=7.4):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h - 0.16, title,
            ha="center", va="top", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=3
        )
        if lines:
            body = "\n".join(lines)
            ax.text(
                x + w / 2, y + h - 0.44, body,
                ha="center", va="top", fontsize=body_size, color="#334155",
                linespacing=1.32, zorder=3
            )

    def arrow(x1, y1, x2, y2, color="#334155", lw=1.5, rad=0.0, ls="-", label=None, lx=0, ly=0, lcolor="#334155"):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6,head_width=3.5",
            color=color, linewidth=lw, linestyle=ls, zorder=4
        )
        ax.add_patch(a)
        if label:
            ax.text(
                lx, ly, label, ha="center", va="center",
                fontsize=7.2, fontweight="bold", color=lcolor,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
                zorder=5
            )

    # Top title strip inside diagram
    ax.text(
        5.75, 4.24,
        "TwinSieve: Teacher-Free Two-Tier Co-Evolving Data Selection Loop",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0F172A"
    )

    # 1. Raw Messy Pool (Left)
    box(
        0.15, 1.35, 2.05, 2.35,
        fc="#F8FAFC", ec="#94A3B8",
        title="Raw Vision Pool  $\\mathcal{D}$",
        lines=[
            "Uncurated real uploads:",
            "• 10× long-tail skew",
            "• ~19% near-duplicates",
            "• ~16% corrupted noise",
            "• 60–90% flat background",
            "",
            "One-time base features",
            "$z_i^{(0)}$ (zero teacher)"
        ],
        title_color="#0F172A", lw=1.2
    )

    # 2. Tier 1: Macro Sieve (Middle-Left)
    box(
        2.70, 1.45, 2.95, 2.40,
        fc="#EFF6FF", ec="#1D4ED8",
        title="Sieve 1: Macro Manifold (Pre-I/O)",
        lines=[
            "1. Global Hypersphere Standardize $\\hat{z}_i$",
            "2. Deduplicated Cluster Mass:",
            "   $|c|_{\\mathrm{unique}} = \\Sigma_{i \\in c}\\, 1 / k_{\\mathrm{dup}}(i)$",
            "3. Cached Weighted Gumbel Queues",
            "4. Amortized Projector $\\psi_t \\to \\mathcal{C}_t$",
            "5. Asymmetric Discounted Mirror Descent",
            "   (velocity $\\tilde{v}_t$, uncentered rank $\\hat{\\rho}_t$)"
        ],
        title_color="#1D4ED8", lw=1.6
    )

    # 3. Tier 2: Micro Sieve (Middle-Right)
    box(
        6.10, 1.45, 2.65, 2.40,
        fc="#ECFDF5", ec="#059669",
        title="Sieve 2: Micro Patch Budget",
        lines=[
            "Vectorized patch features $u_{i,j}$",
            "(<0.1 ms Sobel / std / coords)",
            "",
            "• 25% Stratified Spatial Scaffold",
            "• 75% Active Surprise Patches $g_{\\omega_t}$",
            "• Drops 45% background tokens"
        ],
        title_color="#047857", lw=1.6
    )

    # Mini schematic 6x6 patch grid inside bottom of Tier-2 box
    gx0, gy0, cell = 6.72, 1.54, 0.135
    scaffold_cells = {(0, 0), (0, 3), (2, 1), (2, 4), (4, 0), (4, 3), (5, 5)}
    fg_cells = {(1, 2), (1, 3), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3), (3, 4), (4, 2), (4, 4)}
    for r in range(6):
        for c in range(6):
            if (r, c) in scaffold_cells:
                col = "#2563EB"
            elif (r, c) in fg_cells:
                col = "#F59E0B"
            else:
                col = "#CBD5E1"
            rect = patches.Rectangle(
                (gx0 + c * cell, gy0 + (5 - r) * cell), cell * 0.88, cell * 0.88,
                facecolor=col, edgecolor="white", linewidth=0.4, zorder=4
            )
            ax.add_patch(rect)
    ax.text(gx0 + 6 * cell + 0.08, gy0 + 0.65, "Scaffold", fontsize=6.2, color="#1D4ED8", fontweight="bold", va="center", zorder=4)
    ax.text(gx0 + 6 * cell + 0.08, gy0 + 0.42, "Surprise", fontsize=6.2, color="#B45309", fontweight="bold", va="center", zorder=4)
    ax.text(gx0 + 6 * cell + 0.08, gy0 + 0.18, "Dropped", fontsize=6.2, color="#64748B", fontweight="bold", va="center", zorder=4)

    # 4. Vision Backbone + Lagging EMA (Right)
    box(
        9.20, 1.45, 2.15, 2.40,
        fc="#FEF3C7", ec="#D97706",
        title="Vision Backbone  $\\theta_t$",
        lines=[
            "Dense ViT (e.g. ViT-B/16)",
            "Attention cut: $O(\\kappa^2 N^2 d)$",
            "────────────────",
            "Lagging Self-EMA  $\\theta_{\\mathrm{EMA}}$",
            "(fused multi-tensor update)",
            "",
            "Reducible Velocity:",
            "$\\mathcal{L}_{\\theta_{\\mathrm{EMA}}}(x) - \\mathcal{L}_{\\theta_t}(x)$"
        ],
        title_color="#B45309", lw=1.6
    )

    # Forward arrows
    arrow(2.22, 2.60, 2.67, 2.60, color="#1D4ED8", lw=1.8, label="$\\mathcal{B}_t \\sim \\pi_t$", lx=2.44, ly=2.92, lcolor="#1D4ED8")
    arrow(5.68, 2.60, 6.07, 2.60, color="#059669", lw=1.8, label="Disk I/O", lx=5.88, ly=2.92, lcolor="#047857")
    arrow(8.78, 2.60, 9.17, 2.60, color="#B45309", lw=1.8, label="$\\mathcal{M}_t$", lx=8.98, ly=2.92, lcolor="#B45309")

    # Closed-loop co-evolution feedback banner & arrows at bottom
    fb_box = FancyBboxPatch(
        (2.70, 0.16), 8.65, 0.80,
        boxstyle="round,pad=0.05,rounding_size=0.08",
        facecolor="#F1F5F9", edgecolor="#475569", linewidth=1.1, linestyle="--", zorder=2
    )
    ax.add_patch(fb_box)
    ax.text(
        7.02, 0.80,
        "2nd-Order Closed-Loop Co-Evolution (Zero External Teacher Model)",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A", zorder=3
    )
    ax.text(
        7.02, 0.44,
        "Stop-grad backbone features $\\mathrm{sg}(h_{\\theta_t})$ align projector $\\psi_t$ (every 12 steps)  •  "
        "EMA probes (every 8 steps) drive $\\pi_{t+1}$; aux patch head updates $g_{\\omega_t}$ (every 32 steps)\n"
        "Spherical 2-means splits refine frontier clusters  •  "
        "Live Data Waste Audit exported via export_audit_report()",
        ha="center", va="center", fontsize=6.6, color="#334155", linespacing=1.35, zorder=3
    )

    # Feedback connectors from Backbone down to banner and up to Sieve 1 & Sieve 2
    arrow(10.28, 1.42, 10.28, 1.00, color="#475569", lw=1.4, ls="--")
    arrow(7.42, 1.00, 7.42, 1.42, color="#059669", lw=1.4, ls="--")
    arrow(4.18, 1.00, 4.18, 1.42, color="#1D4ED8", lw=1.4, ls="--")

    # Left bottom summary badge
    badge = FancyBboxPatch(
        (0.15, 0.16), 2.05, 0.80,
        boxstyle="round,pad=0.05,rounding_size=0.08",
        facecolor="#0F172A", edgecolor="#0F172A", linewidth=1.0, zorder=2
    )
    ax.add_patch(badge)
    ax.text(
        1.175, 0.74, "V1 T4 Pilot (CIFAR-100)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=3
    )
    ax.text(
        1.175, 0.41, "+2.1–3.9 Top-1 • +5.0 worst-10%\n18–32× synth. noise cut • +1.17 clean",
        ha="center", va="center", fontsize=6.3, color="#CBD5E1", linespacing=1.32, zorder=3
    )

    fig.savefig(PAPER_MEDIA / "fig1_architecture.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig1_architecture.png")


# =============================================================================
# FIGURE 2: 3-Panel Wall-Clock Pareto Frontiers (Exact Kaggle T4 V3 Data)
# Plus clean single-panel exports for the 3-page PM Memo
# =============================================================================
def _plot_vfm_panel(ax, show_legend=True):
    vfm_files = [
        ("uniform", "vfm_uniform.json", COLORS["uniform"], "--", "o", 1.7),
        ("infobatch", "vfm_infobatch.json", COLORS["infobatch"], "-.", "s", 1.7),
        ("static_semdedup", "vfm_static_semdedup.json", COLORS["static_semdedup"], ":", "^", 1.8),
        ("resel_full", "vfm_resel_full.json", COLORS["twinsieve_full"], "-", "D", 2.5),
    ]
    vfm_labels = {
        "uniform": "Uniform Random",
        "infobatch": "InfoBatch* (<1 ep.)",
        "static_semdedup": "Static SemDeDup†",
        "resel_full": "TwinSieve-Full (Tier 1+2)",
    }
    for key, fname, col, ls, mk, lw in vfm_files:
        d = load_json(fname)
        xs = [h["wall_sec"] for h in d["history"]]
        ys = [h["top1"] for h in d["history"]]
        ax.plot(xs, ys, label=vfm_labels[key], color=col, linestyle=ls, marker=mk, markersize=5.5, linewidth=lw, zorder=4 if key == "resel_full" else 3)

    # Interpolated crossing of 76.70% between (80.1s, 76.40%) and (120.0s, 78.80%) is ~85.1s
    ax.axhline(76.7, color="#94A3B8", linestyle="--", linewidth=0.9, zorder=1)
    ax.annotate(
        "Interp. ~85.1s (~1.41×)\n(80.1s: 76.40% vs 76.70%)",
        xy=(85.1, 76.7), xytext=(45.5, 77.7),
        fontsize=7.3, fontweight="bold", color="#1D4ED8",
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8),
        zorder=5
    )
    ax.annotate(
        "+2.1 pts Top-1\n+5.0 Worst-Decile",
        xy=(120.0, 78.8), xytext=(86.5, 71.0),
        fontsize=7.5, fontweight="bold", color="#047857",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.8),
        zorder=5
    )
    ax.set_title("(a) 224×224 ViT-B/16 (86M, CIFAR-100 Stress)")
    ax.set_xlabel("Wall-Clock GPU Time (s, incl. 0.99s setup & EMA)")
    ax.set_ylabel("Test-Slice Top-1 Accuracy (%)")
    ax.set_xlim(36, 124)
    ax.set_ylim(64, 80.2)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if show_legend:
        ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#E2E8F0")


def _plot_cifar_panel(ax, fname: str, title: str, annotate_speedup: bool = True, show_legend: bool = True):
    data = load_json(fname)["results"]
    order = [
        ("uniform", COLORS["uniform"], "--", "o", 1.7),
        ("raw_loss", COLORS["raw_loss"], ":", "x", 1.6),
        ("infobatch", COLORS["infobatch"], "-.", "s", 1.7),
        ("static_semdedup", COLORS["static_semdedup"], (0, (3, 1, 1, 1)), "^", 1.7),
        ("resel_macro", COLORS["twinsieve_macro"], "-", "v", 2.0),
        ("resel_full", COLORS["twinsieve_full"], "-", "D", 2.5),
    ]
    for key, col, ls, mk, lw in order:
        hist = data[key]["history"]
        xs = [h["wall_sec"] for h in hist]
        ys = [h["top1"] for h in hist]
        ax.plot(xs, ys, label=LABELS[key], color=col, linestyle=ls, marker=mk, markersize=5.0, linewidth=lw, zorder=5 if "resel" in key else 3)

    if annotate_speedup:
        ax.axhline(27.24, color="#94A3B8", linestyle="--", linewidth=0.9, zorder=1)
        ax.annotate(
            "Interp. ~52.3s loop\n(~58.1s w/ 5.8s index)",
            xy=(52.3, 27.24), xytext=(22.5, 28.4),
            fontsize=7.2, fontweight="bold", color="#1D4ED8",
            arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8),
            zorder=6
        )
        ax.set_ylim(7, 32.8)
    else:
        ax.annotate(
            "Full: +1.17 Top-1 (-0.16 Tail)\nMacro-only: -1.38 Top-1",
            xy=(90.0, 37.09), xytext=(33.0, 35.8),
            fontsize=7.1, fontweight="bold", color="#047857",
            arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.8),
            zorder=6
        )
        ax.set_ylim(11, 39.8)

    ax.set_title(title)
    ax.set_xlabel("Training-Loop Wall-Clock Time (s; excl. pre-index)")
    ax.set_xlim(20, 93)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if show_legend:
        ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#E2E8F0", fontsize=7.4)


def build_fig2_pareto() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.85))
    _plot_vfm_panel(axes[0], show_legend=True)
    _plot_cifar_panel(axes[1], "cifar100_stress.json", "(b) CIFAR-100 Stress (Synth. Noise+Dup+LT)", annotate_speedup=True, show_legend=True)
    _plot_cifar_panel(axes[2], "cifar100_clean.json", "(c) 100% Clean Balanced CIFAR-100", annotate_speedup=False, show_legend=False)
    axes[1].set_ylabel("Test Top-1 Accuracy (%)")
    axes[2].set_ylabel("Test Top-1 Accuracy (%)")
    fig.tight_layout(w_pad=1.6)
    fig.savefig(PAPER_MEDIA / "fig2_pareto_suites.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig2_pareto_suites.png")

    # Also save crisp individual TwinSieve Pareto PNGs for the 3-page PM Memo
    fig_a, ax_a = plt.subplots(figsize=(5.4, 3.5))
    _plot_vfm_panel(ax_a, show_legend=True)
    ax_a.set_title("224×224 Pretrained ViT-B/16 (86M, 196 Tokens)")
    fig_a.tight_layout()
    fig_a.savefig(DEMO_DIR / "twinsieve_vfm_pareto.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_a)

    fig_b, ax_b = plt.subplots(figsize=(5.4, 3.5))
    _plot_cifar_panel(ax_b, "cifar100_stress.json", "Real CIFAR-100 Stress (Noise + Dups + 10× LT)", annotate_speedup=True, show_legend=True)
    ax_b.set_ylabel("Validation Top-1 Accuracy (%)")
    fig_b.tight_layout()
    fig_b.savefig(DEMO_DIR / "twinsieve_cifar100_stress_pareto.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_b)
    print("Saved PM memo TwinSieve Pareto figures")


# =============================================================================
# FIGURE 3: Diagnostic Data-Waste Suppression & Worst-Group Robustness
# =============================================================================
def build_fig3_diagnostics() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.85))

    # Panel (a): Noise & Duplicate Sampled % on CIFAR-100 Stress
    stress = load_json("cifar100_stress.json")["results"]
    methods = ["raw_loss", "infobatch", "uniform", "static_semdedup", "resel_macro", "resel_full"]
    short_names = ["Raw-Loss", "InfoBatch", "Uniform", "SemDeDup", "TwinSieve\nMacro", "TwinSieve\nFull"]
    noise_vals = [stress[m]["noise_sampled_pct"] for m in methods]
    dup_vals = [stress[m]["dup_sampled_pct"] for m in methods]

    x = np.arange(len(methods))
    w = 0.36
    b1 = ax1.bar(x - w / 2, noise_vals, width=w, label="Corrupted Noise Sampled (%)", color="#DC2626", alpha=0.88, edgecolor="white")
    b2 = ax1.bar(x + w / 2, dup_vals, width=w, label="Near-Duplicates Sampled (%)", color="#7C3AED", alpha=0.85, edgecolor="white")

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%" if h >= 1 else f"{h:.2f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#991B1B")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#5B21B6")

    ax1.annotate(
        "32× Noise Cut (0.50%)\n8.9× Dup Cut (2.2%)",
        xy=(5 - w / 2, 4.2), xytext=(3.05, 33.5),
        fontsize=8.0, fontweight="bold", color="#047857",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.9),
        zorder=5
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.0)
    ax1.set_ylabel("Fraction of Training Batches (%)")
    ax1.set_ylim(0, 56.5)
    ax1.set_title("(a) Synthetic Noise & Dup Exposure (CIFAR-100 Stress)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#E2E8F0")

    # Panel (b): Worst-Decile & Tail-Class Recall Trajectory on 86M ViT-B/16
    vfm_runs = [
        ("uniform", "vfm_uniform.json", COLORS["uniform"], "--", "o"),
        ("infobatch", "vfm_infobatch.json", COLORS["infobatch"], "-.", "s"),
        ("static_semdedup", "vfm_static_semdedup.json", COLORS["static_semdedup"], ":", "^"),
        ("resel_full", "vfm_resel_full.json", COLORS["twinsieve_full"], "-", "D"),
    ]
    vfm_labels_b = {
        "uniform": "Uniform Random",
        "infobatch": "InfoBatch* (<1 ep.)",
        "static_semdedup": "Static SemDeDup†",
        "resel_full": "TwinSieve-Full (Tier 1+2)",
    }
    for key, fname, col, ls, mk in vfm_runs:
        d = load_json(fname)
        xs = [h["wall_sec"] for h in d["history"]]
        tail = [h["tail_acc"] for h in d["history"]]
        wd = [h["worst_decile_acc"] for h in d["history"]]
        lw = 2.4 if key == "resel_full" else 1.5
        ax2.plot(xs, tail, color=col, linestyle=ls, marker=mk, markersize=5.2, linewidth=lw, label=vfm_labels_b[key])
        ax2.plot(xs, wd, color=col, linestyle=ls, marker=mk, markersize=4.2, linewidth=lw * 0.85, alpha=0.68)

    # Clear band annotations separating Tail vs Worst-Decile curves
    ax2.text(121.5, 71.2, "Tail\n71.2%", fontsize=7.6, fontweight="bold", color="#1D4ED8", va="center")
    ax2.text(121.5, 55.0, "Worst-10%\n55.0%", fontsize=7.6, fontweight="bold", color="#1D4ED8", va="center")
    ax2.annotate(
        "+4.2 pts Tail Acc",
        xy=(120.0, 71.2), xytext=(79, 73.8),
        fontsize=7.6, fontweight="bold", color="#047857",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECFDF5", edgecolor="#A7F3D0")
    )
    ax2.annotate(
        "+5.0 pts Worst-Decile",
        xy=(120.0, 55.0), xytext=(83, 56.8),
        fontsize=7.6, fontweight="bold", color="#1D4ED8",
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor="#BFDBFE")
    )
    ax2.text(40, 67.5, "Upper curves: Bottom-25% Tail Classes", fontsize=7.3, style="italic", color="#475569")
    ax2.text(40, 21.0, "Lower curves: Worst-Decile Classes", fontsize=7.3, style="italic", color="#475569")

    ax2.set_title("(b) Tail & Worst-Decile Recall on 86M ViT-B/16 (120s T4)")
    ax2.set_xlabel("Wall-Clock GPU Time (s, incl. 0.99s setup & EMA)")
    ax2.set_ylabel("Class Group Accuracy (%)")
    ax2.set_xlim(36, 134)
    ax2.set_ylim(16, 77.5)
    ax2.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#E2E8F0", fontsize=7.2)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(PAPER_MEDIA / "fig3_diagnostics_robustness.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig3_diagnostics_robustness.png")


# =============================================================================
# FIGURE 4: Real Qualitative Tier-2 Scaffolded Patch Selection on CIFAR-100 -> 224x224
# Runs the ACTUAL Vision2DPatchAdapter + MicroPatchSelector from src/adaptive_selector!
# =============================================================================
def build_fig4_micro_qualitative() -> None:
    cifar_dir = ROOT / "data" / "cifar-100-python"
    with open(cifar_dir / "test", "rb") as f:
        test_dict = pickle.load(f, encoding="bytes")
    with open(cifar_dir / "meta", "rb") as f:
        meta_dict = pickle.load(f, encoding="bytes")

    imgs = test_dict[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # [N, 32, 32, 3]
    labels = test_dict[b"fine_labels"]
    label_names = [n.decode("utf-8") for n in meta_dict[b"fine_label_names"]]

    # Pick 4 visually distinct classes with clear foreground objects against open natural backgrounds
    target_classes = ["dolphin", "butterfly", "rocket", "sunflower"]
    adapter = Vision2DPatchAdapter(patch_size=16)

    chosen_imgs = []
    chosen_names = []
    for cname in target_classes:
        cid = label_names.index(cname)
        idxs = [i for i, l in enumerate(labels) if l == cid][:80]
        # Score candidates by interior foreground-background contrast and penalize artificial border frames
        best_idx, best_contrast = idxs[0], -1e9
        for idx in idxs:
            t = torch.from_numpy(imgs[idx]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            t224 = F.interpolate(t, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            desc = adapter.extract_unit_descriptors(t224)[0]  # [196, 7]
            energy_grid = (0.5 * (desc[:, 1] + desc[:, 2])).reshape(14, 14)
            interior = energy_grid[1:13, 1:13].reshape(-1)
            border = torch.cat([energy_grid[0, :], energy_grid[-1, :], energy_grid[:, 0], energy_grid[:, -1]])
            s_sorted, _ = torch.sort(interior)
            contrast = float(s_sorted[-40:].mean() - s_sorted[:55].mean() - 0.65 * border.mean())
            if contrast > best_contrast:
                best_contrast = contrast
                best_idx = idx
        chosen_imgs.append(imgs[best_idx])
        chosen_names.append(cname.capitalize())

    # Batch through REAL Vision2DPatchAdapter + MicroPatchSelector (exact ViT-B/16 config: kappa=0.55, scaffold=0.25)
    batch = torch.stack([
        torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in chosen_imgs
    ], dim=0)
    batch_224 = F.interpolate(batch, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)

    cfg = MicroSelectorConfig(enabled=True, keep_ratio=0.55, scaffold_ratio=0.25, temperature=0.15)
    selector = MicroPatchSelector(adapter=adapter, config=cfg, device=torch.device("cpu"), seed=42)
    res = selector.select(batch_224, step_progress=0.5)

    # Plot clean 3-row x 4-col CVPR qualitative grid
    fig, axes = plt.subplots(3, 4, figsize=(10.2, 7.2))
    row_titles = [
        "Input Image\n(224×224, 196 patches)",
        "Tier-2 Structural\nEnergy Score",
        "TwinSieve Active Mask\n(κ=0.55: 108/196 kept)"
    ]

    for col in range(4):
        im_np = batch_224[col].permute(1, 2, 0).numpy()
        scores = res.predicted_scores[col].reshape(14, 14).numpy()
        keep_m = res.keep_mask[col].reshape(14, 14).numpy()
        scaf_m = res.scaffold_mask[col].reshape(14, 14).numpy()
        fg_m = keep_m & (~scaf_m)

        # Row 0: Original image with subtle 14x14 ViT patch grid
        ax = axes[0, col]
        ax.imshow(im_np)
        for g in range(16, 224, 16):
            ax.axhline(g, color="white", linewidth=0.35, alpha=0.45)
            ax.axvline(g, color="white", linewidth=0.35, alpha=0.45)
        ax.set_title(chosen_names[col], fontsize=10.0, fontweight="bold", color="#0F172A", pad=5)
        ax.set_xticks([])
        ax.set_yticks([])

        # Row 1: Patch Energy Heatmap overlaid smoothly
        ax = axes[1, col]
        ax.imshow(im_np, alpha=0.35)
        heat = np.kron(scores, np.ones((16, 16)))
        ax.imshow(heat, cmap="magma", alpha=0.78)
        ax.set_xticks([])
        ax.set_yticks([])

        # Row 2: Active Token Mask — dimmed dropped patches, blue scaffold, amber foreground
        ax = axes[2, col]
        masked = im_np.copy()
        for r in range(14):
            for c in range(14):
                y0, y1 = r * 16, (r + 1) * 16
                x0, x1 = c * 16, (c + 1) * 16
                if not keep_m[r, c]:
                    # Dim dropped background patch strongly
                    masked[y0:y1, x0:x1] = masked[y0:y1, x0:x1] * 0.16 + 0.04
        ax.imshow(masked)
        for r in range(14):
            for c in range(14):
                x0, y0 = c * 16, r * 16
                if scaf_m[r, c]:
                    rect = patches.Rectangle((x0 + 0.6, y0 + 0.6), 14.8, 14.8, fill=False, edgecolor="#38BDF8", linewidth=1.45)
                    ax.add_patch(rect)
                elif fg_m[r, c]:
                    rect = patches.Rectangle((x0 + 0.6, y0 + 0.6), 14.8, 14.8, fill=False, edgecolor="#FBBF24", linewidth=1.15)
                    ax.add_patch(rect)
        ax.set_xticks([])
        ax.set_yticks([])

    for r in range(3):
        axes[r, 0].set_ylabel(row_titles[r], fontsize=8.8, fontweight="bold", color="#0F172A", labelpad=8)

    # Bottom shared legend for Row 2
    legend_handles = [
        patches.Patch(facecolor="#1E293B", edgecolor="#38BDF8", linewidth=1.8, label="Stratified Spatial Scaffold (25% of active, 27 tokens)"),
        patches.Patch(facecolor="#1E293B", edgecolor="#FBBF24", linewidth=1.6, label="Active Foreground Surprise (75% of active, 81 tokens)"),
        patches.Patch(facecolor="#1E293B", edgecolor="#64748B", linewidth=1.0, alpha=0.85, label="Dropped Redundant Background (45%, 88 tokens)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=8.2, bbox_to_anchor=(0.51, -0.015)
    )
    fig.tight_layout(rect=[0.0, 0.035, 1.0, 1.0], h_pad=0.6, w_pad=0.5)
    fig.savefig(PAPER_MEDIA / "fig4_micro_qualitative.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig4_micro_qualitative.png")


if __name__ == "__main__":
    build_fig1_architecture()
    build_fig2_pareto()
    build_fig3_diagnostics()
    build_fig4_micro_qualitative()
    print("All CVPR figures generated successfully!")
