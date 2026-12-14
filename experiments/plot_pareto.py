"""Generate publication-ready compute-normalized Pareto frontier plots from experiment JSONs."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


def main() -> None:
    p = argparse.ArgumentParser(description="Plot wall-clock Pareto curves from ReSel experiment JSON logs.")
    p.add_argument("--glob", type=str, required=True, help="Glob pattern for JSON logs, e.g. 'runs/*.json'")
    p.add_argument("--out", type=str, default="runs/pareto_frontier.png")
    p.add_argument("--title", type=str, default="Compute-Normalized Scaling Frontier (Total Wall-Clock)")
    args = p.parse_args()

    files = sorted(glob.glob(args.glob))
    if not files:
        raise FileNotFoundError(f"No JSON files matched: {args.glob}")

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    for fpath in files:
        data = json.loads(Path(fpath).read_text())
        # Support both nested phase1 stress/clean JSONs AND per-method JSONs
        if "results" in data and isinstance(data["results"], dict):
            for method_name, m_data in data["results"].items():
                hist = m_data.get("history", [])
                if hist:
                    xs = [h["wall_sec"] for h in hist]
                    ys = [h.get("top1", h.get("knn_top1", 0.0)) for h in hist]
                    lw = 2.8 if method_name.startswith("resel") else 1.8
                    ax.plot(xs, ys, marker="o", linewidth=lw, label=method_name)
            continue

        label = data.get("method", Path(fpath).stem)
        history: List[Dict[str, float]] = data.get("history", [])
        if history:
            xs = [h["wall_sec"] for h in history]
            ys = [h.get("top1", h.get("knn_top1", 0.0)) for h in history]
            lw = 2.8 if label.startswith("resel") else 1.8
            ax.plot(xs, ys, marker="o", linewidth=lw, label=label)
        else:
            ax.scatter(
                [data.get("budget_sec", 0.0)],
                [data.get("final_knn_top1", data.get("top1", 0.0))],
                s=70,
                label=label,
            )

    ax.set_xlabel("Total Wall-Clock Compute (seconds, incl. selector & indexing overhead)")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title(args.title)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved Pareto plot to {out_path}")


if __name__ == "__main__":
    main()
