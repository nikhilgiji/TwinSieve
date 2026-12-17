"""Analyze Stage A JSON/CSV results and compute Gate A paired verdicts & exact time-to-target."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def compute_exact_time_to_target(history: List[Dict[str, Any]], target_top1: float) -> Dict[str, Any]:
    """Compute exact observed & linearly interpolated time-to-target; mark censored if never reached."""
    prev_t, prev_acc = 0.0, 0.0
    for pt in history:
        t = float(pt["wall_sec"])
        acc = float(pt["val_top1"])
        if acc >= target_top1:
            if acc > prev_acc:
                frac = (target_top1 - prev_acc) / (acc - prev_acc)
                interp_t = prev_t + frac * (t - prev_t)
            else:
                interp_t = t
            return {"reached": True, "observed_sec": round(t, 2), "interp_sec": round(interp_t, 2)}
        prev_t, prev_acc = t, acc
    return {"reached": False, "observed_sec": None, "interp_sec": None, "censored": True}


def summarize_results(results_dir: Path) -> None:
    files = sorted(results_dir.rglob("*.json"))
    if not files:
        print(f"No Stage A result JSON files found in {results_dir}")
        return

    grouped: Dict[tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for f in files:
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if "method" not in d or "val_top1" not in d:
            continue
        key = (d["dataset"], d["regime"], d["backbone"], d["method"])
        grouped[key].append(d)

    slices = sorted({(k[0], k[1], k[2]) for k in grouped})
    for ds, reg, bb in slices:
        print(f"\n================ {ds} | regime={reg} | backbone={bb} ================")
        # Find A0 mean final val_top1 as target for exact time-to-target
        a0_runs = grouped.get((ds, reg, bb, "a0_uniform_full"), [])
        target_acc: Optional[float] = float(np.mean([r["val_top1"] for r in a0_runs])) if a0_runs else None
        if target_acc is not None:
            print(f"Reference target (A0 mean val_top1): {target_acc:.2f}%")

        header = (
            f"{'Method':<26} | {'n':>2} | {'Val Top-1':>13} | {'Val Tail':>13} | {'AUC':>11} | "
            f"{'Steps':>6} | {'Sel%':>5} | {'VRAM MB':>7} | {'TTT(obs/int)':>14}"
        )
        print(header)
        print("-" * len(header))

        method_means: Dict[str, Dict[str, float]] = {}
        for (_, _, _, m), runs in sorted(grouped.items()):
            if (ds, reg, bb) != (_[0] if isinstance(_, tuple) else ds, reg, bb):
                pass
        methods_here = sorted(k[3] for k in grouped if k[:3] == (ds, reg, bb))
        for m in methods_here:
            runs = grouped[(ds, reg, bb, m)]
            v1 = [r["val_top1"] for r in runs]
            vt = [r["val_tail_acc"] for r in runs]
            aucs = [r["auc_val_top1"] for r in runs]
            steps = [r["steps"] for r in runs]
            selp = [r["selector_total_pct"] for r in runs]
            vram = [r["peak_mem_alloc_mb"] for r in runs]
            method_means[m] = {"val_top1": float(np.mean(v1)), "val_tail": float(np.mean(vt)), "auc": float(np.mean(aucs))}

            ttt_str = "n/a"
            if target_acc is not None:
                ttts = [compute_exact_time_to_target(r["history"], target_acc) for r in runs]
                if all(t["reached"] for t in ttts):
                    obs_m = float(np.mean([t["observed_sec"] for t in ttts]))
                    int_m = float(np.mean([t["interp_sec"] for t in ttts]))
                    ttt_str = f"{obs_m:.1f}s / {int_m:.1f}s"
                else:
                    n_ok = sum(1 for t in ttts if t["reached"])
                    ttt_str = f"censored({n_ok}/{len(ttts)})"

            print(
                f"{m:<26} | {len(runs):2d} | "
                f"{np.mean(v1):5.2f}±{np.std(v1):4.2f}% | "
                f"{np.mean(vt):5.2f}±{np.std(vt):4.2f}% | "
                f"{np.mean(aucs):5.2f}±{np.std(aucs):4.2f} | "
                f"{int(np.mean(steps)):6d} | {np.mean(selp):4.1f}% | {np.mean(vram):7.1f} | {ttt_str:>14}"
            )

        # Gate A automatic paired diagnostic check
        print("\n--- Gate A Diagnostic Deltas (mean val_top1) ---")
        for lhs, rhs, desc in (
            ("a7_macro_learned_micro", "a5_macro_random_patch", "Full V1 vs Macro+RandomPatch (A7 - A5)"),
            ("a7b_macro_learned_no_aux", "a5_macro_random_patch", "No-Aux Learned vs Macro+RandomPatch (A7b - A5)"),
            ("a7_macro_learned_micro", "a6_macro_static_sobel", "Full V1 vs Macro+StaticSobel (A7 - A6)"),
            ("a7b_macro_learned_no_aux", "a6_macro_static_sobel", "No-Aux Learned vs Macro+StaticSobel (A7b - A6)"),
            ("a7_macro_learned_micro", "a7b_macro_learned_no_aux", "Aux Pixel-MSE Confound (A7 - A7b)"),
            ("a1_macro_full", "a0_uniform_full", "Macro Only vs Uniform (A1 - A0)"),
            ("a1_macro_full", "b2_faithful_semdedup", "Macro Only vs FaithfulSemDeDup (A1 - B2)"),
        ):
            if lhs in method_means and rhs in method_means:
                d_top1 = method_means[lhs]["val_top1"] - method_means[rhs]["val_top1"]
                d_auc = method_means[lhs]["auc"] - method_means[rhs]["auc"]
                print(f"  {desc:<48}: {d_top1:+6.2f} pts Top-1 | {d_auc:+6.2f} AUC")


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze Stage A results and Gate A verdicts.")
    p.add_argument("--results-dir", type=str, default="research/results")
    args = p.parse_args()
    summarize_results(Path(args.results_dir))


if __name__ == "__main__":
    main()
