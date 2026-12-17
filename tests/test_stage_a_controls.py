"""Unit and invariant tests for Stage A controls, faithful baselines, and synchronized harness."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from adaptive_selector.adapters.vision_2d import Vision2DPatchAdapter
from adaptive_selector.config import MicroSelectorConfig
from adaptive_selector.core.micro_scorer import MicroPatchSelector
from adaptive_selector.torch_api.baselines import FaithfulSemDeDupSelector
from experiments.phase1_stress_test import CompactPatchViT
from experiments.stage_a_benchmark import (
    _compute_patch_errors_with_optional_detach,
    load_stage_a_dataset,
    run_single_experiment,
)


def test_faithful_semdedup_eliminates_dups_and_preserves_clean() -> None:
    rng = np.random.default_rng(7)
    # 200 distinct random Gaussian concepts + 400 near-duplicates of 10 concepts
    clean = rng.normal(0.0, 1.0, size=(200, 32)).astype(np.float32) + 5.0  # positive-orthant shift!
    dup_parents = clean[:10]
    dups = np.repeat(dup_parents, 40, axis=0) + 0.002 * rng.normal(size=(400, 32)).astype(np.float32)
    all_desc = np.concatenate([clean, dups], axis=0)
    is_dup = np.array([False] * 200 + [True] * 400)

    sel = FaithfulSemDeDupSelector(all_desc, dup_cos_thresh=0.985, num_clusters=8, seed=42)
    dup_rate_after = float(is_dup[sel.pool].mean())
    assert dup_rate_after < 0.08, f"Expected near-duplicates strongly pruned, got {dup_rate_after:.3f}"
    # Clean unique samples should be almost completely preserved (all 190 non-dup + ~10 reps)
    assert 190 <= sel.num_retained <= 220

    # On 100% clean isotropic features, almost zero samples should be dropped
    sel_clean = FaithfulSemDeDupSelector(clean, dup_cos_thresh=0.985, num_clusters=8, seed=42)
    assert sel_clean.retained_fraction >= 0.98


def test_2d_grid_scaffold_strict_spatial_coverage() -> None:
    adapter = Vision2DPatchAdapter(patch_size=16)
    gen = torch.Generator(device="cpu").manual_seed(42)
    idx = adapter.build_2d_grid_scaffold_indices(
        batch_size=8,
        grid_h=14,
        grid_w=14,
        num_scaffold=27,
        device=torch.device("cpu"),
        generator=gen,
    )
    assert idx.shape == (8, 27)
    for b in range(8):
        row_idx = idx[b].tolist()
        assert len(set(row_idx)) == 27, "2D scaffold indices must be strictly unique"
        assert min(row_idx) >= 0 and max(row_idx) < 196
        ys = np.array([i // 14 for i in row_idx])
        xs = np.array([i % 14 for i in row_idx])
        # Must cover all 4 spatial quadrants of the 14x14 grid
        assert np.any((ys < 7) & (xs < 7))
        assert np.any((ys < 7) & (xs >= 7))
        assert np.any((ys >= 7) & (xs < 7))
        assert np.any((ys >= 7) & (xs >= 7))
        # Check maximum Euclidean distance from any grid cell to nearest scaffold token is bounded
        gy, gx = np.meshgrid(np.arange(14), np.arange(14), indexing="ij")
        d2 = (gy[..., None] - ys[None, None, :]) ** 2 + (gx[..., None] - xs[None, None, :]) ** 2
        max_dist = float(np.sqrt(d2.min(axis=-1)).max())
        assert max_dist <= 4.5, f"Unexpectedly large 2D spatial gap: {max_dist:.2f}"


def test_micro_selector_modes_and_exact_token_counts() -> None:
    adapter = Vision2DPatchAdapter(patch_size=16)
    imgs = torch.rand(4, 3, 224, 224)

    for mode in ("random", "static_sobel", "learned"):
        for scaf_mode in ("1d_linear", "2d_grid", "random", "none"):
            cfg = MicroSelectorConfig(
                enabled=True,
                keep_ratio=0.55,
                scaffold_ratio=0.25,
                selection_mode=mode,
                scaffold_mode=scaf_mode,
                update_every=1,
            )
            sel = MicroPatchSelector(adapter=adapter, config=cfg, device=torch.device("cpu"), seed=42)
            res = sel.select(imgs, step_progress=0.3)
            assert res.keep_indices.shape == (4, 108)
            assert int(res.keep_mask.sum().item()) == 4 * 108
            # Verify sorted & strictly unique per sample
            for b in range(4):
                vals = res.keep_indices[b].tolist()
                assert vals == sorted(set(vals))
            if mode == "random":
                # Random PatchDropout must skip Sobel extraction cleanly
                assert res.unit_descriptors.shape == (4, 196, 0)
            if mode in ("random", "static_sobel"):
                w_before = sel.scorer.net[0].weight.detach().clone()
                out = sel.observe(res.unit_descriptors, torch.rand(4, 108), res.keep_indices, 0.3)
                assert out["micro_scorer_loss"] == 0.0
                assert torch.equal(w_before, sel.scorer.net[0].weight)


def test_a7b_detached_patch_head_zero_aux_gradient_into_backbone() -> None:
    torch.manual_seed(0)
    model = CompactPatchViT(img_size=32, patch_size=4, num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    keep_idx = torch.arange(32).unsqueeze(0).expand(4, -1)

    _, _, patch_errs = _compute_patch_errors_with_optional_detach(
        model, x, keep_idx, is_224=False, detach_backbone=True
    )
    assert patch_errs is not None
    model.zero_grad()
    patch_errs.mean().backward()

    # Patch head gets non-zero gradient; backbone weights receive ZERO gradient
    assert model.patch_recon.weight.grad is not None and float(model.patch_recon.weight.grad.abs().sum()) > 0.0
    for name, p in model.named_parameters():
        if not name.startswith("patch_recon."):
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0, f"Unexpected gradient leak on {name}"


def test_frozen_cifar100_manifest_integrity() -> None:
    mpath = Path("research/manifests/cifar100_split_45k_5k_seed42.json")
    if not mpath.exists():
        pytest.skip("Local split manifest not present in public checkout.")
    data = json.loads(mpath.read_text())
    tr, va = data["train_indices"], data["val_indices"]
    assert len(tr) == 45000 and len(va) == 5000
    assert len(set(tr) & set(va)) == 0
    canonical = json.dumps({"train_indices": tr, "val_indices": va}, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == data["sha256"]


def test_stage_a_harness_end_to_end_smoke_all_key_controls(tmp_path: Path) -> None:
    bundle = load_stage_a_dataset(
        dataset="synthetic",
        regime="stress",
        data_root="data",
        manifest_path="",
        seed=42,
        val_limit=128,
        test_limit=128,
    )
    registry_csv = tmp_path / "registry.csv"
    results_dir = tmp_path / "results"

    methods = [
        "a0_uniform_full",
        "a1_macro_full",
        "a2_uniform_random_patch",
        "a5_macro_random_patch",
        "a6_macro_static_sobel",
        "a7_macro_learned_micro",
        "a7b_macro_learned_no_aux",
        "b1_infobatch",
        "b2_faithful_semdedup",
    ]
    records = {}
    for m in methods:
        rec = run_single_experiment(
            method=m,
            bundle=bundle,
            dataset="synthetic",
            regime="stress",
            backbone="compact_vit_32",
            scaffold_mode="2d_grid",
            keep_ratio=0.55,
            scaffold_ratio=0.25,
            clusters=12,
            batch_size=32,
            lr=1.5e-3,
            weight_decay=5e-2,
            budget_sec=0.8,
            eval_every_sec=0.4,
            unfreeze_last_n=4,
            use_amp_flag=False,
            device=torch.device("cpu"),
            seed=42,
            results_dir=results_dir,
            registry_csv=registry_csv,
        )
        records[m] = rec
        assert rec["status"] == "ok"
        assert rec["steps"] > 0
        assert Path(rec["result_path"]).exists()

    # Token-dropping controls must process strictly fewer tokens per image than full-token methods
    tok_per_img_full = records["a0_uniform_full"]["tokens_processed"] / records["a0_uniform_full"]["images_decoded"]
    tok_per_img_drop = records["a5_macro_random_patch"]["tokens_processed"] / records["a5_macro_random_patch"]["images_decoded"]
    assert tok_per_img_full == 64.0
    assert tok_per_img_drop == 35.0  # round(64 * 0.55) == 35

    # Methods using EMA must report strictly > 0 ema_probe_sec separated from backbone_sec
    assert records["a7_macro_learned_micro"]["ema_probe_sec"] > 0.0
    assert records["a7b_macro_learned_no_aux"]["aux_recon_weight"] == 0.0
    assert records["a0_uniform_full"]["ema_probe_sec"] == 0.0

    # Registry CSV must have exact row count matching methods
    with registry_csv.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(methods)
