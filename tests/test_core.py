"""Unit and mathematical-invariant tests for ReSel (adaptive_selector)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from adaptive_selector import (
    EmbeddingIndex,
    EngineConfig,
    MacroSelectorConfig,
    MicroSelectorConfig,
    RecursiveSelectionEngine,
    StepTelemetry,
    Vision2DPatchAdapter,
)
from adaptive_selector.core.telemetry import compute_effective_rank
from adaptive_selector.torch_api.baselines import (
    InfoBatchSelector,
    RawLossMiningSelector,
    StaticSemDeDupSelector,
    UniformSelector,
)


def test_vision2d_adapter_descriptors_and_scaffold() -> None:
    adapter = Vision2DPatchAdapter(patch_size=8)
    imgs = torch.randn(4, 3, 32, 32)
    desc = adapter.extract_unit_descriptors(imgs)
    assert desc.shape == (4, 16, adapter.descriptor_dim)
    assert torch.isfinite(desc).all()

    gen = torch.Generator().manual_seed(0)
    scaf = adapter.build_scaffold_indices(batch_size=4, num_units=16, num_scaffold=4, device=imgs.device, generator=gen)
    assert scaf.shape == (4, 4)
    # Every sample must have 4 distinct scaffold indices spread across the grid
    for row in scaf:
        assert len(torch.unique(row)) == 4

    base_z = adapter.extract_base_image_descriptor(imgs, grid=4)
    assert base_z.ndim == 2 and base_z.shape[0] == 4
    norms = torch.norm(base_z, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_effective_rank_separates_duplicates_from_diverse() -> None:
    rng = np.random.default_rng(0)
    # Collapsed duplicate cluster: identical vector + tiny jitter
    base = rng.normal(size=(1, 32)).astype(np.float32)
    dup_embs = np.repeat(base, 24, axis=0) + 1e-4 * rng.normal(size=(24, 32)).astype(np.float32)
    # Rich diverse cluster: isotropic spread
    div_embs = rng.normal(size=(24, 32)).astype(np.float32)

    r_dup = compute_effective_rank(dup_embs)
    r_div = compute_effective_rank(div_embs)
    assert r_dup < 0.15
    assert r_div > 0.70
    assert r_div > r_dup + 0.5


def test_h1_noise_immunity_and_frontier_focus() -> None:
    """Verify Tier 1 focuses on actively learning clusters and rejects pure-noise clusters."""
    rng = np.random.default_rng(7)
    # Build 3 cleanly separated synthetic clusters (100 samples each)
    c0 = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (100, 1)) + 0.05 * rng.normal(size=(100, 4))
    c1 = np.tile(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), (100, 1)) + 0.05 * rng.normal(size=(100, 4))
    c2 = np.tile(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), (100, 1)) + 0.05 * rng.normal(size=(100, 4))
    desc = np.vstack([c0, c1, c2]).astype(np.float32)

    index = EmbeddingIndex(desc, initial_clusters=3, seed=7)
    cfg = EngineConfig(
        macro=MacroSelectorConfig(
            initial_clusters=3,
            max_clusters=3,
            warmup_steps=5,
            velocity_mode="ema_model",
            eta_policy=0.5,
            gamma_rank=0.0,
            beta_ucb=0.05,
            lambda_decay=0.0,
            epsilon_explore=0.09,
            enable_geometry_recursion=False,
        ),
        micro=MicroSelectorConfig(enabled=False),
        device="cpu",
        seed=7,
    )
    engine = RecursiveSelectionEngine(index=index, config=cfg)

    # Identify which cluster ID corresponds to each semantic group
    frontier_cid = int(np.bincount(index.assignments[:100]).argmax())
    noise_cid = int(np.bincount(index.assignments[100:200]).argmax())
    easy_cid = int(np.bincount(index.assignments[200:300]).argmax())
    assert len({frontier_cid, noise_cid, easy_cid}) == 3

    for step in range(40):
        ids = engine.sample_batch_indices(batch_size=30)
        cids = index.assignments[ids]
        losses = np.empty(len(ids), dtype=np.float32)
        ema_losses = np.empty(len(ids), dtype=np.float32)
        for i, cid in enumerate(cids):
            if cid == frontier_cid:
                # Actively learning: EMA lags behind current model (+0.8 reducible progress)
                losses[i] = 1.0
                ema_losses[i] = 1.8
            elif cid == noise_cid:
                # Pure noise: persistently HUGE loss, zero reducible progress
                losses[i] = 5.0 + float(rng.normal(0.0, 0.1))
                ema_losses[i] = 5.0 + float(rng.normal(0.0, 0.1))
            else:
                # Already mastered easy cluster: persistently low loss, zero progress
                losses[i] = 0.05
                ema_losses[i] = 0.05

        engine.observe(
            ids,
            StepTelemetry(
                sample_losses=torch.from_numpy(losses),
                ema_sample_losses=torch.from_numpy(ema_losses),
                step_progress=step / 40.0,
            ),
        )

    probs = engine.macro.probs
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    # Frontier cluster should strongly dominate Noise and Easy clusters
    assert probs[frontier_cid] > 0.65
    assert probs[noise_cid] < 0.25
    assert probs[easy_cid] < 0.25


def test_h3_geometry_recursion_and_measure_preserving_splits() -> None:
    """Verify AmortizedProjector aligns to backbone features and triggers valid splits."""
    rng = np.random.default_rng(123)
    m, d0, d_bb = 320, 16, 24
    z0 = rng.normal(size=(m, d0)).astype(np.float32)
    # True backbone representation is a nonlinear transform of z0
    w_true = rng.normal(size=(d0, d_bb)).astype(np.float32)
    h_true = np.tanh(z0 @ w_true)
    h_true /= np.linalg.norm(h_true, axis=-1, keepdims=True) + 1e-8

    index = EmbeddingIndex(z0, initial_clusters=4, seed=123)
    cfg = EngineConfig(
        macro=MacroSelectorConfig(
            initial_clusters=4,
            max_clusters=8,
            min_cluster_size=16,
            warmup_steps=4,
            enable_geometry_recursion=True,
            projector_update_every=1,
            refine_clusters_every=15,
            split_fraction=0.5,
        ),
        micro=MicroSelectorConfig(enabled=False),
        device="cpu",
        seed=123,
    )
    engine = RecursiveSelectionEngine(index=index, config=cfg)

    align_losses = []
    for step in range(35):
        ids = engine.sample_batch_indices(batch_size=32)
        losses = torch.full((32,), max(0.1, 2.0 - 0.04 * step))
        embs = torch.from_numpy(h_true[ids])
        m_dict = engine.observe(ids, StepTelemetry(sample_losses=losses, embeddings=embs))
        align_losses.append(m_dict["macro_align_loss"])

    assert align_losses[-1] < align_losses[0]
    assert engine.macro.num_splits_performed >= 1
    assert engine.index.num_clusters > 4 if hasattr(engine, "index") else engine.macro.index.num_clusters > 4
    assert np.isclose(engine.macro.probs.sum(), 1.0, atol=1e-6)


def test_tier2_micro_selector_learns_informative_patches() -> None:
    """Verify Tier 2 keeps exact scaffold + learns to prioritize high-surprise patches."""
    adapter = Vision2DPatchAdapter(patch_size=8)
    cfg = EngineConfig(
        macro=MacroSelectorConfig(initial_clusters=2, warmup_steps=2, enable_geometry_recursion=False),
        micro=MicroSelectorConfig(
            enabled=True,
            keep_ratio=0.50,
            scaffold_ratio=0.25,
            temperature=0.5,
            update_every=1,
            warmup_steps=3,
            scorer_lr=5e-3,
        ),
        device="cpu",
        seed=99,
    )
    index = EmbeddingIndex(np.random.default_rng(99).normal(size=(64, 8)).astype(np.float32), initial_clusters=2)
    engine = RecursiveSelectionEngine(index=index, adapter=adapter, config=cfg)

    # Synthetic images: top-left quadrant has crisp high-contrast edges; rest is flat constant
    torch.manual_seed(99)
    imgs = torch.zeros(16, 3, 32, 32)
    # 4x4 patches (16 total). Patches 0, 1, 4, 5 are top-left high-texture object patches.
    checker = torch.tensor([[1.0, -1.0] * 8, [-1.0, 1.0] * 8] * 8).unsqueeze(0).expand(3, -1, -1)
    imgs[:, :, :16, :16] = checker.unsqueeze(0)
    informative_patches = {0, 1, 4, 5}

    # True reducible error is high ONLY on the informative patches
    true_patch_err = torch.zeros(16, 16)
    for p in informative_patches:
        true_patch_err[:, p] = 3.0

    for step in range(45):
        micro = engine.select_micro_tokens(imgs, step_progress=step / 45.0)
        assert micro is not None
        assert micro.keep_indices.shape == (16, 8)
        assert micro.scaffold_mask.sum(dim=1).eq(2).all()

        ids = engine.sample_batch_indices(16)
        tel = StepTelemetry(
            sample_losses=torch.ones(16),
            patch_reducible_errors=true_patch_err,
            step_progress=step / 45.0,
        )
        engine.observe(ids, tel, micro_result=micro)

    # After learning, informative patches should have strictly higher predicted utility than flat patches
    final_micro = engine.select_micro_tokens(imgs, step_progress=1.0)
    assert final_micro is not None
    scores = final_micro.predicted_scores.mean(dim=0)
    info_score = scores[list(informative_patches)].mean().item()
    bg_patches = [p for p in range(16) if p not in informative_patches]
    bg_score = scores[bg_patches].mean().item()
    assert info_score > bg_score + 0.5


def test_baselines_valid_sampling() -> None:
    rng = np.random.default_rng(1)
    desc = rng.normal(size=(200, 16)).astype(np.float32)
    for sel in [
        UniformSelector(200),
        RawLossMiningSelector(200),
        InfoBatchSelector(200, prune_ratio=0.5),
        StaticSemDeDupSelector(desc, keep_fraction=0.6, num_clusters=8),
    ]:
        for _ in range(5):
            ids, weights = sel.sample_batch_indices(32)
            assert ids.shape == (32,)
            assert weights.shape == (32,)
            assert np.all((ids >= 0) & (ids < 200))
            sel.observe(ids, rng.uniform(0.1, 2.0, size=32).astype(np.float32))
