"""Integration tests for the drop-in PyTorch DataLoader API and wall-clock profiler."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from adaptive_selector import (
    EmbeddingIndex,
    EngineConfig,
    MacroSelectorConfig,
    MicroSelectorConfig,
    RecursiveSelectionEngine,
    StepTelemetry,
    Vision2DPatchAdapter,
)


class _IndexedImageDataset(Dataset):
    def __init__(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return idx, self.images[idx], self.labels[idx]


def test_dataloader_dropin_integration() -> None:
    torch.manual_seed(0)
    imgs = torch.randn(128, 3, 32, 32)
    labels = torch.randint(0, 8, (128,))
    base_z = Vision2DPatchAdapter.extract_base_image_descriptor(imgs, grid=4).numpy()

    index = EmbeddingIndex(base_z, initial_clusters=4, seed=0)
    adapter = Vision2DPatchAdapter(patch_size=8)
    cfg = EngineConfig(
        macro=MacroSelectorConfig(initial_clusters=4, max_clusters=8, warmup_steps=2, refine_clusters_every=4),
        micro=MicroSelectorConfig(enabled=True, keep_ratio=0.5, scaffold_ratio=0.25, warmup_steps=2, update_every=1),
        device="cpu",
        seed=0,
    )
    engine = RecursiveSelectionEngine(index=index, adapter=adapter, config=cfg)
    ds = _IndexedImageDataset(imgs, labels)
    loader = DataLoader(ds, batch_sampler=engine.make_batch_sampler(batch_size=16, num_steps=6))

    seen_batches = 0
    for step, (batch_ids, xb, yb) in enumerate(loader):
        assert xb.shape == (16, 3, 32, 32)
        assert yb.shape == (16,)
        micro = engine.select_micro_tokens(xb, step_progress=step / 6.0)
        assert micro is not None
        assert micro.keep_indices.shape == (16, 8)
        telemetry = StepTelemetry(
            sample_losses=torch.rand(16) + 0.5,
            ema_sample_losses=torch.rand(16) + 0.8,
            embeddings=torch.randn(16, 32),
            patch_reducible_errors=torch.rand(16, 8),
            active_patch_indices=micro.keep_indices,
            step_progress=step / 6.0,
        )
        metrics = engine.observe(batch_ids, telemetry, micro_result=micro)
        assert "macro_num_clusters" in metrics
        assert "micro_scorer_loss" in metrics
        seen_batches += 1

    assert seen_batches == 6
    prof = engine.profiler.summary()
    assert prof["macro_sample"] >= 0.0
    assert prof["micro_select"] >= 0.0
    assert prof["observe"] >= 0.0

    audit = engine.export_audit_report()
    assert audit["total_samples_indexed"] == 128
    assert audit["steps_observed"] == 6
    assert "detected_near_duplicate_pct" in audit
    assert "flagged_unlearnable_noise_pct" in audit
    assert "wall_clock_profile" in audit
