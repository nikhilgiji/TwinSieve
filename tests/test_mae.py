"""Unit tests for AdaptiveMAE with Tier-2 Informative Token Budgeting."""

from __future__ import annotations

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
from adaptive_selector.models import AdaptiveMAE


def test_adaptive_mae_tier2_token_budgeting_and_reducible_telemetry() -> None:
    torch.manual_seed(0)
    imgs = torch.randn(8, 3, 64, 64)
    adapter = Vision2DPatchAdapter(patch_size=8)  # 8x8 = 64 patches
    base_z = adapter.extract_base_image_descriptor(imgs, grid=4).numpy()
    index = EmbeddingIndex(base_z, initial_clusters=2, seed=0)

    cfg = EngineConfig(
        macro=MacroSelectorConfig(initial_clusters=2, max_clusters=4, warmup_steps=1),
        micro=MicroSelectorConfig(enabled=True, keep_ratio=0.5, scaffold_ratio=0.25, warmup_steps=1, update_every=1),
        device="cpu",
        seed=0,
    )
    engine = RecursiveSelectionEngine(index=index, adapter=adapter, config=cfg)

    model = AdaptiveMAE(
        img_size=64,
        patch_size=8,
        embed_dim=64,
        depth=2,
        num_heads=4,
        decoder_embed_dim=32,
        decoder_depth=1,
        decoder_num_heads=4,
    )
    ema_model = AdaptiveMAE(
        img_size=64,
        patch_size=8,
        embed_dim=64,
        depth=2,
        num_heads=4,
        decoder_embed_dim=32,
        decoder_depth=1,
        decoder_num_heads=4,
    )
    ema_model.load_state_dict(model.state_dict())

    micro = engine.select_micro_tokens(imgs, step_progress=0.5)
    assert micro is not None
    assert micro.keep_indices.shape == (8, 32)  # 50% of 64 patches

    # Shared mask_noise guarantees EMA and current model evaluate identical masked patches
    mask_noise = torch.rand(8, 32)
    out = model(imgs, mask_ratio=0.75, active_indices=micro.keep_indices, mask_noise=mask_noise)
    with torch.no_grad():
        ema_out = ema_model(imgs, mask_ratio=0.75, active_indices=micro.keep_indices, mask_noise=mask_noise)

    assert out.sample_losses.shape == (8,)
    assert out.embeddings.shape == (8, 64)
    assert out.masked_patch_errors.shape == (8, 24)  # 75% of 32 active patches
    assert torch.equal(out.masked_patch_indices, ema_out.masked_patch_indices)

    out.loss.backward()
    patch_reducible = (ema_out.masked_patch_errors - out.masked_patch_errors.detach()).clamp(min=0.0)
    metrics = engine.observe(
        batch_ids=torch.arange(8),
        telemetry=StepTelemetry(
            sample_losses=out.sample_losses.detach(),
            ema_sample_losses=ema_out.sample_losses.detach(),
            embeddings=out.embeddings.detach(),
            patch_reducible_errors=patch_reducible,
            active_patch_indices=out.masked_patch_indices,
            step_progress=0.5,
        ),
        micro_result=micro,
    )
    assert "macro_num_clusters" in metrics
    assert "micro_scorer_loss" in metrics

    # Full-image feature extraction for k-NN / linear probe eval
    feats = model.encode_features(imgs)
    assert feats.shape == (8, 64)
