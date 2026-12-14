"""Unit tests for the cross-modal TextLLMAdapter (demonstrating Vision -> LLM transfer)."""

from __future__ import annotations

import numpy as np
import torch

from adaptive_selector import (
    EmbeddingIndex,
    EngineConfig,
    MacroSelectorConfig,
    MicroSelectorConfig,
    RecursiveSelectionEngine,
    StepTelemetry,
)
from adaptive_selector.adapters.text_llm import TextLLMAdapter


def test_text_llm_adapter_end_to_end() -> None:
    texts = [
        f"Explain concept {i % 6} with clear examples and concise reasoning step {i}."
        for i in range(64)
    ]
    desc = TextLLMAdapter.extract_base_text_descriptors(texts, dim=64, seed=0)
    assert desc.shape == (64, 64)
    norms = np.linalg.norm(desc, axis=-1)
    assert np.allclose(norms, np.ones_like(norms), atol=1e-4)

    adapter = TextLLMAdapter(span_size=8, base_dim=64)
    token_ids = torch.randint(1, 5000, (8, 64))  # 8 spans of 8 tokens
    unit_desc = adapter.extract_unit_descriptors(token_ids)
    assert unit_desc.shape == (8, 8, adapter.descriptor_dim)
    assert torch.isfinite(unit_desc).all()

    index = EmbeddingIndex(desc, initial_clusters=4, seed=0)
    cfg = EngineConfig(
        macro=MacroSelectorConfig(initial_clusters=4, max_clusters=8, velocity_mode="dual_ema", warmup_steps=2),
        micro=MicroSelectorConfig(enabled=True, keep_ratio=0.5, scaffold_ratio=0.25, warmup_steps=1, update_every=1),
        device="cpu",
        seed=0,
    )
    engine = RecursiveSelectionEngine(index=index, adapter=adapter, config=cfg)

    for step in range(4):
        ids = engine.sample_batch_indices(8)
        micro = engine.select_micro_tokens(token_ids, step_progress=step / 4.0)
        assert micro is not None
        assert micro.keep_indices.shape == (8, 4)
        engine.observe(
            ids,
            StepTelemetry(
                sample_losses=torch.rand(8) + 1.0,
                embeddings=torch.randn(8, 32),
                patch_reducible_errors=torch.rand(8, 4),
                active_patch_indices=micro.keep_indices,
                step_progress=step / 4.0,
            ),
            micro_result=micro,
        )
