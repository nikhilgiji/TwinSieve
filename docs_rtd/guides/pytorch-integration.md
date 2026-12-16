# PyTorch Integration Guide

This guide walks through integrating TwinSieve (`adaptive-selector`) directly into a PyTorch Vision Transformer training loop with **zero HTTP overhead** and **exact token removal** (not dense attention masking).

---

## Step 1: Extract Teacher-Free Base Descriptors

Before training begins, compute lightweight `118`-dimensional spatial RGB + Sobel edge descriptors for your dataset using `Vision2DPatchAdapter.extract_base_image_descriptor`. No external pretrained model is required.

```python
import numpy as np
import torch
from adaptive_selector import EmbeddingIndex, Vision2DPatchAdapter

@torch.no_grad()
def extract_all_descriptors(images_tensor: torch.Tensor, device: torch.device, chunk: int = 1024) -> np.ndarray:
    chunks = []
    for start in range(0, len(images_tensor), chunk):
        xb = images_tensor[start : start + chunk].to(device)
        desc = Vision2DPatchAdapter.extract_base_image_descriptor(xb, grid=4)
        chunks.append(desc.cpu().numpy())
    return np.concatenate(chunks, axis=0)  # shape: [M, 118]

base_desc = extract_all_descriptors(train_images, device=torch.device("cuda"))
index = EmbeddingIndex(base_desc, initial_clusters=32, dup_cos_thresh=0.985, seed=42)
```

!!! tip "What `EmbeddingIndex` does automatically"
    `EmbeddingIndex` globally standardizes every feature dimension (`(x - mean) / std`) before L2-normalizing onto the unit hypersphere, runs spherical $k$-means, computes deduplicated cluster mass $|c|_{\text{unique}} = \sum_{i \in c} 1/k_{\text{dup}}(i)$, and builds cached Gumbel-max weighted queues so duplicates inside a cluster share unit mass.

---

## Step 2: Configure `RecursiveSelectionEngine`

Choose both Tier-1 (Macro) and Tier-2 (Micro) behavior via `EngineConfig`:

```python
from adaptive_selector import (
    EngineConfig,
    MacroSelectorConfig,
    MicroSelectorConfig,
    RecursiveSelectionEngine,
)

cfg = EngineConfig(
    macro=MacroSelectorConfig(
        initial_clusters=32,
        max_clusters=64,
        velocity_mode="hybrid",
        epsilon_explore=0.06,          # minimum uniform tail exploration floor
        projector_update_every=12,     # amortized MLP alignment cadence
        rank_update_every=24,          # uncentered cosine-Gram rank cadence
        refine_clusters_every=300,     # spherical 2-means split cadence
    ),
    micro=MicroSelectorConfig(
        enabled=True,
        keep_ratio=0.55,               # keep 108 / 196 patches on 224x224 ViT-B/16
        scaffold_ratio=0.25,           # 25% of active tokens reserved for spatial scaffold
        selection_mode="random",       # "random" (PatchDropout), "static_sobel", or "learned"
        scaffold_mode="2d_grid",       # "2d_grid", "1d_linear", "random", or "none"
    ),
    device="auto",
    seed=42,
)

engine = RecursiveSelectionEngine(
    index=index,
    config=cfg,
    adapter=Vision2DPatchAdapter(patch_size=16),
)
```

---

## Step 3: Gather Active Tokens Inside Your Vision Transformer

To achieve genuine wall-clock and VRAM savings, add full 2D positional embeddings **first**, then physically remove dropped tokens with `torch.gather` **before** all Transformer encoder blocks:

```python
def forward_with_token_budget(vit_backbone, x: torch.Tensor, keep_indices: torch.Tensor | None):
    b = x.shape[0]
    tokens = vit_backbone.conv_proj(x).flatten(2).transpose(1, 2)        # [B, 196, D]
    tokens = tokens + vit_backbone.encoder.pos_embedding[:, 1:, :]       # preserve true 2D positions

    if keep_indices is not None:
        idx = keep_indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
        tokens = torch.gather(tokens, dim=1, index=idx)                  # [B, K_keep, D]

    cls = vit_backbone.class_token.expand(b, -1, -1) + vit_backbone.encoder.pos_embedding[:, :1, :]
    seq = vit_backbone.encoder.dropout(torch.cat([cls, tokens], dim=1))  # [B, 1 + K_keep, D]
    for blk in vit_backbone.encoder.layers:
        seq = blk(seq)
    seq = vit_backbone.encoder.ln(seq)
    cls_emb = seq[:, 0]
    logits = vit_backbone.head(cls_emb)
    return logits, cls_emb
```

!!! warning "Inference Evaluation"
    Always pass `keep_indices=None` during validation and test evaluation so accuracy is measured on full-resolution `100%` tokens.

---

## Step 4: Wire `RecursiveBatchSampler`, Lagging EMA Probes, and `observe()`

```python
import copy
import torch.nn.functional as F
from torch.utils.data import DataLoader
from adaptive_selector import StepTelemetry

# Dataset __getitem__ should return (sample_id, image, label)
sampler = engine.make_batch_sampler(batch_size=64, num_steps=600)
loader = DataLoader(indexed_dataset, batch_sampler=sampler, num_workers=4, pin_memory=True)

# Internal lagging EMA reference (no external teacher model)
ema_model = copy.deepcopy(model).eval()
for p in ema_model.parameters():
    p.requires_grad_(False)
ema_params = [pe for pe, pc in zip(ema_model.parameters(), model.parameters()) if pc.requires_grad]
cur_params = [pc for pc in model.parameters() if pc.requires_grad]

for step, (batch_ids, images, labels) in enumerate(loader):
    progress = step / 600.0
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    # Tier 2: select active patch indices
    micro = engine.select_micro_tokens(images, step_progress=progress)
    keep_idx = micro.keep_indices if micro is not None else None

    # Pre-update forward pass
    logits, cls_emb = forward_with_token_budget(model, images, keep_indices=keep_idx)
    per_sample_loss = F.cross_entropy(logits, labels, reduction="none")

    # Sparse EMA probe every 8 steps for teacher-free reducible velocity
    ema_losses = None
    if step % 8 == 0:
        with torch.no_grad():
            ema_logits, _ = forward_with_token_budget(ema_model, images, keep_indices=keep_idx)
            ema_losses = F.cross_entropy(ema_logits, labels, reduction="none")

    optimizer.zero_grad(set_to_none=True)
    per_sample_loss.mean().backward()
    optimizer.step()

    # Fused multi-tensor EMA update every 4 steps
    if step % 4 == 0 and ema_params:
        with torch.no_grad():
            torch._foreach_mul_(ema_params, 0.88)
            torch._foreach_add_(ema_params, cur_params, alpha=0.12)

    # Co-evolve Tier 1 & Tier 2
    engine.observe(
        batch_ids,
        StepTelemetry(
            sample_losses=per_sample_loss.detach().cpu(),
            ema_sample_losses=ema_losses.detach().cpu() if ema_losses is not None else None,
            embeddings=cls_emb.detach() if (step + 1) % 12 == 0 else None,
            step_progress=progress,
        ),
        micro_result=micro,
    )
```

---

## Step 5: Export Audit & Wall-Clock Profile

```python
audit = engine.export_audit_report()
print("Detected near-duplicates (%):", audit["detected_near_duplicate_pct"])
print("Flagged noise clusters (%):  ", audit["flagged_unlearnable_noise_pct"])
print("Wall-clock profile:          ", audit["wall_clock_profile"])
```
