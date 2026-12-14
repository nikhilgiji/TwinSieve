"""Phase 1 M5 Pro Stress-Test Benchmark for ReSel (Two-Tier Recursive Data Selection).

Tests our core falsifiable hypotheses (H1–H5) under a strict WALL-CLOCK compute budget:
  - H1: Noise immunity without a teacher (30% pure random-noise corrupted samples)
  - H2: Duplicate suppression (+40% near-duplicate images)
  - H3: 2nd-order recursive geometry + micro-patch learning vs. 1st-order baselines
  - H4: Real wall-clock Pareto advantage (including 100% of selector overhead!)
  - H5: Long-tail / worst-group recall preservation

Supports:
  --dataset synthetic   Fast, zero-download structured visual-patch benchmark (~30s on MPS/CPU)
  --dataset cifar100    Real CIFAR-100 with optional duplicate/noise/imbalance stress injection
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptive_selector import (
    EmbeddingIndex,
    EngineConfig,
    MacroSelectorConfig,
    MicroSelectorConfig,
    RecursiveSelectionEngine,
    StepTelemetry,
    Vision2DPatchAdapter,
    resolve_device,
)
from adaptive_selector.torch_api.baselines import (
    InfoBatchSelector,
    RawLossMiningSelector,
    StaticSemDeDupSelector,
    UniformSelector,
)


# ---------------------------------------------------------------------------
# 1. Compact Patch-ViT Supporting Native Tier-2 Token Reduction
# ---------------------------------------------------------------------------


class CompactPatchViT(nn.Module):
    """Lightweight ViT that genuinely accelerates when Tier 2 drops redundant patches.

    When `keep_indices` [B, K] is supplied, self-attention runs ONLY over the K active
    tokens (+ CLS), producing true wall-clock FLOP and latency savings.
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        num_classes: int = 20,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        assert img_size % patch_size == 0
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.embed_dim = embed_dim

        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # Lightweight patch reconstruction head for per-patch self-supervised surprise telemetry
        self.patch_recon = nn.Linear(embed_dim, in_chans * patch_size * patch_size)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch_size
        gh, gw = h // p, w // p
        # [B, C, gh, p, gw, p] -> [B, gh*gw, C*p*p]
        return x.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c * p * p)

    def forward(
        self,
        x: torch.Tensor,
        keep_indices: torch.Tensor | None = None,
        return_patch_errors: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        b = x.shape[0]
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B, N, D]
        tokens = tokens + self.pos_embed

        if keep_indices is not None:
            idx_exp = keep_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            tokens = torch.gather(tokens, dim=1, index=idx_exp)

        cls = self.cls_token.expand(b, -1, -1)
        seq = torch.cat([cls, tokens], dim=1)
        seq = self.norm(self.blocks(seq))

        cls_emb = seq[:, 0]
        logits = self.head(cls_emb)

        patch_errs = None
        if return_patch_errors:
            patch_tokens = seq[:, 1:]
            pred_pixels = self.patch_recon(patch_tokens)
            target_pixels = self._patchify(x)
            if keep_indices is not None:
                t_exp = keep_indices.unsqueeze(-1).expand(-1, -1, target_pixels.shape[-1])
                target_pixels = torch.gather(target_pixels, dim=1, index=t_exp)
            patch_errs = ((pred_pixels - target_pixels) ** 2).mean(dim=-1)  # [B, K]

        return logits, cls_emb, patch_errs


# ---------------------------------------------------------------------------
# 2. Controlled Stress-Test Dataset Builder (Duplicates + Noise + Long-Tail)
# ---------------------------------------------------------------------------


@dataclass
class StressDatasetBundle:
    train_x: torch.Tensor          # [M_train, 3, H, W]
    train_y: torch.Tensor          # [M_train]
    train_is_noise: np.ndarray     # [M_train] bool ground truth for diagnostics only
    train_is_dup: np.ndarray       # [M_train] bool ground truth for diagnostics only
    val_x: torch.Tensor            # [M_val, 3, H, W]
    val_y: torch.Tensor            # [M_val]
    tail_classes: List[int]        # Minority classes for H5 worst-group evaluation
    num_classes: int
    patch_size: int


def make_synthetic_stress_dataset(
    num_classes: int = 32,
    head_per_class: int = 160,
    tail_per_class: int = 28,
    num_tail_classes: int = 8,
    dup_fraction: float = 0.50,
    noise_fraction: float = 0.45,
    seed: int = 42,
) -> StressDatasetBundle:
    """Builds a realistic 32x32 structured visual-patch stress dataset (zero download).

    Each class has a distinct multi-frequency visual motif placed in a 10x10 foreground
    region on a large redundant background (exercising BOTH Tier 1 macro selection
    and Tier 2 micro patch selection), plus heavy near-duplicates (50%), pure random-noise
    corrupted samples (45%), and long-tail minority classes.
    """
    rng = np.random.default_rng(seed)
    h, w = 32, 32

    # Generate distinct class prototype motifs (10x10x3)
    motifs = np.zeros((num_classes, 3, 10, 10), dtype=np.float32)
    yy, xx = np.meshgrid(np.linspace(-1, 1, 10), np.linspace(-1, 1, 10), indexing="ij")
    for c in range(num_classes):
        freq_x = 1.2 + 0.35 * (c % 6)
        freq_y = 1.2 + 0.35 * ((c // 6) % 6)
        phase = 0.5 * c
        angle = (np.pi * c) / num_classes
        xr = xx * np.cos(angle) - yy * np.sin(angle)
        yr = xx * np.sin(angle) + yy * np.cos(angle)
        base_pat = np.sin(np.pi * freq_x * xr + phase) * np.cos(np.pi * freq_y * yr)
        color_vec = rng.uniform(0.25, 0.9, size=(3, 1, 1)).astype(np.float32) * rng.choice([-1.0, 1.0], size=(3, 1, 1))
        motifs[c] = (base_pat[None, :, :] * color_vec).astype(np.float32)

    def render_sample(cls_id: int) -> np.ndarray:
        # Smooth, redundant low-frequency background covering ~90% of pixels
        bg_color = rng.uniform(-0.4, 0.4, size=(3, 1, 1)).astype(np.float32)
        img = np.broadcast_to(bg_color, (3, h, w)).copy()
        img += 0.14 * rng.normal(size=(3, h, w)).astype(np.float32)

        # Place class motif in a variable foreground patch region
        y0 = int(rng.integers(1, h - 11))
        x0 = int(rng.integers(1, w - 11))
        contrast = float(rng.uniform(0.55, 1.05))
        img[:, y0 : y0 + 10, x0 : x0 + 10] += contrast * motifs[cls_id]
        return img

    tail_classes = list(range(num_classes - num_tail_classes, num_classes))
    xs: List[np.ndarray] = []
    ys: List[int] = []
    is_noise: List[bool] = []
    is_dup: List[bool] = []

    # 1. Clean imbalanced core (head + tail classes)
    for c in range(num_classes):
        n_c = tail_per_class if c in tail_classes else head_per_class
        for _ in range(n_c):
            xs.append(render_sample(c))
            ys.append(c)
            is_noise.append(False)
            is_dup.append(False)

    n_clean = len(xs)

    # 2. Inject heavy near-duplicates (concentrated on a small subset of head images)
    n_dup = int(round(n_clean * dup_fraction))
    dup_seeds = rng.choice(head_per_class * 3, size=12, replace=False)
    for _ in range(n_dup):
        src = int(rng.choice(dup_seeds))
        xs.append(xs[src] + 0.02 * rng.normal(size=(3, h, w)).astype(np.float32))
        ys.append(ys[src])
        is_noise.append(False)
        is_dup.append(True)

    # 3. Inject unlearnable corrupted / pure-noise images with random labels
    n_noise = int(round(n_clean * noise_fraction))
    for _ in range(n_noise):
        noise_img = rng.normal(0.0, 1.2, size=(3, h, w)).astype(np.float32)
        xs.append(noise_img)
        ys.append(int(rng.integers(0, num_classes)))
        is_noise.append(True)
        is_dup.append(False)

    # Balanced clean validation set (60 per class)
    val_xs: List[np.ndarray] = []
    val_ys: List[int] = []
    for c in range(num_classes):
        for _ in range(60):
            val_xs.append(render_sample(c))
            val_ys.append(c)

    perm = rng.permutation(len(xs))
    train_x = torch.from_numpy(np.stack(xs, axis=0)[perm])
    train_y = torch.from_numpy(np.array(ys, dtype=np.int64)[perm])
    train_is_noise = np.array(is_noise, dtype=bool)[perm]
    train_is_dup = np.array(is_dup, dtype=bool)[perm]

    return StressDatasetBundle(
        train_x=train_x,
        train_y=train_y,
        train_is_noise=train_is_noise,
        train_is_dup=train_is_dup,
        val_x=torch.from_numpy(np.stack(val_xs, axis=0)),
        val_y=torch.from_numpy(np.array(val_ys, dtype=np.int64)),
        tail_classes=tail_classes,
        num_classes=num_classes,
        patch_size=4,
    )


def _load_cifar100_arrays(data_root: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CIFAR-100 as numpy uint8 arrays; uses fast HF CDN if not cached locally to avoid slow mirrors."""
    from pathlib import Path
    import torchvision

    if (Path(data_root) / "cifar-100-python").exists():
        tr = torchvision.datasets.CIFAR100(root=data_root, train=True, download=False)
        va = torchvision.datasets.CIFAR100(root=data_root, train=False, download=False)
        return tr.data, np.array(tr.targets, dtype=np.int64), va.data, np.array(va.targets, dtype=np.int64)

    cache_npz = Path(data_root) / "cifar100_hf_cache.npz"
    if cache_npz.exists():
        d = np.load(cache_npz)
        return d["tr_x"], d["tr_y"], d["va_x"], d["va_y"]

    try:
        from datasets import load_dataset
        ds = load_dataset("uoft-cs/cifar100")
        tr_x = np.stack([np.asarray(img, dtype=np.uint8) for img in ds["train"]["img"]], axis=0)
        tr_y = np.asarray(ds["train"]["fine_label"], dtype=np.int64)
        va_x = np.stack([np.asarray(img, dtype=np.uint8) for img in ds["test"]["img"]], axis=0)
        va_y = np.asarray(ds["test"]["fine_label"], dtype=np.int64)
        Path(data_root).mkdir(parents=True, exist_ok=True)
        np.savez(cache_npz, tr_x=tr_x, tr_y=tr_y, va_x=va_x, va_y=va_y)
        return tr_x, tr_y, va_x, va_y
    except Exception:
        tr = torchvision.datasets.CIFAR100(root=data_root, train=True, download=True)
        va = torchvision.datasets.CIFAR100(root=data_root, train=False, download=True)
        return tr.data, np.array(tr.targets, dtype=np.int64), va.data, np.array(va.targets, dtype=np.int64)


def make_cifar100_stress_dataset(
    dup_fraction: float = 0.30,
    noise_fraction: float = 0.25,
    imbalance_factor: float = 10.0,
    data_root: str = "data",
    seed: int = 42,
) -> StressDatasetBundle:
    """Loads real CIFAR-100 and injects controlled duplicates, noise, and long-tail skew."""
    rng = np.random.default_rng(seed)
    tr_data, tr_targets, va_data, va_targets = _load_cifar100_arrays(data_root)

    raw_x = torch.from_numpy(tr_data).permute(0, 3, 1, 2).float() / 255.0
    raw_y = torch.from_numpy(tr_targets).long()
    mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
    std = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
    raw_x = (raw_x - mean) / std

    val_x = (torch.from_numpy(va_data).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    val_y = torch.from_numpy(va_targets).long()

    # Exponential long-tail subsampling across 100 classes
    kept_idx: List[np.ndarray] = []
    for c in range(100):
        c_idx = torch.nonzero(raw_y == c, as_tuple=False).squeeze(1).numpy()
        n_keep = int(round(len(c_idx) * (imbalance_factor ** (-c / 99.0))))
        kept_idx.append(rng.choice(c_idx, size=max(20, n_keep), replace=False))
    clean_idx = np.concatenate(kept_idx)

    xs = [raw_x[clean_idx]]
    ys = [raw_y[clean_idx]]
    is_noise = [np.zeros(len(clean_idx), dtype=bool)]
    is_dup = [np.zeros(len(clean_idx), dtype=bool)]

    n_clean = len(clean_idx)
    if dup_fraction > 0:
        n_dup = int(round(n_clean * dup_fraction))
        dup_pool = clean_idx[: min(200, n_clean)]
        picks = rng.choice(dup_pool, size=n_dup, replace=True)
        dup_x = raw_x[picks] + 0.03 * torch.randn(n_dup, 3, 32, 32)
        xs.append(dup_x)
        ys.append(raw_y[picks])
        is_noise.append(np.zeros(n_dup, dtype=bool))
        is_dup.append(np.ones(n_dup, dtype=bool))

    if noise_fraction > 0:
        n_noise = int(round(n_clean * noise_fraction))
        noise_x = torch.randn(n_noise, 3, 32, 32) * 1.3
        noise_y = torch.from_numpy(rng.integers(0, 100, size=n_noise))
        xs.append(noise_x)
        ys.append(noise_y)
        is_noise.append(np.ones(n_noise, dtype=bool))
        is_dup.append(np.zeros(n_noise, dtype=bool))

    all_x = torch.cat(xs, dim=0)
    all_y = torch.cat(ys, dim=0)
    all_noise = np.concatenate(is_noise)
    all_dup = np.concatenate(is_dup)

    perm = rng.permutation(len(all_x))
    return StressDatasetBundle(
        train_x=all_x[perm],
        train_y=all_y[perm],
        train_is_noise=all_noise[perm],
        train_is_dup=all_dup[perm],
        val_x=val_x,
        val_y=val_y,
        tail_classes=list(range(75, 100)),
        num_classes=100,
        patch_size=4,
    )


# ---------------------------------------------------------------------------
# 3. Unified Compute-Normalized Evaluation Runner
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_model(
    model: CompactPatchViT,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    tail_classes: List[int],
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    preds_all = []
    for start in range(0, len(val_x), 256):
        xb = val_x[start : start + 256].to(device)
        logits, _, _ = model(xb, keep_indices=None)
        preds_all.append(logits.argmax(dim=-1).cpu())
    preds = torch.cat(preds_all, dim=0)
    top1 = float((preds == val_y).float().mean().item() * 100.0)

    tail_mask = torch.isin(val_y, torch.tensor(tail_classes))
    tail_acc = float((preds[tail_mask] == val_y[tail_mask]).float().mean().item() * 100.0)
    model.train()
    return top1, tail_acc


def run_method(
    method_name: str,
    bundle: StressDatasetBundle,
    base_descriptors: np.ndarray,
    wall_clock_budget_sec: float,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, float]:
    """Train a fresh Patch-ViT under a strict total wall-clock budget (including selector overhead!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = CompactPatchViT(
        img_size=bundle.train_x.shape[-1],
        patch_size=bundle.patch_size,
        num_classes=bundle.num_classes,
    ).to(device)
    base_lr = 1.5e-3
    min_lr = 1.5e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=5e-2)

    ema_model: CompactPatchViT | None = None
    engine: RecursiveSelectionEngine | None = None
    baseline = None
    use_tier2 = False

    n_samples = len(bundle.train_x)
    t0_setup = time.perf_counter()

    if method_name == "uniform":
        baseline = UniformSelector(n_samples, seed=seed)
    elif method_name == "raw_loss":
        baseline = RawLossMiningSelector(n_samples, temperature=0.8, seed=seed)
    elif method_name == "infobatch":
        baseline = InfoBatchSelector(n_samples, prune_ratio=0.5, seed=seed)
    elif method_name == "static_semdedup":
        baseline = StaticSemDeDupSelector(base_descriptors, keep_fraction=0.65, num_clusters=24, seed=seed)
    elif method_name in ("resel_macro", "resel_full"):
        use_tier2 = method_name == "resel_full"
        # Use 0.72 keep_ratio on dense 32px real CIFAR-100 thumbnails (objects fill ~85% of frame),
        # and 0.55 on sparse-background / higher-res layouts.
        tier2_keep = 0.72 if bundle.num_classes >= 100 else 0.55
        index = EmbeddingIndex(base_descriptors, initial_clusters=24, seed=seed)
        cfg = EngineConfig(
            macro=MacroSelectorConfig(
                initial_clusters=24,
                max_clusters=48,
                min_cluster_size=20,
                velocity_mode="hybrid",
                eta_policy=0.35,
                rho_memory=0.85,
                gamma_rank=1.20,
                beta_ucb=0.15,
                lambda_decay=0.25,
                epsilon_explore=0.06,
                max_log_weight_clip=4.5,
                max_positive_boost=0.75,
                warmup_steps=15,
                projector_update_every=12,
                rank_update_every=24,
                refine_clusters_every=600,
                enable_geometry_recursion=True,
            ),
            micro=MicroSelectorConfig(
                enabled=use_tier2,
                keep_ratio=tier2_keep,
                scaffold_ratio=0.25,
                temperature=0.8,
                update_every=4,
                warmup_steps=10,
            ),
            device=str(device),
            seed=seed,
        )
        adapter = Vision2DPatchAdapter(patch_size=bundle.patch_size) if use_tier2 else None
        engine = RecursiveSelectionEngine(index=index, config=cfg, adapter=adapter)
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
    else:
        raise ValueError(f"Unknown method: {method_name}")

    # Pre-cache parameter lists for fused single-kernel CUDA/MPS EMA updates
    ema_params = list(ema_model.parameters()) if ema_model is not None else []
    cur_params = list(model.parameters()) if ema_model is not None else []

    # Count selector setup/indexing time honestly against the wall-clock budget!
    setup_time = time.perf_counter() - t0_setup
    start_time = time.perf_counter() - setup_time

    steps = 0
    noise_sampled = 0
    dup_sampled = 0
    total_sampled = 0
    history: List[Dict[str, float]] = []
    eval_every = max(15.0, wall_clock_budget_sec / 4.0) if wall_clock_budget_sec >= 40.0 else wall_clock_budget_sec + 1.0
    next_eval_at = eval_every

    while (time.perf_counter() - start_time) < wall_clock_budget_sec:
        elapsed = time.perf_counter() - start_time
        progress = min(1.0, elapsed / max(wall_clock_budget_sec, 1e-6))

        # Wall-clock cosine LR decay (identical schedule across all methods)
        cur_lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + float(np.cos(np.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if engine is not None:
            batch_ids = engine.sample_batch_indices(batch_size)
            sample_weights = torch.ones(batch_size, device=device)
        else:
            assert baseline is not None
            batch_ids, w_np = baseline.sample_batch_indices(batch_size)
            sample_weights = torch.from_numpy(w_np).to(device)

        noise_sampled += int(bundle.train_is_noise[batch_ids].sum())
        dup_sampled += int(bundle.train_is_dup[batch_ids].sum())
        total_sampled += len(batch_ids)

        xb = bundle.train_x[batch_ids].to(device, non_blocking=True)
        yb = bundle.train_y[batch_ids].to(device, non_blocking=True)

        # Standard CIFAR augmentation on GPU: RandomHorizontalFlip + RandomCrop(32, padding=4)
        # Fair across every baseline; prevents high-epoch overfitting on 90s T4 runs.
        if bundle.num_classes >= 100:
            flip_mask = torch.rand(xb.shape[0], device=device) < 0.5
            if flip_mask.any():
                xb = xb.clone()
                xb[flip_mask] = torch.flip(xb[flip_mask], dims=[-1])
            # Vectorized random shift crop (padding=4 reflect)
            xb_pad = F.pad(xb, (4, 4, 4, 4), mode="reflect")
            oy = int(torch.randint(0, 9, (1,)).item())
            ox = int(torch.randint(0, 9, (1,)).item())
            xb = xb_pad[:, :, oy : oy + 32, ox : ox + 32].contiguous()

        micro_res = engine.select_micro_tokens(xb, step_progress=progress) if (engine and use_tier2) else None
        keep_idx = micro_res.keep_indices if micro_res is not None else None

        # Sparse EMA probe every 8 steps (~3% total FLOP overhead)
        run_ema_probe = (ema_model is not None) and (steps % 8 == 0)

        if engine is not None:
            engine.profiler.start("backbone")

        logits, cls_emb, patch_errs = model(
            xb,
            keep_indices=keep_idx,
            return_patch_errors=(use_tier2 and run_ema_probe),
        )
        per_sample_ce = F.cross_entropy(logits, yb, reduction="none")
        loss = (per_sample_ce * sample_weights).mean()
        if patch_errs is not None:
            loss = loss + 0.05 * patch_errs.mean()

        ema_losses = None
        patch_reducible = None
        if run_ema_probe and ema_model is not None:
            with torch.no_grad():
                ema_logits, _, ema_patch_errs = ema_model(
                    xb,
                    keep_indices=keep_idx,
                    return_patch_errors=use_tier2,
                )
                ema_losses = F.cross_entropy(ema_logits, yb, reduction="none")
                if use_tier2 and patch_errs is not None and ema_patch_errs is not None:
                    patch_reducible = (ema_patch_errs - patch_errs.detach()).clamp(min=0.0)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # Fused multi-tensor EMA update every 4 steps (zero per-tensor Python kernel loop overhead)
        if ema_model is not None and (steps % 4 == 0):
            with torch.no_grad():
                torch._foreach_mul_(ema_params, 0.85)
                torch._foreach_add_(ema_params, cur_params, alpha=0.15)

        # Pull per-sample losses to CPU *inside* the backbone timer so async CUDA execution time
        # is properly attributed to backbone compute rather than leaking into observe() overhead.
        ce_cpu = per_sample_ce.detach().cpu()
        ema_cpu = ema_losses.detach().cpu() if ema_losses is not None else None

        if engine is not None:
            engine.profiler.stop("backbone")
            need_emb = ((steps + 1) % 12 == 0)
            engine.observe(
                batch_ids,
                StepTelemetry(
                    sample_losses=ce_cpu,
                    ema_sample_losses=ema_cpu,
                    embeddings=cls_emb.detach() if need_emb else None,
                    patch_reducible_errors=patch_reducible,
                    active_patch_indices=keep_idx,
                    step_progress=progress,
                ),
                micro_result=micro_res,
            )
        else:
            assert baseline is not None
            baseline.observe(batch_ids, ce_cpu.numpy())

        steps += 1
        cur_elapsed = time.perf_counter() - start_time
        if cur_elapsed >= next_eval_at and cur_elapsed < wall_clock_budget_sec - 2.0:
            t_ev0 = time.perf_counter()
            ep_top1, ep_tail = evaluate_model(model, bundle.val_x, bundle.val_y, bundle.tail_classes, device)
            # Exclude evaluation pause cleanly from training wall-clock timer
            start_time += time.perf_counter() - t_ev0
            history.append({"wall_sec": round(cur_elapsed, 1), "step": steps, "top1": round(ep_top1, 2), "tail_acc": round(ep_tail, 2)})
            next_eval_at += eval_every

    # Sync accelerator before final eval
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

    top1, tail_acc = evaluate_model(model, bundle.val_x, bundle.val_y, bundle.tail_classes, device)
    history.append({"wall_sec": round(wall_clock_budget_sec, 1), "step": steps, "top1": round(top1, 2), "tail_acc": round(tail_acc, 2)})
    sel_overhead_pct = engine.profiler.overhead_ratio() * 100.0 if engine is not None else 0.0

    return {
        "top1": top1,
        "tail_acc": tail_acc,
        "steps": float(steps),
        "noise_sampled_pct": 100.0 * noise_sampled / max(total_sampled, 1),
        "dup_sampled_pct": 100.0 * dup_sampled / max(total_sampled, 1),
        "setup_sec": setup_time,
        "sel_overhead_pct": round(sel_overhead_pct, 2),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 ReSel Wall-Clock Stress Benchmark")
    parser.add_argument("--dataset", choices=["synthetic", "cifar100"], default="synthetic")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--regime", choices=["stress", "clean"], default="stress", help="'stress' injects noise+dups+LT; 'clean' verifies zero-regression on clean data")
    parser.add_argument("--budget-sec", type=float, default=12.0, help="Strict wall-clock seconds per method")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"=== Phase 1 ReSel Benchmark | dataset={args.dataset} | regime={args.regime} | device={device} | budget={args.budget_sec:.1f}s ===")

    if args.dataset == "synthetic":
        if args.regime == "clean":
            bundle = make_synthetic_stress_dataset(
                head_per_class=160,
                tail_per_class=160,
                num_tail_classes=8,
                dup_fraction=0.0,
                noise_fraction=0.0,
                seed=args.seed,
            )
        else:
            bundle = make_synthetic_stress_dataset(seed=args.seed)
    else:
        if args.regime == "clean":
            bundle = make_cifar100_stress_dataset(
                dup_fraction=0.0,
                noise_fraction=0.0,
                imbalance_factor=1.0,
                data_root=args.data_root,
                seed=args.seed,
            )
        else:
            bundle = make_cifar100_stress_dataset(data_root=args.data_root, seed=args.seed)

    print(
        f"Train samples: {len(bundle.train_x)} "
        f"(noise={100*bundle.train_is_noise.mean():.1f}%, dup={100*bundle.train_is_dup.mean():.1f}%) | "
        f"Val samples: {len(bundle.val_x)} | Classes: {bundle.num_classes}"
    )

    # Pre-index oracle-free base descriptors once (timed and reported)
    t_idx = time.perf_counter()
    desc_chunks = []
    for start in range(0, len(bundle.train_x), 512):
        xb = bundle.train_x[start : start + 512].to(device)
        desc_chunks.append(Vision2DPatchAdapter.extract_base_image_descriptor(xb, grid=4).cpu().numpy())
    base_desc = np.concatenate(desc_chunks, axis=0)
    index_sec = time.perf_counter() - t_idx
    print(f"Oracle-free base indexing completed in {index_sec:.2f}s (dim={base_desc.shape[1]})\n")

    methods = ["uniform", "raw_loss", "infobatch", "static_semdedup", "resel_macro", "resel_full"]
    header = (
        f"{'Method':<16} | {'Val Top-1':>9} | {'Tail Acc':>8} | {'Steps':>6} | "
        f"{'Noise %':>7} | {'Dup %':>6} | {'Setup s':>7}"
    )
    print(header)
    print("-" * len(header))

    all_results: Dict[str, Dict[str, float]] = {}
    for m in methods:
        res = run_method(
            method_name=m,
            bundle=bundle,
            base_descriptors=base_desc,
            wall_clock_budget_sec=args.budget_sec,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
        )
        all_results[m] = res
        print(
            f"{m:<16} | {res['top1']:8.2f}% | {res['tail_acc']:7.2f}% | {int(res['steps']):6d} | "
            f"{res['noise_sampled_pct']:6.1f}% | {res['dup_sampled_pct']:5.1f}% | {res['setup_sec']:6.2f}s"
        )

    if args.out_json:
        import json
        from pathlib import Path
        payload = {
            "dataset": args.dataset,
            "regime": args.regime,
            "budget_sec": args.budget_sec,
            "seed": args.seed,
            "index_sec": round(index_sec, 4),
            "results": all_results,
        }
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(payload, indent=2))
        print(f"\nSaved JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
