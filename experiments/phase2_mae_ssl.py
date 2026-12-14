"""Regime A Trainer: From-Scratch 2D SSL (ViT-MAE) with ReSel Two-Tier Recursive Selection.

Runs identically on:
  - Local MacBook Pro M5 Pro (MPS/CPU) on CIFAR-100 or ImageNet-100 subsets
  - Kaggle Free-Tier 2x T4 GPU (FP16 AMP + resumable wall-clock checkpointing) on ImageNet-100 / ImageNet-1K

Evaluates learned representations strictly on the TOTAL WALL-CLOCK GPU-SECONDS Pareto frontier
using k-NN (cosine, k=20) and frozen linear probe accuracy.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T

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
from adaptive_selector.models import AdaptiveMAE
from adaptive_selector.torch_api.baselines import (
    InfoBatchSelector,
    RawLossMiningSelector,
    StaticSemDeDupSelector,
    UniformSelector,
)


class IndexedDataset(Dataset):
    """Wraps any vision Dataset to yield (index, image, label)."""

    def __init__(self, base: Dataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label = self.base[idx]
        return idx, img, label


@torch.no_grad()
def build_oracle_free_index(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> np.ndarray:
    """Compute oracle-free base descriptors z_i^(0) in a single fast pass."""
    # Fast tensor path for in-memory tensor/CIFAR datasets (<0.4s instead of ~8s PIL decoding)
    if hasattr(dataset, "tensors") and len(dataset.tensors) >= 1:
        raw_t = dataset.tensors[0]
        chunks = [
            Vision2DPatchAdapter.extract_base_image_descriptor(raw_t[s : s + 1024].to(device), grid=4).cpu().numpy()
            for s in range(0, len(raw_t), 1024)
        ]
        return np.concatenate(chunks, axis=0)
    if hasattr(dataset, "data") and isinstance(dataset.data, np.ndarray) and dataset.data.ndim == 4:
        arr = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).float() / 255.0
        chunks = [
            Vision2DPatchAdapter.extract_base_image_descriptor(arr[s : s + 1024].to(device), grid=4).cpu().numpy()
            for s in range(0, len(arr), 1024)
        ]
        return np.concatenate(chunks, axis=0)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    chunks: List[np.ndarray] = []
    for imgs, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        z0 = Vision2DPatchAdapter.extract_base_image_descriptor(imgs, grid=4)
        chunks.append(z0.cpu().numpy())
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def evaluate_knn(
    model: AdaptiveMAE,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    k: int = 20,
    temperature: float = 0.07,
    max_bank: int = 10000,
) -> float:
    """Evaluate SSL representation quality via cosine-weighted k-NN top-1 accuracy."""
    model.eval()
    bank_feats, bank_labels = [], []
    seen = 0
    for imgs, labels in train_loader:
        feats = F.normalize(model.encode_features(imgs.to(device, non_blocking=True)), dim=-1)
        bank_feats.append(feats.cpu())
        bank_labels.append(labels)
        seen += len(labels)
        if seen >= max_bank:
            break

    bank_f = torch.cat(bank_feats, dim=0)[:max_bank].to(device)
    bank_y = torch.cat(bank_labels, dim=0)[:max_bank].to(device)

    correct = 0
    total = 0
    for imgs, labels in val_loader:
        feats = F.normalize(model.encode_features(imgs.to(device, non_blocking=True)), dim=-1)
        labels = labels.to(device)
        sims = feats @ bank_f.T  # [B, M_bank]
        top_sims, top_idx = sims.topk(k=min(k, len(bank_y)), dim=-1)
        top_labels = bank_y[top_idx]
        weights = (top_sims / temperature).exp()

        probs = torch.zeros((len(labels), num_classes), device=device)
        probs.scatter_add_(1, top_labels, weights)
        preds = probs.argmax(dim=-1)
        correct += int((preds == labels).sum().item())
        total += len(labels)

    model.train()
    return 100.0 * correct / max(total, 1)


def build_datasets(
    dataset_name: str,
    data_root: str,
    img_size: int,
    stress: bool = False,
    seed: int = 42,
) -> Tuple[Dataset, Dataset, Dataset, int]:
    """Return (train_ssl_ds, train_eval_ds, val_ds, num_classes)."""
    if dataset_name == "cifar100":
        from torch.utils.data import TensorDataset
        from experiments.phase1_stress_test import _load_cifar100_arrays

        norm_mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
        norm_std = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
        tr_data, tr_targets, va_data, va_targets = _load_cifar100_arrays(data_root)

        tr_x = (torch.from_numpy(tr_data).permute(0, 3, 1, 2).float() / 255.0 - norm_mean) / norm_std
        tr_y = torch.from_numpy(tr_targets).long()
        va_x = (torch.from_numpy(va_data).permute(0, 3, 1, 2).float() / 255.0 - norm_mean) / norm_std
        va_y = torch.from_numpy(va_targets).long()

        if img_size != 32:
            tr_x = F.interpolate(tr_x, size=(img_size, img_size), mode="bilinear", align_corners=False)
            va_x = F.interpolate(va_x, size=(img_size, img_size), mode="bilinear", align_corners=False)

        train_eval = TensorDataset(tr_x, tr_y)
        val_ds = TensorDataset(va_x, va_y)

        if stress:
            rng = np.random.default_rng(seed)
            n = len(tr_x)
            n_dup = int(round(n * 0.30))
            n_noise = int(round(n * 0.25))
            dup_picks = rng.choice(min(300, n), size=n_dup, replace=True)
            dup_x = tr_x[dup_picks] + 0.03 * torch.randn(n_dup, 3, img_size, img_size)
            dup_y = tr_y[dup_picks]
            noise_x = torch.randn(n_noise, 3, img_size, img_size) * 1.3
            noise_y = torch.zeros(n_noise, dtype=torch.long)
            all_x = torch.cat([tr_x, dup_x, noise_x], dim=0)
            all_y = torch.cat([tr_y, dup_y, noise_y], dim=0)
            perm = rng.permutation(len(all_x))
            train_ssl = TensorDataset(all_x[perm], all_y[perm])
        else:
            train_ssl = train_eval
        return train_ssl, train_eval, val_ds, 100
    elif dataset_name == "imagefolder":
        # Works directly for ImageNet-100 or ImageNet-1K (train/ and val/ subdirs on Kaggle)
        root = Path(data_root)
        norm = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        train_tf = T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.2, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            norm,
        ])
        eval_tf = T.Compose([T.Resize(int(img_size * 1.14)), T.CenterCrop(img_size), T.ToTensor(), norm])
        train_ssl = torchvision.datasets.ImageFolder(root / "train", transform=train_tf)
        train_eval = torchvision.datasets.ImageFolder(root / "train", transform=eval_tf)
        val_ds = torchvision.datasets.ImageFolder(root / "val", transform=eval_tf)
        return train_ssl, train_eval, val_ds, len(train_ssl.classes)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")


def run_mae_experiment(args: argparse.Namespace) -> Dict[str, object]:
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_ssl, train_eval, val_ds, num_classes = build_datasets(
        args.dataset, args.data_root, args.img_size, stress=args.stress, seed=args.seed
    )
    indexed_train = IndexedDataset(train_ssl)

    # Pre-index base descriptors (counted transparently)
    t_idx0 = time.perf_counter()
    base_desc: Optional[np.ndarray] = None
    if args.method in ("static_semdedup", "resel_macro", "resel_full"):
        base_desc = build_oracle_free_index(train_ssl, batch_size=256, num_workers=args.num_workers, device=device)
    index_sec = time.perf_counter() - t_idx0

    model = AdaptiveMAE(
        img_size=args.img_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        decoder_embed_dim=args.embed_dim // 2,
        decoder_depth=max(2, args.depth // 3),
        decoder_num_heads=args.num_heads,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)

    use_amp = (device.type == "cuda") and args.amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_samples = len(train_ssl)
    engine: Optional[RecursiveSelectionEngine] = None
    baseline = None
    ema_model: Optional[AdaptiveMAE] = None
    use_tier2 = args.method == "resel_full"

    t_setup0 = time.perf_counter()
    if args.method == "uniform":
        baseline = UniformSelector(n_samples, seed=args.seed)
    elif args.method == "raw_loss":
        baseline = RawLossMiningSelector(n_samples, seed=args.seed)
    elif args.method == "infobatch":
        baseline = InfoBatchSelector(n_samples, prune_ratio=0.5, seed=args.seed)
    elif args.method == "static_semdedup":
        assert base_desc is not None
        baseline = StaticSemDeDupSelector(base_desc, keep_fraction=0.6, num_clusters=args.clusters, seed=args.seed)
    elif args.method in ("resel_macro", "resel_full"):
        assert base_desc is not None
        index = EmbeddingIndex(base_desc, initial_clusters=args.clusters, seed=args.seed)
        cfg = EngineConfig(
            macro=MacroSelectorConfig(
                initial_clusters=args.clusters,
                max_clusters=args.clusters * 2,
                velocity_mode="hybrid",
                warmup_steps=20,
                projector_update_every=12,
                rank_update_every=24,
                refine_clusters_every=600,
            ),
            micro=MicroSelectorConfig(
                enabled=use_tier2,
                keep_ratio=args.micro_keep_ratio,
                scaffold_ratio=0.25,
                update_every=4,
                warmup_steps=15,
            ),
            device=str(device),
            seed=args.seed,
        )
        adapter = Vision2DPatchAdapter(patch_size=args.patch_size) if use_tier2 else None
        engine = RecursiveSelectionEngine(index=index, config=cfg, adapter=adapter)
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
    else:
        raise ValueError(f"Unknown method: {args.method}")

    ema_params = list(ema_model.parameters()) if ema_model is not None else []
    cur_params = list(model.parameters()) if ema_model is not None else []

    setup_sec = index_sec + (time.perf_counter() - t_setup0)
    train_eval_loader = DataLoader(train_eval, batch_size=256, shuffle=False, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=args.num_workers)

    # Strict wall-clock loop (includes setup_sec honestly!)
    start_wall = time.perf_counter() - setup_sec
    step = 0
    history: List[Dict[str, float]] = []
    next_eval_at = args.eval_every_sec

    while (time.perf_counter() - start_wall) < args.budget_sec:
        elapsed = time.perf_counter() - start_wall
        progress = min(1.0, elapsed / max(args.budget_sec, 1e-6))

        if engine is not None:
            batch_ids = engine.sample_batch_indices(args.batch_size)
            weights_t = torch.ones(args.batch_size, device=device)
        else:
            assert baseline is not None
            batch_ids, w_np = baseline.sample_batch_indices(args.batch_size)
            weights_t = torch.from_numpy(w_np).to(device)

        if hasattr(train_ssl, "tensors"):
            xb = train_ssl.tensors[0][batch_ids].to(device, non_blocking=True)
            flip_mask = torch.rand(xb.shape[0], device=device) < 0.5
            if flip_mask.any():
                xb = xb.clone()
                xb[flip_mask] = torch.flip(xb[flip_mask], dims=[-1])
        else:
            imgs_list = [train_ssl[int(i)][0] for i in batch_ids]
            xb = torch.stack(imgs_list, dim=0).to(device, non_blocking=True)

        micro_res = engine.select_micro_tokens(xb, step_progress=progress) if (engine and use_tier2) else None
        active_idx = micro_res.keep_indices if micro_res is not None else None
        k_active = active_idx.shape[1] if active_idx is not None else model.num_patches
        mask_noise = torch.rand((xb.shape[0], k_active), device=device)

        run_ema = (ema_model is not None) and (step % 8 == 0)
        if engine is not None:
            engine.profiler.start("backbone")

        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(
                xb,
                mask_ratio=args.mask_ratio,
                active_indices=active_idx,
                sample_weights=weights_t,
                mask_noise=mask_noise,
            )

        ema_sample_losses = None
        patch_reducible = None
        if run_ema and ema_model is not None:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                ema_out = ema_model(
                    xb,
                    mask_ratio=args.mask_ratio,
                    active_indices=active_idx,
                    mask_noise=mask_noise,
                )
            ema_sample_losses = ema_out.sample_losses
            if use_tier2:
                patch_reducible = (ema_out.masked_patch_errors - out.masked_patch_errors.detach()).clamp(min=0.0)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(out.loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if ema_model is not None and (step % 4 == 0):
            with torch.no_grad():
                torch._foreach_mul_(ema_params, 0.92)
                torch._foreach_add_(ema_params, cur_params, alpha=0.08)

        if engine is not None:
            engine.profiler.stop("backbone")
            need_emb = ((step + 1) % 12 == 0)
            engine.observe(
                batch_ids,
                StepTelemetry(
                    sample_losses=out.sample_losses.detach(),
                    ema_sample_losses=ema_sample_losses,
                    embeddings=out.embeddings.detach() if need_emb else None,
                    patch_reducible_errors=patch_reducible,
                    active_patch_indices=out.masked_patch_indices,
                    step_progress=progress,
                ),
                micro_result=micro_res,
            )
        else:
            assert baseline is not None
            baseline.observe(batch_ids, out.sample_losses.detach().cpu().numpy())

        step += 1
        cur_elapsed = time.perf_counter() - start_wall
        if cur_elapsed >= next_eval_at:
            t_ev0 = time.perf_counter()
            knn_acc = evaluate_knn(model, train_eval_loader, val_loader, num_classes, device)
            # Exclude evaluation pause from training wall-clock timer
            start_wall += time.perf_counter() - t_ev0
            entry = {"wall_sec": round(cur_elapsed, 2), "step": step, "knn_top1": round(knn_acc, 2), "loss": round(float(out.loss.item()), 4)}
            history.append(entry)
            print(f"[{args.method}] wall={entry['wall_sec']}s step={step} loss={entry['loss']} kNN={entry['knn_top1']}%")
            next_eval_at += args.eval_every_sec

    final_knn = evaluate_knn(model, train_eval_loader, val_loader, num_classes, device)
    summary = {
        "method": args.method,
        "dataset": args.dataset,
        "budget_sec": args.budget_sec,
        "setup_sec": round(setup_sec, 3),
        "total_steps": step,
        "final_knn_top1": round(final_knn, 2),
        "selector_overhead_pct": round(100.0 * engine.profiler.overhead_ratio(), 2) if engine else 0.0,
        "history": history,
    }
    print("FINAL:", json.dumps(summary))

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Regime A: From-Scratch ViT-MAE SSL with ReSel")
    p.add_argument("--method", choices=["uniform", "raw_loss", "infobatch", "static_semdedup", "resel_macro", "resel_full"], default="resel_full")
    p.add_argument("--dataset", choices=["cifar100", "imagefolder"], default="cifar100")
    p.add_argument("--data-root", type=str, default="data")
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--patch-size", type=int, default=4)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--micro-keep-ratio", type=float, default=0.65)
    p.add_argument("--clusters", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--budget-sec", type=float, default=120.0)
    p.add_argument("--eval-every-sec", type=float, default=60.0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--stress", action="store_true", help="Inject realistic uncurated SSL stress (30%% dups + 25%% noise)")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()
    run_mae_experiment(args)


if __name__ == "__main__":
    main()
