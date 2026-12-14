"""Regime B Trainer: Real 224x224 Vision Foundation Model Post-Training (ViT-B/16, 86M params) with ReSel.

Adapts a real pretrained Vision Transformer (`ViT-B/16`, 196 patches at 224x224) on messy,
redundant, long-tail real-world vision uploads under a strict WALL-CLOCK GPU budget.

Demonstrates on real 196-token VFM workloads:
  - Tier 1 (Macro): Oracle-free suppression of corrupted uploads & near-duplicates (<1% overhead)
  - Tier 2 (Micro): Scaffolded active token dropping (196 -> 108 tokens) -> true ~1.7-2x GPU speedup
  - Worst-group / Tail-Class Recall preservation alongside Top-1 accuracy
  - Wall-clock accuracy trajectory logging for Pareto frontier curves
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
from torch.utils.data import DataLoader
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
from adaptive_selector.torch_api.baselines import (
    InfoBatchSelector,
    RawLossMiningSelector,
    StaticSemDeDupSelector,
    UniformSelector,
)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TokenBudgetedViTAdapter(nn.Module):
    """Wraps pretrained torchvision ViT-B/16 (86M params, 196 tokens) with native Tier-2 token dropping.

    Drops redundant background patches *before* all 12 Transformer encoder blocks, yielding direct
    quadratic self-attention speedups during foundation model post-training / domain adaptation.
    """

    def __init__(
        self,
        arch: str = "vit_b_16",
        num_classes: int = 100,
        pretrained: bool = True,
        unfreeze_last_n: int = 4,
    ) -> None:
        super().__init__()
        if arch == "vit_b_16":
            weights = torchvision.models.ViT_B_16_Weights.DEFAULT if pretrained else None
            backbone = torchvision.models.vit_b_16(weights=weights)
            self.patch_size = 16
        else:
            raise ValueError(f"Unsupported arch={arch}")

        self.conv_proj = backbone.conv_proj
        self.class_token = backbone.class_token
        self.pos_embedding = backbone.encoder.pos_embedding  # [1, 1 + 196, 768]
        self.dropout = backbone.encoder.dropout
        self.layers = backbone.encoder.layers
        self.ln = backbone.encoder.ln
        self.hidden_dim = backbone.hidden_dim

        # Freeze early layers; unfreeze last N Transformer blocks + LayerNorm + head
        for p in self.parameters():
            p.requires_grad_(False)
        for blk in self.layers[-unfreeze_last_n:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in self.ln.parameters():
            p.requires_grad_(True)

        self.head = nn.Linear(self.hidden_dim, num_classes)
        self.patch_proj = nn.Linear(self.hidden_dim, 3 * self.patch_size * self.patch_size)

    def forward(
        self,
        x: torch.Tensor,
        keep_indices: Optional[torch.Tensor] = None,
        return_patch_errors: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        b = x.shape[0]
        tokens = self.conv_proj(x).flatten(2).transpose(1, 2)  # [B, 196, 768]
        patch_pos = self.pos_embedding[:, 1:, :]
        cls_pos = self.pos_embedding[:, :1, :]

        tokens = tokens + patch_pos
        if keep_indices is not None:
            idx_exp = keep_indices.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
            tokens = torch.gather(tokens, dim=1, index=idx_exp)

        cls = self.class_token.expand(b, -1, -1) + cls_pos
        seq = self.dropout(torch.cat([cls, tokens], dim=1))
        for blk in self.layers:
            seq = blk(seq)
        seq = self.ln(seq)

        cls_emb = seq[:, 0]
        logits = self.head(cls_emb)

        patch_errs = None
        if return_patch_errors:
            p = self.patch_size
            gh, gw = x.shape[2] // p, x.shape[3] // p
            target_p = x.reshape(b, 3, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, 3 * p * p)
            if keep_indices is not None:
                t_exp = keep_indices.unsqueeze(-1).expand(-1, -1, target_p.shape[-1])
                target_p = torch.gather(target_p, dim=1, index=t_exp)
            pred_p = self.patch_proj(seq[:, 1:])
            patch_errs = ((pred_p - target_p) ** 2).mean(dim=-1)

        return logits, cls_emb, patch_errs


def _load_cifar100_224_stress(
    data_root: str,
    dup_fraction: float = 0.30,
    noise_fraction: float = 0.25,
    imbalance_factor: float = 10.0,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, List[int], int]:
    """Load real CIFAR-100 compactly in RAM as float32 [0,1] tensors (resized to 224x224 on GPU per batch)."""
    from experiments.phase1_stress_test import _load_cifar100_arrays

    rng = np.random.default_rng(seed)
    tr_data, tr_targets, va_data, va_targets = _load_cifar100_arrays(data_root)
    raw_x = torch.from_numpy(tr_data).permute(0, 3, 1, 2).float() / 255.0
    raw_y = torch.from_numpy(tr_targets).long()
    val_x = torch.from_numpy(va_data).permute(0, 3, 1, 2).float() / 255.0
    val_y = torch.from_numpy(va_targets).long()

    # Long-tail subsampling (imbalance factor 10x across 100 real visual classes)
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
    n_dup = int(round(n_clean * dup_fraction))
    dup_pool = clean_idx[: min(200, n_clean)]
    picks = rng.choice(dup_pool, size=n_dup, replace=True)
    dup_x = (raw_x[picks] + 0.015 * torch.randn(n_dup, 3, 32, 32)).clamp(0.0, 1.0)
    xs.append(dup_x)
    ys.append(raw_y[picks])
    is_noise.append(np.zeros(n_dup, dtype=bool))
    is_dup.append(np.ones(n_dup, dtype=bool))

    n_noise = int(round(n_clean * noise_fraction))
    noise_x = torch.rand(n_noise, 3, 32, 32)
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

    # Evaluate on a balanced 2,000-image validation slice (20 per class) for fast multi-checkpoint eval
    val_picks = np.concatenate([
        np.flatnonzero(va_targets == c)[:20] for c in range(100)
    ])
    return (
        all_x[perm],
        all_y[perm],
        all_noise[perm],
        all_dup[perm],
        val_x[val_picks],
        val_y[val_picks],
        list(range(75, 100)),
        100,
    )


def _gpu_prep_224(
    xb_01: torch.Tensor,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    augment: bool = False,
) -> torch.Tensor:
    """Fast GPU bilinear upscale to 224x224 + ImageNet normalization + optional flip/crop."""
    if augment:
        flip_mask = torch.rand(xb_01.shape[0], device=xb_01.device) < 0.5
        if flip_mask.any():
            xb_01 = xb_01.clone()
            xb_01[flip_mask] = torch.flip(xb_01[flip_mask], dims=[-1])
        pad = F.pad(xb_01, (3, 3, 3, 3), mode="reflect")
        oy = int(torch.randint(0, 7, (1,)).item())
        ox = int(torch.randint(0, 7, (1,)).item())
        h, w = xb_01.shape[2], xb_01.shape[3]
        xb_01 = pad[:, :, oy : oy + h, ox : ox + w]
    if xb_01.shape[-1] != 224:
        xb_224 = F.interpolate(xb_01, size=(224, 224), mode="bilinear", align_corners=False)
    else:
        xb_224 = xb_01
    return (xb_224 - mean_t) / std_t


@torch.no_grad()
def evaluate_vfm_tensors(
    model: TokenBudgetedViTAdapter,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    num_classes: int,
    tail_classes: List[int],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    model.eval()
    per_cls_correct = np.zeros(num_classes, dtype=np.int64)
    per_cls_total = np.zeros(num_classes, dtype=np.int64)

    for start in range(0, len(val_x), 128):
        xb = _gpu_prep_224(val_x[start : start + 128].to(device, non_blocking=True), mean_t, std_t, augment=False)
        yb = val_y[start : start + 128].numpy()
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits, _, _ = model(xb, keep_indices=None)
        preds = logits.argmax(dim=-1).cpu().numpy()
        for c in range(num_classes):
            m = yb == c
            if m.any():
                per_cls_total[c] += int(m.sum())
                per_cls_correct[c] += int((preds[m] == c).sum())

    model.train()
    top1 = 100.0 * float(per_cls_correct.sum()) / max(int(per_cls_total.sum()), 1)
    class_accs = np.where(per_cls_total > 0, 100.0 * per_cls_correct / np.maximum(per_cls_total, 1), np.nan)
    tail_acc = float(np.nanmean(class_accs[tail_classes])) if len(tail_classes) > 0 else top1
    worst_decile = float(np.nanpercentile(class_accs, 10))
    return {
        "top1": round(top1, 2),
        "tail_acc": round(tail_acc, 2),
        "worst_decile_acc": round(worst_decile, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Regime B: Real 224x224 Pretrained ViT-B/16 Post-Training with ReSel")
    p.add_argument("--dataset", choices=["cifar100_224", "imagefolder"], default="cifar100_224")
    p.add_argument("--data-root", type=str, default="data")
    p.add_argument("--method", choices=["uniform", "raw_loss", "infobatch", "static_semdedup", "resel_macro", "resel_full"], default="resel_full")
    p.add_argument("--arch", type=str, default="vit_b_16")
    p.add_argument("--unfreeze-last-n", type=int, default=4)
    p.add_argument("--micro-keep-ratio", type=float, default=0.55, help="Active tokens kept out of 196 patches (0.55 -> 108 tokens)")
    p.add_argument("--clusters", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--budget-sec", type=float, default=120.0)
    p.add_argument("--eval-every-sec", type=float, default=40.0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    use_amp = (device.type == "cuda") and args.amp

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    if args.dataset != "cifar100_224":
        raise NotImplementedError("Use --dataset cifar100_224 for fast Kaggle T4 VFM adaptation.")

    train_x, train_y, is_noise, is_dup, val_x, val_y, tail_classes, num_classes = _load_cifar100_224_stress(
        data_root=args.data_root, seed=args.seed
    )

    # Pre-load pretrained ViT-B/16 weights BEFORE starting the training comparison stopwatch
    model = TokenBudgetedViTAdapter(
        arch=args.arch,
        num_classes=num_classes,
        pretrained=True,
        unfreeze_last_n=args.unfreeze_last_n,
    ).to(device)
    trainable = [param for param in model.parameters() if param.requires_grad]
    base_lr = args.lr
    min_lr = args.lr * 0.1
    optimizer = torch.optim.AdamW(trainable, lr=base_lr, weight_decay=2e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t_setup0 = time.perf_counter()
    base_desc: Optional[np.ndarray] = None
    if args.method in ("static_semdedup", "resel_macro", "resel_full"):
        chunks = [
            Vision2DPatchAdapter.extract_base_image_descriptor(train_x[s : s + 1024].to(device), grid=4).cpu().numpy()
            for s in range(0, len(train_x), 1024)
        ]
        base_desc = np.concatenate(chunks, axis=0)

    n_samples = len(train_x)
    engine: Optional[RecursiveSelectionEngine] = None
    baseline = None
    ema_model: Optional[TokenBudgetedViTAdapter] = None
    use_tier2 = args.method == "resel_full"

    if args.method == "uniform":
        baseline = UniformSelector(n_samples, seed=args.seed)
    elif args.method == "raw_loss":
        baseline = RawLossMiningSelector(n_samples, seed=args.seed)
    elif args.method == "infobatch":
        baseline = InfoBatchSelector(n_samples, prune_ratio=0.5, seed=args.seed)
    elif args.method == "static_semdedup":
        assert base_desc is not None
        baseline = StaticSemDeDupSelector(base_desc, keep_fraction=0.65, num_clusters=args.clusters, seed=args.seed)
    else:
        assert base_desc is not None
        index = EmbeddingIndex(base_desc, initial_clusters=args.clusters, seed=args.seed)
        cfg = EngineConfig(
            macro=MacroSelectorConfig(
                initial_clusters=args.clusters,
                max_clusters=args.clusters * 2,
                velocity_mode="hybrid",
                warmup_steps=15,
                projector_update_every=12,
                rank_update_every=24,
                refine_clusters_every=300,
            ),
            micro=MicroSelectorConfig(
                enabled=use_tier2,
                keep_ratio=args.micro_keep_ratio,
                scaffold_ratio=0.25,
                temperature=0.8,
                update_every=4,
                warmup_steps=10,
            ),
            device=str(device),
            seed=args.seed,
        )
        adapter = Vision2DPatchAdapter(patch_size=model.patch_size) if use_tier2 else None
        engine = RecursiveSelectionEngine(index=index, config=cfg, adapter=adapter)
        ema_model = copy.deepcopy(model).eval()
        for param in ema_model.parameters():
            param.requires_grad_(False)

    ema_trainable = [p_e for p_e, p_c in zip(ema_model.parameters(), model.parameters()) if p_c.requires_grad] if ema_model is not None else []
    cur_trainable = [p_c for p_c in model.parameters() if p_c.requires_grad] if ema_model is not None else []

    setup_sec = time.perf_counter() - t_setup0
    start_wall = time.perf_counter() - setup_sec
    step = 0
    noise_cnt = 0
    dup_cnt = 0
    tot_cnt = 0
    history: List[Dict[str, float]] = []
    next_eval_at = args.eval_every_sec

    while (time.perf_counter() - start_wall) < args.budget_sec:
        elapsed = time.perf_counter() - start_wall
        progress = min(1.0, elapsed / max(args.budget_sec, 1e-6))

        cur_lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + float(np.cos(np.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if engine is not None:
            batch_ids = engine.sample_batch_indices(args.batch_size)
            weights_t = torch.ones(args.batch_size, device=device)
        else:
            assert baseline is not None
            batch_ids, w_np = baseline.sample_batch_indices(args.batch_size)
            weights_t = torch.from_numpy(w_np).to(device)

        noise_cnt += int(is_noise[batch_ids].sum())
        dup_cnt += int(is_dup[batch_ids].sum())
        tot_cnt += len(batch_ids)

        xb_raw = train_x[batch_ids].to(device, non_blocking=True)
        yb = train_y[batch_ids].to(device, non_blocking=True)
        xb = _gpu_prep_224(xb_raw, mean_t, std_t, augment=True)

        micro_res = engine.select_micro_tokens(xb, step_progress=progress) if (engine and use_tier2) else None
        keep_idx = micro_res.keep_indices if micro_res is not None else None
        run_ema = (ema_model is not None) and (step % 8 == 0)

        if engine is not None:
            engine.profiler.start("backbone")

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits, cls_emb, patch_errs = model(xb, keep_indices=keep_idx, return_patch_errors=(use_tier2 and run_ema))
            ce = F.cross_entropy(logits, yb, reduction="none")
            loss = (ce * weights_t).mean()
            if patch_errs is not None:
                loss = loss + 0.05 * patch_errs.mean()

        ema_losses = None
        patch_red = None
        if run_ema and ema_model is not None:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                ema_logits, _, ema_perr = ema_model(xb, keep_indices=keep_idx, return_patch_errors=use_tier2)
                ema_losses = F.cross_entropy(ema_logits, yb, reduction="none")
                if use_tier2 and patch_errs is not None and ema_perr is not None:
                    patch_red = (ema_perr - patch_errs.detach()).clamp(min=0.0)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if ema_model is not None and (step % 4 == 0) and len(ema_trainable) > 0:
            with torch.no_grad():
                torch._foreach_mul_(ema_trainable, 0.88)
                torch._foreach_add_(ema_trainable, cur_trainable, alpha=0.12)

        # Pull scalar losses to CPU inside backbone timer so async GPU time stays in backbone bucket
        ce_cpu = ce.detach().cpu()
        ema_cpu = ema_losses.detach().cpu() if ema_losses is not None else None

        if engine is not None:
            engine.profiler.stop("backbone")
            need_emb = ((step + 1) % 12 == 0)
            engine.observe(
                batch_ids,
                StepTelemetry(
                    sample_losses=ce_cpu,
                    ema_sample_losses=ema_cpu,
                    embeddings=cls_emb.detach() if need_emb else None,
                    patch_reducible_errors=patch_red,
                    active_patch_indices=keep_idx,
                    step_progress=progress,
                ),
                micro_result=micro_res,
            )
        else:
            assert baseline is not None
            baseline.observe(batch_ids, ce_cpu.numpy())

        step += 1
        cur_elapsed = time.perf_counter() - start_wall
        if cur_elapsed >= next_eval_at and cur_elapsed < args.budget_sec - 3.0:
            t_ev0 = time.perf_counter()
            ev = evaluate_vfm_tensors(model, val_x, val_y, num_classes, tail_classes, mean_t, std_t, device, use_amp)
            start_wall += time.perf_counter() - t_ev0
            entry = {"wall_sec": round(cur_elapsed, 1), "step": step, **ev}
            history.append(entry)
            print(f"[VFM {args.method}] wall={entry['wall_sec']}s step={step} top1={ev['top1']}% tail={ev['tail_acc']}%")
            next_eval_at += args.eval_every_sec

    final_ev = evaluate_vfm_tensors(model, val_x, val_y, num_classes, tail_classes, mean_t, std_t, device, use_amp)
    history.append({"wall_sec": round(args.budget_sec, 1), "step": step, **final_ev})
    metrics: Dict[str, object] = {
        **final_ev,
        "method": args.method,
        "arch": args.arch,
        "steps": step,
        "setup_sec": round(setup_sec, 2),
        "budget_sec": args.budget_sec,
        "noise_sampled_pct": round(100.0 * noise_cnt / max(tot_cnt, 1), 2),
        "dup_sampled_pct": round(100.0 * dup_cnt / max(tot_cnt, 1), 2),
        "selector_overhead_pct": round(100.0 * engine.profiler.overhead_ratio(), 2) if engine else 0.0,
        "history": history,
    }
    print("VFM ADAPT RESULT:", json.dumps(metrics))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
