"""Stage A Unified Ablation & Reproduction Harness (A0-A7, A7b, InfoBatch, FaithfulSemDeDup).

Enforces every Stage A scientific control from TwinSieve_V2_Research_Roadmap.md & research/protocol.md:
  - Frozen stratified 45,000 train / 5,000 held-out val manifest (corruptions applied strictly after splitting;
    official 10,000 test set reserved for final end-of-run evaluation only).
  - Deduplication/indexing setup time (`index_sec` + clustering) deducted inside the wall-clock budget.
  - Explicit CUDA/MPS synchronization before wall-clock stop checks and evaluation pauses.
  - Component-separated timing (`setup_index`, `macro_sample`, `io_aug`, `micro_select`, `backbone`,
    `ema_probe`, `observe`) via CUDA events on GPU so EMA probe cost is never hidden inside `backbone`.
  - Peak GPU memory (`max_memory_allocated`, `max_memory_reserved`), exact tokens processed, unique samples
    visited, corruption/duplicate exposure numerator & denominator, and normalized accuracy-time AUC.
  - Automatic JSON artifact saving + CSV registry append (`research/experiment_registry.csv`) with `--resume`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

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
    FaithfulSemDeDupSelector,
    InfoBatchSelector,
    RawLossMiningSelector,
    StaticSemDeDupSelector,
    UniformSelector,
)
from experiments.phase1_stress_test import (
    CompactPatchViT,
    _load_cifar100_arrays,
    make_synthetic_stress_dataset,
)
from experiments.phase3_vfm_adapt import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    TokenBudgetedViTAdapter,
    _gpu_prep_224,
)

ALL_STAGE_A_METHODS = [
    "a0_uniform_full",
    "a1_macro_full",
    "a2_uniform_random_patch",
    "a3_uniform_static_sobel",
    "a4_uniform_learned_micro",
    "a5_macro_random_patch",
    "a6_macro_static_sobel",
    "a7_macro_learned_micro",
    "a7b_macro_learned_no_aux",
    "b1_infobatch",
    "b2_faithful_semdedup",
    "b3_raw_loss",
]

REGISTRY_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "commit",
    "manifest_sha256",
    "dataset",
    "regime",
    "backbone",
    "method",
    "scaffold_mode",
    "aux_recon_weight",
    "keep_ratio",
    "seed",
    "gpu",
    "torch_version",
    "precision",
    "budget_sec",
    "setup_index_sec",
    "backbone_sec",
    "ema_probe_sec",
    "selector_step_sec",
    "selector_total_pct",
    "peak_mem_alloc_mb",
    "peak_mem_reserved_mb",
    "steps",
    "tokens_processed",
    "images_decoded",
    "unique_samples_visited",
    "noise_exposed",
    "dup_exposed",
    "total_sampled",
    "val_top1",
    "val_tail_acc",
    "val_worst_decile",
    "test_top1",
    "test_tail_acc",
    "test_worst_decile",
    "auc_val_top1",
    "status",
    "result_path",
]


@dataclass
class StageADatasetBundle:
    train_x: torch.Tensor
    train_y: torch.Tensor
    train_is_noise: np.ndarray
    train_is_dup: np.ndarray
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    tail_classes: List[int]
    num_classes: int
    patch_size: int
    manifest_sha256: str
    is_224_raw_01: bool = False


@dataclass
class MethodSpec:
    name: str
    macro_type: str  # "uniform", "twinsieve", "infobatch", "faithful_semdedup", "v1_semdedup", "raw_loss"
    micro_mode: Optional[str]  # None (full tokens), "random", "static_sobel", "learned"
    aux_recon_weight: float
    uses_ema: bool


def resolve_method_spec(method: str) -> MethodSpec:
    specs = {
        "a0_uniform_full": MethodSpec(method, "uniform", None, 0.0, False),
        "a1_macro_full": MethodSpec(method, "twinsieve", None, 0.0, True),
        "a2_uniform_random_patch": MethodSpec(method, "uniform", "random", 0.0, False),
        "a3_uniform_static_sobel": MethodSpec(method, "uniform", "static_sobel", 0.0, False),
        "a4_uniform_learned_micro": MethodSpec(method, "uniform", "learned", 0.05, True),
        "a5_macro_random_patch": MethodSpec(method, "twinsieve", "random", 0.0, True),
        "a6_macro_static_sobel": MethodSpec(method, "twinsieve", "static_sobel", 0.0, True),
        "a7_macro_learned_micro": MethodSpec(method, "twinsieve", "learned", 0.05, True),
        "a7b_macro_learned_no_aux": MethodSpec(method, "twinsieve", "learned", 0.0, True),
        "b1_infobatch": MethodSpec(method, "infobatch", None, 0.0, False),
        "b2_faithful_semdedup": MethodSpec(method, "faithful_semdedup", None, 0.0, False),
        "b3_raw_loss": MethodSpec(method, "raw_loss", None, 0.0, False),
    }
    if method not in specs:
        raise ValueError(f"Unknown Stage A method '{method}'. Valid: {sorted(specs.keys())}")
    return specs[method]


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class ComponentProfiler:
    """Accurate device-aware component profiler (CUDA events on GPU, perf_counter on CPU/MPS)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.use_cuda_events = device.type == "cuda"
        self.totals_sec: Dict[str, float] = {}
        self._pending_events: List[Tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._active_cuda: Dict[str, torch.cuda.Event] = {}
        self._active_cpu: Dict[str, float] = {}

    def start(self, bucket: str) -> None:
        if self.use_cuda_events:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._active_cuda[bucket] = ev
        else:
            self._active_cpu[bucket] = time.perf_counter()

    def stop(self, bucket: str) -> None:
        if self.use_cuda_events:
            start_ev = self._active_cuda.pop(bucket)
            end_ev = torch.cuda.Event(enable_timing=True)
            end_ev.record()
            self._pending_events.append((bucket, start_ev, end_ev))
        else:
            dt_sec = time.perf_counter() - self._active_cpu.pop(bucket)
            self.totals_sec[bucket] = self.totals_sec.get(bucket, 0.0) + dt_sec

    def flush(self) -> Dict[str, float]:
        if self.use_cuda_events and self._pending_events:
            torch.cuda.synchronize(self.device)
            for bucket, s_ev, e_ev in self._pending_events:
                ms = float(s_ev.elapsed_time(e_ev))
                self.totals_sec[bucket] = self.totals_sec.get(bucket, 0.0) + ms / 1000.0
            self._pending_events.clear()
        return dict(self.totals_sec)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def get_gpu_name(device: torch.device) -> str:
    if device.type == "cuda":
        return str(torch.cuda.get_device_name(device))
    if device.type == "mps":
        return "Apple Silicon MPS"
    return "CPU"


def load_stage_a_dataset(
    dataset: str,
    regime: str,
    data_root: str,
    manifest_path: str,
    seed: int,
    val_limit: int = 0,
    test_limit: int = 0,
) -> StageADatasetBundle:
    """Load dataset with strict train/val/test separation before any synthetic corruption."""
    if dataset == "synthetic":
        if regime == "clean":
            b = make_synthetic_stress_dataset(
                head_per_class=100,
                tail_per_class=100,
                num_tail_classes=8,
                dup_fraction=0.0,
                noise_fraction=0.0,
                seed=seed,
            )
        else:
            b = make_synthetic_stress_dataset(
                head_per_class=100,
                tail_per_class=24,
                num_tail_classes=8,
                dup_fraction=0.40,
                noise_fraction=0.35,
                seed=seed,
            )
        half = len(b.val_x) // 2
        vx, vy = b.val_x[:half], b.val_y[:half]
        tx, ty = b.val_x[half:], b.val_y[half:]
        if val_limit > 0:
            vx, vy = vx[:val_limit], vy[:val_limit]
        if test_limit > 0:
            tx, ty = tx[:test_limit], ty[:test_limit]
        return StageADatasetBundle(
            train_x=b.train_x,
            train_y=b.train_y,
            train_is_noise=b.train_is_noise,
            train_is_dup=b.train_is_dup,
            val_x=vx,
            val_y=vy,
            test_x=tx,
            test_y=ty,
            tail_classes=b.tail_classes,
            num_classes=b.num_classes,
            patch_size=b.patch_size,
            manifest_sha256="synthetic_seed42",
            is_224_raw_01=False,
        )

    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        raise FileNotFoundError(f"Frozen split manifest not found: {manifest_file}")
    manifest = json.loads(manifest_file.read_text())
    tr_split_idx = np.asarray(manifest["train_indices"], dtype=np.int64)
    va_split_idx = np.asarray(manifest["val_indices"], dtype=np.int64)
    manifest_sha = str(manifest["sha256"])

    tr_data, tr_targets, te_data, te_targets = _load_cifar100_arrays(data_root)
    is_224 = dataset == "cifar100_224"

    raw_train_x = torch.from_numpy(tr_data[tr_split_idx]).permute(0, 3, 1, 2).float() / 255.0
    raw_train_y = torch.from_numpy(tr_targets[tr_split_idx]).long()
    val_x = torch.from_numpy(tr_data[va_split_idx]).permute(0, 3, 1, 2).float() / 255.0
    val_y = torch.from_numpy(tr_targets[va_split_idx]).long()
    test_x = torch.from_numpy(te_data).permute(0, 3, 1, 2).float() / 255.0
    test_y = torch.from_numpy(te_targets).long()

    if not is_224:
        mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
        std = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
        raw_train_x = (raw_train_x - mean) / std
        val_x = (val_x - mean) / std
        test_x = (test_x - mean) / std

    # Build controlled training corruption strictly inside the 45,000 train partition
    rng = np.random.default_rng(42)  # fixed dataset construction across methods & paired seeds
    if regime == "clean":
        dup_fraction, noise_fraction, imbalance_factor = 0.0, 0.0, 1.0
    else:
        dup_fraction, noise_fraction, imbalance_factor = 0.30, 0.25, 10.0

    kept_idx: List[np.ndarray] = []
    for c in range(100):
        c_idx = torch.nonzero(raw_train_y == c, as_tuple=False).squeeze(1).numpy()
        n_keep = int(round(len(c_idx) * (imbalance_factor ** (-c / 99.0))))
        kept_idx.append(rng.choice(c_idx, size=max(18, min(len(c_idx), n_keep)), replace=False))
    clean_idx = np.concatenate(kept_idx)

    xs = [raw_train_x[clean_idx]]
    ys = [raw_train_y[clean_idx]]
    is_noise = [np.zeros(len(clean_idx), dtype=bool)]
    is_dup = [np.zeros(len(clean_idx), dtype=bool)]

    n_clean = len(clean_idx)
    if dup_fraction > 0:
        n_dup = int(round(n_clean * dup_fraction))
        dup_pool = clean_idx[: min(200, n_clean)]
        picks = rng.choice(dup_pool, size=n_dup, replace=True)
        if is_224:
            dup_x = (raw_train_x[picks] + 0.015 * torch.randn(n_dup, 3, 32, 32)).clamp(0.0, 1.0)
        else:
            dup_x = raw_train_x[picks] + 0.03 * torch.randn(n_dup, 3, 32, 32)
        xs.append(dup_x)
        ys.append(raw_train_y[picks])
        is_noise.append(np.zeros(n_dup, dtype=bool))
        is_dup.append(np.ones(n_dup, dtype=bool))

    if noise_fraction > 0:
        n_noise = int(round(n_clean * noise_fraction))
        if is_224:
            noise_x = torch.rand(n_noise, 3, 32, 32)
        else:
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

    if val_limit > 0:
        val_x, val_y = val_x[:val_limit], val_y[:val_limit]
    if test_limit > 0:
        test_x, test_y = test_x[:test_limit], test_y[:test_limit]

    return StageADatasetBundle(
        train_x=all_x[perm],
        train_y=all_y[perm],
        train_is_noise=all_noise[perm],
        train_is_dup=all_dup[perm],
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
        tail_classes=list(range(75, 100)),
        num_classes=100,
        patch_size=16 if is_224 else 4,
        manifest_sha256=manifest_sha,
        is_224_raw_01=is_224,
    )


def _compute_patch_errors_with_optional_detach(
    model: nn.Module,
    x: torch.Tensor,
    keep_indices: Optional[torch.Tensor],
    is_224: bool,
    detach_backbone: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run model forward pass; when detach_backbone=True, compute patch MSE on detached tokens only."""
    if not detach_backbone:
        return model(x, keep_indices=keep_indices, return_patch_errors=True)

    # Pure CE forward through backbone, then detached linear patch head (zero aux gradient into backbone)
    b = x.shape[0]
    if is_224:
        assert isinstance(model, TokenBudgetedViTAdapter)
        tokens = model.conv_proj(x).flatten(2).transpose(1, 2) + model.pos_embedding[:, 1:, :]
        if keep_indices is not None:
            tokens = torch.gather(tokens, dim=1, index=keep_indices.unsqueeze(-1).expand(-1, -1, model.hidden_dim))
        cls = model.class_token.expand(b, -1, -1) + model.pos_embedding[:, :1, :]
        seq = model.dropout(torch.cat([cls, tokens], dim=1))
        for blk in model.layers:
            seq = blk(seq)
        seq = model.ln(seq)
        cls_emb = seq[:, 0]
        logits = model.head(cls_emb)

        p = model.patch_size
        gh, gw = x.shape[2] // p, x.shape[3] // p
        target_p = x.reshape(b, 3, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, 3 * p * p)
        if keep_indices is not None:
            target_p = torch.gather(target_p, dim=1, index=keep_indices.unsqueeze(-1).expand(-1, -1, target_p.shape[-1]))
        pred_p = model.patch_proj(seq[:, 1:].detach().float())
        patch_errs = ((pred_p - target_p.float()) ** 2).mean(dim=-1)
        return logits, cls_emb, patch_errs

    assert isinstance(model, CompactPatchViT)
    tokens = model.patch_embed(x).flatten(2).transpose(1, 2) + model.pos_embed
    if keep_indices is not None:
        tokens = torch.gather(tokens, dim=1, index=keep_indices.unsqueeze(-1).expand(-1, -1, model.embed_dim))
    cls = model.cls_token.expand(b, -1, -1)
    seq = model.norm(model.blocks(torch.cat([cls, tokens], dim=1)))
    cls_emb = seq[:, 0]
    logits = model.head(cls_emb)
    target_p = model._patchify(x)
    if keep_indices is not None:
        target_p = torch.gather(target_p, dim=1, index=keep_indices.unsqueeze(-1).expand(-1, -1, target_p.shape[-1]))
    pred_p = model.patch_recon(seq[:, 1:].detach().float())
    patch_errs = ((pred_p - target_p.float()) ** 2).mean(dim=-1)
    return logits, cls_emb, patch_errs


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    num_classes: int,
    tail_classes: List[int],
    is_224: bool,
    mean_t: Optional[torch.Tensor],
    std_t: Optional[torch.Tensor],
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    model.eval()
    per_cls_correct = np.zeros(num_classes, dtype=np.int64)
    per_cls_total = np.zeros(num_classes, dtype=np.int64)
    bs = 128 if is_224 else 256

    for start in range(0, len(eval_x), bs):
        xb = eval_x[start : start + bs].to(device, non_blocking=True)
        if is_224:
            assert mean_t is not None and std_t is not None
            xb = _gpu_prep_224(xb, mean_t, std_t, augment=False)
        yb = eval_y[start : start + bs].numpy()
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
    tail_vals = class_accs[tail_classes] if len(tail_classes) > 0 else np.array([], dtype=np.float64)
    tail_acc = float(np.nanmean(tail_vals)) if np.any(np.isfinite(tail_vals)) else top1
    valid_cls = class_accs[np.isfinite(class_accs)]
    worst_decile = float(np.percentile(valid_cls, 10)) if len(valid_cls) > 0 else top1
    return {
        "top1": round(top1, 2),
        "tail_acc": round(tail_acc, 2),
        "worst_decile": round(worst_decile, 2),
    }


def compute_normalized_auc(history: List[Dict[str, Any]], budget_sec: float, key: str = "val_top1") -> float:
    """Compute normalized area under accuracy-time curve over [0, budget_sec] via trapezoid rule."""
    if not history or budget_sec <= 0:
        return 0.0
    xs = [0.0] + [float(h["wall_sec"]) for h in history]
    ys = [0.0] + [float(h[key]) for h in history]
    area = 0.0
    for i in range(1, len(xs)):
        dt_s = max(0.0, xs[i] - xs[i - 1])
        area += 0.5 * (ys[i] + ys[i - 1]) * dt_s
    return round(area / max(xs[-1], budget_sec), 3)


def run_single_experiment(
    method: str,
    bundle: StageADatasetBundle,
    dataset: str,
    regime: str,
    backbone: str,
    scaffold_mode: str,
    keep_ratio: float,
    scaffold_ratio: float,
    clusters: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    budget_sec: float,
    eval_every_sec: float,
    unfreeze_last_n: int,
    use_amp_flag: bool,
    device: torch.device,
    seed: int,
    results_dir: Path,
    registry_csv: Path,
    pretrained_vit: bool = True,
) -> Dict[str, Any]:
    spec = resolve_method_spec(method)
    is_224 = bundle.is_224_raw_01
    use_amp = (device.type == "cuda") and use_amp_flag
    precision_str = "fp16_amp" if use_amp else "fp32"

    # Bit-identical model initialization across every method for a given seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1) if is_224 else None
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1) if is_224 else None

    if backbone == "vit_b_16":
        model: nn.Module = TokenBudgetedViTAdapter(
            arch="vit_b_16",
            num_classes=bundle.num_classes,
            pretrained=pretrained_vit,
            unfreeze_last_n=unfreeze_last_n,
        ).to(device)
        full_tokens_per_img = (224 // 16) ** 2
    else:
        model = CompactPatchViT(
            img_size=bundle.train_x.shape[-1],
            patch_size=bundle.patch_size,
            num_classes=bundle.num_classes,
        ).to(device)
        full_tokens_per_img = model.num_patches

    # Separate tiny optimizer for detached patch head in A7b (so backbone gets ZERO aux MSE gradient)
    patch_head_opt: Optional[torch.optim.Optimizer] = None
    detach_patch_head = (spec.micro_mode == "learned") and (spec.aux_recon_weight == 0.0)
    patch_head_param_ids: set[int] = set()
    if detach_patch_head:
        patch_head = model.patch_proj if is_224 else model.patch_recon
        patch_head_param_ids = {id(p) for p in patch_head.parameters()}
        patch_head_opt = torch.optim.AdamW(patch_head.parameters(), lr=lr, weight_decay=1e-4)

    trainable = [p for p in model.parameters() if p.requires_grad and id(p) not in patch_head_param_ids]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    min_lr = lr * 0.1
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    profiler = ComponentProfiler(device)
    sync_device(device)
    t_wall_start = time.perf_counter()

    # 1. Timed setup & base descriptor indexing (CHARGED INSIDE budget_sec for every indexed method!)
    profiler.start("setup_index")
    n_samples = len(bundle.train_x)
    base_desc: Optional[np.ndarray] = None
    needs_index = spec.macro_type in ("twinsieve", "faithful_semdedup", "v1_semdedup")
    if needs_index:
        chunks = [
            Vision2DPatchAdapter.extract_base_image_descriptor(
                bundle.train_x[s : s + 1024].to(device), grid=4
            ).cpu().numpy()
            for s in range(0, n_samples, 1024)
        ]
        base_desc = np.concatenate(chunks, axis=0)

    engine: Optional[RecursiveSelectionEngine] = None
    baseline: Any = None
    standalone_micro: Optional[Any] = None
    ema_model: Optional[nn.Module] = None

    adapter = Vision2DPatchAdapter(patch_size=bundle.patch_size) if spec.micro_mode is not None else None
    micro_cfg = MicroSelectorConfig(
        enabled=(spec.micro_mode is not None),
        keep_ratio=keep_ratio,
        scaffold_ratio=scaffold_ratio,
        temperature=0.8,
        update_every=4,
        warmup_steps=10,
        selection_mode=(spec.micro_mode or "learned"),
        scaffold_mode=scaffold_mode,
    )

    if spec.macro_type == "twinsieve":
        assert base_desc is not None
        index = EmbeddingIndex(base_desc, initial_clusters=clusters, seed=seed)
        cfg = EngineConfig(
            macro=MacroSelectorConfig(
                initial_clusters=clusters,
                max_clusters=clusters * 2,
                min_cluster_size=20,
                velocity_mode="hybrid",
                warmup_steps=15,
                projector_update_every=12,
                rank_update_every=24,
                refine_clusters_every=300 if is_224 else 600,
                enable_geometry_recursion=True,
            ),
            micro=micro_cfg,
            device=str(device),
            seed=seed,
            profile_wall_clock=False,  # profiled externally with synchronized CUDA events
        )
        engine = RecursiveSelectionEngine(index=index, config=cfg, adapter=adapter)
    else:
        if spec.macro_type == "uniform":
            baseline = UniformSelector(n_samples, seed=seed)
        elif spec.macro_type == "infobatch":
            baseline = InfoBatchSelector(n_samples, prune_ratio=0.5, seed=seed)
        elif spec.macro_type == "faithful_semdedup":
            assert base_desc is not None
            baseline = FaithfulSemDeDupSelector(base_desc, dup_cos_thresh=0.985, num_clusters=clusters, seed=seed)
        elif spec.macro_type == "v1_semdedup":
            assert base_desc is not None
            baseline = StaticSemDeDupSelector(base_desc, keep_fraction=0.65, num_clusters=clusters, seed=seed)
        elif spec.macro_type == "raw_loss":
            baseline = RawLossMiningSelector(n_samples, temperature=0.8, seed=seed)

        if spec.micro_mode is not None:
            from adaptive_selector.core.micro_scorer import MicroPatchSelector
            assert adapter is not None
            standalone_micro = MicroPatchSelector(adapter=adapter, config=micro_cfg, device=device, seed=seed + 1)

    if spec.uses_ema:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_trainable = [pe for pe, pc in zip(ema_model.parameters(), model.parameters()) if pc.requires_grad]
        cur_trainable = [pc for pc in model.parameters() if pc.requires_grad]
    else:
        ema_trainable, cur_trainable = [], []

    profiler.stop("setup_index")
    sync_device(device)
    setup_index_sec = time.perf_counter() - t_wall_start

    # 2. Main synchronized wall-clock training loop
    step = 0
    tokens_processed = 0
    images_decoded = 0
    noise_exposed = 0
    dup_exposed = 0
    total_sampled = 0
    visited_mask = np.zeros(n_samples, dtype=bool)
    history: List[Dict[str, Any]] = []
    next_eval_at = eval_every_sec

    while True:
        sync_device(device)
        elapsed = time.perf_counter() - t_wall_start
        if elapsed >= budget_sec:
            break
        progress = min(1.0, elapsed / max(budget_sec, 1e-6))

        cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + float(np.cos(np.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # Macro sample
        profiler.start("macro_sample")
        if engine is not None:
            batch_ids = engine.sample_batch_indices(batch_size)
            weights_t = torch.ones(batch_size, device=device)
        else:
            batch_ids, w_np = baseline.sample_batch_indices(batch_size)
            weights_t = torch.from_numpy(w_np).to(device)
        profiler.stop("macro_sample")

        visited_mask[batch_ids] = True
        noise_exposed += int(bundle.train_is_noise[batch_ids].sum())
        dup_exposed += int(bundle.train_is_dup[batch_ids].sum())
        total_sampled += len(batch_ids)
        images_decoded += len(batch_ids)

        # I/O + GPU Augmentation
        profiler.start("io_aug")
        xb = bundle.train_x[batch_ids].to(device, non_blocking=True)
        yb = bundle.train_y[batch_ids].to(device, non_blocking=True)
        if is_224:
            assert mean_t is not None and std_t is not None
            xb = _gpu_prep_224(xb, mean_t, std_t, augment=True)
        elif bundle.num_classes >= 100:
            flip_mask = torch.rand(xb.shape[0], device=device) < 0.5
            if flip_mask.any():
                xb = xb.clone()
                xb[flip_mask] = torch.flip(xb[flip_mask], dims=[-1])
            xb_pad = F.pad(xb, (4, 4, 4, 4), mode="reflect")
            oy = int(torch.randint(0, 9, (1,)).item())
            ox = int(torch.randint(0, 9, (1,)).item())
            xb = xb_pad[:, :, oy : oy + 32, ox : ox + 32].contiguous()
        profiler.stop("io_aug")

        # Tier-2 Micro token selection
        micro_res = None
        keep_idx = None
        if spec.micro_mode is not None:
            profiler.start("micro_select")
            if engine is not None:
                micro_res = engine.select_micro_tokens(xb, step_progress=progress)
            else:
                assert standalone_micro is not None
                micro_res = standalone_micro.select(xb, step_progress=progress)
            keep_idx = micro_res.keep_indices if micro_res is not None else None
            profiler.stop("micro_select")

        active_tokens = int(keep_idx.shape[1]) if keep_idx is not None else full_tokens_per_img
        tokens_processed += len(batch_ids) * active_tokens

        run_ema = (ema_model is not None) and (step % 8 == 0)
        want_patch_errs = (spec.micro_mode == "learned") and run_ema

        # Backbone forward + backward + optimizer step (STRICTLY separated from EMA probe)
        profiler.start("backbone")
        with torch.amp.autocast("cuda", enabled=use_amp):
            if want_patch_errs:
                logits, cls_emb, patch_errs = _compute_patch_errors_with_optional_detach(
                    model, xb, keep_idx, is_224=is_224, detach_backbone=detach_patch_head
                )
            else:
                logits, cls_emb, patch_errs = model(xb, keep_indices=keep_idx, return_patch_errors=False)
            ce = F.cross_entropy(logits, yb, reduction="none")
            loss = (ce * weights_t).mean()
            if patch_errs is not None and spec.aux_recon_weight > 0.0:
                loss = loss + spec.aux_recon_weight * patch_errs.mean()

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # In A7b (aux_recon_weight=0.0), update detached linear patch head separately so backbone stays pure CE
        if detach_patch_head and patch_errs is not None and patch_head_opt is not None:
            patch_head_opt.zero_grad(set_to_none=True)
            patch_errs.mean().backward()
            patch_head_opt.step()

        ce_cpu = ce.detach().cpu()
        profiler.stop("backbone")

        # EMA probe forward pass & EMA weight update (TIMED EXPLICITLY IN ema_probe BUCKET!)
        ema_cpu = None
        patch_red = None
        if ema_model is not None and (run_ema or (step % 4 == 0)):
            profiler.start("ema_probe")
            if run_ema:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    ema_logits, _, ema_perr = ema_model(xb, keep_indices=keep_idx, return_patch_errors=want_patch_errs)
                    ema_losses = F.cross_entropy(ema_logits, yb, reduction="none")
                    if want_patch_errs and patch_errs is not None and ema_perr is not None:
                        patch_red = (ema_perr - patch_errs.detach()).clamp(min=0.0)
                ema_cpu = ema_losses.detach().cpu()
            if (step % 4 == 0) and len(ema_trainable) > 0:
                alpha = 0.12 if is_224 else 0.15
                with torch.no_grad():
                    torch._foreach_mul_(ema_trainable, 1.0 - alpha)
                    torch._foreach_add_(ema_trainable, cur_trainable, alpha=alpha)
            profiler.stop("ema_probe")

        # Selector observe step
        profiler.start("observe")
        if engine is not None:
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
            baseline.observe(batch_ids, ce_cpu.numpy())
            if standalone_micro is not None and micro_res is not None and patch_red is not None:
                standalone_micro.observe(
                    unit_descriptors=micro_res.unit_descriptors,
                    patch_reducible_errors=patch_red,
                    active_patch_indices=keep_idx,
                    step_progress=progress,
                )
        profiler.stop("observe")

        step += 1
        cur_elapsed = time.perf_counter() - t_wall_start
        if cur_elapsed >= next_eval_at and cur_elapsed < budget_sec - 2.0:
            sync_device(device)
            t_ev0 = time.perf_counter()
            ev = evaluate_split(
                model, bundle.val_x, bundle.val_y, bundle.num_classes, bundle.tail_classes,
                is_224, mean_t, std_t, device, use_amp,
            )
            sync_device(device)
            t_wall_start += time.perf_counter() - t_ev0
            history.append({
                "wall_sec": round(cur_elapsed, 2),
                "step": step,
                "tokens_processed": tokens_processed,
                "val_top1": ev["top1"],
                "val_tail_acc": ev["tail_acc"],
                "val_worst_decile": ev["worst_decile"],
            })
            next_eval_at += eval_every_sec

    sync_device(device)
    final_wall = time.perf_counter() - t_wall_start
    timings = profiler.flush()

    peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    # Final held-out validation + one-time official test evaluation
    final_val = evaluate_split(
        model, bundle.val_x, bundle.val_y, bundle.num_classes, bundle.tail_classes,
        is_224, mean_t, std_t, device, use_amp,
    )
    final_test = evaluate_split(
        model, bundle.test_x, bundle.test_y, bundle.num_classes, bundle.tail_classes,
        is_224, mean_t, std_t, device, use_amp,
    )
    history.append({
        "wall_sec": round(final_wall, 2),
        "step": step,
        "tokens_processed": tokens_processed,
        "val_top1": final_val["top1"],
        "val_tail_acc": final_val["tail_acc"],
        "val_worst_decile": final_val["worst_decile"],
    })

    auc_val = compute_normalized_auc(history, budget_sec, key="val_top1")
    selector_step_sec = (
        timings.get("macro_sample", 0.0)
        + timings.get("micro_select", 0.0)
        + timings.get("observe", 0.0)
    )
    ema_probe_sec = timings.get("ema_probe", 0.0)
    backbone_sec = timings.get("backbone", 0.0)
    selector_total_sec = setup_index_sec + selector_step_sec + ema_probe_sec
    selector_total_pct = round(100.0 * selector_total_sec / max(final_wall, 1e-6), 2)

    run_id = f"{dataset}_{regime}_{backbone}_{method}_{scaffold_mode}_s{seed}_b{int(budget_sec)}"
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"{run_id}.json"

    record: Dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "commit": get_git_commit(),
        "manifest_sha256": bundle.manifest_sha256,
        "dataset": dataset,
        "regime": regime,
        "backbone": backbone,
        "method": method,
        "scaffold_mode": scaffold_mode,
        "aux_recon_weight": spec.aux_recon_weight,
        "keep_ratio": keep_ratio if spec.micro_mode is not None else 1.0,
        "seed": seed,
        "gpu": get_gpu_name(device),
        "torch_version": torch.__version__,
        "precision": precision_str,
        "budget_sec": budget_sec,
        "elapsed_wall_sec": round(final_wall, 2),
        "setup_index_sec": round(setup_index_sec, 3),
        "backbone_sec": round(backbone_sec, 3),
        "ema_probe_sec": round(ema_probe_sec, 3),
        "selector_step_sec": round(selector_step_sec, 3),
        "selector_total_pct": selector_total_pct,
        "timings_sec": {k: round(v, 4) for k, v in timings.items()},
        "peak_mem_alloc_mb": peak_alloc_mb,
        "peak_mem_reserved_mb": peak_res_mb,
        "steps": step,
        "tokens_processed": tokens_processed,
        "images_decoded": images_decoded,
        "unique_samples_visited": int(visited_mask.sum()),
        "noise_exposed": noise_exposed,
        "dup_exposed": dup_exposed,
        "total_sampled": total_sampled,
        "noise_sampled_pct": round(100.0 * noise_exposed / max(total_sampled, 1), 2),
        "dup_sampled_pct": round(100.0 * dup_exposed / max(total_sampled, 1), 2),
        "val_top1": final_val["top1"],
        "val_tail_acc": final_val["tail_acc"],
        "val_worst_decile": final_val["worst_decile"],
        "test_top1": final_test["top1"],
        "test_tail_acc": final_test["tail_acc"],
        "test_worst_decile": final_test["worst_decile"],
        "auc_val_top1": auc_val,
        "extra_baseline_diagnostics": {
            "infobatch_refreshes": int(getattr(baseline, "refresh_count", 0)) if baseline is not None else 0,
            "semdedup_retained_pct": round(100.0 * float(getattr(baseline, "retained_fraction", 1.0)), 2) if baseline is not None else 100.0,
        },
        "history": history,
        "status": "ok",
        "result_path": str(result_path),
    }

    result_path.write_text(json.dumps(record, indent=2))
    append_registry_row(registry_csv, record)
    return record


def append_registry_row(registry_csv: Path, record: Dict[str, Any]) -> None:
    registry_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not registry_csv.exists() or registry_csv.stat().st_size == 0
    with registry_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REGISTRY_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(record)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage A Synchronized Ablation & Gate A Benchmark Harness")
    p.add_argument("--config", type=str, default="", help="Optional JSON config file from research/configs/")
    p.add_argument("--dataset", choices=["synthetic", "cifar100", "cifar100_224"], default="cifar100")
    p.add_argument("--regime", choices=["stress", "clean"], default="stress")
    p.add_argument("--backbone", choices=["compact_vit_32", "vit_b_16"], default="compact_vit_32")
    p.add_argument("--methods", nargs="+", default=ALL_STAGE_A_METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--scaffold-mode", choices=["1d_linear", "2d_grid", "random", "none"], default="2d_grid")
    p.add_argument("--keep-ratio", type=float, default=0.72)
    p.add_argument("--scaffold-ratio", type=float, default=0.25)
    p.add_argument("--clusters", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=5e-2)
    p.add_argument("--unfreeze-last-n", type=int, default=4)
    p.add_argument("--budget-sec", type=float, default=90.0)
    p.add_argument("--eval-every-sec", type=float, default=30.0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--data-root", type=str, default="data")
    p.add_argument("--manifest-path", type=str, default="research/manifests/cifar100_split_45k_5k_seed42.json")
    p.add_argument("--results-dir", type=str, default="research/results/stage_a")
    p.add_argument("--registry-csv", type=str, default="research/experiment_registry.csv")
    p.add_argument("--val-limit", type=int, default=0, help="Optional cap for fast local CPU smoke tests")
    p.add_argument("--test-limit", type=int, default=0, help="Optional cap for fast local CPU smoke tests")
    p.add_argument("--resume", action="store_true", help="Skip run_ids that already have saved result JSON")
    args = p.parse_args()

    # Override defaults from JSON config if provided
    regimes = [args.regime]
    if args.config:
        cfg = json.loads(Path(args.config).read_text())
        args.dataset = cfg.get("dataset", args.dataset)
        args.backbone = cfg.get("backbone", args.backbone)
        regimes = cfg.get("regimes", regimes)
        args.methods = cfg.get("methods", args.methods)
        args.seeds = cfg.get("seeds", args.seeds)
        args.scaffold_mode = cfg.get("scaffold_mode", args.scaffold_mode)
        args.keep_ratio = float(cfg.get("keep_ratio", args.keep_ratio))
        args.scaffold_ratio = float(cfg.get("scaffold_ratio", args.scaffold_ratio))
        args.clusters = int(cfg.get("clusters", args.clusters))
        args.batch_size = int(cfg.get("batch_size", args.batch_size))
        args.lr = float(cfg.get("lr", args.lr))
        args.weight_decay = float(cfg.get("weight_decay", args.weight_decay))
        args.unfreeze_last_n = int(cfg.get("unfreeze_last_n", args.unfreeze_last_n))
        args.budget_sec = float(cfg.get("budget_sec", args.budget_sec))
        args.eval_every_sec = float(cfg.get("eval_every_sec", args.eval_every_sec))
        args.amp = bool(cfg.get("amp", args.amp))
        args.manifest_path = cfg.get("manifest_path", args.manifest_path)

    device = resolve_device(args.device)
    results_dir = Path(args.results_dir)
    registry_csv = Path(args.registry_csv)

    print(
        f"=== TwinSieve Stage A Benchmark | dataset={args.dataset} | backbone={args.backbone} | "
        f"device={device} ({get_gpu_name(device)}) | budget={args.budget_sec}s | scaffold={args.scaffold_mode} ==="
    )

    for reg in regimes:
        bundle = load_stage_a_dataset(
            dataset=args.dataset,
            regime=reg,
            data_root=args.data_root,
            manifest_path=args.manifest_path,
            seed=42,
            val_limit=args.val_limit,
            test_limit=args.test_limit,
        )
        print(
            f"\n--- Regime={reg} | train={len(bundle.train_x)} (noise={100*bundle.train_is_noise.mean():.1f}%, "
            f"dup={100*bundle.train_is_dup.mean():.1f}%) | val={len(bundle.val_x)} | test={len(bundle.test_x)} ---"
        )
        header = (
            f"{'Method':<26} | {'Seed':>4} | {'Val1':>6} | {'ValTail':>7} | {'Test1':>6} | "
            f"{'AUC':>6} | {'Steps':>5} | {'Sel%':>5} | {'EMA s':>5} | {'Noise%':>6} | {'Dup%':>5}"
        )
        print(header)
        print("-" * len(header))

        for seed in args.seeds:
            for method in args.methods:
                run_id = f"{args.dataset}_{reg}_{args.backbone}_{method}_{args.scaffold_mode}_s{seed}_b{int(args.budget_sec)}"
                out_file = results_dir / f"{run_id}.json"
                if args.resume and out_file.exists():
                    rec = json.loads(out_file.read_text())
                    print(f"[SKIP/RESUMED] {run_id} -> val_top1={rec['val_top1']}%")
                    continue
                rec = run_single_experiment(
                    method=method,
                    bundle=bundle,
                    dataset=args.dataset,
                    regime=reg,
                    backbone=args.backbone,
                    scaffold_mode=args.scaffold_mode,
                    keep_ratio=args.keep_ratio,
                    scaffold_ratio=args.scaffold_ratio,
                    clusters=args.clusters,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    budget_sec=args.budget_sec,
                    eval_every_sec=args.eval_every_sec,
                    unfreeze_last_n=args.unfreeze_last_n,
                    use_amp_flag=args.amp,
                    device=device,
                    seed=seed,
                    results_dir=results_dir,
                    registry_csv=registry_csv,
                )
                print(
                    f"{method:<26} | {seed:4d} | {rec['val_top1']:5.2f}% | {rec['val_tail_acc']:6.2f}% | "
                    f"{rec['test_top1']:5.2f}% | {rec['auc_val_top1']:6.2f} | {rec['steps']:5d} | "
                    f"{rec['selector_total_pct']:4.1f}% | {rec['ema_probe_sec']:5.2f} | "
                    f"{rec['noise_sampled_pct']:5.1f}% | {rec['dup_sampled_pct']:4.1f}%"
                )


if __name__ == "__main__":
    main()
