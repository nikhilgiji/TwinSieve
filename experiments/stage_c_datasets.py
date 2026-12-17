"""Stage C Real-World Dataset Loaders & Isolated Corruption Matrix.

Implements the complete dataset & corruption evaluation protocol from
``TwinSieve_V2_Research_Roadmap.md`` (Section 7):

1. **Isolated Corruption Matrix on Frozen CIFAR-100 (45k train / 5k clean val / 10k clean test):**
   - ``clean``: balanced clean 45,000 train partition
   - ``imbalance_only``: 10x exponential long-tail imbalance (tail classes 75..99)
   - ``duplicates_only``: realistic multi-class transformed near-duplicates across 25 classes
     (slight brightness/contrast jitter + 1px spatial shift + sensor noise; NOT single-class!)
   - ``random_pixel_only``: isolated synthetic random pixels + random labels (for V1 attribution)
   - ``label_flips_only``: 100% natural CIFAR-100 images with symmetric label flips (default 20%)
   - ``asym_label_flips_only``: 100% natural CIFAR-100 images with within-superclass semantic
     label confusion using CIFAR-100's 20 official coarse superclasses (default 25%)
   - ``rare_valid_outliers``: 10x long-tail where the rarest 15 classes (85..99) remain 100% clean
     and tagged via ``train_is_rare_valid`` (eval-only), paired with 20% natural label flips on
     head/mid classes (0..84) to verify noise rejection does NOT starve rare valid classes
   - ``combined_realistic``: 10x long-tail + multi-class transformed duplicates + natural label flips
   - ``v1_legacy_stress``: exact V1 stress regime for direct controlled comparison

2. **Real Human Label Noise (CIFAR-100N, Wei et al. ICLR 2022):**
   - Loads ``CIFAR-100_human.pt`` (``noisy_label`` key, ~40.2% real human annotation errors)
     strictly aligned to the frozen 45k train / 5k **clean** val manifest and 10k clean test split.

3. **Native-Resolution 224x224 Vision Benchmarks:**
   - **Oxford Flowers-102** (official ``train`` / ``val`` / ``test`` splits, 102 fine-grained classes)
   - **Food-101** (official ``train`` with natural real-world label noise + frozen deterministic
     stratified 90%/10% train/val manifest + official manually cleaned ``test`` split; supports
     explicitly documented stratified subsets with frozen manifests).

Scientific integrity invariant:
  - Validation and test partitions are ALWAYS split *before* any corruption or duplication.
  - ``train_is_noise``, ``train_is_dup``, and ``train_is_rare_valid`` are strictly for offline
    evaluation and oracle diagnostics — never passed to TwinSieve or any non-oracle selector.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T

from adaptive_selector.adapters.vision_2d import Vision2DPatchAdapter

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)

CIFAR100N_DEFAULT_URL = (
    "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-100_human.pt"
)

ALL_CIFAR100_REGIMES = (
    "clean",
    "imbalance_only",
    "duplicates_only",
    "random_pixel_only",
    "label_flips_only",
    "asym_label_flips_only",
    "rare_valid_outliers",
    "combined_realistic",
    "v1_legacy_stress",
)


@dataclass
class StageCDatasetBundle:
    """In-memory tensor dataset bundle compatible with Stage A/B/C training loops."""

    dataset_name: str
    regime_name: str
    train_x: torch.Tensor
    train_y: torch.Tensor
    train_is_noise: np.ndarray        # eval-only bool mask
    train_is_dup: np.ndarray          # eval-only bool mask
    train_is_rare_valid: np.ndarray   # eval-only bool mask (clean rare-class examples)
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    tail_classes: List[int]
    num_classes: int
    patch_size: int
    manifest_sha256: str
    is_224_raw_01: bool = False
    regime_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NativeVisionDatasetBundle:
    """Disk-backed native-resolution 224x224 dataset bundle (Flowers-102, Food-101)."""

    dataset_name: str
    regime_name: str
    train_dataset: Dataset[Any]
    val_dataset: Dataset[Any]
    test_dataset: Dataset[Any]
    descriptor_dataset: Dataset[Any]   # Deterministic resized view for base descriptor indexing
    train_labels: np.ndarray
    train_is_noise: np.ndarray         # eval-only bool mask
    train_is_dup: np.ndarray           # eval-only bool mask
    train_is_rare_valid: np.ndarray    # eval-only bool mask
    tail_classes: List[int]
    num_classes: int
    image_size: int
    patch_size: int
    manifest_sha256: str
    regime_metadata: Dict[str, Any] = field(default_factory=dict)


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_cifar100_with_coarse(
    data_root: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CIFAR-100 train/test images alongside fine AND coarse labels."""
    root = Path(data_root)
    py_dir = root / "cifar-100-python"
    if not (py_dir / "train").exists() or not (py_dir / "test").exists():
        # Trigger torchvision download if local cache is absent
        torchvision.datasets.CIFAR100(root=str(root), train=True, download=True)
        torchvision.datasets.CIFAR100(root=str(root), train=False, download=True)

    with open(py_dir / "train", "rb") as f:
        tr_dict = pickle.load(f, encoding="bytes")
    with open(py_dir / "test", "rb") as f:
        te_dict = pickle.load(f, encoding="bytes")

    tr_data = tr_dict[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    tr_fine = np.asarray(tr_dict[b"fine_labels"], dtype=np.int64)
    tr_coarse = np.asarray(tr_dict[b"coarse_labels"], dtype=np.int64)
    te_data = te_dict[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    te_fine = np.asarray(te_dict[b"fine_labels"], dtype=np.int64)
    return tr_data, tr_fine, tr_coarse, te_data, te_fine


def _make_realistic_near_duplicates(
    base_x_01: torch.Tensor,
    rng: np.random.Generator,
    gen: torch.Generator,
    noise_std: float = 0.015,
) -> torch.Tensor:
    """Create realistic transformed near-duplicates in [0, 1] pixel space.

    Applies mild photometric jitter (brightness/contrast +/- 6%), random 1px
    spatial translation (mimicking minor re-cropping/compression), and small
    sensor noise so duplicates are non-trivial yet genuinely redundant.
    """
    n, c, h, w = base_x_01.shape
    out = base_x_01.clone()

    # 1. Mild per-image brightness & contrast jitter (+/- 6%)
    scale = torch.from_numpy(rng.uniform(0.94, 1.06, size=(n, 1, 1, 1)).astype(np.float32))
    shift = torch.from_numpy(rng.uniform(-0.04, 0.04, size=(n, 1, 1, 1)).astype(np.float32))
    out = out * scale + shift

    # 2. Random +/- 1px spatial roll on ~60% of duplicates (fast vectorized groups)
    shifts = rng.integers(-1, 2, size=(n, 2))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            mask = (shifts[:, 0] == dy) & (shifts[:, 1] == dx)
            if np.any(mask):
                idx = torch.from_numpy(np.flatnonzero(mask))
                out[idx] = torch.roll(out[idx], shifts=(dy, dx), dims=(2, 3))

    # 3. Mild sensor noise
    if noise_std > 0.0:
        out = out + noise_std * torch.randn(out.shape, generator=gen)
    return out.clamp(0.0, 1.0)


def _apply_symmetric_label_flips(
    labels: np.ndarray,
    num_classes: int,
    flip_rate: float,
    rng: np.random.Generator,
    eligible_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flip ``flip_rate`` of eligible labels strictly to a different class (y_new != y_old)."""
    noisy_y = labels.copy()
    is_noise = np.zeros(len(labels), dtype=bool)
    eligible_idx = np.arange(len(labels)) if eligible_mask is None else np.flatnonzero(eligible_mask)
    n_flip = int(round(len(eligible_idx) * flip_rate))
    if n_flip <= 0:
        return noisy_y, is_noise

    flip_idx = rng.choice(eligible_idx, size=n_flip, replace=False)
    offsets = rng.integers(1, num_classes, size=n_flip)
    noisy_y[flip_idx] = (noisy_y[flip_idx] + offsets) % num_classes
    is_noise[flip_idx] = True
    return noisy_y, is_noise


def _apply_superclass_asymmetric_flips(
    fine_labels: np.ndarray,
    coarse_labels: np.ndarray,
    flip_rate: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flip ``flip_rate`` of labels to the next fine class inside the same CIFAR-100 superclass."""
    # Map each fine class -> next fine class in the same coarse superclass (cyclic of length 5)
    super_to_fine: Dict[int, List[int]] = {}
    for fine_c, coarse_c in zip(fine_labels.tolist(), coarse_labels.tolist()):
        lst = super_to_fine.setdefault(coarse_c, [])
        if fine_c not in lst:
            lst.append(fine_c)
    next_in_super: Dict[int, int] = {}
    for members in super_to_fine.values():
        members_sorted = sorted(members)
        m = len(members_sorted)
        for pos, f_cls in enumerate(members_sorted):
            next_in_super[f_cls] = members_sorted[(pos + 1) % m]

    noisy_y = fine_labels.copy()
    is_noise = np.zeros(len(fine_labels), dtype=bool)
    n_flip = int(round(len(fine_labels) * flip_rate))
    if n_flip <= 0:
        return noisy_y, is_noise

    flip_idx = rng.choice(len(fine_labels), size=n_flip, replace=False)
    for idx in flip_idx:
        old_y = int(noisy_y[idx])
        noisy_y[idx] = next_in_super.get(old_y, (old_y + 1) % 100)
        is_noise[idx] = noisy_y[idx] != old_y
    return noisy_y, is_noise


def build_cifar100_corruption_regime(
    regime: str,
    data_root: str = "data",
    manifest_path: str = "research/manifests/cifar100_split_45k_5k_seed42.json",
    is_224_raw_01: bool = False,
    seed: int = 42,
    dup_fraction: Optional[float] = None,
    noise_fraction: Optional[float] = None,
    imbalance_factor: Optional[float] = None,
    dup_num_classes: int = 25,
    val_limit: int = 0,
    test_limit: int = 0,
) -> StageCDatasetBundle:
    """Build an isolated or combined corruption regime on the frozen CIFAR-100 45k/5k split.

    All corruptions and near-duplicates are constructed strictly inside the frozen 45,000
    training partition; the 5,000 validation and 10,000 test partitions remain 100% clean
    and untouched.

    Args:
        regime: One of :data:`ALL_CIFAR100_REGIMES`.
        data_root: Directory containing (or downloading) ``cifar-100-python``.
        manifest_path: Frozen stratified 45k/5k split JSON manifest.
        is_224_raw_01: If ``True``, return raw ``[0, 1]`` float tensors suitable for on-GPU
            224x224 bilinear upscaling + ImageNet normalization (ViT-B/16). If ``False``,
            return CIFAR-100 normalized 32x32 tensors (CompactPatchViT).
        seed: Deterministic seed for corruption generation.
        dup_fraction: Optional override for duplicate fraction relative to clean base size.
        noise_fraction: Optional override for corruption/label-flip fraction.
        imbalance_factor: Optional override for exponential long-tail imbalance ratio.
        dup_num_classes: Number of distinct classes represented in multi-class duplicate pool.
        val_limit: Optional cap on validation size (``0`` = full 5,000).
        test_limit: Optional cap on test size (``0`` = full 10,000).

    Returns:
        :class:`StageCDatasetBundle` with full metadata and eval-only corruption masks.
    """
    if regime not in ALL_CIFAR100_REGIMES:
        raise ValueError(f"Unknown regime '{regime}'. Valid regimes: {ALL_CIFAR100_REGIMES}")

    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        raise FileNotFoundError(f"Frozen split manifest not found: {manifest_file}")
    manifest = json.loads(manifest_file.read_text())
    tr_split_idx = np.asarray(manifest["train_indices"], dtype=np.int64)
    va_split_idx = np.asarray(manifest["val_indices"], dtype=np.int64)
    manifest_sha = str(manifest["sha256"])

    tr_data, tr_fine, tr_coarse, te_data, te_fine = _load_cifar100_with_coarse(data_root)

    # Always work in clean [0, 1] pixel space while constructing realistic corruptions
    raw_train_x_01 = torch.from_numpy(tr_data[tr_split_idx]).permute(0, 3, 1, 2).float() / 255.0
    raw_train_y = tr_fine[tr_split_idx].copy()
    raw_train_coarse = tr_coarse[tr_split_idx].copy()

    val_x_01 = torch.from_numpy(tr_data[va_split_idx]).permute(0, 3, 1, 2).float() / 255.0
    val_y = torch.from_numpy(tr_fine[va_split_idx]).long()
    test_x_01 = torch.from_numpy(te_data).permute(0, 3, 1, 2).float() / 255.0
    test_y = torch.from_numpy(te_fine).long()

    rng = np.random.default_rng(seed)
    t_gen = torch.Generator(device="cpu").manual_seed(seed)

    # Resolve regime defaults
    imb = 1.0
    dup_frac = 0.0
    pixel_noise_frac = 0.0
    sym_flip_rate = 0.0
    asym_flip_rate = 0.0
    realistic_dups = True
    rare_tail_start = 75
    protect_rare_from_flips = False

    if regime == "clean":
        pass
    elif regime == "imbalance_only":
        imb = 10.0
    elif regime == "duplicates_only":
        dup_frac = 0.30
    elif regime == "random_pixel_only":
        pixel_noise_frac = 0.25
    elif regime == "label_flips_only":
        sym_flip_rate = 0.20
    elif regime == "asym_label_flips_only":
        asym_flip_rate = 0.25
    elif regime == "rare_valid_outliers":
        imb = 10.0
        sym_flip_rate = 0.20
        rare_tail_start = 85
        protect_rare_from_flips = True
    elif regime == "combined_realistic":
        imb = 10.0
        dup_frac = 0.25
        sym_flip_rate = 0.20
    elif regime == "v1_legacy_stress":
        imb = 10.0
        dup_frac = 0.30
        pixel_noise_frac = 0.25
        realistic_dups = False

    if imbalance_factor is not None:
        imb = float(imbalance_factor)
    if dup_fraction is not None:
        dup_frac = float(dup_fraction)
    if noise_fraction is not None:
        if regime in ("random_pixel_only", "v1_legacy_stress"):
            pixel_noise_frac = float(noise_fraction)
        elif regime == "asym_label_flips_only":
            asym_flip_rate = float(noise_fraction)
        else:
            sym_flip_rate = float(noise_fraction)

    # 1. Optional exponential long-tail class subsampling strictly within 45k train
    kept_idx_parts: List[np.ndarray] = []
    for c in range(100):
        c_idx = np.flatnonzero(raw_train_y == c)
        if imb > 1.0:
            n_keep = int(round(len(c_idx) * (imb ** (-c / 99.0))))
            n_keep = max(18, min(len(c_idx), n_keep))
            kept_idx_parts.append(rng.choice(c_idx, size=n_keep, replace=False))
        else:
            kept_idx_parts.append(c_idx)
    clean_idx = np.concatenate(kept_idx_parts)

    base_x = raw_train_x_01[clean_idx]
    base_y_clean = raw_train_y[clean_idx].copy()
    base_coarse = raw_train_coarse[clean_idx].copy()
    n_clean = len(clean_idx)

    # Tag rare valid classes BEFORE label flips (strictly for offline evaluation)
    base_is_rare_valid = (base_y_clean >= rare_tail_start) if imb > 1.0 else np.zeros(n_clean, dtype=bool)

    # 2. Optional natural-image label flips (symmetric or within-superclass asymmetric)
    base_y = base_y_clean.copy()
    base_is_noise = np.zeros(n_clean, dtype=bool)
    if sym_flip_rate > 0.0:
        eligible = (~base_is_rare_valid) if protect_rare_from_flips else None
        base_y, base_is_noise = _apply_symmetric_label_flips(
            base_y_clean, num_classes=100, flip_rate=sym_flip_rate, rng=rng, eligible_mask=eligible
        )
    elif asym_flip_rate > 0.0:
        base_y, base_is_noise = _apply_superclass_asymmetric_flips(
            base_y_clean, base_coarse, flip_rate=asym_flip_rate, rng=rng
        )
    # Rare valid mask requires examples to be genuinely clean (not flipped)
    base_is_rare_valid = base_is_rare_valid & (~base_is_noise)

    xs: List[torch.Tensor] = [base_x]
    ys: List[np.ndarray] = [base_y]
    is_noise_parts: List[np.ndarray] = [base_is_noise]
    is_dup_parts: List[np.ndarray] = [np.zeros(n_clean, dtype=bool)]
    is_rare_parts: List[np.ndarray] = [base_is_rare_valid]

    dup_classes_used: List[int] = []

    # 3. Optional near-duplicates
    if dup_frac > 0.0:
        n_dup = int(round(n_clean * dup_frac))
        if realistic_dups:
            # Spread duplicate templates evenly across `dup_num_classes` distinct head/mid classes
            chosen_classes = np.linspace(0, 74, num=min(dup_num_classes, 75), dtype=np.int64)
            dup_classes_used = sorted(set(int(c) for c in chosen_classes))
            pool_parts: List[np.ndarray] = []
            per_cls_templates = max(2, 200 // max(len(dup_classes_used), 1))
            for c in dup_classes_used:
                c_pos = np.flatnonzero((base_y_clean == c) & (~base_is_noise))
                if len(c_pos) > 0:
                    take = min(per_cls_templates, len(c_pos))
                    pool_parts.append(rng.choice(c_pos, size=take, replace=False))
            dup_pool_local = np.concatenate(pool_parts)
            picks = rng.choice(dup_pool_local, size=n_dup, replace=True)
            dup_x = _make_realistic_near_duplicates(base_x[picks], rng=rng, gen=t_gen, noise_std=0.015)
            dup_y = base_y[picks].copy()
        else:
            # Legacy V1 stress duplicate construction (for controlled apples-to-apples comparison)
            dup_pool_local = np.arange(min(200, n_clean))
            picks = rng.choice(dup_pool_local, size=n_dup, replace=True)
            dup_x = (base_x[picks] + 0.015 * torch.randn((n_dup, 3, 32, 32), generator=t_gen)).clamp(0.0, 1.0)
            dup_y = base_y[picks].copy()
            dup_classes_used = sorted(set(int(v) for v in dup_y))

        xs.append(dup_x)
        ys.append(dup_y)
        is_noise_parts.append(np.zeros(n_dup, dtype=bool))
        is_dup_parts.append(np.ones(n_dup, dtype=bool))
        is_rare_parts.append(np.zeros(n_dup, dtype=bool))

    # 4. Optional synthetic random-pixel corruption
    if pixel_noise_frac > 0.0:
        n_pix = int(round(n_clean * pixel_noise_frac))
        noise_x = torch.rand((n_pix, 3, 32, 32), generator=t_gen)
        noise_y = rng.integers(0, 100, size=n_pix, dtype=np.int64)
        xs.append(noise_x)
        ys.append(noise_y)
        is_noise_parts.append(np.ones(n_pix, dtype=bool))
        is_dup_parts.append(np.zeros(n_pix, dtype=bool))
        is_rare_parts.append(np.zeros(n_pix, dtype=bool))

    all_x_01 = torch.cat(xs, dim=0)
    all_y = torch.from_numpy(np.concatenate(ys)).long()
    all_noise = np.concatenate(is_noise_parts)
    all_dup = np.concatenate(is_dup_parts)
    all_rare = np.concatenate(is_rare_parts)

    perm = rng.permutation(len(all_x_01))
    train_x = all_x_01[perm]
    train_y = all_y[perm]
    train_is_noise = all_noise[perm]
    train_is_dup = all_dup[perm]
    train_is_rare = all_rare[perm]

    val_x = val_x_01
    test_x = test_x_01
    if not is_224_raw_01:
        mean = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)
        train_x = (train_x - mean) / std
        val_x = (val_x - mean) / std
        test_x = (test_x - mean) / std

    if val_limit > 0:
        val_x, val_y = val_x[:val_limit], val_y[:val_limit]
    if test_limit > 0:
        test_x, test_y = test_x[:test_limit], test_y[:test_limit]

    tail_classes = list(range(rare_tail_start, 100))
    metadata = {
        "regime": regime,
        "seed": seed,
        "n_train": int(len(train_x)),
        "n_clean_base": int(n_clean),
        "n_val": int(len(val_x)),
        "n_test": int(len(test_x)),
        "imbalance_factor": float(imb),
        "actual_noise_rate": float(train_is_noise.mean()),
        "actual_dup_rate": float(train_is_dup.mean()),
        "actual_rare_valid_count": int(train_is_rare.sum()),
        "dup_num_distinct_classes": len(dup_classes_used),
        "realistic_duplicates": realistic_dups,
        "pixel_noise_fraction": float(pixel_noise_frac),
        "sym_flip_rate": float(sym_flip_rate),
        "asym_flip_rate": float(asym_flip_rate),
    }

    return StageCDatasetBundle(
        dataset_name="cifar100_224" if is_224_raw_01 else "cifar100",
        regime_name=regime,
        train_x=train_x,
        train_y=train_y,
        train_is_noise=train_is_noise,
        train_is_dup=train_is_dup,
        train_is_rare_valid=train_is_rare,
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
        tail_classes=tail_classes,
        num_classes=100,
        patch_size=16 if is_224_raw_01 else 4,
        manifest_sha256=manifest_sha,
        is_224_raw_01=is_224_raw_01,
        regime_metadata=metadata,
    )


def load_cifar100n_human_noise(
    data_root: str = "data",
    manifest_path: str = "research/manifests/cifar100_split_45k_5k_seed42.json",
    human_labels_path: Optional[str] = None,
    human_labels_url: str = CIFAR100N_DEFAULT_URL,
    download: bool = True,
    is_224_raw_01: bool = False,
    human_labels_override: Optional[np.ndarray] = None,
    val_limit: int = 0,
    test_limit: int = 0,
) -> StageCDatasetBundle:
    """Load CIFAR-100N real human annotation noise aligned to the frozen 45k/5k split.

    Training partition (45,000 images) receives the real human-annotated ``noisy_label``
    array from ``CIFAR-100_human.pt`` (~40.2% natural human labeling errors), while the
    5,000 held-out validation split and 10,000 test split strictly retain CLEAN labels.

    Args:
        data_root: Root directory for CIFAR-100 and cached ``cifar100n/CIFAR-100_human.pt``.
        manifest_path: Frozen stratified 45k/5k split JSON manifest.
        human_labels_path: Optional explicit path to ``CIFAR-100_human.pt``.
        human_labels_url: Download URL if file is missing and ``download=True``.
        download: Whether to download ``CIFAR-100_human.pt`` when absent locally.
        is_224_raw_01: Return raw ``[0, 1]`` tensors for on-GPU 224x224 resizing if ``True``.
        human_labels_override: Optional 50,000-element label array for offline unit testing.
        val_limit: Optional cap on validation size (``0`` = full 5,000).
        test_limit: Optional cap on test size (``0`` = full 10,000).

    Returns:
        :class:`StageCDatasetBundle` with ``train_is_noise`` marking true human mismatches
        strictly for offline evaluation.
    """
    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        raise FileNotFoundError(f"Frozen split manifest not found: {manifest_file}")
    manifest = json.loads(manifest_file.read_text())
    tr_split_idx = np.asarray(manifest["train_indices"], dtype=np.int64)
    va_split_idx = np.asarray(manifest["val_indices"], dtype=np.int64)
    manifest_sha = str(manifest["sha256"])

    tr_data, tr_fine, _, te_data, te_fine = _load_cifar100_with_coarse(data_root)

    if human_labels_override is not None:
        noisy_all = np.asarray(human_labels_override, dtype=np.int64)
        source_label_info = "override"
    else:
        cache_path = (
            Path(human_labels_path)
            if human_labels_path is not None
            else Path(data_root) / "cifar100n" / "CIFAR-100_human.pt"
        )
        if not cache_path.exists():
            if not download:
                raise FileNotFoundError(
                    f"CIFAR-100N human labels file not found at {cache_path} and download=False."
                )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(human_labels_url, str(cache_path))

        raw_pt = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if not isinstance(raw_pt, dict) or "noisy_label" not in raw_pt:
            raise ValueError(
                f"Expected dict containing 'noisy_label' in {cache_path}, got {type(raw_pt)}."
            )
        noisy_all = np.asarray(raw_pt["noisy_label"], dtype=np.int64)
        # Verify alignment if clean_label key is also bundled in CIFAR-100_human.pt
        if "clean_label" in raw_pt:
            pt_clean = np.asarray(raw_pt["clean_label"], dtype=np.int64)
            if not np.array_equal(pt_clean, tr_fine):
                raise RuntimeError("CIFAR-100N clean_label ordering does not match local CIFAR-100.")
        source_label_info = str(cache_path)

    if len(noisy_all) != len(tr_fine):
        raise ValueError(f"Expected 50,000 human labels, got {len(noisy_all)}.")

    train_x = torch.from_numpy(tr_data[tr_split_idx]).permute(0, 3, 1, 2).float() / 255.0
    train_y_noisy = noisy_all[tr_split_idx]
    train_y_clean = tr_fine[tr_split_idx]
    train_is_noise = (train_y_noisy != train_y_clean)

    val_x = torch.from_numpy(tr_data[va_split_idx]).permute(0, 3, 1, 2).float() / 255.0
    val_y = torch.from_numpy(tr_fine[va_split_idx]).long()
    test_x = torch.from_numpy(te_data).permute(0, 3, 1, 2).float() / 255.0
    test_y = torch.from_numpy(te_fine).long()

    if not is_224_raw_01:
        mean = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)
        train_x = (train_x - mean) / std
        val_x = (val_x - mean) / std
        test_x = (test_x - mean) / std

    if val_limit > 0:
        val_x, val_y = val_x[:val_limit], val_y[:val_limit]
    if test_limit > 0:
        test_x, test_y = test_x[:test_limit], test_y[:test_limit]

    n_train = len(train_x)
    metadata = {
        "regime": "human_noise",
        "source": source_label_info,
        "n_train": int(n_train),
        "n_val": int(len(val_x)),
        "n_test": int(len(test_x)),
        "human_noise_rate": float(train_is_noise.mean()),
        "human_noise_count": int(train_is_noise.sum()),
    }

    return StageCDatasetBundle(
        dataset_name="cifar100n_224" if is_224_raw_01 else "cifar100n",
        regime_name="human_noise",
        train_x=train_x,
        train_y=torch.from_numpy(train_y_noisy).long(),
        train_is_noise=train_is_noise,
        train_is_dup=np.zeros(n_train, dtype=bool),
        train_is_rare_valid=np.zeros(n_train, dtype=bool),
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
        tail_classes=list(range(75, 100)),
        num_classes=100,
        patch_size=16 if is_224_raw_01 else 4,
        manifest_sha256=manifest_sha,
        is_224_raw_01=is_224_raw_01,
        regime_metadata=metadata,
    )


class IndexedVisionDataset(Dataset[Tuple[torch.Tensor, int]]):
    """Dataset view supporting index remapping (duplicates/subsets) and label overrides.

    Allows realistic controlled duplicate/label-flip regimes on disk-backed native
    datasets (Flowers-102, Food-101) without copying image files on disk.
    """

    def __init__(
        self,
        base_dataset: Dataset[Any],
        source_indices: Sequence[int],
        labels: Sequence[int],
        transform: Optional[Callable[[Any], torch.Tensor]] = None,
        dup_flags: Optional[np.ndarray] = None,
        dup_transform: Optional[Callable[[Any], torch.Tensor]] = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.source_indices = np.asarray(source_indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform
        self.dup_flags = (
            np.asarray(dup_flags, dtype=bool)
            if dup_flags is not None
            else np.zeros(len(self.source_indices), dtype=bool)
        )
        self.dup_transform = dup_transform

    def __len__(self) -> int:
        return int(len(self.source_indices))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        src_idx = int(self.source_indices[idx])
        img, _ = self.base_dataset[src_idx]
        if self.dup_flags[idx] and self.dup_transform is not None:
            img = self.dup_transform(img)
        elif self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def _build_native_transforms(
    image_size: int = 224,
) -> Tuple[T.Compose, T.Compose, T.Compose, T.Compose]:
    """Return (train_tf, eval_tf, dup_train_tf, descriptor_tf) for native RGB datasets."""
    train_tf = T.Compose(
        [
            T.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    dup_train_tf = T.Compose(
        [
            T.ColorJitter(brightness=0.06, contrast=0.06, saturation=0.04),
            T.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = T.Compose(
        [
            T.Resize(int(round(image_size * 256 / 224))),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    descriptor_tf = T.Compose(
        [
            T.Resize((64, 64)),
            T.ToTensor(),
        ]
    )
    return train_tf, eval_tf, dup_train_tf, descriptor_tf


def _apply_native_train_regime(
    base_indices: np.ndarray,
    base_labels: np.ndarray,
    num_classes: int,
    regime: str,
    seed: int = 42,
    dup_fraction: float = 0.30,
    noise_fraction: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build train index/label arrays for native datasets without touching disk files."""
    rng = np.random.default_rng(seed)
    n_base = len(base_indices)
    src_idx = base_indices.copy()
    labels = base_labels.copy()
    is_noise = np.zeros(n_base, dtype=bool)
    is_dup = np.zeros(n_base, dtype=bool)
    is_rare = np.zeros(n_base, dtype=bool)

    if regime == "clean":
        return src_idx, labels, is_noise, is_dup, is_rare

    if regime in ("label_flips_only", "combined_realistic"):
        labels, is_noise = _apply_symmetric_label_flips(
            labels, num_classes=num_classes, flip_rate=noise_fraction, rng=rng
        )

    if regime in ("duplicates_only", "combined_realistic"):
        n_dup = int(round(n_base * dup_fraction))
        # Multi-class duplicate templates spread across 25% of classes
        dup_classes = np.linspace(0, num_classes - 1, num=max(1, num_classes // 4), dtype=np.int64)
        pool_parts = [
            np.flatnonzero((base_labels == c) & (~is_noise))[:4] for c in dup_classes
        ]
        pool_local = np.concatenate([p for p in pool_parts if len(p) > 0])
        picks = rng.choice(pool_local, size=n_dup, replace=True)

        src_idx = np.concatenate([src_idx, src_idx[picks]])
        labels = np.concatenate([labels, labels[picks]])
        is_noise = np.concatenate([is_noise, np.zeros(n_dup, dtype=bool)])
        is_dup = np.concatenate([is_dup, np.ones(n_dup, dtype=bool)])
        is_rare = np.concatenate([is_rare, np.zeros(n_dup, dtype=bool)])

    perm = rng.permutation(len(src_idx))
    return src_idx[perm], labels[perm], is_noise[perm], is_dup[perm], is_rare[perm]


def load_flowers102(
    data_root: str = "data",
    regime: str = "clean",
    image_size: int = 224,
    download: bool = True,
    seed: int = 42,
    dup_fraction: float = 0.30,
    noise_fraction: float = 0.20,
) -> NativeVisionDatasetBundle:
    """Load Oxford Flowers-102 using official ``train`` / ``val`` / ``test`` splits.

    Official splits: 1,020 train (10/class), 1,020 val (10/class), 6,149 test across 102
    fine-grained flower species at native resolution. Supports ``clean``, ``duplicates_only``,
    ``label_flips_only``, and ``combined_realistic`` strictly on the training split.
    """
    valid_regimes = ("clean", "duplicates_only", "label_flips_only", "combined_realistic")
    if regime not in valid_regimes:
        raise ValueError(f"Unsupported Flowers-102 regime '{regime}'. Valid: {valid_regimes}")

    train_tf, eval_tf, dup_tf, desc_tf = _build_native_transforms(image_size)
    raw_train = torchvision.datasets.Flowers102(root=data_root, split="train", download=download)
    val_ds = torchvision.datasets.Flowers102(root=data_root, split="val", transform=eval_tf, download=download)
    test_ds = torchvision.datasets.Flowers102(root=data_root, split="test", transform=eval_tf, download=download)

    base_labels = np.asarray(raw_train._labels, dtype=np.int64)
    base_indices = np.arange(len(base_labels), dtype=np.int64)
    src_idx, tr_labels, is_noise, is_dup, is_rare = _apply_native_train_regime(
        base_indices=base_indices,
        base_labels=base_labels,
        num_classes=102,
        regime=regime,
        seed=seed,
        dup_fraction=dup_fraction,
        noise_fraction=noise_fraction,
    )

    train_ds = IndexedVisionDataset(
        base_dataset=raw_train,
        source_indices=src_idx,
        labels=tr_labels,
        transform=train_tf,
        dup_flags=is_dup,
        dup_transform=dup_tf,
    )
    desc_ds = IndexedVisionDataset(
        base_dataset=raw_train,
        source_indices=src_idx,
        labels=tr_labels,
        transform=desc_tf,
        dup_flags=is_dup,
        dup_transform=desc_tf,
    )

    manifest_sha = _sha256_json(
        {
            "dataset": "flowers102",
            "split": "official",
            "regime": regime,
            "seed": seed,
            "n_train": int(len(train_ds)),
            "n_val": int(len(val_ds)),
            "n_test": int(len(test_ds)),
        }
    )
    return NativeVisionDatasetBundle(
        dataset_name="flowers102",
        regime_name=regime,
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        descriptor_dataset=desc_ds,
        train_labels=tr_labels,
        train_is_noise=is_noise,
        train_is_dup=is_dup,
        train_is_rare_valid=is_rare,
        tail_classes=list(range(77, 102)),
        num_classes=102,
        image_size=image_size,
        patch_size=16,
        manifest_sha256=manifest_sha,
        regime_metadata={
            "split": "official",
            "n_train": int(len(train_ds)),
            "n_val": int(len(val_ds)),
            "n_test": int(len(test_ds)),
            "actual_noise_rate": float(is_noise.mean()),
            "actual_dup_rate": float(is_dup.mean()),
        },
    )


def create_or_load_stratified_manifest(
    labels: np.ndarray,
    manifest_path: str | Path,
    val_fraction: float = 0.10,
    subset_per_class: Optional[int] = None,
    seed: int = 42,
    dataset_tag: str = "food101",
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Create (once) or load & hash-verify a deterministic stratified train/val manifest."""
    path = Path(manifest_path)
    if path.exists():
        data = json.loads(path.read_text())
        tr_idx = np.asarray(data["train_indices"], dtype=np.int64)
        va_idx = np.asarray(data["val_indices"], dtype=np.int64)
        expected_sha = _sha256_json({"train_indices": tr_idx.tolist(), "val_indices": va_idx.tolist()})
        if data.get("sha256") != expected_sha:
            raise RuntimeError(f"Manifest SHA-256 mismatch in {path}.")
        return tr_idx, va_idx, expected_sha

    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    tr_parts: List[np.ndarray] = []
    va_parts: List[np.ndarray] = []
    for c in classes:
        c_idx = np.flatnonzero(labels == c)
        perm = rng.permutation(c_idx)
        n_val = max(1, int(round(len(perm) * val_fraction)))
        va_c = np.sort(perm[:n_val])
        tr_c = perm[n_val:]
        if subset_per_class is not None:
            tr_c = tr_c[: min(int(subset_per_class), len(tr_c))]
        tr_parts.append(np.sort(tr_c))
        va_parts.append(va_c)

    tr_idx = np.concatenate(tr_parts)
    va_idx = np.concatenate(va_parts)
    sha = _sha256_json({"train_indices": tr_idx.tolist(), "val_indices": va_idx.tolist()})
    payload = {
        "dataset": dataset_tag,
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "subset_per_class": int(subset_per_class) if subset_per_class is not None else None,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "sha256": sha,
        "train_indices": tr_idx.tolist(),
        "val_indices": va_idx.tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return tr_idx, va_idx, sha


def load_food101(
    data_root: str = "data",
    manifest_path: str = "research/manifests/food101_split_90_10_seed42.json",
    regime: str = "clean",
    subset_per_class: Optional[int] = None,
    image_size: int = 224,
    download: bool = True,
    seed: int = 42,
    dup_fraction: float = 0.25,
    noise_fraction: float = 0.20,
) -> NativeVisionDatasetBundle:
    """Load Food-101 with a frozen stratified 90%/10% train/val split and official clean test.

    Food-101's official training set naturally contains real-world web-scraped label noise
    while its official 25,250-image test set is manually cleaned. When ``subset_per_class``
    is set, the returned bundle explicitly marks ``is_subset=True`` and encodes the subset
    in its name and frozen manifest hash.
    """
    valid_regimes = ("clean", "duplicates_only", "label_flips_only", "combined_realistic")
    if regime not in valid_regimes:
        raise ValueError(f"Unsupported Food-101 regime '{regime}'. Valid: {valid_regimes}")

    train_tf, eval_tf, dup_tf, desc_tf = _build_native_transforms(image_size)
    raw_train = torchvision.datasets.Food101(root=data_root, split="train", download=download)
    test_ds = torchvision.datasets.Food101(root=data_root, split="test", transform=eval_tf, download=download)

    all_labels = np.asarray(raw_train._labels, dtype=np.int64)
    ds_name = f"food101_subset{subset_per_class}" if subset_per_class is not None else "food101"
    tr_idx, va_idx, manifest_sha = create_or_load_stratified_manifest(
        labels=all_labels,
        manifest_path=manifest_path,
        val_fraction=0.10,
        subset_per_class=subset_per_class,
        seed=seed,
        dataset_tag=ds_name,
    )

    src_idx, tr_labels, is_noise, is_dup, is_rare = _apply_native_train_regime(
        base_indices=tr_idx,
        base_labels=all_labels[tr_idx],
        num_classes=101,
        regime=regime,
        seed=seed,
        dup_fraction=dup_fraction,
        noise_fraction=noise_fraction,
    )

    train_ds = IndexedVisionDataset(
        base_dataset=raw_train,
        source_indices=src_idx,
        labels=tr_labels,
        transform=train_tf,
        dup_flags=is_dup,
        dup_transform=dup_tf,
    )
    desc_ds = IndexedVisionDataset(
        base_dataset=raw_train,
        source_indices=src_idx,
        labels=tr_labels,
        transform=desc_tf,
        dup_flags=is_dup,
        dup_transform=desc_tf,
    )
    val_ds = IndexedVisionDataset(
        base_dataset=raw_train,
        source_indices=va_idx,
        labels=all_labels[va_idx],
        transform=eval_tf,
    )

    return NativeVisionDatasetBundle(
        dataset_name=ds_name,
        regime_name=regime,
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        descriptor_dataset=desc_ds,
        train_labels=tr_labels,
        train_is_noise=is_noise,
        train_is_dup=is_dup,
        train_is_rare_valid=is_rare,
        tail_classes=list(range(76, 101)),
        num_classes=101,
        image_size=image_size,
        patch_size=16,
        manifest_sha256=manifest_sha,
        regime_metadata={
            "is_subset": subset_per_class is not None,
            "subset_per_class": subset_per_class,
            "n_train": int(len(train_ds)),
            "n_val": int(len(val_ds)),
            "n_test": int(len(test_ds)),
            "natural_train_label_noise": True,
            "injected_noise_rate": float(is_noise.mean()),
            "injected_dup_rate": float(is_dup.mean()),
        },
    )


@torch.no_grad()
def extract_native_base_descriptors(
    descriptor_dataset: Dataset[Any],
    batch_size: int = 128,
    num_workers: int = 0,
    device: Optional[torch.device] = None,
    grid: int = 4,
) -> np.ndarray:
    """Extract deterministic 118-dim TwinSieve base image descriptors for native datasets.

    Runs in one sequential pass over ``descriptor_dataset`` without invoking any external
    pretrained teacher model.
    """
    dev = device if device is not None else torch.device("cpu")
    loader = DataLoader(
        descriptor_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    chunks: List[np.ndarray] = []
    for imgs, _ in loader:
        feats = Vision2DPatchAdapter.extract_base_image_descriptor(imgs.to(dev), grid=grid)
        chunks.append(feats.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)
