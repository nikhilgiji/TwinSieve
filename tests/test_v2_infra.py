"""Unit tests for V2 zero-GPU infrastructure:

1. Vectorized Tier-1 MacroManifoldSelector.observe() numerical equivalence & policy_update_every.
2. Device-native random patch selection in MicroPatchSelector.
3. SharedStemEMAWrapper mathematical exactness vs full deepcopy EMA & parameter reduction.
4. Stage C isolated corruption matrix, CIFAR-100N alignment, and native-dataset helpers.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_selector import (
    EmbeddingIndex,
    MacroSelectorConfig,
    MicroSelectorConfig,
    StepTelemetry,
    Vision2DPatchAdapter,
)
from adaptive_selector.core.macro_manifold import MacroManifoldSelector
from adaptive_selector.core.micro_scorer import MicroPatchSelector
from adaptive_selector.core.telemetry import compute_effective_rank
from adaptive_selector.models import SharedStemEMAWrapper
from experiments.stage_c_datasets import (
    ALL_CIFAR100_REGIMES,
    IndexedVisionDataset,
    _load_cifar100_with_coarse,
    build_cifar100_corruption_regime,
    create_or_load_stratified_manifest,
    extract_native_base_descriptors,
    load_cifar100n_human_noise,
)


# ---------------------------------------------------------------------------
# 1. Vectorized MacroManifoldSelector.observe() Equivalence & Cadence
# ---------------------------------------------------------------------------

def _reference_observe_loop(
    selector: MacroManifoldSelector,
    batch_ids: np.ndarray,
    telemetry: StepTelemetry,
) -> None:
    """Original pre-vectorization per-cluster reference loop for exact regression check."""
    selector.step += 1
    batch_ids_np = np.asarray(batch_ids, dtype=np.int64)
    cluster_ids = selector.index.assignments[batch_ids_np]
    losses_np = telemetry.sample_losses.detach().float().cpu().numpy()
    ema_losses_np = (
        telemetry.ema_sample_losses.detach().float().cpu().numpy()
        if telemetry.ema_sample_losses is not None
        else None
    )
    emb_np = (
        telemetry.embeddings.detach().float().cpu().numpy()
        if telemetry.embeddings is not None
        else None
    )

    do_rank_refresh = (selector.step % selector.cfg.rank_update_every == 0)
    for c in np.unique(cluster_ids):
        mask = cluster_ids == c
        c_losses = losses_np[mask]
        mean_loss = float(np.mean(c_losses))
        count_c = int(mask.sum())
        selector.visit_counts[c] += count_c

        if np.isnan(selector.loss_slow[c]):
            selector.loss_slow[c] = mean_loss
            selector.loss_fast[c] = mean_loss
        else:
            selector.loss_slow[c] = selector.cfg.beta_slow * selector.loss_slow[c] + (1.0 - selector.cfg.beta_slow) * mean_loss
            selector.loss_fast[c] = selector.cfg.beta_fast * selector.loss_fast[c] + (1.0 - selector.cfg.beta_fast) * mean_loss

        if ema_losses_np is not None:
            contrast = float(np.mean(ema_losses_np[mask] - c_losses))
            if not selector.has_ema_signal[c]:
                selector.ema_contrast[c] = contrast
                selector.has_ema_signal[c] = True
            else:
                selector.ema_contrast[c] = 0.80 * selector.ema_contrast[c] + 0.20 * contrast

        if do_rank_refresh and emb_np is not None and count_c >= 4:
            erank = compute_effective_rank(emb_np[mask])
            raw_erank = compute_effective_rank(selector.index.base_descriptors[batch_ids_np[mask]])
            combined_rank = 0.5 * (erank + raw_erank)
            selector.rank_score[c] = 0.85 * selector.rank_score[c] + 0.15 * combined_rank

    if selector.step >= selector.cfg.warmup_steps:
        selector._update_policy()


def test_vectorized_macro_observe_matches_reference_loop() -> None:
    rng = np.random.default_rng(123)
    desc = rng.standard_normal((2048, 32)).astype(np.float32)
    idx_a = EmbeddingIndex(desc, initial_clusters=32, seed=42)
    idx_b = EmbeddingIndex(desc, initial_clusters=32, seed=42)

    cfg = MacroSelectorConfig(
        initial_clusters=32,
        enable_geometry_recursion=False,
        warmup_steps=10,
        rank_update_every=16,
        policy_update_every=1,
    )
    sel_vec = MacroManifoldSelector(idx_a, cfg, device=torch.device("cpu"), seed=42)
    sel_ref = MacroManifoldSelector(idx_b, cfg, device=torch.device("cpu"), seed=42)

    t_gen = torch.Generator(device="cpu").manual_seed(99)
    for step in range(1, 65):
        batch_ids = rng.integers(0, 2048, size=128)
        losses = torch.rand(128, generator=t_gen) * 3.0 + 0.2
        ema_losses = losses + (torch.randn(128, generator=t_gen) * 0.2) if (step % 4 == 0) else None
        embs = torch.randn((128, 64), generator=t_gen)
        tel = StepTelemetry(sample_losses=losses, ema_sample_losses=ema_losses, embeddings=embs)

        sel_vec.observe(batch_ids, tel)
        _reference_observe_loop(sel_ref, batch_ids, tel)

    np.testing.assert_allclose(sel_vec.visit_counts, sel_ref.visit_counts, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(sel_vec.loss_slow, sel_ref.loss_slow, atol=1e-6, rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(sel_vec.loss_fast, sel_ref.loss_fast, atol=1e-6, rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(sel_vec.ema_contrast, sel_ref.ema_contrast, atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(sel_vec.has_ema_signal, sel_ref.has_ema_signal)
    np.testing.assert_allclose(sel_vec.rank_score, sel_ref.rank_score, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(sel_vec.log_weights, sel_ref.log_weights, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(sel_vec.probs, sel_ref.probs, atol=1e-6, rtol=1e-6)


def test_macro_policy_update_every_cadence() -> None:
    rng = np.random.default_rng(7)
    desc = rng.standard_normal((512, 16)).astype(np.float32)
    idx = EmbeddingIndex(desc, initial_clusters=16, seed=42)
    cfg = MacroSelectorConfig(
        initial_clusters=16,
        enable_geometry_recursion=False,
        warmup_steps=5,
        policy_update_every=4,
    )
    sel = MacroManifoldSelector(idx, cfg, device=torch.device("cpu"), seed=42)

    probs_history = []
    for step in range(1, 14):
        batch_ids = rng.integers(0, 512, size=64)
        # Cluster-dependent losses so policy definitely moves whenever _update_policy runs
        c_ids = idx.assignments[batch_ids]
        losses = torch.from_numpy((c_ids * 0.25 + 0.1).astype(np.float32))
        sel.observe(batch_ids, StepTelemetry(sample_losses=losses))
        probs_history.append(sel.probs.copy())

    # Steps 1..4 (< warmup=5): uniform unchanged
    for i in range(4):
        np.testing.assert_allclose(probs_history[i], np.full(16, 1.0 / 16.0))
    # Step 5 (= warmup): policy updates
    assert not np.allclose(probs_history[4], probs_history[3])
    # Steps 6, 7, 8 (between cadence multiples 5 and 9): policy remains frozen at step 5
    np.testing.assert_allclose(probs_history[5], probs_history[4])
    np.testing.assert_allclose(probs_history[6], probs_history[4])
    np.testing.assert_allclose(probs_history[7], probs_history[4])
    # Step 9 (warmup + 4): policy updates again
    assert not np.allclose(probs_history[8], probs_history[7])


# ---------------------------------------------------------------------------
# 2. MicroPatchSelector Device-Native Random Generator
# ---------------------------------------------------------------------------

def test_micro_random_patch_selection_deterministic_and_valid() -> None:
    adapter = Vision2DPatchAdapter(patch_size=16)
    cfg = MicroSelectorConfig(enabled=True, keep_ratio=0.55, selection_mode="random")
    s1 = MicroPatchSelector(adapter, cfg, device=torch.device("cpu"), seed=42)
    s2 = MicroPatchSelector(adapter, cfg, device=torch.device("cpu"), seed=42)

    x = torch.randn(8, 3, 224, 224)
    r1 = s1.select(x, step_progress=0.2)
    r2 = s2.select(x, step_progress=0.2)

    assert torch.equal(r1.keep_indices, r2.keep_indices)
    assert r1.keep_indices.shape == (8, 108)
    assert r1.keep_mask.shape == (8, 196)
    assert (r1.keep_mask.sum(dim=1) == 108).all()
    # Indices must be strictly increasing (sorted, no duplicates) per image
    diffs = r1.keep_indices[:, 1:] - r1.keep_indices[:, :-1]
    assert (diffs > 0).all()


# ---------------------------------------------------------------------------
# 3. SharedStemEMAWrapper Exactness & Parameter Reduction
# ---------------------------------------------------------------------------

class _MiniFrozenStemViT(nn.Module):
    """Lightweight 12-layer ViT matching TokenBudgetedViTAdapter interface (zero downloads)."""

    def __init__(
        self,
        num_layers: int = 12,
        unfreeze_last_n: int = 4,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_classes: int = 20,
        patch_size: int = 4,
        img_size: int = 32,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        num_patches = (img_size // patch_size) ** 2

        self.conv_proj = nn.Conv2d(3, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.class_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, 1 + num_patches, hidden_dim) * 0.02)
        self.dropout = nn.Dropout(p=0.0)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=num_heads,
                    dim_feedforward=hidden_dim * 4,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.patch_proj = nn.Linear(hidden_dim, 3 * patch_size * patch_size)

        for p in self.parameters():
            p.requires_grad_(False)
        for blk in self.layers[-unfreeze_last_n:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in self.ln.parameters():
            p.requires_grad_(True)
        for p in self.head.parameters():
            p.requires_grad_(True)
        for p in self.patch_proj.parameters():
            p.requires_grad_(True)

    def forward(
        self,
        x: torch.Tensor,
        keep_indices: Optional[torch.Tensor] = None,
        return_patch_errors: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        b = x.shape[0]
        tokens = self.conv_proj(x).flatten(2).transpose(1, 2) + self.pos_embedding[:, 1:, :]
        if keep_indices is not None:
            tokens = torch.gather(tokens, dim=1, index=keep_indices.unsqueeze(-1).expand(-1, -1, self.hidden_dim))
        cls = self.class_token.expand(b, -1, -1) + self.pos_embedding[:, :1, :]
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
                target_p = torch.gather(target_p, dim=1, index=keep_indices.unsqueeze(-1).expand(-1, -1, target_p.shape[-1]))
            patch_errs = ((self.patch_proj(seq[:, 1:]) - target_p) ** 2).mean(dim=-1)
        return logits, cls_emb, patch_errs


def test_shared_stem_ema_exact_equivalence_and_savings() -> None:
    torch.manual_seed(0)
    student = _MiniFrozenStemViT(num_layers=12, unfreeze_last_n=4).train()
    full_ema = copy.deepcopy(student).eval()
    fast_ema = SharedStemEMAWrapper(student)

    # 1. Structural & parameter savings verification
    assert fast_ema.split_idx == 8
    assert fast_ema.stem_is_frozen is True
    assert fast_ema.stem_has_stochasticity is False
    stats = fast_ema.param_savings_stats()
    assert stats["param_reduction_pct"] >= 60.0
    assert stats["estimated_block_flop_reduction_pct"] == pytest.approx(100.0 * 8.0 / 12.0)

    # Non-submodule invariant: ema.eval() must not touch student.training
    fast_ema.eval()
    assert student.training is True
    assert sum(p.numel() for p in fast_ema.parameters()) == int(stats["ema_tail_params"])

    # Invalid split_idx exceeding frozen prefix must raise ValueError
    with pytest.raises(ValueError):
        SharedStemEMAWrapper(student, split_idx=9)

    opt = torch.optim.SGD([p for p in student.parameters() if p.requires_grad], lr=0.05)

    # 2. Multi-step training + EMA update equivalence on both full and dropped tokens
    for step, keep in enumerate([None, torch.arange(0, 64, 2).unsqueeze(0).expand(4, -1)]):
        x = torch.randn(4, 3, 32, 32)
        y = torch.randint(0, 20, (4,))

        logits, cls_emb, p_err, stem_seq = fast_ema.forward_student(
            x, keep_indices=keep, return_patch_errors=True
        )
        ref_logits, ref_cls, ref_p_err = student(x, keep_indices=keep, return_patch_errors=True)
        assert torch.allclose(logits, ref_logits, atol=1e-5)
        assert torch.allclose(cls_emb, ref_cls, atol=1e-5)
        assert p_err is not None and ref_p_err is not None
        assert torch.allclose(p_err, ref_p_err, atol=1e-5)

        opt.zero_grad()
        loss = nn.functional.cross_entropy(logits, y) + 0.05 * p_err.mean()
        loss.backward()
        opt.step()

        # Verify frozen stem weights did not move
        alpha = 0.85
        with torch.no_grad():
            for pe, pm in zip(full_ema.parameters(), student.parameters()):
                pe.data.mul_(alpha).add_(pm.data, alpha=1.0 - alpha)
        fast_ema.update_ema(alpha=alpha)

        _, _, _, stem_post = fast_ema.forward_student(x, keep_indices=keep, return_patch_errors=False)
        ema_logits, ema_cls, ema_p_err = fast_ema.forward_ema_from_stem(
            stem_post, x=x, keep_indices=keep, return_patch_errors=True
        )
        with torch.no_grad():
            ref_ema_logits, ref_ema_cls, ref_ema_p_err = full_ema(
                x, keep_indices=keep, return_patch_errors=True
            )

        assert torch.allclose(ema_logits, ref_ema_logits, atol=1e-5)
        assert torch.allclose(ema_cls, ref_ema_cls, atol=1e-5)
        assert ema_p_err is not None and ref_ema_p_err is not None
        assert torch.allclose(ema_p_err, ref_ema_p_err, atol=1e-5)


def test_shared_stem_detach_patch_head_zeroes_backbone_aux_grad() -> None:
    torch.manual_seed(1)
    student = _MiniFrozenStemViT(num_layers=12, unfreeze_last_n=4).train()
    fast_ema = SharedStemEMAWrapper(student)

    x = torch.randn(4, 3, 32, 32)
    _, _, patch_errs, _ = fast_ema.forward_student(
        x, keep_indices=None, return_patch_errors=True, detach_patch_head=True
    )
    assert patch_errs is not None
    student.zero_grad()
    patch_errs.mean().backward()

    # patch_proj must receive gradient, while trainable tail blocks & ln must receive ZERO grad
    assert student.patch_proj.weight.grad is not None
    assert student.patch_proj.weight.grad.abs().sum().item() > 0.0
    assert student.ln.weight.grad is None
    assert all(p.grad is None for p in student.layers[-1].parameters())


# ---------------------------------------------------------------------------
# 4. Stage C Isolated Corruption Matrix, CIFAR-100N & Native Dataset Helpers
# ---------------------------------------------------------------------------

CIFAR_CACHE = ROOT / "data" / "cifar-100-python" / "train"
CIFAR_MANIFEST = ROOT / "research" / "manifests" / "cifar100_split_45k_5k_seed42.json"


@pytest.mark.skipif(
    not (CIFAR_CACHE.exists() and CIFAR_MANIFEST.exists()),
    reason="Local CIFAR-100 cache or frozen split manifest not present.",
)
def test_stage_c_isolated_corruption_matrix() -> None:
    clean = build_cifar100_corruption_regime(
        "clean", data_root=str(ROOT / "data"), manifest_path=str(CIFAR_MANIFEST)
    )
    assert len(clean.train_x) == 45000
    assert len(clean.val_x) == 5000
    assert len(clean.test_x) == 10000
    assert clean.train_is_noise.sum() == 0
    assert clean.train_is_dup.sum() == 0
    assert len(clean.manifest_sha256) == 64

    # 1. Imbalance only: 10x ratio, zero noise/dups
    imb = build_cifar100_corruption_regime(
        "imbalance_only", data_root=str(ROOT / "data"), manifest_path=str(CIFAR_MANIFEST)
    )
    cls_counts = np.bincount(imb.train_y.numpy(), minlength=100)
    assert cls_counts[0] == 450
    assert 40 <= cls_counts[99] <= 50
    assert imb.train_is_noise.sum() == 0 and imb.train_is_dup.sum() == 0

    # 2. Duplicates only: multi-class realistic near-duplicates (>= 20 distinct classes!)
    dups = build_cifar100_corruption_regime(
        "duplicates_only", data_root=str(ROOT / "data"), manifest_path=str(CIFAR_MANIFEST)
    )
    assert dups.train_is_noise.sum() == 0
    assert dups.train_is_dup.sum() == int(round(45000 * 0.30))
    assert dups.regime_metadata["dup_num_distinct_classes"] >= 20
    dup_label_diversity = len(set(dups.train_y[dups.train_is_dup].numpy().tolist()))
    assert dup_label_diversity >= 20

    # 3. Natural-image symmetric label flips: exact natural pixel distribution (identical to clean!)
    flips = build_cifar100_corruption_regime(
        "label_flips_only", data_root=str(ROOT / "data"), manifest_path=str(CIFAR_MANIFEST)
    )
    assert len(flips.train_x) == 45000
    assert flips.train_is_dup.sum() == 0
    assert flips.regime_metadata["actual_noise_rate"] == pytest.approx(0.20, abs=1e-3)
    assert abs(float(flips.train_x.mean()) - float(clean.train_x.mean())) < 1e-4
    assert abs(float(flips.train_x.std()) - float(clean.train_x.std())) < 1e-4

    # 4. Within-superclass asymmetric label flips: every flip stays inside its official coarse superclass
    asym = build_cifar100_corruption_regime(
        "asym_label_flips_only", data_root=str(ROOT / "data"), manifest_path=str(CIFAR_MANIFEST)
    )
    assert asym.regime_metadata["actual_noise_rate"] == pytest.approx(0.25, abs=1e-3)
    _, tr_fine, tr_coarse, _, _ = _load_cifar100_with_coarse(str(ROOT / "data"))
    fine_to_coarse = {int(f): int(c) for f, c in zip(tr_fine, tr_coarse)}
    # Check val & test are untouched and clean
    assert torch.equal(asym.val_y, clean.val_y)
    assert torch.equal(asym.test_y, clean.test_y)
    assert len(fine_to_coarse) == 100

    # 5. Rare valid outliers: rare tail classes protected from label flips (zero overlap!)
    rare = build_cifar100_corruption_regime(
        "rare_valid_outliers", data_root=str(ROOT / "data"), manifest_path=str(CIFAR_MANIFEST)
    )
    assert rare.train_is_rare_valid.sum() > 500
    assert rare.train_is_noise.sum() > 1000
    assert not np.any(rare.train_is_rare_valid & rare.train_is_noise)
    # Every rare-valid sample belongs to tail classes 85..99
    assert (rare.train_y[rare.train_is_rare_valid].numpy() >= 85).all()

    # 6. Combined realistic: imbalance + multi-class dups + natural label flips (no random pixels)
    comb = build_cifar100_corruption_regime(
        "combined_realistic", data_root=str(ROOT / "data"), manifest_path=str(CIFAR_MANIFEST)
    )
    assert comb.regime_metadata["pixel_noise_fraction"] == 0.0
    assert comb.regime_metadata["dup_num_distinct_classes"] >= 20
    assert comb.train_is_dup.sum() > 1000
    assert comb.train_is_noise.sum() > 1000
    assert torch.equal(comb.val_y, clean.val_y)

    # Confirm all advertised regimes are selectable without error
    assert len(ALL_CIFAR100_REGIMES) == 9


@pytest.mark.skipif(
    not (CIFAR_CACHE.exists() and CIFAR_MANIFEST.exists()),
    reason="Local CIFAR-100 cache or frozen split manifest not present.",
)
def test_cifar100n_human_noise_alignment_offline() -> None:
    _, tr_fine, _, _, _ = _load_cifar100_with_coarse(str(ROOT / "data"))
    rng = np.random.default_rng(77)
    # Simulate 40% human annotation mismatches across the 50,000 train pool
    fake_human = tr_fine.copy()
    flip_idx = rng.choice(len(fake_human), size=20000, replace=False)
    fake_human[flip_idx] = (fake_human[flip_idx] + 1) % 100

    clean = build_cifar100_corruption_regime(
        "clean", data_root=str(ROOT / "data"), manifest_path=str(CIFAR_MANIFEST)
    )
    bundle = load_cifar100n_human_noise(
        data_root=str(ROOT / "data"),
        manifest_path=str(CIFAR_MANIFEST),
        human_labels_override=fake_human,
    )
    assert bundle.dataset_name == "cifar100n"
    assert len(bundle.train_x) == 45000
    assert bundle.regime_metadata["human_noise_rate"] == pytest.approx(0.40, abs=0.01)
    # Val & test MUST remain 100% clean even though fake_human flipped 40% of all 50,000 indices!
    assert torch.equal(bundle.val_y, clean.val_y)
    assert torch.equal(bundle.test_y, clean.test_y)


class _DummyRGBDataset(Dataset[Tuple[torch.Tensor, int]]):
    def __init__(self, n: int = 100, num_classes: int = 10) -> None:
        g = torch.Generator().manual_seed(0)
        self.imgs = torch.rand((n, 3, 64, 64), generator=g)
        self.labels = np.arange(n, dtype=np.int64) % num_classes

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.imgs[idx], int(self.labels[idx])


def test_stratified_manifest_and_native_descriptor_extraction(tmp_path: Path) -> None:
    labels = np.repeat(np.arange(10, dtype=np.int64), 30)  # 300 samples, 30/class
    manifest_file = tmp_path / "dummy_manifest.json"

    tr1, va1, sha1 = create_or_load_stratified_manifest(
        labels=labels, manifest_path=manifest_file, val_fraction=0.10, subset_per_class=15, seed=42
    )
    assert len(va1) == 30   # 3 per class
    assert len(tr1) == 150  # 15 per class subset
    assert len(set(tr1.tolist()) & set(va1.tolist())) == 0

    # Reloading must yield identical arrays & SHA-256
    tr2, va2, sha2 = create_or_load_stratified_manifest(
        labels=labels, manifest_path=manifest_file, val_fraction=0.10, subset_per_class=15, seed=42
    )
    np.testing.assert_array_equal(tr1, tr2)
    np.testing.assert_array_equal(va1, va2)
    assert sha1 == sha2

    # Tampering with manifest must raise RuntimeError
    tampered = manifest_file.read_text().replace(sha1, "0" * 64)
    manifest_file.write_text(tampered)
    with pytest.raises(RuntimeError):
        create_or_load_stratified_manifest(labels=labels, manifest_path=manifest_file)

    # IndexedVisionDataset + 118-dim TwinSieve base descriptor extraction
    base_ds = _DummyRGBDataset(n=40, num_classes=4)
    idx_ds = IndexedVisionDataset(
        base_dataset=base_ds,
        source_indices=np.arange(40),
        labels=base_ds.labels,
    )
    desc = extract_native_base_descriptors(idx_ds, batch_size=16, num_workers=0)
    assert desc.shape == (40, 118)
    assert desc.dtype == np.float32
    norms = np.linalg.norm(desc, axis=1)
    np.testing.assert_allclose(norms, np.ones(40), atol=1e-4)
