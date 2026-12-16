"""Unified RecursiveSelectionEngine orchestrating Tier 1 (Macro) + Tier 2 (Micro)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional
import numpy as np
import torch

from adaptive_selector.adapters.base import ModalityAdapter
from adaptive_selector.config import EngineConfig
from adaptive_selector.core.index import EmbeddingIndex
from adaptive_selector.core.macro_manifold import MacroManifoldSelector
from adaptive_selector.core.micro_scorer import MicroPatchSelector, MicroSelectionResult
from adaptive_selector.core.telemetry import StepTelemetry, WallClockProfiler

if TYPE_CHECKING:
    from adaptive_selector.torch_api.sampler import RecursiveBatchSampler


def resolve_device(device_spec: str) -> torch.device:
    """Resolve a PyTorch compute device string (``"auto"``, ``"cuda"``, ``"mps"``, or ``"cpu"``).

    When ``device_spec == "auto"``, selects CUDA if available, then Apple Silicon MPS,
    falling back to CPU.

    Args:
        device_spec: Device name or ``"auto"``.

    Returns:
        Resolved ``torch.device`` instance.
    """
    if device_spec != "auto":
        return torch.device(device_spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class RecursiveSelectionEngine:
    """Top-level orchestrator for TwinSieve (Teacher-Free Two-Tier Data Selection).

    Coordinates Tier 1 (pre-I/O ``MacroManifoldSelector``) and Tier 2 (in-batch
    ``MicroPatchSelector``), wall-clock profiling, and cluster-level Data Waste Audits.

    Args:
        index: Pre-built ``EmbeddingIndex`` over dataset base descriptors ``[M, D]``.
        config: Optional ``EngineConfig`` specifying Tier-1/Tier-2 hyperparameters and device.
        adapter: Optional ``ModalityAdapter`` (e.g., ``Vision2DPatchAdapter``) enabling Tier 2.

    Example:
        ```python
        engine = RecursiveSelectionEngine(index=index, adapter=adapter, config=cfg)
        sampler = engine.make_batch_sampler(batch_size=64, num_steps=500)
        for batch_ids, images, labels in DataLoader(dataset, batch_sampler=sampler):
            micro = engine.select_micro_tokens(images, step_progress=progress)
            loss, telemetry = model_step(images, labels, micro)
            engine.observe(batch_ids, telemetry, micro_result=micro)
        audit = engine.export_audit_report()
        ```
    """

    def __init__(
        self,
        index: EmbeddingIndex,
        config: EngineConfig | None = None,
        adapter: Optional[ModalityAdapter] = None,
    ) -> None:
        self.cfg = config or EngineConfig()
        self.device = resolve_device(self.cfg.device)
        self.profiler = WallClockProfiler()

        self.macro = MacroManifoldSelector(
            index=index,
            config=self.cfg.macro,
            device=self.device,
            seed=self.cfg.seed,
        )
        self.micro: Optional[MicroPatchSelector] = (
            MicroPatchSelector(
                adapter=adapter,
                config=self.cfg.micro,
                device=self.device,
                seed=self.cfg.seed + 1,
            )
            if adapter is not None
            else None
        )

    def sample_batch_indices(self, batch_size: int) -> np.ndarray:
        """Tier 1: Sample a mini-batch of dataset indices prior to image loading/decoding.

        Args:
            batch_size: Number of dataset indices to draw.

        Returns:
            1D NumPy ``int64`` array of shape ``[batch_size]`` containing dataset indices.
        """
        if self.cfg.profile_wall_clock:
            self.profiler.start("macro_sample")
        ids = self.macro.sample_batch_indices(batch_size)
        if self.cfg.profile_wall_clock:
            self.profiler.stop("macro_sample")
        return ids

    def select_micro_tokens(
        self,
        batch: torch.Tensor,
        step_progress: float = 0.0,
    ) -> Optional[MicroSelectionResult]:
        """Tier 2: Select active patches/tokens for a loaded batch before ViT encoder blocks.

        Args:
            batch: Loaded input batch tensor (e.g., ``[B, C, H, W]`` for 2D vision).
            step_progress: Normalized training progress in ``[0.0, 1.0]``.

        Returns:
            ``MicroSelectionResult`` containing ``keep_indices``, ``keep_mask``,
            ``scaffold_mask``, ``unit_descriptors``, and ``predicted_scores``, or ``None``
            when no ``ModalityAdapter`` was configured.
        """
        if self.micro is None:
            return None
        if self.cfg.profile_wall_clock:
            self.profiler.start("micro_select")
        res = self.micro.select(batch, step_progress=step_progress)
        if self.cfg.profile_wall_clock:
            self.profiler.stop("micro_select")
        return res

    def observe(
        self,
        batch_ids: np.ndarray | torch.Tensor,
        telemetry: StepTelemetry,
        micro_result: Optional[MicroSelectionResult] = None,
    ) -> Dict[str, float]:
        """Feed pre-update training telemetry back into Tier 1 and Tier 2.

        Args:
            batch_ids: Dataset indices corresponding to the current mini-batch.
            telemetry: ``StepTelemetry`` carrying per-sample losses, optional lagging EMA
                probe losses, optional backbone embeddings, and optional patch-level errors.
            micro_result: Optional ``MicroSelectionResult`` returned by ``select_micro_tokens()``.

        Returns:
            Dictionary of scalar diagnostic metrics (``macro_num_clusters``,
            ``macro_policy_entropy``, ``macro_align_loss``, ``macro_splits``, and
            ``micro_scorer_loss`` when Tier 2 updates).
        """
        if self.cfg.profile_wall_clock:
            self.profiler.start("observe")

        if isinstance(batch_ids, torch.Tensor):
            batch_ids_np = batch_ids.detach().cpu().numpy()
        else:
            batch_ids_np = np.asarray(batch_ids, dtype=np.int64)

        metrics = self.macro.observe(batch_ids_np, telemetry)

        if (
            self.micro is not None
            and micro_result is not None
            and telemetry.patch_reducible_errors is not None
        ):
            micro_metrics = self.micro.observe(
                unit_descriptors=micro_result.unit_descriptors,
                patch_reducible_errors=telemetry.patch_reducible_errors,
                active_patch_indices=telemetry.active_patch_indices,
                step_progress=telemetry.step_progress,
            )
            metrics.update(micro_metrics)

        if self.cfg.profile_wall_clock:
            self.profiler.stop("observe")
        return metrics

    def make_batch_sampler(self, batch_size: int, num_steps: int) -> "RecursiveBatchSampler":
        """Create a drop-in PyTorch ``BatchSampler`` driven by this engine.

        Args:
            batch_size: Mini-batch size yielded per step.
            num_steps: Total number of steps yielded per iterator pass.

        Returns:
            ``RecursiveBatchSampler`` ready to pass as ``DataLoader(..., batch_sampler=sampler)``.
        """
        from adaptive_selector.torch_api.sampler import RecursiveBatchSampler

        return RecursiveBatchSampler(self, batch_size=batch_size, num_steps=num_steps)

    def export_audit_report(self) -> Dict[str, object]:
        """Generate an automated cluster-level Data Waste & Training Telemetry Audit Report.

        Turns live teacher-free Tier-1/Tier-2 training telemetry into structured diagnostics:
          - Flags collapsed near-duplicate clusters (low Roy-Vetterli effective rank ``< 0.25``)
          - Flags suspected unlearnable/corrupted clusters (persistently high loss, negative velocity)
          - Highlights high-signal learning-frontier clusters driving validation gains
          - Reports measured selector wall-clock profile breakdown

        Returns:
            JSON-serializable dictionary of dataset waste percentages, flagged cluster IDs,
            split counts, and wall-clock profile timings.
        """
        m = self.macro
        k = m.index.num_clusters
        sizes = m.index.cluster_sizes()
        total_samples = int(sizes.sum())
        ranks = m.rank_score
        vels = m.last_velocity
        losses = np.where(np.isnan(m.loss_fast), 0.0, m.loss_fast)
        med_loss = float(np.median(losses[m.visit_counts > 0])) if np.any(m.visit_counts > 0) else 0.0

        # Classify clusters diagnostically using strictly oracle-free telemetry
        dup_mask = ranks < 0.25
        noise_mask = (~dup_mask) & (m.visit_counts > 0) & (losses > med_loss * 1.35) & (vels < -0.25)
        frontier_mask = (~dup_mask) & (~noise_mask) & (vels > 0.25)

        dup_samples = int(sizes[dup_mask].sum())
        noise_samples = int(sizes[noise_mask].sum())
        frontier_samples = int(sizes[frontier_mask].sum())

        top_frontier = np.argsort(-m.probs)[: min(5, k)].tolist()
        top_noise = np.flatnonzero(noise_mask).tolist()[:5]
        top_dup = np.flatnonzero(dup_mask).tolist()[:5]

        return {
            "total_samples_indexed": total_samples,
            "active_clusters": int(k),
            "recursive_splits_performed": int(m.num_splits_performed),
            "steps_observed": int(m.step),
            "detected_near_duplicate_samples": dup_samples,
            "detected_near_duplicate_pct": round(100.0 * dup_samples / max(total_samples, 1), 2),
            "flagged_unlearnable_noise_samples": noise_samples,
            "flagged_unlearnable_noise_pct": round(100.0 * noise_samples / max(total_samples, 1), 2),
            "high_signal_frontier_samples": frontier_samples,
            "high_signal_frontier_pct": round(100.0 * frontier_samples / max(total_samples, 1), 2),
            "top_frontier_cluster_ids": top_frontier,
            "flagged_noise_cluster_ids": top_noise,
            "flagged_duplicate_cluster_ids": top_dup,
            "wall_clock_profile": {k_: round(v_, 4) for k_, v_ in self.profiler.summary().items()},
        }
