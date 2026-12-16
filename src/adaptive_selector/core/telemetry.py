"""Telemetry containers, effective-rank diversity estimator, and wall-clock profiler."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np
import torch


@dataclass
class StepTelemetry:
    """Lightweight per-step feedback returned from the model forward pass to TwinSieve.

    Attributes:
        sample_losses: Per-sample pre-update losses [B] from current model theta_t.
        ema_sample_losses: Optional per-sample losses [B] from lagging EMA model theta_EMA
            (only needed on sparse probe steps when velocity_mode is 'ema_model' or 'hybrid').
        embeddings: Optional stop-gradient backbone features [B, D] for amortized
            geometry recursion (psi_t) and local effective-rank estimation.
        patch_reducible_errors: Optional per-patch reducible errors [B, N_patches]
            (or [B, K_active] paired with active_patch_indices) for Tier 2 updates.
        active_patch_indices: Optional LongTensor [B, K_active] indicating which patches
            were scored if patch_reducible_errors is sparse.
        step_progress: Normalized training progress s_t in [0, 1].
    """

    sample_losses: torch.Tensor
    ema_sample_losses: Optional[torch.Tensor] = None
    embeddings: Optional[torch.Tensor] = None
    patch_reducible_errors: Optional[torch.Tensor] = None
    active_patch_indices: Optional[torch.Tensor] = None
    step_progress: float = 0.0


def compute_effective_rank(embeddings: np.ndarray, eps: float = 1e-8) -> float:
    """Compute normalized Roy-Vetterli effective rank in [0, 1] on L2-normalized features.

    Uses the uncentered cosine Gram matrix E_hat @ E_hat^T (NOT mean-centered), so a
    cluster of near-duplicates with tiny augmentation jitter (u + 1e-3 * noise) retains a
    single dominant eigenvalue (effective rank ~0.0), whereas a semantically diverse cluster
    spans many directions (high spectral entropy toward 1.0).
    """
    n, d = embeddings.shape
    if n <= 1:
        return 0.0
    x = embeddings.astype(np.float32, copy=False)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    x_norm = x / np.maximum(norms, eps)

    if n <= d:
        gram = x_norm @ x_norm.T
    else:
        gram = x_norm.T @ x_norm
    eigvals = np.linalg.eigvalsh(gram)
    eigvals = np.maximum(eigvals, 0.0)
    total = float(eigvals.sum())
    if total <= eps:
        return 0.0
    p = eigvals / total
    p = p[p > eps]
    entropy = -float(np.sum(p * np.log(p)))
    max_entropy = float(np.log(min(n, d)))
    if max_entropy <= eps:
        return 0.0
    return float(np.clip(entropy / max_entropy, 0.0, 1.0))


@dataclass
class WallClockProfiler:
    """Tracks strict wall-clock overhead of selection vs. backbone compute.

    Enforces our paper rule: every speedup claim must include total selector overhead.
    """

    totals_sec: Dict[str, float] = field(default_factory=dict)
    _starts: Dict[str, float] = field(default_factory=dict)

    def start(self, name: str) -> None:
        """Start a monotonic wall-clock timer for the named bucket.

        Args:
            name: Bucket name (e.g., ``"backbone"``, ``"macro_sample"``, ``"micro_select"``).
        """
        self._starts[name] = time.perf_counter()

    def stop(self, name: str) -> float:
        """Stop the timer for ``name`` and accumulate elapsed seconds.

        Args:
            name: Bucket name previously passed to ``start()``.

        Returns:
            Elapsed wall-clock duration in seconds for this interval.
        """
        elapsed = time.perf_counter() - self._starts.pop(name)
        self.totals_sec[name] = self.totals_sec.get(name, 0.0) + elapsed
        return elapsed

    def overhead_ratio(self, selector_keys: tuple[str, ...] = ("macro_sample", "micro_select", "observe")) -> float:
        """Compute the fraction of total profiled time spent in selector buckets.

        Args:
            selector_keys: Tuple of bucket names counted as selector overhead.

        Returns:
            Ratio in ``[0.0, 1.0]``.
        """
        sel = sum(self.totals_sec.get(k, 0.0) for k in selector_keys)
        total = sum(self.totals_sec.values())
        return sel / max(total, 1e-9)

    def summary(self) -> Dict[str, float]:
        """Return accumulated seconds per bucket plus ``selector_overhead_pct``.

        Returns:
            Dictionary mapping each bucket name to elapsed seconds and
            ``selector_overhead_pct`` to ``100.0 * overhead_ratio()``.
        """
        out = dict(self.totals_sec)
        out["selector_overhead_pct"] = 100.0 * self.overhead_ratio()
        return out
