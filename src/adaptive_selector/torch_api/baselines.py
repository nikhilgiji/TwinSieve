"""Clean, compute-fair baseline selectors for rigorous head-to-head comparison.

Implements:
  - UniformSelector: standard random shuffling without replacement
  - RawLossMiningSelector: naive high-loss prioritization (demonstrates noise-attraction failure)
  - InfoBatchSelector: ICLR 2024 unbiased probabilistic easy-sample pruning + gradient rescaling
  - StaticSemDeDupSelector: 0th-order static semantic deduplication before training
"""

from __future__ import annotations

from typing import Tuple
import numpy as np


class UniformSelector:
    """Standard uniform random batch sampler."""

    def __init__(self, num_samples: int, seed: int = 42) -> None:
        self.num_samples = num_samples
        self.rng = np.random.default_rng(seed)
        self._order = self.rng.permutation(num_samples)
        self._cursor = 0

    def sample_batch_indices(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        out = np.empty(batch_size, dtype=np.int64)
        filled = 0
        while filled < batch_size:
            avail = self.num_samples - self._cursor
            take = min(avail, batch_size - filled)
            out[filled : filled + take] = self._order[self._cursor : self._cursor + take]
            filled += take
            self._cursor += take
            if self._cursor >= self.num_samples:
                self._order = self.rng.permutation(self.num_samples)
                self._cursor = 0
        weights = np.ones(batch_size, dtype=np.float32)
        return out, weights

    def observe(self, batch_ids: np.ndarray, sample_losses: np.ndarray) -> None:
        del batch_ids, sample_losses


class FaithfulSemDeDupSelector:
    """Faithful SemDeDup (Abbas et al., 2023) baseline on globally standardized descriptors.

    Fixes two V1 baseline confounds identified in research/audit.md:
      1. Applies global feature standardization before L2-normalization (identical to TwinSieve's
         EmbeddingIndex), removing positive-orthant cone anisotropy.
      2. Performs true within-cluster pairwise cosine deduplication at threshold `dup_cos_thresh`
         (retaining one representative per near-duplicate clique, ordered by distance to centroid)
         instead of blindly discarding 35% of every cluster.
    """

    def __init__(
        self,
        descriptors: np.ndarray,
        dup_cos_thresh: float = 0.985,
        num_clusters: int = 32,
        seed: int = 42,
    ) -> None:
        from adaptive_selector.core.index import spherical_kmeans

        self.rng = np.random.default_rng(seed)
        self.dup_cos_thresh = dup_cos_thresh
        raw = descriptors.astype(np.float32)
        feat_mean = raw.mean(axis=0, keepdims=True)
        feat_std = raw.std(axis=0, keepdims=True)
        std_mask = feat_std > 1e-6
        centered = np.where(std_mask, (raw - feat_mean) / np.where(std_mask, feat_std, 1.0), 0.0)
        norms = np.linalg.norm(centered, axis=-1, keepdims=True)
        x = centered / np.maximum(norms, 1e-8)

        assignments, centroids = spherical_kmeans(x, k=num_clusters, n_iter=15, rng=self.rng)

        kept_parts: list[np.ndarray] = []
        for c in range(len(centroids)):
            members = np.flatnonzero(assignments == c)
            n = len(members)
            if n <= 1:
                if n == 1:
                    kept_parts.append(members)
                continue

            # Order from furthest-to-centroid to closest (matching Abbas et al. 2023 keeping diverse reps)
            vecs = x[members]
            centroid_sims = vecs @ centroids[c]
            order = np.argsort(centroid_sims)  # ascending cosine sim = furthest first
            ordered_members = members[order]
            ordered_vecs = vecs[order]

            # Exact pairwise upper-triangular duplicate mask (chunked for large clusters to bound RAM)
            keep_mask = np.ones(n, dtype=bool)
            block = 2048
            for i0 in range(0, n, block):
                i1 = min(i0 + block, n)
                # Compare block [i0:i1] against all strictly later items [i0:]
                sims = ordered_vecs[i0:i1] @ ordered_vecs[i0:].T
                # Zero out lower triangle + diagonal within the block
                for local_r in range(i1 - i0):
                    sims[local_r, : local_r + 1] = -2.0
                # Drop any later item j that is a near-duplicate of an active earlier item i
                active_rows = keep_mask[i0:i1]
                if active_rows.any():
                    dup_later = (sims[active_rows] >= dup_cos_thresh).any(axis=0)
                    keep_mask[i0:][dup_later] = False

            kept_parts.append(ordered_members[keep_mask])

        self.pool = np.concatenate(kept_parts).astype(np.int64)
        self.num_total = len(descriptors)
        self.num_retained = len(self.pool)
        self.retained_fraction = float(self.num_retained) / max(self.num_total, 1)
        self.rng.shuffle(self.pool)
        self._cursor = 0

    def sample_batch_indices(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        out = np.empty(batch_size, dtype=np.int64)
        filled = 0
        n = len(self.pool)
        while filled < batch_size:
            avail = n - self._cursor
            take = min(avail, batch_size - filled)
            out[filled : filled + take] = self.pool[self._cursor : self._cursor + take]
            filled += take
            self._cursor += take
            if self._cursor >= n:
                self.rng.shuffle(self.pool)
                self._cursor = 0
        return out, np.ones(batch_size, dtype=np.float32)

    def observe(self, batch_ids: np.ndarray, sample_losses: np.ndarray) -> None:
        del batch_ids, sample_losses


class RawLossMiningSelector:
    """Naive 1st-order high-loss sampler (expected to fail severely under web/label noise)."""

    def __init__(self, num_samples: int, temperature: float = 1.0, seed: int = 42) -> None:
        self.num_samples = num_samples
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.scores = np.ones(num_samples, dtype=np.float64)
        self.seen = np.zeros(num_samples, dtype=bool)

    def sample_batch_indices(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        if not self.seen.any():
            ids = self.rng.choice(self.num_samples, size=batch_size, replace=False)
            return ids.astype(np.int64), np.ones(batch_size, dtype=np.float32)

        # Unseen items get median-high score so everything is visited at least once
        s = self.scores.copy()
        mean_seen = float(np.mean(s[self.seen]))
        s[~self.seen] = mean_seen
        s = np.clip((s - np.mean(s)) / (np.std(s) + 1e-6), -4.0, 4.0)
        exps = np.exp(s / max(self.temperature, 1e-3))
        probs = exps / float(np.sum(exps))
        ids = self.rng.choice(self.num_samples, size=batch_size, replace=False, p=probs)
        return ids.astype(np.int64), np.ones(batch_size, dtype=np.float32)

    def observe(self, batch_ids: np.ndarray, sample_losses: np.ndarray) -> None:
        self.scores[batch_ids] = 0.7 * self.scores[batch_ids] + 0.3 * sample_losses
        self.seen[batch_ids] = True


class InfoBatchSelector:
    """InfoBatch (Qin et al., ICLR 2024): unbiased dynamic pruning with gradient rescaling.

    Probabilistically drops below-mean-loss samples with probability `prune_ratio` and
    rescales surviving easy samples' loss weights by `1 / (1 - prune_ratio)` to keep the
    expected gradient unbiased.
    """

    def __init__(
        self,
        num_samples: int,
        prune_ratio: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.prune_ratio = prune_ratio
        self.rng = np.random.default_rng(seed)
        self.scores = np.ones(num_samples, dtype=np.float64)
        self.weights = np.ones(num_samples, dtype=np.float32)
        self.seen = np.zeros(num_samples, dtype=bool)
        self._active_pool = self.rng.permutation(num_samples)
        self._cursor = 0
        self.refresh_count = 0

    def _refresh_pool(self) -> None:
        self.refresh_count += 1
        if not self.seen.any():
            self._active_pool = self.rng.permutation(self.num_samples)
            self.weights[:] = 1.0
            self._cursor = 0
            return

        mean_loss = float(np.mean(self.scores[self.seen]))
        easy_mask = self.seen & (self.scores < mean_loss)
        hard_idx = np.flatnonzero(~easy_mask)
        easy_idx = np.flatnonzero(easy_mask)

        keep_prob = 1.0 - self.prune_ratio
        if len(easy_idx) > 0:
            keep_draw = self.rng.random(len(easy_idx)) < keep_prob
            kept_easy = easy_idx[keep_draw]
        else:
            kept_easy = np.empty(0, dtype=np.int64)

        self.weights[:] = 1.0
        if len(kept_easy) > 0:
            self.weights[kept_easy] = float(1.0 / max(keep_prob, 1e-3))

        pool = np.concatenate([hard_idx, kept_easy])
        if len(pool) == 0:
            pool = np.arange(self.num_samples, dtype=np.int64)
        self.rng.shuffle(pool)
        self._active_pool = pool
        self._cursor = 0

    def sample_batch_indices(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        out = np.empty(batch_size, dtype=np.int64)
        filled = 0
        while filled < batch_size:
            avail = len(self._active_pool) - self._cursor
            if avail <= 0:
                self._refresh_pool()
                avail = len(self._active_pool)
            take = min(avail, batch_size - filled)
            out[filled : filled + take] = self._active_pool[self._cursor : self._cursor + take]
            filled += take
            self._cursor += take
        return out, self.weights[out].copy()

    def observe(self, batch_ids: np.ndarray, sample_losses: np.ndarray) -> None:
        self.scores[batch_ids] = sample_losses
        self.seen[batch_ids] = True


class StaticSemDeDupSelector:
    """0th-order static semantic deduplication baseline (drops near-duplicates before training)."""

    def __init__(
        self,
        descriptors: np.ndarray,
        keep_fraction: float = 0.6,
        num_clusters: int = 32,
        seed: int = 42,
    ) -> None:
        from adaptive_selector.core.index import spherical_kmeans

        self.rng = np.random.default_rng(seed)
        norms = np.linalg.norm(descriptors, axis=-1, keepdims=True)
        x = descriptors.astype(np.float32) / np.maximum(norms, 1e-8)
        assignments, centroids = spherical_kmeans(x, k=num_clusters, n_iter=10, rng=self.rng)

        # Within each cluster, keep points furthest from each other / lowest cosine redundancy
        kept: list[np.ndarray] = []
        for c in range(len(centroids)):
            members = np.flatnonzero(assignments == c)
            if len(members) == 0:
                continue
            target_n = max(1, int(round(len(members) * keep_fraction)))
            if len(members) <= target_n:
                kept.append(members)
                continue
            # Score by cosine similarity to centroid; keep diverse spread (lowest similarity first)
            sims = x[members] @ centroids[c]
            order = np.argsort(sims)[:target_n]
            kept.append(members[order])

        self.pool = np.concatenate(kept).astype(np.int64)
        self.rng.shuffle(self.pool)
        self._cursor = 0

    def sample_batch_indices(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        out = np.empty(batch_size, dtype=np.int64)
        filled = 0
        n = len(self.pool)
        while filled < batch_size:
            avail = n - self._cursor
            take = min(avail, batch_size - filled)
            out[filled : filled + take] = self.pool[self._cursor : self._cursor + take]
            filled += take
            self._cursor += take
            if self._cursor >= n:
                self.rng.shuffle(self.pool)
                self._cursor = 0
        return out, np.ones(batch_size, dtype=np.float32)

    def observe(self, batch_ids: np.ndarray, sample_losses: np.ndarray) -> None:
        del batch_ids, sample_losses


class FaithfulSemDeDupSelector:
    """Faithful SemDeDup (Abbas et al., 2023) baseline on globally standardized descriptors.

    Fixes two V1 baseline confounds identified in research/audit.md:
      1. Applies global feature standardization before L2-normalization (identical to TwinSieve's
         EmbeddingIndex), removing positive-orthant cone anisotropy.
      2. Performs true within-cluster pairwise cosine deduplication at threshold `dup_cos_thresh`
         (retaining one representative per near-duplicate clique, ordered by distance to centroid)
         instead of blindly discarding 35% of every cluster.
    """

    def __init__(
        self,
        descriptors: np.ndarray,
        dup_cos_thresh: float = 0.985,
        num_clusters: int = 32,
        seed: int = 42,
    ) -> None:
        from adaptive_selector.core.index import spherical_kmeans

        self.rng = np.random.default_rng(seed)
        self.dup_cos_thresh = dup_cos_thresh
        raw = descriptors.astype(np.float32)
        feat_mean = raw.mean(axis=0, keepdims=True)
        feat_std = raw.std(axis=0, keepdims=True)
        std_mask = feat_std > 1e-6
        centered = np.where(std_mask, (raw - feat_mean) / np.where(std_mask, feat_std, 1.0), 0.0)
        norms = np.linalg.norm(centered, axis=-1, keepdims=True)
        x = centered / np.maximum(norms, 1e-8)

        assignments, centroids = spherical_kmeans(x, k=num_clusters, n_iter=15, rng=self.rng)

        kept_parts: list[np.ndarray] = []
        for c in range(len(centroids)):
            members = np.flatnonzero(assignments == c)
            n = len(members)
            if n <= 1:
                if n == 1:
                    kept_parts.append(members)
                continue

            # Order from furthest-to-centroid to closest (matching Abbas et al. 2023 keeping diverse reps)
            vecs = x[members]
            centroid_sims = vecs @ centroids[c]
            order = np.argsort(centroid_sims)  # ascending cosine sim = furthest first
            ordered_members = members[order]
            ordered_vecs = vecs[order]

            # Exact pairwise upper-triangular duplicate mask (chunked for large clusters to bound RAM)
            keep_mask = np.ones(n, dtype=bool)
            block = 2048
            for i0 in range(0, n, block):
                i1 = min(i0 + block, n)
                # Compare block [i0:i1] against all strictly later items [i0:]
                sims = ordered_vecs[i0:i1] @ ordered_vecs[i0:].T
                # Zero out lower triangle + diagonal within the block
                for local_r in range(i1 - i0):
                    sims[local_r, : local_r + 1] = -2.0
                # Drop any later item j that is a near-duplicate of an active earlier item i
                active_rows = keep_mask[i0:i1]
                if active_rows.any():
                    dup_later = (sims[active_rows] >= dup_cos_thresh).any(axis=0)
                    keep_mask[i0:][dup_later] = False

            kept_parts.append(ordered_members[keep_mask])

        self.pool = np.concatenate(kept_parts).astype(np.int64)
        self.num_total = len(descriptors)
        self.num_retained = len(self.pool)
        self.retained_fraction = float(self.num_retained) / max(self.num_total, 1)
        self.rng.shuffle(self.pool)
        self._cursor = 0

    def sample_batch_indices(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        out = np.empty(batch_size, dtype=np.int64)
        filled = 0
        n = len(self.pool)
        while filled < batch_size:
            avail = n - self._cursor
            take = min(avail, batch_size - filled)
            out[filled : filled + take] = self.pool[self._cursor : self._cursor + take]
            filled += take
            self._cursor += take
            if self._cursor >= n:
                self.rng.shuffle(self.pool)
                self._cursor = 0
        return out, np.ones(batch_size, dtype=np.float32)

    def observe(self, batch_ids: np.ndarray, sample_losses: np.ndarray) -> None:
        del batch_ids, sample_losses
