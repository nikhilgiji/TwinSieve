"""Memory-efficient EmbeddingIndex and dynamic spherical cluster tree for Tier 1."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def spherical_kmeans(
    embeddings: np.ndarray,
    k: int,
    n_iter: int = 15,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast vectorized mini-batch/full spherical k-means on L2-normalized float32 embeddings.

    Args:
        embeddings: [M, D] float32 array.
        k: Number of clusters.
        n_iter: Lloyd iterations.
        rng: NumPy random generator.

    Returns:
        assignments: [M] int32 cluster IDs in [0, k_actual).
        centroids: [k_actual, D] float32 unit centroids.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    x = _l2_normalize(embeddings.astype(np.float32, copy=False))
    m, d = x.shape
    k = max(1, min(k, m))

    # k-means++ style seeded init on a fast subsample when M is large
    sub_idx = rng.choice(m, size=min(m, max(4096, 32 * k)), replace=False)
    x_sub = x[sub_idx]

    centroids = np.empty((k, d), dtype=np.float32)
    first = int(rng.integers(0, len(x_sub)))
    centroids[0] = x_sub[first]
    max_sim = x_sub @ centroids[0]
    for c_idx in range(1, k):
        # Distance on unit sphere is 1 - cos_sim; sample proportionally to squared distance
        dist_sq = np.maximum(1.0 - max_sim, 0.0) ** 2
        total = float(dist_sq.sum())
        if total <= 1e-12:
            pick = int(rng.integers(0, len(x_sub)))
        else:
            probs = dist_sq / total
            pick = int(rng.choice(len(x_sub), p=probs))
        centroids[c_idx] = x_sub[pick]
        sim_new = x_sub @ centroids[c_idx]
        max_sim = np.maximum(max_sim, sim_new)

    assignments = np.zeros(m, dtype=np.int32)
    chunk = 16384
    for _ in range(n_iter):
        # Assign in chunks to bound peak RAM
        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            sims = x[start:end] @ centroids.T
            assignments[start:end] = np.argmax(sims, axis=1).astype(np.int32)

        # Recompute centroids
        new_centroids = np.zeros_like(centroids)
        counts = np.bincount(assignments, minlength=k)
        for c_idx in range(k):
            if counts[c_idx] > 0:
                new_centroids[c_idx] = x[assignments == c_idx].sum(axis=0)
            else:
                # Re-seed empty cluster from a random point
                new_centroids[c_idx] = x[int(rng.integers(0, m))]
        centroids = _l2_normalize(new_centroids)

    # Compact away any empty clusters (rare)
    unique_ids = np.unique(assignments)
    if len(unique_ids) < k:
        remap = np.full(k, -1, dtype=np.int32)
        remap[unique_ids] = np.arange(len(unique_ids), dtype=np.int32)
        assignments = remap[assignments]
        centroids = centroids[unique_ids]

    return assignments, centroids


class EmbeddingIndex:
    """Stores globally standardized base descriptors z_i^(0) and evolving projected manifold z_i^(t).

    Global feature standardization before L2-normalization ensures natural-image descriptors
    (e.g., non-negative edge/std histograms) span the full unit hypersphere rather than
    collapsing into the positive orthant. Maintains O(1)-amortized de-duplicated sampling
    queues and exact effective unique cluster sizes sum_i (1 / k_dup(i)).
    """

    def __init__(
        self,
        base_descriptors: np.ndarray,
        initial_clusters: int = 32,
        dup_cos_thresh: float = 0.985,
        seed: int = 42,
    ) -> None:
        if base_descriptors.ndim != 2:
            raise ValueError(f"Expected 2D base_descriptors [M, D], got {base_descriptors.shape}")
        self.rng = np.random.default_rng(seed)
        self.dup_cos_thresh = dup_cos_thresh

        # Globally center & scale each feature dimension before projecting onto the unit sphere
        raw = base_descriptors.astype(np.float32)
        feat_mean = raw.mean(axis=0, keepdims=True)
        feat_std = raw.std(axis=0, keepdims=True)
        std_mask = feat_std > 1e-6
        centered = np.where(std_mask, (raw - feat_mean) / np.where(std_mask, feat_std, 1.0), 0.0)

        self.base_descriptors = _l2_normalize(centered)
        self.projected_embeddings = self.base_descriptors.copy()
        self.num_samples, self.base_dim = self.base_descriptors.shape

        assignments, centroids = spherical_kmeans(
            self.projected_embeddings,
            k=initial_clusters,
            n_iter=15,
            rng=self.rng,
        )
        self.assignments: np.ndarray = assignments
        self.centroids: np.ndarray = centroids
        self.num_clusters: int = len(centroids)

        self._cluster_members: List[np.ndarray] = []
        self._cluster_weights: List[np.ndarray] = []
        self._cluster_unique_counts: List[float] = []
        self._cluster_queues: List[np.ndarray] = []
        self._cluster_cursors: List[int] = []
        self._rebuild_member_queues()

    def _compute_intra_cluster_weights(
        self,
        members: np.ndarray,
        dup_cos_thresh: float | None = None,
    ) -> Tuple[np.ndarray, float]:
        """Compute inverse near-duplicate density weights 1 / k_dup(i) and exact unique count.

        Unique samples (including rare tail examples) receive weight 1.0, while a group of K
        near-identical duplicates each receive weight ~1/K so the entire group counts as 1
        unique example without distorting clean unique images or amplifying noise outliers.
        """
        thresh = self.dup_cos_thresh if dup_cos_thresh is None else dup_cos_thresh
        n = len(members)
        if n <= 1:
            return np.ones(n, dtype=np.float64), float(n)
        vecs = self.projected_embeddings[members]
        if n <= 1500:
            sims = vecs @ vecs.T
            dup_counts = (sims >= thresh).sum(axis=1).astype(np.float64)
        else:
            ref_idx = self.rng.choice(n, size=1024, replace=False)
            sims = vecs @ vecs[ref_idx].T
            raw_matches = (sims >= thresh).sum(axis=1).astype(np.float64)
            dup_counts = np.maximum(1.0, raw_matches * (n / 1024.0))
        inv_dup = 1.0 / np.maximum(dup_counts, 1.0)
        eff_unique = float(np.maximum(inv_dup.sum(), 1.0))
        probs = inv_dup / float(inv_dup.sum())
        return probs, eff_unique

    def _build_queue(self, members: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """Pre-sample a fast O(1)-pop weighted permutation queue of size len(members)."""
        n = len(members)
        if n <= 1:
            return members.copy()
        # Fast weighted order without replacement via Gumbel-max trick: O(N log N) once per epoch!
        u = np.clip(self.rng.random(n), 1e-12, 1.0 - 1e-12)
        keys = np.log(np.maximum(probs, 1e-12)) - np.log(-np.log(u))
        order = np.argsort(-keys)
        return members[order]

    def _rebuild_member_queues(self) -> None:
        self._cluster_members = []
        self._cluster_weights = []
        self._cluster_unique_counts = []
        self._cluster_queues = []
        self._cluster_cursors = []
        for c in range(self.num_clusters):
            members = np.flatnonzero(self.assignments == c).astype(np.int64)
            probs, eff_u = self._compute_intra_cluster_weights(members)
            self._cluster_members.append(members)
            self._cluster_weights.append(probs)
            self._cluster_unique_counts.append(eff_u)
            self._cluster_queues.append(self._build_queue(members, probs))
            self._cluster_cursors.append(0)

    def cluster_sizes(self) -> np.ndarray:
        """Return raw sample cardinalities ``|c|`` for every active cluster.

        Returns:
            1D NumPy ``int64`` array of shape ``[num_clusters]``.
        """
        return np.array([len(m) for m in self._cluster_members], dtype=np.int64)

    def effective_unique_sizes(self) -> np.ndarray:
        """Return deduplicated cluster mass ``sum_{i in c} 1 / k_dup(i)`` per cluster.

        Returns:
            1D NumPy ``float64`` array of shape ``[num_clusters]``.
        """
        return np.array(self._cluster_unique_counts, dtype=np.float64)

    def cluster_dispersion(self, cluster_id: int) -> float:
        """Mean cosine distance (1 - cos_sim) from centroid in current projected geometry."""
        members = self._cluster_members[cluster_id]
        if len(members) <= 1:
            return 0.0
        vecs = self.projected_embeddings[members]
        centroid = self.centroids[cluster_id]
        sims = vecs @ centroid
        return float(np.mean(1.0 - sims))

    def draw_from_cluster(self, cluster_id: int, count: int) -> np.ndarray:
        """O(count) draw from pre-built weighted deduplicated cluster queue."""
        queue = self._cluster_queues[cluster_id]
        n = len(queue)
        if n == 0 or count <= 0:
            return np.empty(0, dtype=np.int64)

        out = np.empty(count, dtype=np.int64)
        filled = 0
        cursor = self._cluster_cursors[cluster_id]
        # Cap queue refresh cycle at effective unique count so duplicates don't linger at tail
        cycle_len = max(1, min(n, int(round(self._cluster_unique_counts[cluster_id]))))
        while filled < count:
            avail = cycle_len - cursor
            if avail <= 0:
                queue = self._build_queue(self._cluster_members[cluster_id], self._cluster_weights[cluster_id])
                self._cluster_queues[cluster_id] = queue
                cursor = 0
                avail = cycle_len
            take = min(avail, count - filled)
            out[filled : filled + take] = queue[cursor : cursor + take]
            filled += take
            cursor += take
        self._cluster_cursors[cluster_id] = cursor
        return out

    def update_projected_embeddings(self, new_embeddings: np.ndarray) -> None:
        """Replace projected geometry z_i^(t) = f_{psi_t}(z_i^(0)) with global centering to avoid cone anisotropy."""
        if new_embeddings.shape[0] != self.num_samples:
            raise ValueError("Projected embeddings must match num_samples.")
        raw = new_embeddings.astype(np.float32)
        raw = raw - raw.mean(axis=0, keepdims=True)
        self.projected_embeddings = _l2_normalize(raw)
        d_new = self.projected_embeddings.shape[1]
        new_centroids = np.zeros((self.num_clusters, d_new), dtype=np.float32)
        for c in range(self.num_clusters):
            members = self._cluster_members[c]
            if len(members) > 0:
                new_centroids[c] = self.projected_embeddings[members].sum(axis=0)
                probs, eff_u = self._compute_intra_cluster_weights(members)
                self._cluster_weights[c] = probs
                self._cluster_unique_counts[c] = eff_u
                self._cluster_queues[c] = self._build_queue(members, probs)
                self._cluster_cursors[c] = 0
        self.centroids = _l2_normalize(new_centroids)

    def split_cluster(self, cluster_id: int, min_cluster_size: int = 16) -> Tuple[int, int] | None:
        """Split a cluster via spherical 2-means in the upgraded projected space.

        Returns:
            (cluster_id, new_cluster_id) if split succeeded, else None.
        """
        members = self._cluster_members[cluster_id]
        if len(members) < 2 * min_cluster_size:
            return None

        sub_vecs = self.projected_embeddings[members]
        sub_assign, sub_centroids = spherical_kmeans(sub_vecs, k=2, n_iter=10, rng=self.rng)
        if len(sub_centroids) < 2:
            return None

        m0 = members[sub_assign == 0]
        m1 = members[sub_assign == 1]
        if len(m0) < min_cluster_size or len(m1) < min_cluster_size:
            return None

        new_id = self.num_clusters
        self.assignments[m0] = cluster_id
        self.assignments[m1] = new_id
        self.centroids[cluster_id] = sub_centroids[0]
        self.centroids = np.vstack([self.centroids, sub_centroids[1:2]])
        self.num_clusters += 1

        p0, u0 = self._compute_intra_cluster_weights(m0)
        p1, u1 = self._compute_intra_cluster_weights(m1)
        self._cluster_members[cluster_id] = m0
        self._cluster_weights[cluster_id] = p0
        self._cluster_unique_counts[cluster_id] = u0
        self._cluster_queues[cluster_id] = self._build_queue(m0, p0)
        self._cluster_cursors[cluster_id] = 0

        self._cluster_members.append(m1)
        self._cluster_weights.append(p1)
        self._cluster_unique_counts.append(u1)
        self._cluster_queues.append(self._build_queue(m1, p1))
        self._cluster_cursors.append(0)
        return (cluster_id, new_id)
