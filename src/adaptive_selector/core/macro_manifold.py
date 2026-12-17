"""Tier 1: Macro Co-Evolving Manifold Selector (Amortized Geometry + Mirror Descent Policy)."""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptive_selector.config import MacroSelectorConfig
from adaptive_selector.core.index import EmbeddingIndex
from adaptive_selector.core.telemetry import StepTelemetry, compute_effective_rank


class AmortizedGeometryProjector(nn.Module):
    """Tiny 2-layer MLP aligning static base descriptors z^(0) -> evolving backbone space h_{theta_t}."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1, eps=1e-6)


class MacroManifoldSelector:
    """Co-evolving Tier 1 selector choosing which samples/scenes to load before disk I/O.

    Couples two recursive updates:
      1. Utility recursion: Mirror Descent over clusters driven by teacher-free reducible
         learning velocity + Roy-Vetterli effective-rank diversity + UCB - repetition decay.
      2. Geometry recursion: Amortized MLP alignment from base descriptors to backbone
         embeddings, triggering measure-preserving recursive cluster splits.
    """

    def __init__(
        self,
        index: EmbeddingIndex,
        config: MacroSelectorConfig,
        device: torch.device,
        seed: int = 42,
    ) -> None:
        self.index = index
        self.cfg = config
        self.device = device
        self.rng = np.random.default_rng(seed)

        k = index.num_clusters
        self.step: int = 0
        self.num_splits_performed: int = 0

        # Policy state (kept in fast CPU float32 numpy to avoid MPS/CUDA sync overhead)
        self.probs: np.ndarray = np.full(k, 1.0 / k, dtype=np.float64)
        self.log_weights: np.ndarray = np.zeros(k, dtype=np.float64)

        # Dual-timescale loss EMAs & sparse EMA-model contrast per cluster
        self.loss_slow: np.ndarray = np.full(k, np.nan, dtype=np.float64)
        self.loss_fast: np.ndarray = np.full(k, np.nan, dtype=np.float64)
        self.ema_contrast: np.ndarray = np.zeros(k, dtype=np.float64)
        self.has_ema_signal: np.ndarray = np.zeros(k, dtype=bool)

        # Effective-rank diversity & visit counters
        self.rank_score: np.ndarray = self._compute_all_cluster_ranks()
        self.visit_counts: np.ndarray = np.zeros(k, dtype=np.float64)
        self.last_velocity: np.ndarray = np.zeros(k, dtype=np.float64)

        # Lazily initialized once backbone embedding dimension is observed
        self.projector: Optional[AmortizedGeometryProjector] = None
        self.projector_opt: Optional[torch.optim.Optimizer] = None

        # Cached base descriptors on CPU as float32 tensor for fast batch lookup
        self._base_desc_tensor = torch.from_numpy(index.base_descriptors)

    def _compute_cluster_rank(self, cluster_id: int, max_points: int = 64) -> float:
        """Compute exact Roy-Vetterli effective rank on a fast subsample of cluster members."""
        members = self.index._cluster_members[cluster_id]
        if len(members) <= 1:
            return 0.0
        if len(members) > max_points:
            picks = self.rng.choice(members, size=max_points, replace=False)
        else:
            picks = members
        vecs = self.index.projected_embeddings[picks]
        return compute_effective_rank(vecs)

    def _compute_all_cluster_ranks(self) -> np.ndarray:
        return np.array(
            [self._compute_cluster_rank(c) for c in range(self.index.num_clusters)],
            dtype=np.float64,
        )

    def _ensure_projector(self, target_dim: int) -> None:
        if self.projector is None and self.cfg.enable_geometry_recursion:
            self.projector = AmortizedGeometryProjector(
                in_dim=self.index.base_dim,
                out_dim=target_dim,
                hidden_dim=self.cfg.projector_hidden_dim,
            ).to(self.device)
            self.projector_opt = torch.optim.AdamW(
                self.projector.parameters(),
                lr=self.cfg.projector_lr,
                weight_decay=1e-4,
            )

    def sample_batch_indices(self, batch_size: int) -> np.ndarray:
        """Sample a batch of dataset indices BEFORE image loading/decoding."""
        k = self.index.num_clusters
        sizes = self.index.cluster_sizes()
        valid_mask = sizes > 0

        if self.step < self.cfg.warmup_steps:
            # Uniform over samples during initial warmup
            p = sizes.astype(np.float64)
            p /= p.sum()
        else:
            p = self.probs.copy()
            p[~valid_mask] = 0.0
            total = p.sum()
            if total <= 1e-12 or not np.isfinite(total):
                p = sizes.astype(np.float64)
                p /= p.sum()
            else:
                p /= total

        # Draw cluster counts via multinomial
        counts = self.rng.multinomial(batch_size, p)
        batch_parts: List[np.ndarray] = []
        for c_id, cnt in enumerate(counts):
            if cnt > 0:
                batch_parts.append(self.index.draw_from_cluster(c_id, int(cnt)))

        batch_ids = np.concatenate(batch_parts)
        self.rng.shuffle(batch_ids)
        return batch_ids

    def observe(self, batch_ids: np.ndarray, telemetry: StepTelemetry) -> Dict[str, float]:
        """Consume pre-update losses and backbone embeddings to recursively update Tier 1."""
        self.step += 1
        batch_ids_np = np.asarray(batch_ids, dtype=np.int64)
        cluster_ids = self.index.assignments[batch_ids_np]
        k = self.index.num_clusters

        losses_np = telemetry.sample_losses.detach().float().cpu().numpy()
        ema_losses_np = (
            telemetry.ema_sample_losses.detach().float().cpu().numpy()
            if telemetry.ema_sample_losses is not None
            else None
        )

        # Only transfer full [B, D] embeddings to CPU on amortized rank-refresh steps
        do_rank_refresh = (self.step % self.cfg.rank_update_every == 0)
        emb_np = (
            telemetry.embeddings.detach().float().cpu().numpy()
            if (do_rank_refresh and telemetry.embeddings is not None)
            else None
        )

        # 1. Vectorized per-cluster statistics update via np.bincount (eliminates Python mask loop)
        counts = np.bincount(cluster_ids, minlength=k)
        touched_ids = np.flatnonzero(counts > 0)
        if touched_ids.size > 0:
            t_counts = counts[touched_ids].astype(np.float64)
            self.visit_counts[touched_ids] += t_counts

            loss_sums = np.bincount(cluster_ids, weights=losses_np, minlength=k)[touched_ids]
            mean_losses = loss_sums / t_counts

            # Dual-timescale loss EMAs (preserve exact NaN first-visit initialization)
            first_visit = np.isnan(self.loss_slow[touched_ids])
            if np.any(first_visit):
                fv_ids = touched_ids[first_visit]
                fv_means = mean_losses[first_visit]
                self.loss_slow[fv_ids] = fv_means
                self.loss_fast[fv_ids] = fv_means
            if np.any(~first_visit):
                nv_ids = touched_ids[~first_visit]
                nv_means = mean_losses[~first_visit]
                self.loss_slow[nv_ids] = self.cfg.beta_slow * self.loss_slow[nv_ids] + (1.0 - self.cfg.beta_slow) * nv_means
                self.loss_fast[nv_ids] = self.cfg.beta_fast * self.loss_fast[nv_ids] + (1.0 - self.cfg.beta_fast) * nv_means

            # Sparse EMA-model reducible contrast: L(theta_EMA) - L(theta_t)
            if ema_losses_np is not None:
                diff_sums = np.bincount(
                    cluster_ids, weights=(ema_losses_np - losses_np), minlength=k
                )[touched_ids]
                mean_contrasts = diff_sums / t_counts
                first_ema = ~self.has_ema_signal[touched_ids]
                if np.any(first_ema):
                    fe_ids = touched_ids[first_ema]
                    self.ema_contrast[fe_ids] = mean_contrasts[first_ema]
                    self.has_ema_signal[fe_ids] = True
                if np.any(~first_ema):
                    ne_ids = touched_ids[~first_ema]
                    self.ema_contrast[ne_ids] = (
                        0.80 * self.ema_contrast[ne_ids] + 0.20 * mean_contrasts[~first_ema]
                    )

            # Amortized effective-rank refresh (avoids running CPU SVD every GPU step)
            if do_rank_refresh and emb_np is not None:
                eligible = touched_ids[counts[touched_ids] >= 4]
                for c in eligible:
                    mask = cluster_ids == c
                    erank = compute_effective_rank(emb_np[mask])
                    raw_erank = compute_effective_rank(self.index.base_descriptors[batch_ids_np[mask]])
                    combined_rank = 0.5 * (erank + raw_erank)
                    self.rank_score[c] = 0.85 * self.rank_score[c] + 0.15 * combined_rank

        # 2. Update Mirror Descent policy after warmup (optionally amortized via policy_update_every)
        policy_cadence = max(1, int(self.cfg.policy_update_every))
        if (
            self.step >= self.cfg.warmup_steps
            and ((self.step - self.cfg.warmup_steps) % policy_cadence == 0)
        ):
            self._update_policy()

        # 3. Amortized geometry projector update (only on loaded mini-batch)
        align_loss_val = 0.0
        if (
            self.cfg.enable_geometry_recursion
            and telemetry.embeddings is not None
            and (self.step % self.cfg.projector_update_every == 0)
        ):
            align_loss_val = self._update_projector(batch_ids_np, telemetry.embeddings)

        # 4. Periodic recursive cluster refinement in upgraded geometry
        if (
            self.cfg.enable_geometry_recursion
            and self.projector is not None
            and self.step >= self.cfg.warmup_steps
            and (self.step % self.cfg.refine_clusters_every == 0)
            and self.index.num_clusters < self.cfg.max_clusters
        ):
            self._refine_manifold_clusters()

        return {
            "macro_num_clusters": float(self.index.num_clusters),
            "macro_policy_entropy": float(-np.sum(self.probs * np.log(np.maximum(self.probs, 1e-12)))),
            "macro_align_loss": align_loss_val,
            "macro_splits": float(self.num_splits_performed),
        }

    def _compute_reducible_velocity(self) -> np.ndarray:
        """Compute robust z-scored reducible learning velocity per cluster."""
        k = self.index.num_clusters
        vel_dual = np.where(np.isnan(self.loss_slow), 0.0, self.loss_slow - self.loss_fast)

        if self.cfg.velocity_mode == "dual_ema":
            raw_vel = vel_dual
        elif self.cfg.velocity_mode == "ema_model":
            raw_vel = np.where(self.has_ema_signal, self.ema_contrast, 0.0)
        else:  # "hybrid"
            # Blend dual-timescale and EMA contrast where EMA signal is available
            raw_vel = np.where(
                self.has_ema_signal,
                0.5 * vel_dual + 0.5 * self.ema_contrast,
                vel_dual,
            )

        # Standardize across observed clusters with a noise floor so clean, balanced datasets
        # (where all clusters learn at similar speed) do NOT amplify tiny batch noise into +-3 sigma.
        observed = self.visit_counts > 0
        if int(observed.sum()) < 2:
            return np.zeros(k, dtype=np.float64)

        obs_vals = raw_vel[observed]
        center = float(np.mean(obs_vals))
        # Noise-floored dispersion scale around mean:
        # - On clean balanced data (all clusters near `center`), scale >= 0.35*|center| keeps |z| tiny (zero bias).
        # - On noisy/saturated clusters (raw_vel ~ 0 while active clusters have raw_vel >> 0),
        #   dead clusters fall cleanly negative below `center` and get strongly suppressed.
        scale = max(float(np.std(obs_vals)), 0.35 * abs(center), 0.08)
        z = np.clip((raw_vel - center) / scale, -3.0, 3.0)
        z[~observed] = 0.0
        self.last_velocity = z
        return z

    def _update_policy(self) -> None:
        """Discounted Mirror Descent with Exact Unique-Size Prior & Asymmetric Anti-Collapse Bounds."""
        k = self.index.num_clusters
        # Exact deduplicated sample count sum_{i in c} (1 / k_dup(i)) from EmbeddingIndex:
        # On clean datasets eff_unique_sizes == sizes (zero class-prior distortion);
        # on duplicated datasets it equals the exact true unique count per cluster.
        eff_unique_sizes = np.maximum(self.index.effective_unique_sizes(), 1.0)

        vel_z = self._compute_reducible_velocity()

        # Relative-quartile collapsed-rank detector (immune to dataset-specific rank baselines!):
        # Only penalizes genuinely collapsed noise/duplicate clusters sitting well below the
        # upper-quartile healthy cluster rank (rank < 0.55 * r_ref).
        r_ref = max(float(np.percentile(self.rank_score, 75)), 0.30)
        rank_thresh = 0.55 * r_ref
        rank_penalty = np.minimum(0.0, (self.rank_score - rank_thresh) / max(0.25 * r_ref, 0.05))
        rank_penalty = np.clip(rank_penalty, -3.0, 0.0)

        # UCB bonus for under-sampled clusters (promotes tail & frontier discovery)
        ucb = np.sqrt(np.log(self.step + 2.0) / (self.visit_counts + 1.0))
        ucb = np.clip(ucb, 0.0, 2.0)

        # Effective unique epochs per cluster
        eff_epochs = self.visit_counts / eff_unique_sizes
        rel_decay = np.clip(eff_epochs - float(np.median(eff_epochs)), 0.0, 3.0)

        # Baseline prior proportional to exact unique cluster sizes (unbiased equilibrium on clean data!)
        log_prior = np.log(eff_unique_sizes)
        log_prior -= float(np.mean(log_prior))

        utility = vel_z + self.cfg.gamma_rank * rank_penalty + self.cfg.beta_ucb * ucb
        delta = self.cfg.eta_policy * utility - self.cfg.lambda_decay * rel_decay

        # Asymmetric clamping: strongly suppress dead/noise clusters (down to -max_log_weight_clip)
        # while capping upside boost (+max_positive_boost) so no single cluster starves clean classes!
        self.log_weights = np.clip(
            self.cfg.rho_memory * self.log_weights + delta,
            -self.cfg.max_log_weight_clip,
            self.cfg.max_positive_boost,
        )

        total_logits = log_prior + self.log_weights
        shifted = total_logits - float(np.max(total_logits))
        exps = np.exp(shifted)
        pi_tilde = exps / float(np.sum(exps))
        eps = self.cfg.epsilon_explore
        self.probs = (1.0 - eps) * pi_tilde + eps / float(k)

    def _update_projector(self, batch_ids: np.ndarray, backbone_embeddings: torch.Tensor) -> float:
        target = F.normalize(backbone_embeddings.detach().float().to(self.device), dim=-1, eps=1e-6)
        self._ensure_projector(target.shape[1])
        assert self.projector is not None and self.projector_opt is not None

        z0 = self._base_desc_tensor[batch_ids].to(self.device, non_blocking=True)
        pred = self.projector(z0)
        loss = (1.0 - (pred * target).sum(dim=-1)).mean()

        self.projector_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.projector_opt.step()
        return float(loss.item())

    @torch.no_grad()
    def _refine_manifold_clusters(self) -> None:
        """Project all base descriptors with upgraded psi_t and recursively split frontier clusters."""
        assert self.projector is not None
        self.projector.eval()
        m = self.index.num_samples
        out_chunks: List[np.ndarray] = []
        chunk_size = 8192
        for start in range(0, m, chunk_size):
            end = min(start + chunk_size, m)
            z0 = self._base_desc_tensor[start:end].to(self.device)
            proj = self.projector(z0).cpu().numpy()
            out_chunks.append(proj)
        self.projector.train()

        self.index.update_projected_embeddings(np.concatenate(out_chunks, axis=0))

        # Score clusters for splitting: high geometric dispersion * positive utility / size
        k = self.index.num_clusters
        sizes = self.index.cluster_sizes()
        split_scores = np.full(k, -np.inf, dtype=np.float64)
        for c in range(k):
            if sizes[c] >= 2 * self.cfg.min_cluster_size:
                disp = self.index.cluster_dispersion(c)
                split_scores[c] = disp * (1.0 + max(0.0, float(self.last_velocity[c])))

        n_to_split = max(1, int(round(k * self.cfg.split_fraction)))
        n_to_split = min(n_to_split, self.cfg.max_clusters - k)
        candidates = np.argsort(-split_scores)[:n_to_split]

        for c in candidates:
            if not np.isfinite(split_scores[c]):
                continue
            parent_size = int(sizes[c])
            res = self.index.split_cluster(int(c), min_cluster_size=self.cfg.min_cluster_size)
            if res is None:
                continue
            parent_id, child_id = res
            new_sizes = self.index.cluster_sizes()
            frac_p = float(new_sizes[parent_id]) / max(parent_size, 1)
            frac_c = float(new_sizes[child_id]) / max(parent_size, 1)

            # Measure-preserving inheritance of state into parent & child
            parent_prob = self.probs[parent_id]
            parent_visits = self.visit_counts[parent_id]

            self.probs[parent_id] = parent_prob * frac_p
            self.probs = np.append(self.probs, parent_prob * frac_c)

            self.log_weights = np.append(self.log_weights, self.log_weights[parent_id])
            self.loss_slow = np.append(self.loss_slow, self.loss_slow[parent_id])
            self.loss_fast = np.append(self.loss_fast, self.loss_fast[parent_id])
            self.ema_contrast = np.append(self.ema_contrast, self.ema_contrast[parent_id])
            self.has_ema_signal = np.append(self.has_ema_signal, self.has_ema_signal[parent_id])
            self.rank_score[parent_id] = self._compute_cluster_rank(parent_id)
            self.rank_score = np.append(self.rank_score, self._compute_cluster_rank(child_id))

            self.visit_counts[parent_id] = parent_visits * frac_p
            self.visit_counts = np.append(self.visit_counts, parent_visits * frac_c)
            self.last_velocity = np.append(self.last_velocity, self.last_velocity[parent_id])
            self.num_splits_performed += 1

        # Renormalize probabilities cleanly
        self.probs = self.probs / float(np.sum(self.probs))
