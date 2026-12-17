"""Strongly-typed configuration dataclasses for TwinSieve (Two-Tier Data Selection)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class MacroSelectorConfig:
    """Configuration for Tier 1: Macro Co-Evolving Manifold Selector."""

    # Initial & maximum cluster hierarchy bounds
    initial_clusters: int = 32
    max_clusters: int = 128
    min_cluster_size: int = 16

    # Reducible learning velocity estimator
    velocity_mode: Literal["dual_ema", "ema_model", "hybrid"] = "hybrid"
    beta_slow: float = 0.96
    beta_fast: float = 0.75

    # Utility & Discounted (Non-Stationary) Mirror Descent policy hyperparameters
    eta_policy: float = 0.35          # Mirror Descent step size
    rho_memory: float = 0.85          # Non-stationary log-weight discount factor (<1 prevents stale lock-in)
    gamma_rank: float = 1.20          # Weight on collapsed-rank penalty (relative quartile anchored)
    beta_ucb: float = 0.15            # UCB optimism weight for under-sampled clusters
    lambda_decay: float = 0.25        # Repetition/saturation decay penalty (effective unique epochs)
    epsilon_explore: float = 0.06     # Uniform exploration floor (anti-collapse)
    max_log_weight_clip: float = 4.5  # Max downward suppression clip for verified noise/dead clusters
    max_positive_boost: float = 0.75  # Conservative upside cap prevents starving healthy clean classes

    # Amortized geometry recursion (theta_t -> psi_t -> C_t)
    enable_geometry_recursion: bool = True
    projector_hidden_dim: int = 128
    projector_lr: float = 1e-3
    projector_update_every: int = 8   # Amortized MLP projector cadence (<0.3% FLOPs)
    rank_update_every: int = 16       # Amortized effective-rank update cadence (avoids CPU SVD stall)
    policy_update_every: int = 1      # Mirror-Descent policy update cadence (1 = every step; >1 amortizes overhead)
    refine_clusters_every: int = 600  # Steps between recursive split passes (3-5x per run, not 35x)
    split_fraction: float = 0.15      # Top fraction of high-variance/velocity clusters to split
    warmup_steps: int = 20            # Uniform warmup before policy diverges from uniform


@dataclass
class MicroSelectorConfig:
    """Configuration for Tier 2: Micro Co-Evolving Scaffolded Patch/Token Selector."""

    enabled: bool = True
    keep_ratio: float = 0.50          # Fraction of total patches/tokens kept active
    scaffold_ratio: float = 0.25      # Fraction of *kept* budget reserved for uniform global scaffold
    scorer_hidden_dim: int = 64
    scorer_lr: float = 1e-3
    temperature: float = 1.0          # Sampling temperature for Gumbel-Top-K adaptive selection
    update_every: int = 2             # Online update cadence for micro scorer
    warmup_steps: int = 10            # Uniform patch selection during early warmup
    selection_mode: Literal["learned", "static_sobel", "random"] = "learned"
    scaffold_mode: Literal["1d_linear", "2d_grid", "random", "none"] = "1d_linear"


@dataclass
class EngineConfig:
    """Top-level configuration for RecursiveSelectionEngine."""

    macro: MacroSelectorConfig = field(default_factory=MacroSelectorConfig)
    micro: MicroSelectorConfig = field(default_factory=MicroSelectorConfig)
    seed: int = 42
    device: str = "auto"              # "auto", "mps", "cuda", or "cpu"
    profile_wall_clock: bool = True
