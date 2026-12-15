"""Pydantic v2 request and response schemas for the TwinSieve REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "twinsieve-api"
    version: str = "0.1.0"
    torch_version: str
    device: str
    active_sessions: int
    auth_mode: Literal["dev", "api_key"]


class CreateSessionRequest(BaseModel):
    """Create a live Tier-1 Macro Manifold selection session.

    Either pass explicit `base_descriptors` (shape [M, D]) or select `preset="vision_stress"`
    to initialize a realistic noisy/duplicated/long-tail vision stream for immediate testing.
    """

    name: str = Field(default="vision-run", max_length=120)
    preset: Optional[Literal["vision_stress", "vision_clean"]] = Field(
        default=None,
        description="Optional built-in benchmark stream if base_descriptors are omitted.",
    )
    base_descriptors: Optional[List[List[float]]] = Field(
        default=None,
        description="Pre-indexed dataset descriptors of shape [M, D] (teacher-free image stats or embeddings).",
    )
    num_samples: int = Field(default=2400, ge=64, le=50000, description="Sample count for preset streams.")
    descriptor_dim: int = Field(default=32, ge=4, le=512, description="Feature dimension for preset streams.")
    noise_fraction: float = Field(default=0.18, ge=0.0, le=0.5, description="Corrupted slice for vision_stress preset.")
    dup_fraction: float = Field(default=0.22, ge=0.0, le=0.6, description="Near-duplicate slice for vision_stress preset.")
    num_clusters: int = Field(default=16, ge=2, le=256)
    epsilon_floor: float = Field(default=0.08, ge=0.01, le=0.5, description="Minimum exploration floor.")
    keep_ratio: float = Field(default=0.55, ge=0.2, le=1.0, description="Tier-2 active patch keep ratio kappa.")
    scaffold_ratio: float = Field(default=0.25, ge=0.05, le=0.6, description="Tier-2 stratified spatial scaffold fraction.")
    seed: int = Field(default=42)


class SessionSummary(BaseModel):
    session_id: str
    name: str
    num_samples: int
    descriptor_dim: int
    active_clusters: int
    steps_observed: int
    epsilon_floor: float
    keep_ratio: float
    scaffold_ratio: float
    preset: Optional[str] = None
    index_setup_ms: float


class SampleBatchRequest(BaseModel):
    batch_size: int = Field(default=64, ge=1, le=4096)


class SampleBatchResponse(BaseModel):
    session_id: str
    step: int
    batch_ids: List[int]
    cluster_ids: List[int]
    latency_ms: float


class ObserveStepRequest(BaseModel):
    batch_ids: List[int] = Field(..., min_length=1)
    losses: List[float] = Field(..., min_length=1)
    ema_losses: Optional[List[float]] = None
    embeddings: Optional[List[List[float]]] = None
    step_progress: float = Field(default=0.0, ge=0.0, le=1.0)


class ObserveStepResponse(BaseModel):
    session_id: str
    step: int
    metrics: Dict[str, float]
    top_cluster_probs: List[float]
    latency_ms: float


class SimulateStepsRequest(BaseModel):
    num_steps: int = Field(default=15, ge=1, le=100)
    batch_size: int = Field(default=64, ge=8, le=512)


class SimulationStepPoint(BaseModel):
    step: int
    noise_sampled_pct: float
    dup_sampled_pct: float
    clean_signal_pct: float
    policy_entropy: float


class SimulateStepsResponse(BaseModel):
    session_id: str
    steps_executed: int
    total_steps: int
    baseline_noise_pct: float
    baseline_dup_pct: float
    trajectory: List[SimulationStepPoint]
    cluster_probs: List[float]
    audit: Dict[str, Any]


class MicroBase64Request(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded PNG/JPEG image (with or without data URL prefix).")
    keep_ratio: float = Field(default=0.55, ge=0.2, le=1.0)
    scaffold_ratio: float = Field(default=0.25, ge=0.05, le=0.6)
    patch_size: Literal[16, 32] = Field(default=16)
    target_size: Literal[224, 256, 384] = Field(default=224)
    seed: int = Field(default=42)


class MicroImageSelectResponse(BaseModel):
    target_size: int
    patch_size: int
    grid_h: int
    grid_w: int
    total_patches: int
    kept_patches: int
    scaffold_patches: int
    surprise_patches: int
    dropped_patches: int
    keep_ratio: float
    scaffold_ratio: float
    attention_flops_speedup: float
    latency_ms: float
    keep_indices: List[int]
    keep_mask: List[List[bool]]
    scaffold_mask: List[List[bool]]
    energy_grid: List[List[float]]
