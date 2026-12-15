"""Thread-safe session manager and real PyTorch execution engine for the TwinSieve REST API."""

from __future__ import annotations

import io
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

from adaptive_selector.adapters.vision_2d import Vision2DPatchAdapter
from adaptive_selector.config import EngineConfig, MacroSelectorConfig, MicroSelectorConfig
from adaptive_selector.core.engine import RecursiveSelectionEngine
from adaptive_selector.core.index import EmbeddingIndex
from adaptive_selector.core.micro_scorer import MicroPatchSelector
from adaptive_selector.core.telemetry import StepTelemetry


@dataclass
class ManagedSession:
    session_id: str
    name: str
    engine: RecursiveSelectionEngine
    preset: Optional[str]
    index_setup_ms: float
    created_at: float = field(default_factory=time.time)
    is_noise: Optional[np.ndarray] = None
    is_dup: Optional[np.ndarray] = None
    sim_step: int = 0
    trajectory: List[Dict[str, float]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _generate_preset_stream(
    preset: str,
    num_samples: int,
    dim: int,
    noise_fraction: float,
    dup_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a realistic multi-concept visual descriptor pool with optional noise & near-duplicates."""
    rng = np.random.default_rng(seed)
    n_clean_concepts = 12
    centers = rng.normal(0.0, 1.0, size=(n_clean_concepts, dim)).astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=-1, keepdims=True), 1e-8)

    if preset == "vision_clean":
        noise_fraction = 0.0
        dup_fraction = 0.0

    n_noise = int(round(num_samples * noise_fraction))
    n_dup = int(round(num_samples * dup_fraction))
    n_clean = max(16, num_samples - n_noise - n_dup)

    # Exponential long-tail distribution across clean concepts
    weights = np.array([10.0 ** (-i / max(n_clean_concepts - 1, 1)) for i in range(n_clean_concepts)])
    weights /= weights.sum()
    concept_ids = rng.choice(n_clean_concepts, size=n_clean, p=weights)
    clean_desc = centers[concept_ids] + 0.24 * rng.normal(0.0, 1.0, size=(n_clean, dim)).astype(np.float32)

    parts = [clean_desc]
    noise_flags = [np.zeros(n_clean, dtype=bool)]
    dup_flags = [np.zeros(n_clean, dtype=bool)]

    if n_dup > 0:
        # Tight near-duplicate cliques anchored to 2 distinct frames with tiny jitter
        dup_anchors = rng.normal(0.0, 1.0, size=(2, dim)).astype(np.float32)
        dup_anchors /= np.maximum(np.linalg.norm(dup_anchors, axis=-1, keepdims=True), 1e-8)
        dup_pick = rng.integers(0, 2, size=n_dup)
        dup_desc = dup_anchors[dup_pick] + 0.008 * rng.normal(0.0, 1.0, size=(n_dup, dim)).astype(np.float32)
        parts.append(dup_desc)
        noise_flags.append(np.zeros(n_dup, dtype=bool))
        dup_flags.append(np.ones(n_dup, dtype=bool))

    if n_noise > 0:
        # Corrupted/mislabeled upload cluster (distinct high-entropy texture signatures)
        noise_anchor = rng.normal(0.0, 1.0, size=(1, dim)).astype(np.float32)
        noise_anchor /= np.maximum(np.linalg.norm(noise_anchor, axis=-1, keepdims=True), 1e-8)
        noise_desc = noise_anchor * 1.4 + 0.22 * rng.normal(0.0, 1.0, size=(n_noise, dim)).astype(np.float32)
        parts.append(noise_desc)
        noise_flags.append(np.ones(n_noise, dtype=bool))
        dup_flags.append(np.zeros(n_noise, dtype=bool))

    desc = np.concatenate(parts, axis=0)
    is_noise = np.concatenate(noise_flags, axis=0)
    is_dup = np.concatenate(dup_flags, axis=0)

    perm = rng.permutation(len(desc))
    return desc[perm], is_noise[perm], is_dup[perm]


class SessionManager:
    """In-memory session registry managing active TwinSieve selection loops."""

    def __init__(self, max_sessions: int = 64) -> None:
        self._sessions: Dict[str, ManagedSession] = {}
        self._lock = threading.Lock()
        self.max_sessions = max_sessions

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def list_sessions(self) -> List[ManagedSession]:
        with self._lock:
            return list(self._sessions.values())

    def get(self, session_id: str) -> Optional[ManagedSession]:
        with self._lock:
            return self._sessions.get(session_id)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def create_session(
        self,
        name: str,
        preset: Optional[str],
        base_descriptors: Optional[List[List[float]]],
        num_samples: int,
        descriptor_dim: int,
        noise_fraction: float,
        dup_fraction: float,
        num_clusters: int,
        epsilon_floor: float,
        keep_ratio: float,
        scaffold_ratio: float,
        seed: int,
    ) -> ManagedSession:
        t0 = time.perf_counter()
        is_noise: Optional[np.ndarray] = None
        is_dup: Optional[np.ndarray] = None

        if base_descriptors is not None:
            desc = np.asarray(base_descriptors, dtype=np.float32)
            if desc.ndim != 2 or desc.shape[0] < 4 or desc.shape[1] < 2:
                raise ValueError("base_descriptors must be a 2D array with shape [M >= 4, D >= 2].")
            effective_preset = None
        else:
            effective_preset = preset or "vision_stress"
            desc, is_noise, is_dup = _generate_preset_stream(
                preset=effective_preset,
                num_samples=num_samples,
                dim=descriptor_dim,
                noise_fraction=noise_fraction,
                dup_fraction=dup_fraction,
                seed=seed,
            )

        k_init = max(2, min(num_clusters, len(desc) // 4))
        index = EmbeddingIndex(
            base_descriptors=desc,
            initial_clusters=k_init,
            dup_cos_thresh=0.985,
            seed=seed,
        )
        cfg = EngineConfig(
            device="cpu",
            seed=seed,
            macro=MacroSelectorConfig(
                initial_clusters=k_init,
                epsilon_explore=epsilon_floor,
                velocity_mode="hybrid",
                warmup_steps=4 if effective_preset is not None else 10,
            ),
            micro=MicroSelectorConfig(
                enabled=True,
                keep_ratio=keep_ratio,
                scaffold_ratio=scaffold_ratio,
            ),
        )
        adapter = Vision2DPatchAdapter(patch_size=16)
        engine = RecursiveSelectionEngine(index=index, config=cfg, adapter=adapter)
        setup_ms = (time.perf_counter() - t0) * 1000.0

        session_id = f"ts_sess_{uuid.uuid4().hex[:12]}"
        managed = ManagedSession(
            session_id=session_id,
            name=name,
            engine=engine,
            preset=effective_preset,
            index_setup_ms=round(setup_ms, 2),
            is_noise=is_noise,
            is_dup=is_dup,
        )
        with self._lock:
            if len(self._sessions) >= self.max_sessions:
                oldest_id = min(self._sessions.values(), key=lambda s: s.created_at).session_id
                self._sessions.pop(oldest_id, None)
            self._sessions[session_id] = managed
        return managed

    def simulate_steps(
        self,
        session: ManagedSession,
        num_steps: int,
        batch_size: int,
    ) -> List[Dict[str, float]]:
        """Execute realistic online training steps through the real RecursiveSelectionEngine."""
        rng = np.random.default_rng(session.engine.cfg.seed + session.sim_step + 101)
        new_points: List[Dict[str, float]] = []

        with session.lock:
            m_total = session.engine.macro.index.num_samples
            is_noise = session.is_noise if session.is_noise is not None else np.zeros(m_total, dtype=bool)
            is_dup = session.is_dup if session.is_dup is not None else np.zeros(m_total, dtype=bool)

            for _ in range(num_steps):
                session.sim_step += 1
                step = session.sim_step
                progress = min(1.0, step / 80.0)

                batch_ids = session.engine.sample_batch_indices(batch_size)
                b_noise = is_noise[batch_ids]
                b_dup = is_dup[batch_ids]

                # Realistic teacher-free loss trajectories:
                # - Clean frontier concepts actively decrease in loss (positive EMA reducible velocity)
                # - Near-duplicates saturate quickly (low loss, near-zero reducible velocity)
                # - Corrupted/mislabeled noise stays permanently high loss with ~0 reducible velocity
                clean_curr = np.maximum(0.25, 2.4 * np.exp(-0.028 * step)) + rng.normal(0.0, 0.08, size=len(batch_ids))
                clean_ema = clean_curr + np.maximum(0.05, 0.52 * np.exp(-0.014 * step))

                dup_curr = np.maximum(0.08, 0.45 * np.exp(-0.08 * step)) + rng.normal(0.0, 0.03, size=len(batch_ids))
                dup_ema = dup_curr + 0.015

                noise_curr = 4.6 + rng.normal(0.0, 0.14, size=len(batch_ids))
                noise_ema = 4.6 + rng.normal(0.0, 0.14, size=len(batch_ids))

                losses = np.where(b_noise, noise_curr, np.where(b_dup, dup_curr, clean_curr)).astype(np.float32)
                ema_losses = np.where(b_noise, noise_ema, np.where(b_dup, dup_ema, clean_ema)).astype(np.float32)

                telemetry = StepTelemetry(
                    sample_losses=torch.from_numpy(np.maximum(losses, 0.01)),
                    ema_sample_losses=torch.from_numpy(np.maximum(ema_losses, 0.01)),
                    step_progress=progress,
                )
                session.engine.observe(batch_ids, telemetry)

                probs = session.engine.macro.probs
                p_safe = probs[probs > 1e-12]
                entropy = float(-np.sum(p_safe * np.log(p_safe)) / max(np.log(len(probs)), 1e-8))

                noise_pct = round(100.0 * float(b_noise.mean()), 2)
                dup_pct = round(100.0 * float(b_dup.mean()), 2)
                clean_pct = round(max(0.0, 100.0 - noise_pct - dup_pct), 2)

                pt = {
                    "step": int(step),
                    "noise_sampled_pct": noise_pct,
                    "dup_sampled_pct": dup_pct,
                    "clean_signal_pct": clean_pct,
                    "policy_entropy": round(entropy, 4),
                }
                session.trajectory.append(pt)
                new_points.append(pt)

        return new_points


def run_micro_patch_selection_on_bytes(
    image_bytes: bytes,
    keep_ratio: float = 0.55,
    scaffold_ratio: float = 0.25,
    patch_size: int = 16,
    target_size: int = 224,
    seed: int = 42,
) -> Dict[str, Any]:
    """Decode any uploaded PNG/JPEG and run real PyTorch Vision2DPatchAdapter + MicroPatchSelector."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((target_size, target_size), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]

    t0 = time.perf_counter()
    adapter = Vision2DPatchAdapter(patch_size=patch_size)
    cfg = MicroSelectorConfig(
        enabled=True,
        keep_ratio=keep_ratio,
        scaffold_ratio=scaffold_ratio,
        temperature=0.15,
    )
    selector = MicroPatchSelector(adapter=adapter, config=cfg, device=torch.device("cpu"), seed=seed)
    res = selector.select(tensor, step_progress=0.5)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    gh = target_size // patch_size
    gw = target_size // patch_size
    total_patches = gh * gw

    keep_mask_2d = res.keep_mask[0].reshape(gh, gw).cpu().numpy()
    scaf_mask_2d = res.scaffold_mask[0].reshape(gh, gw).cpu().numpy()
    raw_scores = res.predicted_scores[0].reshape(gh, gw).cpu().numpy()

    s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
    norm_energy = (raw_scores - s_min) / max(s_max - s_min, 1e-6)

    kept_patches = int(keep_mask_2d.sum())
    scaffold_patches = int((keep_mask_2d & scaf_mask_2d).sum())
    surprise_patches = kept_patches - scaffold_patches
    dropped_patches = total_patches - kept_patches
    effective_kappa = kept_patches / max(total_patches, 1)
    flops_speedup = 1.0 / max(effective_kappa * effective_kappa, 1e-4)

    return {
        "target_size": target_size,
        "patch_size": patch_size,
        "grid_h": gh,
        "grid_w": gw,
        "total_patches": total_patches,
        "kept_patches": kept_patches,
        "scaffold_patches": scaffold_patches,
        "surprise_patches": surprise_patches,
        "dropped_patches": dropped_patches,
        "keep_ratio": round(effective_kappa, 4),
        "scaffold_ratio": round(scaffold_patches / max(kept_patches, 1), 4),
        "attention_flops_speedup": round(flops_speedup, 2),
        "latency_ms": round(latency_ms, 2),
        "keep_indices": [int(i) for i in res.keep_indices[0].cpu().tolist()],
        "keep_mask": [[bool(v) for v in row] for row in keep_mask_2d],
        "scaffold_mask": [[bool(v) for v in row] for row in scaf_mask_2d],
        "energy_grid": [[round(float(v), 4) for v in row] for row in norm_energy],
    }
