"""Lightweight Python REST client SDK for the TwinSieve API (zero external HTTP dependencies)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib import error as urllib_error
from urllib import request as urllib_request


class TwinSieveAPIError(RuntimeError):
    """Raised when the TwinSieve API returns an error status."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"TwinSieve API error ({status_code}): {message}")
        self.status_code = status_code
        self.message = message


class TwinSieveClient:
    """Official Python client for the TwinSieve Teacher-Free Two-Tier Data Selection API.

    Example:
        >>> client = TwinSieveClient(base_url="http://127.0.0.1:8000", api_key="ts_live_...")
        >>> sess = client.create_session(name="vit-b16-run", base_descriptors=desc)
        >>> batch = client.sample_batch(sess["session_id"], batch_size=64)
        >>> client.observe(sess["session_id"], batch["batch_ids"], losses=step_losses)
        >>> audit = client.get_audit_report(sess["session_id"])
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: Optional[str] = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("TWINSIEVE_API_KEY", "")
        self.timeout_sec = timeout_sec

    def _request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        url = f"{self.base_url}{path}"
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data: Optional[bytes] = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")

        req = urllib_request.Request(url=url, data=data, headers=headers, method=method)
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise TwinSieveAPIError(exc.code, detail) from exc

    def health(self) -> Dict[str, Any]:
        """Check server health, detected PyTorch compute device, and authentication mode.

        Returns:
            Dictionary matching ``HealthResponse`` (``status``, ``service``, ``version``,
            ``torch_version``, ``device``, ``active_sessions``, ``auth_mode``).

        Raises:
            TwinSieveAPIError: If the server returns a non-2xx HTTP status.
        """
        return self._request("GET", "/v1/health")

    def get_benchmarks(self) -> Dict[str, Any]:
        """Fetch recorded NVIDIA Tesla T4 vision benchmark logs from the server.

        Returns:
            Dictionary containing ``vfm``, ``cifar100_stress``, and ``cifar100_clean`` JSON suites.

        Raises:
            TwinSieveAPIError: If the server returns a non-2xx HTTP status.
        """
        return self._request("GET", "/v1/benchmarks")

    def create_session(
        self,
        name: str = "vision-run",
        base_descriptors: Optional[Any] = None,
        preset: Optional[str] = None,
        num_samples: int = 2400,
        descriptor_dim: int = 32,
        noise_fraction: float = 0.18,
        dup_fraction: float = 0.22,
        num_clusters: int = 16,
        epsilon_floor: float = 0.08,
        keep_ratio: float = 0.55,
        scaffold_ratio: float = 0.25,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Create a new Tier-1 Macro Manifold selection session on the server.

        Pass either explicit ``base_descriptors`` (shape ``[M, D]``) or set ``preset`` to
        ``"vision_stress"`` / ``"vision_clean"`` to initialize a synthetic stream for testing.

        Args:
            name: Human-readable session identifier (up to 120 characters).
            base_descriptors: Optional 2D array/list of shape ``[M, D]`` containing teacher-free
                base descriptors (e.g., from ``Vision2DPatchAdapter.extract_base_image_descriptor``).
            preset: Optional built-in preset stream (``"vision_stress"`` or ``"vision_clean"``)
                used when ``base_descriptors`` is omitted.
            num_samples: Number of samples generated when using a preset stream (64–50,000).
            descriptor_dim: Feature dimension when using a preset stream (4–512).
            noise_fraction: Fraction of synthetic corrupted samples for ``"vision_stress"``.
            dup_fraction: Fraction of synthetic near-duplicates for ``"vision_stress"``.
            num_clusters: Initial spherical k-means cluster count (2–256).
            epsilon_floor: Uniform exploration floor protecting tail clusters (0.01–0.50).
            keep_ratio: Default Tier-2 active patch retention ratio ``kappa`` (0.20–1.00).
            scaffold_ratio: Default Tier-2 stratified scaffold fraction (0.05–0.60).
            seed: Deterministic RNG seed for clustering and queue initialization.

        Returns:
            Dictionary matching ``SessionSummary`` including the assigned ``session_id`` and
            ``index_setup_ms``.

        Raises:
            TwinSieveAPIError: On authentication (401/403) or validation (422) errors.
        """
        body: Dict[str, Any] = {
            "name": name,
            "num_samples": num_samples,
            "descriptor_dim": descriptor_dim,
            "noise_fraction": noise_fraction,
            "dup_fraction": dup_fraction,
            "num_clusters": num_clusters,
            "epsilon_floor": epsilon_floor,
            "keep_ratio": keep_ratio,
            "scaffold_ratio": scaffold_ratio,
            "seed": seed,
        }
        if base_descriptors is not None:
            body["base_descriptors"] = (
                base_descriptors.tolist() if hasattr(base_descriptors, "tolist") else base_descriptors
            )
        elif preset is not None:
            body["preset"] = preset
        return self._request("POST", "/v1/sessions", body)

    def sample_batch(self, session_id: str, batch_size: int = 64) -> Dict[str, Any]:
        """Sample the next mini-batch of dataset indices prior to image loading or decoding.

        Args:
            session_id: Active session identifier returned by ``create_session()``.
            batch_size: Number of sample indices to draw (1–4,096).

        Returns:
            Dictionary matching ``SampleBatchResponse`` with ``batch_ids``, ``cluster_ids``,
            ``step``, and ``latency_ms``.

        Raises:
            TwinSieveAPIError: If the session does not exist (404) or request fails.
        """
        return self._request("POST", f"/v1/sessions/{session_id}/sample", {"batch_size": batch_size})

    def observe(
        self,
        session_id: str,
        batch_ids: Sequence[int],
        losses: Sequence[float],
        ema_losses: Optional[Sequence[float]] = None,
        embeddings: Optional[Any] = None,
        step_progress: float = 0.0,
    ) -> Dict[str, Any]:
        """Report pre-update step telemetry to co-evolve Tier-1 cluster weights and geometry.

        Args:
            session_id: Active session identifier.
            batch_ids: Dataset indices processed in the training step.
            losses: Per-sample pre-update losses from the current model ``theta_t``.
            ema_losses: Optional per-sample losses from the lagging internal EMA model
                ``theta_EMA`` on sparse probe steps.
            embeddings: Optional stop-gradient backbone features of shape ``[B, D]`` used to
                train the amortized geometry projector and refresh cluster effective rank.
            step_progress: Normalized training progress in ``[0.0, 1.0]``.

        Returns:
            Dictionary matching ``ObserveStepResponse`` with updated ``step``, ``metrics``,
            ``top_cluster_probs``, and ``latency_ms``.

        Raises:
            TwinSieveAPIError: If lengths mismatch (422) or session is missing (404).
        """
        body: Dict[str, Any] = {
            "batch_ids": [int(i) for i in batch_ids],
            "losses": [float(v) for v in losses],
            "step_progress": float(step_progress),
        }
        if ema_losses is not None:
            body["ema_losses"] = [float(v) for v in ema_losses]
        if embeddings is not None:
            body["embeddings"] = embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings
        return self._request("POST", f"/v1/sessions/{session_id}/observe", body)

    def simulate_steps(self, session_id: str, num_steps: int = 15, batch_size: int = 64) -> Dict[str, Any]:
        """Advance a preset session through live ``RecursiveSelectionEngine`` Mirror Descent steps.

        Args:
            session_id: Active preset session identifier.
            num_steps: Number of simulation steps to execute (1–100).
            batch_size: Mini-batch size per simulated step (8–512).

        Returns:
            Dictionary matching ``SimulateStepsResponse`` containing ``trajectory``,
            ``cluster_probs``, baseline noise/duplicate fractions, and the latest ``audit``.

        Raises:
            TwinSieveAPIError: If the session does not exist (404).
        """
        return self._request(
            "POST",
            f"/v1/sessions/{session_id}/simulate",
            {"num_steps": num_steps, "batch_size": batch_size},
        )

    def get_audit_report(self, session_id: str) -> Dict[str, Any]:
        """Export the live cluster-level Data Waste and Noise Audit report for a session.

        Args:
            session_id: Active session identifier.

        Returns:
            Dictionary containing ``detected_near_duplicate_pct``,
            ``flagged_unlearnable_noise_pct``, ``high_signal_frontier_pct``, cluster ID lists,
            and ``wall_clock_profile``.

        Raises:
            TwinSieveAPIError: If the session does not exist (404).
        """
        return self._request("GET", f"/v1/sessions/{session_id}/audit")

    def delete_session(self, session_id: str) -> Dict[str, Any]:
        """Delete an in-memory session and release its indexed descriptors and queues.

        Args:
            session_id: Session identifier to delete.

        Returns:
            Dictionary ``{"deleted": True, "session_id": session_id}``.

        Raises:
            TwinSieveAPIError: If the session does not exist (404).
        """
        return self._request("DELETE", f"/v1/sessions/{session_id}")

    def select_image_patches(
        self,
        image_path: str | Path,
        keep_ratio: float = 0.55,
        scaffold_ratio: float = 0.25,
        patch_size: int = 16,
        target_size: int = 224,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Run server-side PyTorch Tier-2 Scaffolded Patch Selection on a local image file.

        Reads the image bytes, base64-encodes them, and calls ``POST /v1/micro/select-base64``.

        Args:
            image_path: Path to a local PNG, JPEG, or WebP image.
            keep_ratio: Fraction of patches to keep active (0.20–1.00).
            scaffold_ratio: Fraction of active patches reserved for the spatial scaffold (0.05–0.60).
            patch_size: ViT patch side length in pixels (``16`` or ``32``).
            target_size: Resize dimension before patchifying (``224``, ``256``, or ``384``).
            seed: Deterministic seed for scaffold and Gumbel-Top-K sampling.

        Returns:
            Dictionary matching ``MicroImageSelectResponse`` with ``keep_indices``,
            ``keep_mask``, ``scaffold_mask``, ``energy_grid``, ``attention_flops_speedup``,
            and ``latency_ms``.

        Raises:
            TwinSieveAPIError: If decoding fails (400) or parameters are invalid (422).
        """
        raw = Path(image_path).read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        return self._request(
            "POST",
            "/v1/micro/select-base64",
            {
                "image_base64": b64,
                "keep_ratio": keep_ratio,
                "scaffold_ratio": scaffold_ratio,
                "patch_size": patch_size,
                "target_size": target_size,
                "seed": seed,
            },
        )
