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
        return self._request("GET", "/v1/health")

    def get_benchmarks(self) -> Dict[str, Any]:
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
        return self._request(
            "POST",
            f"/v1/sessions/{session_id}/simulate",
            {"num_steps": num_steps, "batch_size": batch_size},
        )

    def get_audit_report(self, session_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/v1/sessions/{session_id}/audit")

    def delete_session(self, session_id: str) -> Dict[str, Any]:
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
