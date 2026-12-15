# REST API Reference (`/v1`)

TwinSieve ships an end-to-end FastAPI microservice (`adaptive_selector.api.server:app`) exposing Tier-1 Macro Manifold sessions, live Data Waste Audits, Tier-2 Scaffolded Patch Selection, and verified T4 benchmark logs.

When running locally (`uvicorn adaptive_selector.api.server:app --port 8080`), interactive OpenAPI documentation is available at:

- **Swagger UI:** `http://127.0.0.1:8080/api/docs`
- **ReDoc:** `http://127.0.0.1:8080/api/redoc`
- **OpenAPI JSON:** `http://127.0.0.1:8080/api/openapi.json`

---

## Authentication

Authentication is controlled by the `TWINSIEVE_API_KEY` environment variable:

- **Open Dev Mode (default):** When `TWINSIEVE_API_KEY` is unset or empty, all `/v1/*` endpoints accept unauthenticated requests (`auth_mode: "dev"`).
- **Bearer Token Mode:** When `TWINSIEVE_API_KEY` is set, all session and Tier-2 endpoints require:

```http
Authorization: Bearer <TWINSIEVE_API_KEY>
```

`GET /v1/health` and `GET /v1/benchmarks` remain accessible without authentication for container readiness probes.

| Status Code | Meaning |
| :---: | :--- |
| `401` | Missing `Authorization: Bearer ...` header when `TWINSIEVE_API_KEY` is configured |
| `403` | Invalid API key |
| `404` | Requested `session_id` does not exist |
| `413` | Uploaded image is empty or exceeds 10 MB |
| `422` | Schema or parameter validation failure |

---

## System & Benchmarks

### `GET /v1/health`

Returns server status, PyTorch version, detected compute device (`cuda`, `mps`, or `cpu`), active session count, and auth mode.

=== "cURL"

    ```bash
    curl -s http://127.0.0.1:8080/v1/health | jq
    ```

=== "Response `200 OK`"

    ```json
    {
      "status": "ok",
      "service": "twinsieve-api",
      "version": "0.1.0",
      "torch_version": "2.6.0",
      "device": "mps",
      "active_sessions": 0,
      "auth_mode": "dev"
    }
    ```

### `GET /v1/benchmarks`

Returns the verified NVIDIA Tesla T4 GPU JSON benchmark suites (`vfm`, `cifar100_stress`, `cifar100_clean`) stored under `runs/kaggle_t4_v3/`.

---

## Tier 1: Macro Manifold Sessions

### `POST /v1/sessions`

Creates a new `RecursiveSelectionEngine` session. Pass either:

- `base_descriptors`: 2D float matrix of shape `[M, D]` representing your dataset's lightweight image descriptors, **or**
- `preset`: `"vision_stress"` or `"vision_clean"` to initialize a built-in synthetic vision stream for testing.

=== "cURL"

    ```bash
    curl -s -X POST http://127.0.0.1:8080/v1/sessions \
      -H "Content-Type: application/json" \
      -d '{
        "name": "vit-b16-run",
        "preset": "vision_stress",
        "num_samples": 2400,
        "descriptor_dim": 32,
        "noise_fraction": 0.18,
        "dup_fraction": 0.22,
        "num_clusters": 16,
        "epsilon_floor": 0.08,
        "keep_ratio": 0.55,
        "scaffold_ratio": 0.25,
        "seed": 42
      }' | jq
    ```

=== "Python SDK"

    ```python
    from adaptive_selector import TwinSieveClient

    client = TwinSieveClient("http://127.0.0.1:8080")
    session = client.create_session(
        name="vit-b16-run",
        base_descriptors=base_descriptors,  # shape [M, D]
        num_clusters=24,
        epsilon_floor=0.08,
    )
    ```

=== "Response `200 OK`"

    ```json
    {
      "session_id": "ts_9f3a1c2b8e10",
      "name": "vit-b16-run",
      "num_samples": 2400,
      "descriptor_dim": 32,
      "active_clusters": 16,
      "steps_observed": 0,
      "epsilon_floor": 0.08,
      "keep_ratio": 0.55,
      "scaffold_ratio": 0.25,
      "preset": "vision_stress",
      "index_setup_ms": 14.8
    }
    ```

### `GET /v1/sessions`

Lists all active in-memory sessions as an array of `SessionSummary` objects.

### `POST /v1/sessions/{session_id}/sample`

Samples the next mini-batch of dataset indices **before** loading or decoding images from disk/object storage.

=== "Request"

    ```json
    {
      "batch_size": 64
    }
    ```

=== "Response `200 OK`"

    ```json
    {
      "session_id": "ts_9f3a1c2b8e10",
      "step": 12,
      "batch_ids": [412, 1893, 77, 1024],
      "cluster_ids": [3, 11, 0, 7],
      "latency_ms": 0.42
    }
    ```

### `POST /v1/sessions/{session_id}/observe`

Ingests per-sample pre-update training losses (and optional EMA probe losses and backbone embeddings) to update cluster Mirror Descent probabilities and the amortized geometry projector.

=== "Request"

    ```json
    {
      "batch_ids": [412, 1893, 77, 1024],
      "losses": [1.42, 0.88, 2.31, 1.15],
      "ema_losses": [1.85, 0.94, 2.34, 1.52],
      "step_progress": 0.25
    }
    ```

=== "Response `200 OK`"

    ```json
    {
      "session_id": "ts_9f3a1c2b8e10",
      "step": 13,
      "metrics": {
        "policy_entropy": 2.4182
      },
      "top_cluster_probs": [0.1124, 0.0981, 0.0894],
      "latency_ms": 0.89
    }
    ```

### `POST /v1/sessions/{session_id}/simulate`

Advances a preset session through `num_steps` (1–100) of live `RecursiveSelectionEngine` sampling and Mirror Descent updates, returning the batch composition trajectory (`noise_sampled_pct`, `dup_sampled_pct`, `clean_signal_pct`, `policy_entropy`) plus the latest Data Waste Audit JSON.

### `GET /v1/sessions/{session_id}/audit`

Exports the live cluster-level Data Waste & Noise Audit via `engine.export_audit_report()`.

```bash
curl -s http://127.0.0.1:8080/v1/sessions/ts_9f3a1c2b8e10/audit | jq
```

### `DELETE /v1/sessions/{session_id}`

Frees an active session from memory and returns `{"deleted": true, "session_id": "..."}`.

---

## Tier 2: Micro Scaffolded Patch Selection

### `POST /v1/micro/select-image`

Accepts a `multipart/form-data` image upload (`PNG`, `JPEG`, or `WEBP`, up to 10 MB) and executes real PyTorch `Vision2DPatchAdapter` + `MicroPatchSelector` token budgeting.

| Form Field | Type | Default | Constraints |
| :--- | :---: | :---: | :--- |
| `file` | binary | required | Non-empty image, `<= 10 MB` |
| `keep_ratio` | float | `0.55` | `0.2 <= keep_ratio <= 1.0` |
| `scaffold_ratio` | float | `0.25` | `0.05 <= scaffold_ratio <= 0.6` |
| `patch_size` | int | `16` | `16` or `32` |
| `target_size` | int | `224` | `224`, `256`, or `384` (divisible by `patch_size`) |
| `seed` | int | `42` | Deterministic scaffold/Gumbel seed |

=== "cURL"

    ```bash
    curl -s -X POST http://127.0.0.1:8080/v1/micro/select-image \
      -F "file=@web/samples/dolphin.png" \
      -F "keep_ratio=0.55" \
      -F "scaffold_ratio=0.25" \
      -F "patch_size=16" | jq '{total_patches, kept_patches, scaffold_patches, surprise_patches, attention_flops_speedup, latency_ms}'
    ```

=== "Response `200 OK`"

    ```json
    {
      "target_size": 224,
      "patch_size": 16,
      "grid_h": 14,
      "grid_w": 14,
      "total_patches": 196,
      "kept_patches": 108,
      "scaffold_patches": 27,
      "surprise_patches": 81,
      "dropped_patches": 88,
      "keep_ratio": 0.55,
      "scaffold_ratio": 0.25,
      "attention_flops_speedup": 3.29,
      "latency_ms": 2.41,
      "keep_indices": [0, 2, 5, "..."],
      "keep_mask": [[true, false, "..."]],
      "scaffold_mask": [[true, false, "..."]],
      "energy_grid": [[0.14, 0.72, "..."]]
    }
    ```

### `POST /v1/micro/select-base64`

JSON equivalent of `/v1/micro/select-image` accepting `{"image_base64": "...", "keep_ratio": 0.55, "scaffold_ratio": 0.25, "patch_size": 16, "target_size": 224, "seed": 42}`. Used directly by `TwinSieveClient.select_image_patches()` and the interactive web studio.
