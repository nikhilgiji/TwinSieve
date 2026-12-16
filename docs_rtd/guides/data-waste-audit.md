# Data Waste Audits

Every TwinSieve training loop automatically collects teacher-free cluster telemetry (effective rank, dual-timescale / EMA reducible learning velocity, visit counts, and loss trajectories) and exports a structured JSON diagnostic report via:

- **Python SDK:** `engine.export_audit_report()`
- **REST Client:** `client.get_audit_report(session_id)`
- **HTTP Endpoint:** `GET /v1/sessions/{session_id}/audit`

---

## Example Audit Payload

```json
{
  "session_id": "ts_9f3a1c2b8e10",
  "name": "vit-b16-domain-adapt",
  "total_samples_indexed": 30425,
  "active_clusters": 32,
  "recursive_splits_performed": 2,
  "steps_observed": 600,
  "detected_near_duplicate_samples": 5812,
  "detected_near_duplicate_pct": 19.1,
  "flagged_unlearnable_noise_samples": 4890,
  "flagged_unlearnable_noise_pct": 16.07,
  "high_signal_frontier_samples": 11240,
  "high_signal_frontier_pct": 36.94,
  "top_frontier_cluster_ids": [4, 17, 11, 2, 26],
  "flagged_noise_cluster_ids": [9],
  "flagged_duplicate_cluster_ids": [1, 10, 23],
  "wall_clock_profile": {
    "macro_sample": 0.412,
    "micro_select": 1.184,
    "observe": 1.621,
    "selector_overhead_pct": 4.17
  }
}
```

---

## Field Reference & Diagnostic Criteria

| Field | Meaning | Internal Heuristic |
| :--- | :--- | :--- |
| `detected_near_duplicate_pct` | Percentage of indexed samples sitting in collapsed low-rank clusters | Clusters with uncentered cosine-Gram effective rank $\hat{\rho}(c) < 0.25$ |
| `flagged_unlearnable_noise_pct` | Percentage of samples in persistently high-loss, zero/negative-velocity clusters | Visited non-duplicate clusters with $\ell_{\text{fast}}(c) > 1.35 \cdot \text{median}(\ell_{\text{fast}})$ and $\tilde{v}(c) < -0.25$ |
| `high_signal_frontier_pct` | Percentage of samples in active positive-velocity learning-frontier clusters | Non-duplicate, non-noise clusters with standardized velocity $\tilde{v}(c) > +0.25$ |
| `flagged_noise_cluster_ids` | Top 5 cluster IDs flagged as suspected corrupted/unlearnable slices | Inspect member indices via `np.flatnonzero(index.assignments == cid)` |
| `flagged_duplicate_cluster_ids` | Top 5 cluster IDs flagged as collapsed near-duplicate groups | Inspect member indices via `np.flatnonzero(index.assignments == cid)` |
| `wall_clock_profile` | Accumulated seconds per profiled bucket + `selector_overhead_pct` | Produced by `WallClockProfiler.summary()` |

---

## Inspecting Flagged Samples Locally

```python
import numpy as np

audit = engine.export_audit_report()
for cid in audit["flagged_noise_cluster_ids"]:
    sample_indices = np.flatnonzero(engine.macro.index.assignments == cid)
    print(f"Cluster {cid}: {len(sample_indices)} flagged samples -> first 10 IDs: {sample_indices[:10]}")
```

!!! note "Audit Scope Caveat"
    Cluster-level diagnostics cleanly detect **visually separable** corruptions (e.g., corrupted/blank/noisy uploads and near-duplicate bursts). Natural-image label errors that share clusters with clean samples cannot be isolated solely by cluster averages — sample-level uncertainty scoring for organic human label noise (CIFAR-100N) is part of the V2 roadmap.
