"""End-to-end automated tests for the TwinSieve REST API and Research Portal."""

from __future__ import annotations

import base64
import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from adaptive_selector.api.server import create_app


def _make_sample_png_bytes(size: int = 128) -> bytes:
    """Create a synthetic high-contrast RGB PNG (bright center square on dark background)."""
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[size // 4 : 3 * size // 4, size // 4 : 3 * size // 4] = [240, 180, 40]
    arr[size // 3 : 2 * size // 3, size // 3 : 2 * size // 3] = [30, 120, 220]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_health_benchmarks_and_static_portal() -> None:
    app = create_app()
    client = TestClient(app)

    r_health = client.get("/v1/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["service"] == "twinsieve-api"

    r_bench = client.get("/v1/benchmarks")
    assert r_bench.status_code == 200
    bdata = r_bench.json()
    assert len(bdata["vfm"]) == 4
    assert bdata["cifar100_stress"] is not None
    assert bdata["cifar100_clean"] is not None

    # All three open-source website pages & static assets served cleanly
    for route, expected_text in (
        ("/", "Open-Source Data Selection That"),
        ("/index.html", "Open-Source Data Selection That"),
        ("/research", "Building Data Selection that"),
        ("/research.html", "Building Data Selection that"),
        ("/api", "for Adaptive Vision Training."),
        ("/api.html", "for Adaptive Vision Training."),
    ):
        resp = client.get(route)
        assert resp.status_code == 200, f"Failed route {route}"
        assert expected_text in resp.text, f"Unexpected HTML for {route}"

    # Enterprise routes removed
    assert client.get("/enterprise").status_code == 404
    assert client.get("/enterprise.html").status_code == 404

    for asset in (
        "/web/styles.css",
        "/web/app.js",
        "/web/samples/dolphin.png",
        "/web/samples/butterfly.png",
        "/web/samples/rocket.png",
        "/web/samples/sunflower.png",
        "/paper/main.pdf",
        "/paper/media/fig1_architecture.png",
        "/paper/media/fig2_pareto_suites.png",
        "/paper/media/fig3_diagnostics_robustness.png",
        "/paper/media/fig4_micro_qualitative.png",
        "/docs/research_spec.md",
        "/docs/kaggle_quickstart.md",
        "/demo/twinsieve_dashboard.html",
        "/api/docs",
    ):
        resp = client.get(asset)
        assert resp.status_code == 200, f"Failed static asset {asset}"

    # Private local notes must never be exposed via /docs/
    assert client.get("/docs/target_companies_and_outreach.md").status_code == 404


def test_tier1_macro_session_full_lifecycle() -> None:
    app = create_app()
    client = TestClient(app)

    # 1. Create custom descriptor session
    rng = np.random.default_rng(7)
    desc = rng.normal(0.0, 1.0, size=(200, 16)).astype(np.float32).tolist()
    r_create = client.post(
        "/v1/sessions",
        json={"name": "unit-test-run", "base_descriptors": desc, "num_clusters": 8, "epsilon_floor": 0.1},
    )
    assert r_create.status_code == 200
    sess = r_create.json()
    sid = sess["session_id"]
    assert sess["num_samples"] == 200
    assert sess["active_clusters"] == 8

    # 2. Sample batch pre-I/O
    r_sample = client.post(f"/v1/sessions/{sid}/sample", json={"batch_size": 32})
    assert r_sample.status_code == 200
    batch = r_sample.json()
    assert len(batch["batch_ids"]) == 32
    assert len(batch["cluster_ids"]) == 32

    # 3. Observe step telemetry
    losses = [1.5] * 32
    ema_losses = [1.9] * 32
    r_obs = client.post(
        f"/v1/sessions/{sid}/observe",
        json={"batch_ids": batch["batch_ids"], "losses": losses, "ema_losses": ema_losses, "step_progress": 0.2},
    )
    assert r_obs.status_code == 200
    assert r_obs.json()["step"] == 1

    # 4. Export Data Waste Audit report
    r_audit = client.get(f"/v1/sessions/{sid}/audit")
    assert r_audit.status_code == 200
    audit = r_audit.json()
    assert audit["total_samples_indexed"] == 200
    assert "flagged_unlearnable_noise_pct" in audit
    assert "detected_near_duplicate_pct" in audit

    # 5. Delete session cleanly
    r_del = client.delete(f"/v1/sessions/{sid}")
    assert r_del.status_code == 200
    assert client.get(f"/v1/sessions/{sid}/audit").status_code == 404


def test_tier1_preset_simulation_suppresses_noise_and_dups() -> None:
    app = create_app()
    client = TestClient(app)

    r_create = client.post(
        "/v1/sessions",
        json={
            "name": "stress-sim",
            "preset": "vision_stress",
            "num_samples": 1200,
            "noise_fraction": 0.20,
            "dup_fraction": 0.25,
            "num_clusters": 12,
            "seed": 42,
        },
    )
    assert r_create.status_code == 200
    sid = r_create.json()["session_id"]

    r_sim = client.post(f"/v1/sessions/{sid}/simulate", json={"num_steps": 30, "batch_size": 64})
    assert r_sim.status_code == 200
    sim = r_sim.json()
    assert sim["total_steps"] == 30
    assert len(sim["trajectory"]) == 30
    # Final 5 steps should strongly suppress duplicates and corrupted noise relative to baseline
    tail_noise = np.mean([pt["noise_sampled_pct"] for pt in sim["trajectory"][-5:]])
    tail_dup = np.mean([pt["dup_sampled_pct"] for pt in sim["trajectory"][-5:]])
    assert tail_noise < sim["baseline_noise_pct"]
    assert tail_dup < sim["baseline_dup_pct"]


def test_tier2_micro_image_upload_and_base64() -> None:
    app = create_app()
    client = TestClient(app)
    png_bytes = _make_sample_png_bytes(128)

    # Multipart upload
    r_up = client.post(
        "/v1/micro/select-image",
        files={"file": ("test.png", png_bytes, "image/png")},
        data={"keep_ratio": "0.55", "scaffold_ratio": "0.25", "patch_size": "16", "target_size": "224"},
    )
    assert r_up.status_code == 200
    res = r_up.json()
    assert res["total_patches"] == 196
    assert res["kept_patches"] == 108
    assert res["scaffold_patches"] == 27
    assert res["surprise_patches"] == 81
    assert res["attention_flops_speedup"] > 3.0
    assert len(res["keep_mask"]) == 14 and len(res["keep_mask"][0]) == 14

    # JSON base64 endpoint
    b64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    r_b64 = client.post(
        "/v1/micro/select-base64",
        json={"image_base64": b64, "keep_ratio": 0.50, "scaffold_ratio": 0.25, "patch_size": 16, "target_size": 224},
    )
    assert r_b64.status_code == 200
    assert r_b64.json()["kept_patches"] == 98


def test_api_key_authentication_guard(monkeypatch) -> None:
    monkeypatch.setenv("TWINSIEVE_API_KEY", "ts_live_secret_token")
    app = create_app()
    client = TestClient(app)

    assert client.get("/v1/health").json()["auth_mode"] == "api_key"
    assert client.post("/v1/sessions", json={"preset": "vision_clean"}).status_code == 401
    assert client.post(
        "/v1/sessions",
        json={"preset": "vision_clean"},
        headers={"Authorization": "Bearer wrong_key"},
    ).status_code == 403
    assert client.post(
        "/v1/sessions",
        json={"preset": "vision_clean", "num_samples": 200, "num_clusters": 4},
        headers={"Authorization": "Bearer ts_live_secret_token"},
    ).status_code == 200
