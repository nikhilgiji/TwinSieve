"""FastAPI server exposing the complete TwinSieve end-to-end REST API + Research Portal."""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from adaptive_selector.api.schemas import (
    CreateSessionRequest,
    HealthResponse,
    MicroBase64Request,
    MicroImageSelectResponse,
    ObserveStepRequest,
    ObserveStepResponse,
    SampleBatchRequest,
    SampleBatchResponse,
    SessionSummary,
    SimulateStepsRequest,
    SimulateStepsResponse,
    SimulationStepPoint,
)
from adaptive_selector.api.store import SessionManager, run_micro_patch_selection_on_bytes
from adaptive_selector.core.telemetry import StepTelemetry

REPO_ROOT = Path(__file__).resolve().parents[3]


def _verify_api_key(authorization: Optional[str] = Header(default=None)) -> None:
    """Enforce Bearer token auth when TWINSIEVE_API_KEY is configured; open in local dev mode."""
    expected = os.environ.get("TWINSIEVE_API_KEY", "").strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization: Bearer <TWINSIEVE_API_KEY> header.")
    token = authorization.removeprefix("Bearer ").strip()
    if token != expected:
        raise HTTPException(status_code=403, detail="Invalid TwinSieve API key.")


def _load_verified_benchmarks() -> Dict[str, Any]:
    runs_dir = REPO_ROOT / "runs" / "kaggle_t4_v3"
    out: Dict[str, Any] = {"vfm": [], "cifar100_stress": None, "cifar100_clean": None}
    if not runs_dir.exists():
        return out
    for name in ("vfm_uniform.json", "vfm_infobatch.json", "vfm_static_semdedup.json", "vfm_resel_full.json"):
        p = runs_dir / name
        if p.exists():
            out["vfm"].append(json.loads(p.read_text()))
    for key, fname in (("cifar100_stress", "cifar100_stress.json"), ("cifar100_clean", "cifar100_clean.json")):
        p = runs_dir / fname
        if p.exists():
            out[key] = json.loads(p.read_text())
    return out


def create_app() -> FastAPI:
    app = FastAPI(
        title="TwinSieve API",
        version="0.1.0",
        description=(
            "Teacher-Free Two-Tier Data Selection REST API for Compute-Efficient Vision Training. "
            "Exposes Tier-1 Macro Manifold Curation, Tier-2 Scaffolded Patch Budgeting, and automated "
            "cluster-level Data Waste Audits."
        ),
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    manager = SessionManager(max_sessions=64)
    app.state.manager = manager

    def _summary(s) -> SessionSummary:
        idx = s.engine.macro.index
        return SessionSummary(
            session_id=s.session_id,
            name=s.name,
            num_samples=int(idx.num_samples),
            descriptor_dim=int(idx.base_dim),
            active_clusters=int(idx.num_clusters),
            steps_observed=int(s.engine.macro.step),
            epsilon_floor=float(s.engine.cfg.macro.epsilon_explore),
            keep_ratio=float(s.engine.cfg.micro.keep_ratio),
            scaffold_ratio=float(s.engine.cfg.micro.scaffold_ratio),
            preset=s.preset,
            index_setup_ms=s.index_setup_ms,
        )

    @app.get("/v1/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        auth_mode = "api_key" if os.environ.get("TWINSIEVE_API_KEY", "").strip() else "dev"
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        return HealthResponse(
            torch_version=torch.__version__,
            device=device,
            active_sessions=manager.count(),
            auth_mode=auth_mode,
        )

    @app.get("/v1/benchmarks", tags=["Benchmarks"])
    def get_benchmarks() -> Dict[str, Any]:
        """Return verified NVIDIA Tesla T4 GPU vision benchmark logs."""
        return _load_verified_benchmarks()

    @app.get("/v1/sessions", response_model=List[SessionSummary], tags=["Tier 1: Macro Sieve"], dependencies=[Depends(_verify_api_key)])
    def list_sessions() -> List[SessionSummary]:
        return [_summary(s) for s in manager.list_sessions()]

    @app.post("/v1/sessions", response_model=SessionSummary, tags=["Tier 1: Macro Sieve"], dependencies=[Depends(_verify_api_key)])
    def create_session(req: CreateSessionRequest) -> SessionSummary:
        try:
            sess = manager.create_session(
                name=req.name,
                preset=req.preset,
                base_descriptors=req.base_descriptors,
                num_samples=req.num_samples,
                descriptor_dim=req.descriptor_dim,
                noise_fraction=req.noise_fraction,
                dup_fraction=req.dup_fraction,
                num_clusters=req.num_clusters,
                epsilon_floor=req.epsilon_floor,
                keep_ratio=req.keep_ratio,
                scaffold_ratio=req.scaffold_ratio,
                seed=req.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _summary(sess)

    @app.post("/v1/sessions/{session_id}/sample", response_model=SampleBatchResponse, tags=["Tier 1: Macro Sieve"], dependencies=[Depends(_verify_api_key)])
    def sample_batch(session_id: str, req: SampleBatchRequest) -> SampleBatchResponse:
        sess = manager.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        t0 = time.perf_counter()
        with sess.lock:
            ids = sess.engine.sample_batch_indices(req.batch_size)
            cids = sess.engine.macro.index.assignments[ids]
            step = int(sess.engine.macro.step)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SampleBatchResponse(
            session_id=session_id,
            step=step,
            batch_ids=[int(i) for i in ids.tolist()],
            cluster_ids=[int(c) for c in cids.tolist()],
            latency_ms=round(latency_ms, 3),
        )

    @app.post("/v1/sessions/{session_id}/observe", response_model=ObserveStepResponse, tags=["Tier 1: Macro Sieve"], dependencies=[Depends(_verify_api_key)])
    def observe_step(session_id: str, req: ObserveStepRequest) -> ObserveStepResponse:
        sess = manager.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        if len(req.batch_ids) != len(req.losses):
            raise HTTPException(status_code=422, detail="batch_ids and losses must have equal length.")
        if req.ema_losses is not None and len(req.ema_losses) != len(req.losses):
            raise HTTPException(status_code=422, detail="ema_losses and losses must have equal length.")

        t0 = time.perf_counter()
        telemetry = StepTelemetry(
            sample_losses=torch.tensor(req.losses, dtype=torch.float32),
            ema_sample_losses=torch.tensor(req.ema_losses, dtype=torch.float32) if req.ema_losses is not None else None,
            embeddings=torch.tensor(req.embeddings, dtype=torch.float32) if req.embeddings is not None else None,
            step_progress=req.step_progress,
        )
        with sess.lock:
            metrics = sess.engine.observe(np.asarray(req.batch_ids, dtype=np.int64), telemetry)
            top_probs = sorted([round(float(p), 5) for p in sess.engine.macro.probs.tolist()], reverse=True)[:8]
            step = int(sess.engine.macro.step)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        clean_metrics = {k: round(float(v), 5) for k, v in metrics.items()}
        return ObserveStepResponse(
            session_id=session_id,
            step=step,
            metrics=clean_metrics,
            top_cluster_probs=top_probs,
            latency_ms=round(latency_ms, 3),
        )

    @app.post("/v1/sessions/{session_id}/simulate", response_model=SimulateStepsResponse, tags=["Tier 1: Macro Sieve"], dependencies=[Depends(_verify_api_key)])
    def simulate_steps(session_id: str, req: SimulateStepsRequest) -> SimulateStepsResponse:
        """Advance a live preset session through real RecursiveSelectionEngine updates."""
        sess = manager.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        manager.simulate_steps(sess, num_steps=req.num_steps, batch_size=req.batch_size)
        with sess.lock:
            base_noise = round(100.0 * float(sess.is_noise.mean()), 2) if sess.is_noise is not None else 0.0
            base_dup = round(100.0 * float(sess.is_dup.mean()), 2) if sess.is_dup is not None else 0.0
            audit = sess.engine.export_audit_report()
            probs = [round(float(p), 4) for p in sess.engine.macro.probs.tolist()]
            traj = [SimulationStepPoint(**pt) for pt in sess.trajectory[-60:]]
            total_steps = int(sess.sim_step)
        return SimulateStepsResponse(
            session_id=session_id,
            steps_executed=req.num_steps,
            total_steps=total_steps,
            baseline_noise_pct=base_noise,
            baseline_dup_pct=base_dup,
            trajectory=traj,
            cluster_probs=probs,
            audit=audit,
        )

    @app.get("/v1/sessions/{session_id}/audit", tags=["Data Waste Audit"], dependencies=[Depends(_verify_api_key)])
    def get_audit_report(session_id: str) -> Dict[str, Any]:
        """Export real cluster-level Data Waste & Noise Diagnostics via engine.export_audit_report()."""
        sess = manager.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        with sess.lock:
            report = sess.engine.export_audit_report()
        return {"session_id": session_id, "name": sess.name, **report}

    @app.delete("/v1/sessions/{session_id}", tags=["Tier 1: Macro Sieve"], dependencies=[Depends(_verify_api_key)])
    def delete_session(session_id: str) -> Dict[str, Any]:
        deleted = manager.delete(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"deleted": True, "session_id": session_id}

    @app.post("/v1/micro/select-image", response_model=MicroImageSelectResponse, tags=["Tier 2: Micro Patch Sieve"], dependencies=[Depends(_verify_api_key)])
    async def select_image_upload(
        file: UploadFile = File(...),
        keep_ratio: float = Form(0.55),
        scaffold_ratio: float = Form(0.25),
        patch_size: int = Form(16),
        target_size: int = Form(224),
        seed: int = Form(42),
    ) -> MicroImageSelectResponse:
        """Run real PyTorch Tier-2 Scaffolded Patch Budgeting on an uploaded PNG/JPEG image."""
        if patch_size not in (16, 32):
            raise HTTPException(status_code=422, detail="patch_size must be 16 or 32.")
        if target_size not in (224, 256, 384) or target_size % patch_size != 0:
            raise HTTPException(status_code=422, detail="target_size must be 224, 256, or 384 and divisible by patch_size.")
        if not (0.2 <= keep_ratio <= 1.0) or not (0.05 <= scaffold_ratio <= 0.6):
            raise HTTPException(status_code=422, detail="keep_ratio must be in [0.2, 1.0] and scaffold_ratio in [0.05, 0.6].")

        raw = await file.read()
        if len(raw) == 0 or len(raw) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image must be non-empty and under 10 MB.")
        try:
            res = run_micro_patch_selection_on_bytes(
                image_bytes=raw,
                keep_ratio=keep_ratio,
                scaffold_ratio=scaffold_ratio,
                patch_size=patch_size,
                target_size=target_size,
                seed=seed,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to process image: {exc}") from exc
        return MicroImageSelectResponse(**res)

    @app.post("/v1/micro/select-base64", response_model=MicroImageSelectResponse, tags=["Tier 2: Micro Patch Sieve"], dependencies=[Depends(_verify_api_key)])
    def select_image_base64(req: MicroBase64Request) -> MicroImageSelectResponse:
        """Run real PyTorch Tier-2 Scaffolded Patch Budgeting on a base64-encoded image."""
        payload = req.image_base64.split(",", 1)[-1]
        try:
            raw = base64.b64decode(payload)
            res = run_micro_patch_selection_on_bytes(
                image_bytes=raw,
                keep_ratio=req.keep_ratio,
                scaffold_ratio=req.scaffold_ratio,
                patch_size=req.patch_size,
                target_size=req.target_size,
                seed=req.seed,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode or process image: {exc}") from exc
        return MicroImageSelectResponse(**res)

    # Mount static website & paper/demo assets so one server provides both Website + Live API
    for mount_name in ("web", "paper", "demo"):
        folder = REPO_ROOT / mount_name
        if folder.exists():
            app.mount(f"/{mount_name}", StaticFiles(directory=str(folder)), name=mount_name)

    _PUBLIC_DOCS = {
        "TwinSieve_Product_Strategy_Memo.pdf",
        "pm_product_memo.md",
        "research_spec.md",
        "kaggle_quickstart.md",
    }

    @app.get("/docs/{filename}", include_in_schema=False)
    def serve_public_doc(filename: str):
        if filename not in _PUBLIC_DOCS:
            raise HTTPException(status_code=404, detail="Document not found.")
        doc_path = REPO_ROOT / "docs" / filename
        if not doc_path.exists():
            raise HTTPException(status_code=404, detail="Document not found.")
        return FileResponse(doc_path)

    def _serve_page(filename: str, fallback_title: str):
        page = REPO_ROOT / filename
        if page.exists():
            return FileResponse(page)
        return HTMLResponse(f"<h1>{fallback_title}</h1><p>Visit <a href='/api/docs'>/api/docs</a>.</p>")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/index.html", response_class=HTMLResponse, include_in_schema=False)
    def serve_root():
        return _serve_page("index.html", "TwinSieve API Running")

    @app.get("/research", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/research.html", response_class=HTMLResponse, include_in_schema=False)
    def serve_research():
        return _serve_page("research.html", "TwinSieve Research")

    @app.get("/api", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/api.html", response_class=HTMLResponse, include_in_schema=False)
    def serve_api_portal():
        return _serve_page("api.html", "TwinSieve API & SDK")

    return app


app = create_app()
