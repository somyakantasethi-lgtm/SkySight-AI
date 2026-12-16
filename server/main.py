"""SkySight AI web API.

FastAPI backend for the React dashboard:

* live pipeline over WebSocket (annotated JPEG frames + metrics)
* browser-webcam frame ingestion over the same WebSocket
* session history, trajectories, charts data and CSV/video downloads
* serves the built React app from ``frontend/dist`` when present
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import secrets
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from src.config import device_label, load_config, resolve_device, resolve_path
from src.storage import (
    fetch_detections,
    fetch_overview,
    fetch_session_bundle,
    fetch_sessions,
    fetch_trajectories,
    storage_backend_name,
)
from src.video_source import DEFAULT_SAMPLE, SAMPLE_FILES

from .live import LiveManager, recording_path
from .recorder import VideoRecorder  # noqa: F401  (re-exported for convenience)

load_dotenv(resolve_path(".env"))
log = logging.getLogger(__name__)

APP_VERSION = "1.0.0"
ALLOWED_UPLOADS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
REID_MODELS = [
    "osnet_x0_25_msmt17",
    "osnet_x0_5_msmt17",
    "osnet_x0_75_msmt17",
    "osnet_x1_0_msmt17",
]
MAX_UPLOAD_BYTES = 500 * 1024 * 1024

app = FastAPI(title="SkySight AI API", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = LiveManager()


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #
class LiveStartRequest(BaseModel):
    source: str = "sample"  # sample | upload | stream | browser
    value: str | None = None
    profile: str = "webcam"
    conf: float | None = None
    imgsz: int | None = None
    reid_enabled: bool | None = None
    reid_model: str | None = None
    reid_threshold: float | None = None
    save_db: bool = True
    record: bool = True
    show_speed: bool = False


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _profile_payload(name: str) -> dict[str, Any]:
    cfg = load_config(name)
    return {
        "name": name,
        "conf": cfg.conf,
        "imgsz": cfg.imgsz,
        "model": cfg.model_path,
        "reid": {
            "enabled": cfg.reid.enabled,
            "model": cfg.reid.model,
            "threshold": cfg.reid.threshold,
            "ttl_s": cfg.reid.ttl_s,
        },
        "trajectory": {"max_points": cfg.trajectory.max_points, "speed_window_s": cfg.trajectory.speed_window_s},
    }


def _resolve_source(source: str, value: str | None) -> tuple[Any | None, bool]:
    """Return (source argument, push_mode)."""
    source = (source or "").strip().lower()
    if source == "sample":
        name = (value or DEFAULT_SAMPLE).strip()
        if name not in SAMPLE_FILES:
            raise HTTPException(status_code=400, detail=f"Unknown sample clip: {name}")
        return name, False
    if source == "upload":
        if not value:
            raise HTTPException(status_code=400, detail="Upload a video file first.")
        uploads = resolve_path("data/uploads").resolve()
        path = resolve_path(value).resolve()
        if not path.is_relative_to(uploads) or not path.is_file():
            raise HTTPException(status_code=400, detail="Invalid uploaded file.")
        return path, False
    if source == "stream":
        url = (value or "").strip()
        if not url.lower().startswith(("rtsp://", "rtmp://", "udp://", "http://", "https://")):
            raise HTTPException(status_code=400, detail="Enter a valid RTSP/RTMP/HTTP stream URL.")
        return url, False
    if source == "browser":
        return None, True
    raise HTTPException(status_code=400, detail=f"Unknown source type: {source}")


def _build_overrides(req: LiveStartRequest) -> dict[str, Any]:
    overrides: dict[str, Any] = {"storage": {"enabled": req.save_db}}
    if req.conf is not None:
        overrides["conf"] = float(req.conf)
    if req.imgsz is not None:
        overrides["imgsz"] = int(req.imgsz)
    reid: dict[str, Any] = {}
    if req.reid_enabled is not None:
        reid["enabled"] = bool(req.reid_enabled)
    if req.reid_model:
        reid["model"] = req.reid_model
    if req.reid_threshold is not None:
        reid["threshold"] = float(req.reid_threshold)
    if reid:
        overrides["reid"] = reid
    return overrides


def _csv_response(rows: list[dict[str, Any]], filename: str) -> Response:
    if not rows:
        rows = [{"info": "no rows"}]
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        clean = {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
        writer.writerow(clean)
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _recording_info(session_id: str) -> dict[str, Any]:
    path = recording_path(session_id)
    available = path.is_file() and path.stat().st_size > 0
    return {
        "available": available,
        "url": f"/api/sessions/{session_id}/video" if available else None,
        "download_url": f"/api/sessions/{session_id}/video?download=1" if available else None,
        "bytes": path.stat().st_size if available else 0,
    }


# --------------------------------------------------------------------------- #
# Meta endpoints
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": APP_VERSION, "backend": storage_backend_name(), "time": time.time()}


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return {
        "app": {"name": "SkySight AI", "version": APP_VERSION},
        "device": {"id": resolve_device(), "label": device_label(resolve_device())},
        "backend": storage_backend_name(),
        "samples": [{"name": name, "description": desc} for name, desc in SAMPLE_FILES.items()],
        "default_sample": DEFAULT_SAMPLE,
        "profiles": [_profile_payload("webcam"), _profile_payload("aerial")],
        "reid_models": REID_MODELS,
        "active_session": manager.active_id(),
    }


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    try:
        data = fetch_overview()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read the database: {exc}") from exc
    data["device"] = {"id": resolve_device(), "label": device_label(resolve_device())}
    data["active_session"] = manager.active_id()
    recordings = resolve_path("data/recordings")
    data["recording_count"] = sum(1 for _ in recordings.glob("*.mp4")) if recordings.is_dir() else 0
    return data


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
@app.get("/api/sessions")
def list_sessions(limit: int = 50, offset: int = 0, q: str | None = None) -> dict[str, Any]:
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    try:
        data = fetch_sessions(limit=limit, offset=offset, q=q or None)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read sessions: {exc}") from exc
    for row in data["sessions"]:
        row["recording"] = _recording_info(row["id"])["available"]
    data["backend"] = storage_backend_name()
    return data


@app.get("/api/sessions/{session_id}")
def session_detail(session_id: str) -> dict[str, Any]:
    try:
        bundle = fetch_session_bundle(session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read session: {exc}") from exc
    if bundle is None:
        raise HTTPException(status_code=404, detail="Session not found")
    bundle["recording"] = _recording_info(session_id)
    bundle["backend"] = storage_backend_name()
    return bundle


@app.get("/api/sessions/{session_id}/trajectories")
def session_trajectories(session_id: str, identity_id: str | None = None) -> dict[str, Any]:
    try:
        rows = fetch_trajectories(session_id, identity_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read trajectories: {exc}") from exc
    return {"trajectories": rows, "count": len(rows)}


@app.get("/api/sessions/{session_id}/detections")
def session_detections(session_id: str, limit: int = 5000, offset: int = 0) -> dict[str, Any]:
    try:
        rows = fetch_detections(session_id, limit=max(1, min(limit, 50000)), offset=max(0, offset))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read detections: {exc}") from exc
    return {"detections": rows, "count": len(rows)}


@app.get("/api/sessions/{session_id}/export/{kind}")
def export_session(session_id: str, kind: str) -> Response:
    if kind == "identities":
        bundle = fetch_session_bundle(session_id, include_trajectories=False)
        if bundle is None:
            raise HTTPException(status_code=404, detail="Session not found")
        rows = bundle["identities"]
    elif kind == "detections":
        rows = fetch_detections(session_id, limit=50000)
    elif kind == "trajectories":
        rows = fetch_trajectories(session_id)
    else:
        raise HTTPException(status_code=400, detail="kind must be identities, detections or trajectories")
    return _csv_response(rows, f"skysight-{session_id[:8]}-{kind}.csv")


@app.get("/api/sessions/{session_id}/video")
def session_video(session_id: str, download: int = 0) -> FileResponse:
    path = recording_path(session_id)
    if not path.is_file() or path.stat().st_size == 0:
        raise HTTPException(status_code=404, detail="No recording for this session")
    headers = {"Cache-Control": "no-store"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="skysight-{session_id[:8]}.mp4"'
    return FileResponse(path, media_type="video/mp4", headers=headers)


# --------------------------------------------------------------------------- #
# Uploads
# --------------------------------------------------------------------------- #
@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    suffix = Path(file.filename or "clip.mp4").suffix.lower()
    if suffix not in ALLOWED_UPLOADS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")
    uploads = resolve_path("data/uploads")
    uploads.mkdir(parents=True, exist_ok=True)
    name = f"{int(time.time())}-{secrets.token_hex(4)}{suffix}"
    dest = uploads / name
    size = 0
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File is larger than 500 MB.")
                out.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc
    return {
        "name": file.filename,
        "path": f"data/uploads/{name}",
        "size": size,
        "url": f"/api/uploads/{name}",
    }


@app.get("/api/uploads/{name}")
def uploaded_video(name: str) -> FileResponse:
    uploads = resolve_path("data/uploads").resolve()
    path = (uploads / Path(name).name).resolve()
    if not path.is_relative_to(uploads) or not path.is_file():
        raise HTTPException(status_code=404, detail="Upload not found")
    return FileResponse(path, media_type="video/mp4")


# --------------------------------------------------------------------------- #
# Live control + WebSocket
# --------------------------------------------------------------------------- #
@app.post("/api/live/start")
async def live_start(req: LiveStartRequest) -> dict[str, Any]:
    try:
        cfg = load_config(req.profile, overrides=_build_overrides(req))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    source_arg, push_mode = _resolve_source(req.source, req.value)
    try:
        session = await run_in_threadpool(
            manager.start,
            cfg,
            source_arg=source_arg,
            push_mode=push_mode,
            save_db=req.save_db,
            record=req.record,
            show_speed=req.show_speed,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "session_id": session.session_id,
        "ws_url": f"/ws/live/{session.session_id}",
        "source": session.meta.get("source"),
        "profile": cfg.profile,
        "device": session.pipeline.device,
        "device_label": device_label(session.pipeline.device),
        "embedder": session.pipeline.embedder.describe() if session.pipeline.embedder is not None else "disabled",
        "storage": session.sink.name if session.sink is not None else "off",
        "push_mode": push_mode,
    }


@app.get("/api/live/status")
def live_status() -> dict[str, Any]:
    session = manager.current
    if session is None:
        return {"active": False, "last_summary": manager.last_summary}
    return {"active": session.running, "session_id": session.session_id, "metrics": session.metrics()}


@app.post("/api/live/stop")
async def live_stop(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    session_id = (payload or {}).get("session_id")
    try:
        summary = await run_in_threadpool(manager.stop, session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown live session") from exc
    if summary is None:
        return {"stopped": False, "summary": manager.last_summary}
    return {"stopped": True, "summary": manager.last_summary}


@app.websocket("/ws/live/{session_id}")
async def live_websocket(ws: WebSocket, session_id: str) -> None:
    await ws.accept()
    session = manager.get(session_id)
    if session is None:
        await ws.send_json({"type": "error", "message": "Unknown or finished live session."})
        await ws.close(code=4404)
        return

    await ws.send_json({"type": "hello", **session.metrics()})
    last_seq = -1
    last_metrics = 0.0
    try:
        while True:
            message = None
            try:
                message = await asyncio.wait_for(ws.receive(), timeout=0.05)
            except asyncio.TimeoutError:
                message = None
            if message:
                kind = message.get("type")
                if kind == "websocket.disconnect":
                    break
                payload = message.get("bytes")
                if payload is not None:
                    frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        session.submit_frame(frame)
                elif message.get("text"):
                    try:
                        command = json.loads(message["text"])
                    except (ValueError, TypeError):
                        command = {}
                    if command.get("type") == "stop":
                        await run_in_threadpool(session.stop, "Stopped by user")

            seq, jpeg = session.snapshot()
            if jpeg is not None and seq != last_seq:
                await ws.send_bytes(jpeg)
                last_seq = seq

            now = time.monotonic()
            if now - last_metrics >= 0.35:
                await ws.send_json(session.metrics())
                last_metrics = now

            if session.finished:
                seq, jpeg = session.snapshot()
                if jpeg is not None and seq != last_seq:
                    await ws.send_bytes(jpeg)
                await ws.send_json(session.summary_payload())
                break
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # pragma: no cover - transport dependent
        log.warning("Live websocket error: %s", exc)
    finally:
        try:
            await ws.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Serve the built React app (single-service deployment)
# --------------------------------------------------------------------------- #
FRONTEND_DIST = Path(
    os.environ.get("SKYSIGHT_FRONTEND") or (Path(__file__).resolve().parent.parent / "frontend" / "dist")
)

if (FRONTEND_DIST / "index.html").is_file():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str) -> FileResponse:
        if full_path.startswith(("api/", "ws/")):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(FRONTEND_DIST.resolve()):
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
