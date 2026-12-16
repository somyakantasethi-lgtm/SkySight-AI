"""Live pipeline sessions for the web API.

A session owns a VisionPipeline and either pulls frames from a video source or
receives JPEG frames from the browser (``push_mode``). The latest annotated
frame and metrics are published for the WebSocket endpoint to stream.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import PipelineConfig, device_label, resolve_path
from src.storage import StorageSink
from src.tracker import VisionPipeline
from src.video_source import VideoSource, open_source
from src.viz import draw_overlay

from .recorder import VideoRecorder

log = logging.getLogger(__name__)

MAX_STREAM_WIDTH = 1100
JPEG_QUALITY = 82
PUSH_MAX_WIDTH = 1280


def recording_path(session_id: str) -> Path:
    return resolve_path("data/recordings") / f"{session_id}.mp4"


class LiveSession:
    """One running pipeline (either pull or browser-push)."""

    def __init__(
        self,
        cfg: PipelineConfig,
        *,
        source_arg: Any | None = None,
        push_mode: bool = False,
        save_db: bool = True,
        record: bool = True,
        show_speed: bool = False,
    ):
        self.cfg = cfg
        self.push_mode = push_mode
        self.save_db = save_db
        self.record = record
        self.show_speed = show_speed
        self.pipeline = VisionPipeline(cfg)
        self.source: VideoSource | None = None
        self.sink: StorageSink | None = None
        self.recorder: VideoRecorder | None = None
        self.session_id = self.pipeline.session_id
        self.meta: dict[str, Any] = {}
        self.started_unix = time.time()
        self.summary: dict[str, Any] | None = None
        self.error: str | None = None
        self.status = "starting"

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._finalized = False
        self._thread: threading.Thread | None = None
        self._inbox: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=2)
        self._seq = 0
        self._jpeg: bytes | None = None
        self._core: dict[str, Any] = {}
        self._t0 = time.monotonic()
        self._last_frame_size: tuple[int, int] | None = None

        if not push_mode:
            if source_arg is None:
                raise ValueError("A video source is required.")
            self.source = open_source(source_arg, cfg)
            size = (self.source.width or 640, self.source.height or 480)
            self._last_frame_size = size
            rec_fps = min(max(self.source.fps, 8.0), 30.0)
            if record:
                self.recorder = VideoRecorder(recording_path(self.session_id), size, fps=rec_fps)

    # -- lifecycle ------------------------------------------------------ #
    def prepare(self) -> "LiveSession":
        self.pipeline.load()
        label = self.source.label if self.source is not None else "browser-webcam"
        self.meta = self.pipeline.session_meta(label)
        if self.save_db:
            self.sink = StorageSink(self.cfg.storage)
            self.sink.start_session(self.session_id, self.meta, started_unix=self.started_unix)
            self.pipeline.attach_sink(self.sink)
        self.status = "running"
        self._core = {
            "type": "metrics",
            "session_id": self.session_id,
            "source": label,
            "profile": self.cfg.profile,
            "device": self.pipeline.device,
            "device_label": device_label(self.pipeline.device),
            "embedder": self.pipeline.embedder.describe() if self.pipeline.embedder is not None else "disabled",
            "storage": self.sink.name if self.sink is not None else "off",
            "recording": self.recorder is not None,
            "status": "running",
            "frame_idx": 0,
            "fps": 0.0,
            "latency_ms": 0.0,
            "active_objects": 0,
            "total_identities": 0,
            "reid_matches": 0,
            "class_counts": {},
        }
        return self

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=f"live-{self.session_id[:8]}", daemon=True)
        self._thread.start()

    def stop(self, reason: str = "Stopped by user") -> dict[str, Any] | None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=30)
        self._finalize(reason)
        self._finished.set()
        return self.summary

    @property
    def running(self) -> bool:
        return self.status == "running" and not self._finished.is_set()

    @property
    def finished(self) -> bool:
        return self._finished.is_set()

    # -- frame handling ------------------------------------------------- #
    def submit_frame(self, frame: np.ndarray) -> None:
        """Called by the WebSocket for browser-webcam frames."""
        if not self.push_mode or self._finished.is_set():
            return
        h, w = frame.shape[:2]
        if w > PUSH_MAX_WIDTH:
            scale = PUSH_MAX_WIDTH / float(w)
            frame = cv2.resize(frame, (PUSH_MAX_WIDTH, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        try:
            self._inbox.put_nowait(frame)
        except queue.Full:
            try:
                self._inbox.get_nowait()  # drop the oldest frame, keep latency low
            except queue.Empty:
                pass
            try:
                self._inbox.put_nowait(frame)
            except queue.Full:
                pass

    def _run(self) -> None:
        try:
            if self.push_mode:
                self._loop_push()
            else:
                self._loop_pull()
        except Exception as exc:  # pragma: no cover - hardware dependent
            log.exception("Live session failed")
            self.error = str(exc)
            self.status = "error"
            self._finalize(f"Session failed: {exc}")
            self._finished.set()

    def _loop_pull(self) -> None:
        assert self.source is not None
        while not self._stop.is_set():
            ok, frame, ts = self.source.read()
            if not ok or frame is None:
                self._finalize("Source ended")
                self._finished.set()
                return
            self._process(frame, ts)
        self._finalize("Stopped by user")
        self._finished.set()

    def _loop_push(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._inbox.get(timeout=0.25)
            except queue.Empty:
                continue
            self._process(frame, time.monotonic() - self._t0)
        self._finalize("Stopped by user")
        self._finished.set()

    def _ensure_recorder(self, frame: np.ndarray) -> None:
        if not self.record or self.recorder is not None:
            return
        h, w = frame.shape[:2]
        self._last_frame_size = (w, h)
        self.recorder = VideoRecorder(recording_path(self.session_id), (w, h), fps=12)
        with self._lock:
            self._core["recording"] = self.recorder.ok

    def _process(self, frame: np.ndarray, ts: float) -> None:
        self._ensure_recorder(frame)
        result = self.pipeline.process_frame(frame, ts)
        annotated = draw_overlay(
            frame, result, show_trails=True, show_hud=True, show_speed=self.show_speed
        )
        if self.recorder is not None:
            self.recorder.write(annotated)

        h, w = annotated.shape[:2]
        if w > MAX_STREAM_WIDTH:
            scale = MAX_STREAM_WIDTH / float(w)
            annotated = cv2.resize(annotated, (MAX_STREAM_WIDTH, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        jpeg = buf.tobytes() if ok else None

        identities = self.pipeline.identity_rows()
        with self._lock:
            if jpeg is not None:
                self._jpeg = jpeg
                self._seq += 1
            self._core.update(
                frame_idx=result.frame_idx + 1,
                fps=round(result.fps, 2),
                latency_ms=round(result.latency_ms, 1),
                active_objects=result.active_objects,
                total_identities=result.total_identities,
                reid_matches=result.reid_matches,
                class_counts=result.class_counts,
                identities=identities,
                objects=[
                    {
                        "uuid": o.identity_id,
                        "short_id": o.short_id,
                        "track_id": o.track_id,
                        "class_name": o.class_name,
                        "confidence": round(float(o.confidence), 3),
                        "bbox": [round(float(v), 1) for v in o.bbox],
                        "speed": round(float(o.speed), 1),
                        "reid_score": round(float(o.reid_score), 3) if o.reid_score is not None else None,
                        "reidentified": o.reidentified,
                    }
                    for o in result.objects
                ],
            )

    # -- publish -------------------------------------------------------- #
    def snapshot(self) -> tuple[int, bytes | None]:
        with self._lock:
            return self._seq, self._jpeg

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            payload = dict(self._core)
            payload["status"] = self.status
            if self.error:
                payload["error"] = self.error
            payload["recording_url"] = f"/api/sessions/{self.session_id}/video" if self.recorder and self.recorder.frames_written else None
        return payload

    def summary_payload(self) -> dict[str, Any]:
        summary = dict(self.summary or {})
        summary.update(
            type="ended",
            session_id=self.session_id,
            source=self.meta.get("source"),
            profile=self.cfg.profile,
            status=self.status,
            error=self.error,
            recording_url=f"/api/sessions/{self.session_id}/video" if self.recorder and self.recorder.frames_written else None,
            recording_frames=self.recorder.frames_written if self.recorder is not None else 0,
        )
        return summary

    # -- finalize ------------------------------------------------------- #
    def _finalize(self, reason: str) -> None:
        with self._lock:
            if self._finalized:
                return
            self._finalized = True
        if self.status == "running":
            self.status = "ended"
        try:
            self.summary = self.pipeline.summary()
            self.summary["reason"] = reason
        except Exception:
            self.summary = {"reason": reason}
        if self.sink is not None:
            try:
                self.sink.end_session(
                    self.session_id,
                    self.meta,
                    self.started_unix,
                    self.summary,
                    self.pipeline.gallery.identities,
                    self.pipeline.trajectories,
                )
            except Exception as exc:
                log.warning("Could not finalize storage: %s", exc)
            finally:
                try:
                    self.sink.close()
                except Exception:
                    pass
        if self.recorder is not None:
            self.recorder.close()
        if self.source is not None:
            self.source.close()
        with self._lock:
            self._core["status"] = self.status
            self._core["summary"] = self.summary
        log.info("Live session %s finished: %s", self.session_id[:8], reason)


class LiveManager:
    """Only one live session at a time (the pipeline is CPU/GPU bound)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current: LiveSession | None = None
        self.last_summary: dict[str, Any] | None = None

    @property
    def current(self) -> LiveSession | None:
        return self._current

    def active_id(self) -> str | None:
        session = self._current
        return session.session_id if session is not None and session.running else None

    def start(
        self,
        cfg: PipelineConfig,
        *,
        source_arg: Any | None = None,
        push_mode: bool = False,
        save_db: bool = True,
        record: bool = True,
        show_speed: bool = False,
    ) -> LiveSession:
        with self._lock:
            if self._current is not None and self._current.running:
                raise RuntimeError("A session is already running. Stop it before starting another one.")
            session = LiveSession(
                cfg,
                source_arg=source_arg,
                push_mode=push_mode,
                save_db=save_db,
                record=record,
                show_speed=show_speed,
            )
            try:
                session.prepare()
                session.start()
            except Exception:
                session.stop("Start failed")
                raise
            self._current = session
            return session

    def get(self, session_id: str) -> LiveSession | None:
        session = self._current
        if session is not None and session.session_id == session_id:
            return session
        return None

    def stop(self, session_id: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            session = self._current
            if session is None:
                return None
            if session_id is not None and session.session_id != session_id:
                raise KeyError("Unknown live session")
        summary = session.stop()
        self.last_summary = session.summary_payload()
        return summary


manager = LiveManager()
