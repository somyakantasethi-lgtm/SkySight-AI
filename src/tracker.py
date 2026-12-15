"""Core pipeline: YOLO11n detection -> ByteTrack tracking -> OSNet re-ID -> trajectories."""

from __future__ import annotations

import logging
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import PipelineConfig, resolve_device, resolve_path
from .reid import IdentityGallery, build_embedder
from .trajectory import Trajectory

log = logging.getLogger(__name__)


@dataclass
class TrackedObject:
    identity_id: str
    short_id: str
    track_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)
    center: tuple[float, float]
    speed: float = 0.0  # px/s
    reid_score: float | None = None  # similarity if matched to a previous identity
    reidentified: bool = False


@dataclass
class FrameResult:
    frame_idx: int
    timestamp: float
    objects: list[TrackedObject] = field(default_factory=list)
    trails: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    active_objects: int = 0
    total_identities: int = 0
    reid_matches: int = 0
    fps: float = 0.0
    latency_ms: float = 0.0
    device: str = "cpu"
    frame_size: tuple[int, int] = (0, 0)


def _resolve_model_path(model_path: str) -> str:
    """Keep downloaded model weights inside ``models/weights`` when given a bare filename."""
    p = Path(model_path)
    if p.exists() or p.is_absolute() or len(p.parts) > 1:
        return str(p)
    return str(resolve_path("models/weights") / p.name)


class VisionPipeline:
    """Stateful frame processor. One instance per video session.

    Usage::

        pipe = VisionPipeline(cfg)
        pipe.load()
        result = pipe.process_frame(frame_bgr, timestamp_seconds)
    """

    def __init__(self, cfg: PipelineConfig, session_id: str | None = None, sink=None):
        self.cfg = cfg
        self.session_id = session_id or str(uuid.uuid4())
        self.device = resolve_device(cfg.device)
        self.model = None
        self.embedder = None
        self.reid_classes = set(cfg.reid.classes)
        self.gallery = IdentityGallery(
            reid_classes=cfg.reid.classes,
            threshold=cfg.reid.threshold,
            ttl_s=cfg.reid.ttl_s,
            ema=cfg.reid.ema,
        )
        self.trajectories: dict[str, Trajectory] = {}
        self.frame_idx = 0
        self.sink = None
        self._fps = 0.0
        self._last_call_wall: float | None = None
        self._first_call_wall: float | None = None
        self._loaded = False
        if sink is not None:
            self.attach_sink(sink)

    # ------------------------------------------------------------------ #
    def load(self) -> "VisionPipeline":
        """Load YOLO11 + ReID embedder. Safe to call multiple times."""
        if self._loaded:
            return self
        from ultralytics import YOLO

        model_path = _resolve_model_path(self.cfg.model_path)
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        log.info("Loading detector %s on %s", model_path, self.device)
        self.model = YOLO(model_path)
        self.embedder = build_embedder(self.cfg.reid, device=self.device)
        if self.embedder is not None:
            log.info("ReID embedder ready: %s", self.embedder.describe())
        self._loaded = True
        return self

    def attach_sink(self, sink) -> None:
        self.sink = sink

    # ------------------------------------------------------------------ #
    def process_frame(self, frame: np.ndarray, timestamp: float) -> FrameResult:
        """Detect, track, re-identify and update trajectories for one BGR frame."""
        if not self._loaded:
            raise RuntimeError("VisionPipeline.load() must be called before process_frame()")
        t0 = time.perf_counter()
        frame_idx = self.frame_idx
        self.frame_idx += 1
        h, w = frame.shape[:2]

        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.cfg.tracker,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            imgsz=self.cfg.imgsz,
            classes=self.cfg.classes,
            device=self.device,
            verbose=False,
        )
        r = results[0]
        names = r.names
        boxes = r.boxes
        dets: list[tuple[int, str, float, tuple[float, float, float, float]]] = []
        crops: list[np.ndarray] = []
        crop_pos: list[int] = []

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
            min_h = self.cfg.reid.min_box_height
            for i in range(len(xyxy)):
                tid = int(ids[i]) if ids is not None else -(i + 1)
                cls_id = int(clss[i])
                cls_name = names[cls_id] if isinstance(names, dict) else names[cls_id]
                x1, y1, x2, y2 = (float(v) for v in xyxy[i])
                dets.append((tid, cls_name, float(confs[i]), (x1, y1, x2, y2)))
                if self.embedder is not None and cls_name in self.reid_classes and (y2 - y1) >= min_h:
                    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                    ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
                    if ix2 - ix1 >= 4 and iy2 - iy1 >= 4:
                        crops.append(frame[iy1:iy2, ix1:ix2])
                        crop_pos.append(i)

        emb_by_det: dict[int, np.ndarray] = {}
        if crops and self.embedder is not None:
            embeddings = self.embedder.embed(crops)
            for k, i in enumerate(crop_pos):
                emb_by_det[i] = embeddings[k]

        # Identities whose ByteTrack track vanished in this frame become matchable
        # again BEFORE new tracks are resolved, so a replacement track ID can be
        # re-associated with the lost identity within the very same frame.
        active_track_ids = {d[0] for d in dets}
        self.gallery.release_missing(active_track_ids)

        objects: list[TrackedObject] = []
        tc = self.cfg.trajectory
        for i, (tid, cls_name, conf, bbox) in enumerate(dets):
            emb = emb_by_det.get(i)
            ident, score = self.gallery.resolve(tid, cls_name, emb, timestamp, frame_idx, bbox, conf)
            traj = self.trajectories.get(ident.id)
            if traj is None:
                traj = Trajectory(tc.max_points, tc.min_step_px, tc.speed_window_s, tc.speed_smooth)
                self.trajectories[ident.id] = traj
            cx, cy = (bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5
            traj.add(cx, cy, timestamp)
            objects.append(
                TrackedObject(
                    identity_id=ident.id,
                    short_id=ident.short_id,
                    track_id=tid,
                    class_name=cls_name,
                    confidence=conf,
                    bbox=bbox,
                    center=(cx, cy),
                    speed=traj.current_speed,
                    reid_score=score,
                    reidentified=score is not None,
                )
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        now_wall = time.perf_counter()
        if self._first_call_wall is None:
            self._first_call_wall = now_wall
        if self._last_call_wall is not None:
            dt = now_wall - self._last_call_wall
            if dt > 1e-6:
                inst = 1.0 / dt
                self._fps = inst if self._fps == 0.0 else 0.9 * self._fps + 0.1 * inst
        else:
            self._fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0
        self._last_call_wall = now_wall

        result = FrameResult(
            frame_idx=frame_idx,
            timestamp=timestamp,
            objects=objects,
            trails={o.identity_id: self.trajectories[o.identity_id].snapshot() for o in objects},
            class_counts=dict(Counter(o.class_name for o in objects)),
            active_objects=len(objects),
            total_identities=len(self.gallery),
            reid_matches=self.gallery.total_reid_hits,
            fps=self._fps,
            latency_ms=latency_ms,
            device=self.device,
            frame_size=(w, h),
        )
        if self.sink is not None:
            try:
                self.sink.record_frame(
                    self.session_id, frame_idx, timestamp, objects, self.gallery.identities, self.trajectories
                )
            except Exception as exc:  # storage must never break tracking
                log.warning("Failed to queue frame for storage: %s", exc)
        return result

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        elapsed = 0.0
        if self._first_call_wall is not None:
            elapsed = max(time.perf_counter() - self._first_call_wall, 1e-6)
        return {
            "session_id": self.session_id,
            "frames_processed": self.frame_idx,
            "total_identities": len(self.gallery),
            "reid_matches": self.gallery.total_reid_hits,
            "fps_avg": round(self.frame_idx / elapsed, 2) if elapsed else 0.0,
            "device": self.device,
            "embedder": self.embedder.describe() if self.embedder is not None else "disabled",
            "profile": self.cfg.profile,
            "model": self.cfg.model_path,
        }

    def session_meta(self, source_label: str) -> dict:
        return {
            "source": source_label,
            "camera_type": self.cfg.profile,
            "model": self.cfg.model_path,
            "device": self.device,
        }

    def identity_rows(self) -> list[dict]:
        """Snapshot of identities for table display (newest first)."""
        rows = []
        for ident in sorted(self.gallery.identities.values(), key=lambda i: -i.last_seen):
            traj = self.trajectories.get(ident.id)
            rows.append(
                {
                    "id": ident.short_id,
                    "uuid": ident.id,
                    "class": ident.class_name,
                    "status": "active" if ident.is_active else "lost",
                    "frames": ident.frames,
                    "segments": ident.segments,
                    "reid_hits": ident.reid_hits,
                    "speed_px_s": round(traj.current_speed, 1) if traj else 0.0,
                    "distance_px": round(traj.distance_px, 1) if traj else 0.0,
                    "track_id": ident.active_track_id,
                }
            )
        return rows
