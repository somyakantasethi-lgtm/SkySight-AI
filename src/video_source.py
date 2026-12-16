"""Video sources: webcam, video file, RTSP/UDP drone stream, and a bundled sample."""

from __future__ import annotations

import logging
import os
import queue
import shutil
import time
import urllib.request
from pathlib import Path

import cv2

from .config import PipelineConfig, resolve_path

log = logging.getLogger(__name__)

# Public sample clips from intel-iot-devkit/sample-videos (MIT) used for demos/tests.
SAMPLE_BASE = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
SAMPLE_FILES: dict[str, str] = {
    "people-detection.mp4": "Three people walking - good for tracking and Re-ID",
    "face-demographics-walking.mp4": "People walking towards the camera in a corridor",
    "store-aisle-detection.mp4": "Overhead retail aisle view (mostly objects, no people)",
}
DEFAULT_SAMPLE = "people-detection.mp4"


def ensure_sample(name: str = DEFAULT_SAMPLE, timeout: float = 120.0) -> Path:
    """Download a sample clip to ``data/samples`` if not already present."""
    if name not in SAMPLE_FILES:
        raise ValueError(f"Unknown sample '{name}'. Available: {sorted(SAMPLE_FILES)}")
    target = resolve_path("data/samples") / name
    if target.exists() and target.stat().st_size > 10_000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(SAMPLE_BASE + name, headers={"User-Agent": "skysight-ai/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(target)
    return target


class VideoSource:
    """Thin wrapper around ``cv2.VideoCapture`` providing session-relative timestamps.

    * Live sources (webcam / RTSP): timestamp = wall-clock seconds since opening.
    * Files: timestamp = frame index / fps (video timeline), so processing a
      file faster than real time still yields correct speeds in px/s.
    """

    def __init__(self, label: str, cap: cv2.VideoCapture, is_live: bool, fps: float = 25.0):
        self.label = label
        self.cap = cap
        self.is_live = is_live
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self._t0 = time.monotonic()
        self._frame_idx = 0
        self._released = False

    def read(self) -> tuple[bool, "cv2.typing.MatLike | None", float]:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None, 0.0
        idx = self._frame_idx
        self._frame_idx += 1
        ts = (time.monotonic() - self._t0) if self.is_live else idx / self.fps
        return True, frame, ts

    def close(self) -> None:
        if not self._released:
            self._released = True
            try:
                self.cap.release()
            except Exception:
                pass

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


WEBCAM_SCAN_MAX = 4


def _camera_backends() -> list[int]:
    if os.name == "nt":
        # DirectShow is the quickest to open and probe; Media Foundation catches
        # devices DirectShow refuses.
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    return [cv2.CAP_ANY]


def _try_open_camera(index: int) -> cv2.VideoCapture | None:
    """Open a camera index on the first backend that also delivers a frame."""
    for backend in _camera_backends():
        candidate = cv2.VideoCapture(index, backend)
        if candidate.isOpened():
            try:
                ok, frame = candidate.read()
            except Exception:
                ok, frame = False, None
            if ok and frame is not None:
                return candidate
        candidate.release()
    return None


def list_webcams(max_index: int = WEBCAM_SCAN_MAX) -> list[int]:
    """Indices of cameras that answer a quick test grab on this machine."""
    found: list[int] = []
    for index in range(0, max_index + 1):
        cap = _try_open_camera(index)
        if cap is not None:
            cap.release()
            found.append(index)
    return found


class FrameQueueSource:
    """Live source fed by frames pushed from another thread (browser WebRTC camera).

    ``read`` never blocks for long: it returns ``(False, None, 0.0)`` when no
    frame is queued yet so callers can stay responsive. ``stalled`` flips to
    True when the stream delivered frames and then went silent (camera stopped).
    """

    is_live = True
    is_queue = True

    def __init__(self, label: str = "browser webcam", maxsize: int = 8, timeout: float = 0.25, stall_s: float = 8.0):
        self.label = label
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._timeout = timeout
        self._stall_s = stall_s
        self._t0 = time.monotonic()
        self._last_push = 0.0
        self._frame_idx = 0
        self._closed = False
        self.stalled = False
        self.width = 0
        self.height = 0

    def push(self, frame) -> None:
        if self._closed or frame is None:
            return
        if self.height == 0:
            self.height, self.width = frame.shape[:2]
        self._last_push = time.monotonic()
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            try:
                self._q.get_nowait()  # drop the oldest frame, keep latency low
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(frame)
            except queue.Full:
                pass

    def read(self):
        if self._closed:
            self.stalled = True
            return False, None, 0.0
        if self._frame_idx > 0 and (time.monotonic() - self._last_push) > self._stall_s:
            self.stalled = True
            return False, None, 0.0
        try:
            frame = self._q.get(timeout=self._timeout)
        except queue.Empty:
            return False, None, 0.0
        idx = self._frame_idx
        self._frame_idx += 1
        return True, frame, time.monotonic() - self._t0

    def close(self) -> None:
        self._closed = True
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break


def _open_webcam(index: int, cfg: PipelineConfig | None) -> VideoSource:
    cap = _try_open_camera(index)
    if cap is None:
        others = [i for i in list_webcams() if i != index]
        if others:
            tried = ", ".join(str(i) for i in others)
            raise RuntimeError(
                f"Could not open webcam {index}. Camera index {tried} responded instead — "
                f"pick index {others[0]} in the sidebar."
            )
        if os.name == "nt":
            hint = (
                "check that it is plugged in, close any other app that is using it, and allow "
                "camera access for desktop apps in Windows Settings > Privacy & security > Camera."
            )
        else:
            hint = (
                "check that a camera is attached to the machine running this app (hosted servers "
                "usually have none) and that no other process is using it."
            )
        raise RuntimeError(
            f"Could not open webcam {index}. No camera answered at indices 0-{WEBCAM_SCAN_MAX}: {hint}"
        )
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if cfg is not None:
        if cfg.camera_width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg.camera_width))
        if cfg.camera_height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg.camera_height))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    return VideoSource(f"webcam:{index}", cap, is_live=True, fps=fps)


def _open_stream(url: str) -> VideoSource:
    if url.lower().startswith("rtsp"):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video stream: {url}")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # prefer fresh frames over buffered ones
    safe = url.split("@")[-1] if "@" in url else url
    return VideoSource(f"stream:{safe}", cap, is_live=True, fps=cap.get(cv2.CAP_PROP_FPS) or 25.0)


def _open_file(path: Path) -> VideoSource:
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not decode video file: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps > 240 or fps <= 0:
        fps = 25.0
    return VideoSource(path.name, cap, is_live=False, fps=fps)


def open_source(source, cfg: PipelineConfig | None = None) -> VideoSource:
    """Open a source.

    ``source`` may be:
      * an ``int`` (or digit string) -> webcam index (e.g. 0)
      * ``"sample"`` / ``"demo"`` -> bundled sample clip (downloaded on demand)
      * an ``rtsp://``, ``rtmp://``, ``udp://``, ``http(s)://`` URL -> network stream
      * a path to a local video file (e.g. recorded drone footage)
    """
    if isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit()):
        return _open_webcam(int(source), cfg)

    if isinstance(source, Path):
        return _open_file(source)

    s = str(source).strip().strip('"')
    if s.lower() in ("sample", "demo"):
        return _open_file(ensure_sample())
    if s.lower() in SAMPLE_FILES:
        return _open_file(ensure_sample(s))
    if s.lower().startswith(("rtsp://", "rtmp://", "udp://", "http://", "https://")):
        return _open_stream(s)
    return _open_file(resolve_path(s))
