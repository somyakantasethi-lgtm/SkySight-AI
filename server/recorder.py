"""Annotated-session recorder.

Writes frames to a browser-friendly H.264 MP4 through the system ``ffmpeg``
binary. If ffmpeg is unavailable, falls back to OpenCV's ``mp4v`` writer.
Frames are retimed to wall clock at a fixed output rate so a slow CPU run
still plays back at roughly real speed instead of a hyper-speed time-lapse.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


class VideoRecorder:
    def __init__(self, path: str | Path, size: tuple[int, int], fps: float = 10.0, crf: int = 24):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        width, height = int(size[0]), int(size[1])
        # yuv420p needs even dimensions
        self.width = max(2, width - width % 2)
        self.height = max(2, height - height % 2)
        self.fps = max(1, int(round(fps)))
        self._proc: subprocess.Popen | None = None
        self._writer: cv2.VideoWriter | None = None
        self._lock = threading.Lock()
        self._last_t: float | None = None
        self._frames_written = 0
        self._closed = False
        self.codec = "none"

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{self.width}x{self.height}", "-r", str(self.fps), "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path),
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                self.codec = "h264"
            except Exception as exc:  # pragma: no cover - depends on the host
                log.warning("ffmpeg recorder unavailable (%s); using OpenCV mp4v.", exc)
                self._proc = None

        if self._proc is None:
            self._writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (self.width, self.height)
            )
            self.codec = "mp4v" if self._writer.isOpened() else "none"

    @property
    def ok(self) -> bool:
        return self.codec != "none"

    def write(self, frame: np.ndarray) -> None:
        if self._closed or frame is None or not self.ok:
            return
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)

        now = time.monotonic()
        if self._last_t is None:
            copies = 1
        else:
            copies = int(round((now - self._last_t) * self.fps))
            copies = max(1, min(copies, self.fps * 3))
        self._last_t = now

        with self._lock:
            for _ in range(copies):
                try:
                    if self._proc is not None and self._proc.stdin is not None:
                        self._proc.stdin.write(frame.tobytes())
                    elif self._writer is not None:
                        self._writer.write(frame)
                    else:
                        return
                    self._frames_written += 1
                except (BrokenPipeError, OSError, ValueError) as exc:  # pragma: no cover
                    log.warning("Recorder write failed (%s); disabling video recording.", exc)
                    self._closed = True
                    return

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin is not None:
                        self._proc.stdin.close()
                    self._proc.wait(timeout=20)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            if self._writer is not None:
                try:
                    self._writer.release()
                except Exception:
                    pass
        if self._frames_written == 0 and self.path.exists():
            try:
                self.path.unlink()
            except OSError:
                pass

    @property
    def frames_written(self) -> int:
        return self._frames_written
