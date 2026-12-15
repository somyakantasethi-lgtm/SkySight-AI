"""Per-identity trajectory history, speed estimation and distance travelled."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class TrackPoint:
    x: float
    y: float
    t: float  # session timeline in seconds


class Trajectory:
    """Bounded, smoothed trail of an identity's centroid on screen.

    * Jitter is reduced with an exponential moving average on the centroid.
    * Trail points are stored only when the smoothed centroid moved at least
      ``min_step_px`` (keeps paths compact and speeds meaningful).
    * Speed (px/s) is average displacement over a short time window, then
      smoothed with a moving average.
    """

    def __init__(
        self,
        max_points: int = 80,
        min_step_px: float = 2.0,
        speed_window_s: float = 1.0,
        speed_smooth: int = 5,
        smoothing: float = 0.55,
    ):
        self.max_points = max(2, int(max_points))
        self.min_step_px = float(min_step_px)
        self.speed_window_s = float(speed_window_s)
        self.smoothing = float(smoothing)
        # Keep extra raw points so the speed window still works when the trail maxlen is small.
        self.points: deque[TrackPoint] = deque(maxlen=self.max_points)
        self._history: deque[TrackPoint] = deque(maxlen=240)
        self._speeds: deque[float] = deque(maxlen=max(1, int(speed_smooth)))
        self._smooth_xy: tuple[float, float] | None = None
        self.distance_px: float = 0.0
        self.current_speed: float = 0.0
        self.last_t: float | None = None

    # ------------------------------------------------------------------ #
    def add(self, x: float, y: float, t: float) -> bool:
        """Feed a new raw centroid. Returns True when a trail point was stored."""
        # Never move backwards in time (protects against mixed clocks).
        if self.last_t is not None and t < self.last_t:
            t = self.last_t
        self.last_t = t

        if self._smooth_xy is None:
            sx, sy = float(x), float(y)
        else:
            a = self.smoothing
            sx = a * float(x) + (1.0 - a) * self._smooth_xy[0]
            sy = a * float(y) + (1.0 - a) * self._smooth_xy[1]
        self._smooth_xy = (sx, sy)

        added = False
        if not self._history or math.hypot(sx - self._history[-1].x, sy - self._history[-1].y) >= self.min_step_px:
            if self._history:
                last = self._history[-1]
                self.distance_px += math.hypot(sx - last.x, sy - last.y)
            point = TrackPoint(sx, sy, t)
            self._history.append(point)
            self.points.append(point)
            added = True

        # Speed is refreshed on every frame (even when no new trail point was
        # stored) so a standing person's speed correctly decays towards zero.
        self._update_speed(sx, sy, t)
        return added

    def _update_speed(self, x: float, y: float, t: float) -> None:
        if not self._history:
            return
        window_start = t - self.speed_window_s
        reference = None
        for p in reversed(self._history):
            if p.t <= window_start:
                reference = p
                break
        if reference is None:
            # Not enough history yet: measure against the oldest stored point.
            reference = self._history[0]
        if reference.t < t:
            dist = math.hypot(x - reference.x, y - reference.y)
            self._speeds.append(dist / (t - reference.t))
            self.current_speed = sum(self._speeds) / len(self._speeds)

    # ------------------------------------------------------------------ #
    @property
    def latest(self) -> TrackPoint | None:
        return self.points[-1] if self.points else None

    def snapshot(self) -> list[tuple[float, float, float]]:
        """Lightweight copy for drawing / serialisation: list of (x, y, t)."""
        return [(p.x, p.y, p.t) for p in self.points]
