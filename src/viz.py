"""OpenCV drawing helpers: boxes, persistent IDs, fading trails and a HUD."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np

from .tracker import FrameResult

# Vivid BGR colours; each identity gets a stable colour derived from its UUID.
PALETTE: list[tuple[int, int, int]] = [
    (71, 99, 255), (50, 205, 50), (0, 215, 255), (255, 144, 30), (238, 130, 238),
    (209, 206, 0), (0, 140, 255), (50, 205, 154), (180, 105, 255), (204, 209, 72),
    (219, 112, 147), (60, 20, 220), (255, 191, 0), (0, 165, 255), (0, 255, 127),
    (193, 182, 255),
]


def color_for(identity_id: str) -> tuple[int, int, int]:
    digest = hashlib.blake2b(identity_id.encode("utf-8"), digest_size=8).digest()
    return PALETTE[digest[0] % len(PALETTE)]


def _label_for(obj, show_speed: bool = False) -> str:
    name = obj.short_id if obj.class_name == "person" else f"{obj.class_name[:6]}:{obj.short_id}"
    label = f"{name} {obj.confidence:.2f}"
    if obj.reidentified:
        label += " REID"
    if show_speed:
        label += f" {obj.speed:.0f}px/s"
    return label


def draw_overlay(
    frame: np.ndarray,
    result: FrameResult,
    show_trails: bool = True,
    show_hud: bool = True,
    show_speed: bool = False,
) -> np.ndarray:
    """Return a copy of ``frame`` annotated with trails, boxes, IDs and a HUD."""
    out = frame.copy()
    h, w = out.shape[:2]
    k = max(0.55, min(1.6, min(w, h) / 900.0))
    thick = max(1, int(round(2 * k)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5 * k
    font_th = max(1, int(round(1.2 * k)))

    # ---- trails (oldest segment dim & thin, newest bright & thick) ------
    if show_trails:
        for uid, pts in result.trails.items():
            if len(pts) < 2:
                continue
            base = color_for(uid)
            n = len(pts)
            for i in range(1, n):
                alpha = i / (n - 1)
                shade = 0.3 + 0.7 * alpha
                col = (int(base[0] * shade), int(base[1] * shade), int(base[2] * shade))
                p1 = (int(round(pts[i - 1][0])), int(round(pts[i - 1][1])))
                p2 = (int(round(pts[i][0])), int(round(pts[i][1])))
                cv2.line(out, p1, p2, col, max(1, int(round((1 + 2 * alpha) * k))), cv2.LINE_AA)
            cv2.circle(out, (int(round(pts[-1][0])), int(round(pts[-1][1]))), max(2, int(round(3 * k))), base, -1, cv2.LINE_AA)

    # ---- boxes + labels -------------------------------------------------
    for obj in result.objects:
        col = color_for(obj.identity_id)
        x1, y1, x2, y2 = (int(round(v)) for v in obj.bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)
        label = _label_for(obj, show_speed=show_speed)
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_th)
        pad = max(3, int(round(4 * k)))
        box_h = th + baseline + 2 * pad
        top = y1 - box_h
        if top < 0:  # keep the label visible for objects at the top edge
            top = y1
        right = min(w - 1, x1 + tw + 2 * pad)
        cv2.rectangle(out, (x1, top), (right, top + box_h), col, -1, cv2.LINE_AA)
        cv2.putText(out, label, (x1 + pad, top + pad + th), font, font_scale, (15, 15, 15), font_th, cv2.LINE_AA)

    # ---- HUD --------------------------------------------------------------
    if show_hud:
        text = (
            f"FPS {result.fps:4.1f}  |  active {result.active_objects}  |  "
            f"IDs {result.total_identities}  |  REID {result.reid_matches}  |  {result.latency_ms:.0f} ms"
        )
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_th)
        bar_h = th + baseline + 2 * max(4, int(round(6 * k)))
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (min(w, tw + 24), bar_h + 8), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.55, out, 0.45, 0.0, out)
        cv2.putText(out, text, (12, 8 + th + 2), font, font_scale, (240, 240, 240), font_th, cv2.LINE_AA)

    return out
