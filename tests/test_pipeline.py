"""Pipeline integration tests using a scripted fake detector (no YOLO download)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.config import PipelineConfig, ReidConfig, TrajectoryConfig
from src.reid import ColorHistogramEmbedder, build_embedder
from src.tracker import VisionPipeline
from src.viz import color_for, draw_overlay


class FakeBoxes:
    def __init__(self, dets):
        # dets: list of (x1, y1, x2, y2, conf, cls_id, track_id)
        self.xyxy = torch.tensor([[d[0], d[1], d[2], d[3]] for d in dets], dtype=torch.float32)
        self.conf = torch.tensor([d[4] for d in dets], dtype=torch.float32)
        self.cls = torch.tensor([d[5] for d in dets], dtype=torch.float32)
        self.id = torch.tensor([d[6] for d in dets], dtype=torch.float32)

    def __len__(self):
        return len(self.conf)


class FakeModel:
    """Returns pre-scripted detections for each ``track()`` call."""

    NAMES = {0: "person", 2: "car"}

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def track(self, **kwargs):
        spec = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        boxes = FakeBoxes(spec) if spec else None
        return [SimpleNamespace(names=self.NAMES, boxes=boxes)]


def make_pipe(script):
    cfg = PipelineConfig(
        reid=ReidConfig(model="does-not-exist", threshold=0.5, ttl_s=10.0, ema=0.85, min_box_height=20, color_fallback=True),
        trajectory=TrajectoryConfig(max_points=20, min_step_px=1.0, speed_window_s=1.0, speed_smooth=1),
    )
    pipe = VisionPipeline(cfg)
    pipe.model = FakeModel(script)
    pipe.embedder = build_embedder(cfg.reid, device="cpu")  # falls back to colour histogram
    assert isinstance(pipe.embedder, ColorHistogramEmbedder)
    pipe._loaded = True
    return pipe


def make_frame():
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    frame[100:220, 60:170] = (30, 30, 220)  # a red "person" region for both tracks
    return frame


def test_fallback_embedder_handles_unknown_osnet_model():
    emb = build_embedder(ReidConfig(enabled=True, model="not-a-real-model", color_fallback=True))
    assert isinstance(emb, ColorHistogramEmbedder)


def test_pipeline_reidentifies_person_after_track_loss():
    script = [
        [(80, 100, 140, 220, 0.9, 0, 1)],   # frame 0: track 1
        [(84, 100, 144, 220, 0.9, 0, 1)],   # frame 1: track 1 moves 4 px
        [(90, 100, 150, 220, 0.9, 0, 5)],   # frame 2: ByteTrack gave up -> new track 5, same person
    ]
    pipe = make_pipe(script)
    frame = make_frame()

    r0 = pipe.process_frame(frame, 0.0)
    assert r0.active_objects == 1 and r0.total_identities == 1 and r0.reid_matches == 0
    obj0 = r0.objects[0]
    assert obj0.class_name == "person" and obj0.track_id == 1 and not obj0.reidentified

    r1 = pipe.process_frame(frame, 1.0)
    obj1 = r1.objects[0]
    assert obj1.identity_id == obj0.identity_id and obj1.track_id == 1
    assert r1.total_identities == 1 and r1.reid_matches == 0

    r2 = pipe.process_frame(frame, 2.0)
    obj2 = r2.objects[0]
    assert obj2.track_id == 5
    assert obj2.identity_id == obj0.identity_id  # persistent UUID survived the track loss
    assert obj2.reidentified and obj2.reid_score is not None and obj2.reid_score >= 0.5
    assert r2.total_identities == 1 and r2.reid_matches == 1
    assert r2.class_counts == {"person": 1}
    assert r2.active_objects == 1

    trail = r2.trails[obj0.identity_id]
    assert len(trail) == 3
    xs = [p[0] for p in trail]
    # EMA (alpha=0.55) of raw centroids 110 -> 114 -> 120
    assert xs == pytest.approx([110.0, 112.2, 116.49], abs=0.05)
    traj = pipe.trajectories[obj0.identity_id]
    assert traj.distance_px == pytest.approx(6.49, abs=0.05)

    summary = pipe.summary()
    assert summary["frames_processed"] == 3
    assert summary["total_identities"] == 1 and summary["reid_matches"] == 1

    rows = pipe.identity_rows()
    assert rows[0]["status"] == "active" and rows[0]["reid_hits"] == 1 and rows[0]["segments"] == 2


def test_pipeline_handles_empty_frames_and_non_reid_classes():
    script = [
        [(200, 100, 260, 160, 0.8, 2, 3)],  # a car: track 3 -> own UUID
        [],                                  # nothing detected -> track released
        [(200, 100, 260, 160, 0.8, 2, 9)],  # car again with a new ByteTrack id: no ReID for cars
    ]
    pipe = make_pipe(script)
    frame = make_frame()
    r0 = pipe.process_frame(frame, 0.0)
    assert r0.objects[0].class_name == "car" and r0.total_identities == 1
    r1 = pipe.process_frame(frame, 0.5)
    assert r1.active_objects == 0 and r1.objects == [] and r1.total_identities == 1
    r2 = pipe.process_frame(frame, 1.0)
    assert r2.objects[0].track_id == 9
    assert r2.objects[0].identity_id != r0.objects[0].identity_id
    assert r2.total_identities == 2 and r2.reid_matches == 0


def test_overlay_draws_without_changing_input_frame():
    script = [[(80, 100, 140, 220, 0.9, 0, 1)]]
    pipe = make_pipe(script)
    frame = make_frame()
    original = frame.copy()
    result = pipe.process_frame(frame, 0.0)
    out = draw_overlay(frame, result, show_trails=True, show_hud=True, show_speed=True)
    assert out.shape == frame.shape and out.dtype == frame.dtype
    assert np.array_equal(frame, original)  # drawing works on a copy
    assert not np.array_equal(out[100:220, 80:140], original[100:220, 80:140])  # box was drawn
    assert color_for(result.objects[0].identity_id) == color_for(result.objects[0].identity_id)
