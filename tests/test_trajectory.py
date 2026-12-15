import pytest

from src.trajectory import Trajectory


def test_distance_and_speed_are_measured():
    tr = Trajectory(max_points=50, min_step_px=1.0, speed_window_s=1.0, speed_smooth=1, smoothing=1.0)
    for i in range(11):
        tr.add(100 + 10 * i, 50, i * 0.1)  # 100 px over 1 second -> 100 px/s
    assert tr.distance_px == pytest.approx(100.0, abs=1e-3)
    assert tr.current_speed == pytest.approx(100.0, rel=1e-3)
    assert len(tr.points) == 11
    assert tr.latest.x == pytest.approx(200.0)
    snap = tr.snapshot()
    assert snap[0] == (pytest.approx(100.0), pytest.approx(50.0), pytest.approx(0.0))


def test_min_step_filters_jitter():
    tr = Trajectory(min_step_px=5.0, speed_smooth=1, smoothing=1.0)
    tr.add(0, 0, 0.0)
    tr.add(1, 0, 0.1)
    tr.add(2, 0, 0.2)
    assert [p.x for p in tr.points] == [0.0]
    tr.add(8, 0, 0.3)
    assert [p.x for p in tr.points] == [0.0, 8.0]
    assert tr.distance_px == pytest.approx(8.0)


def test_max_points_bounds_trail_but_not_distance():
    tr = Trajectory(max_points=5, min_step_px=0.5, smoothing=1.0)
    for i in range(30):
        tr.add(i * 2, 0, i * 0.1)
    assert len(tr.points) == 5
    assert tr.points[-1].x == 58.0
    assert tr.distance_px == pytest.approx(58.0)


def test_ema_smoothing_reduces_jump():
    tr = Trajectory(min_step_px=0.1, speed_smooth=1, smoothing=0.5)
    tr.add(0, 0, 0.0)
    tr.add(10, 0, 0.1)  # smoothed x = 0.5 * 10 + 0.5 * 0 = 5
    assert tr.latest.x == pytest.approx(5.0)


def test_speed_goes_to_zero_when_standing_still():
    tr = Trajectory(min_step_px=1.0, speed_window_s=0.5, speed_smooth=1, smoothing=1.0)
    for i in range(11):
        tr.add(i * 10, 0, i * 0.1)
    moving_speed = tr.current_speed
    assert moving_speed == pytest.approx(100.0, rel=1e-2)
    t = 1.0
    for _ in range(15):
        t += 0.1
        tr.add(100, 0, t)  # no movement -> no new points
    assert tr.current_speed < 1e-6
    assert tr.distance_px == pytest.approx(100.0, abs=1e-3)


def test_time_never_moves_backwards():
    tr = Trajectory(min_step_px=0.5, smoothing=1.0)
    tr.add(0, 0, 5.0)
    tr.add(10, 0, 4.0)  # earlier timestamp gets clamped
    assert tr.points[-1].t >= 5.0
