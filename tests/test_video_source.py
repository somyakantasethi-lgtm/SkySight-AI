import pytest

from src import video_source


class FakeCapture:
    def __init__(self, index: int):
        self.index = index
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self):
        return True, object()

    def set(self, prop, value):
        return True

    def get(self, prop):
        return 30

    def release(self) -> None:
        self.released = True


def test_list_webcams_reports_working_indices(monkeypatch):
    working = {0, 2}
    monkeypatch.setattr(video_source, "_try_open_camera", lambda i: FakeCapture(i) if i in working else None)
    assert video_source.list_webcams(4) == [0, 2]


def test_open_webcam_failure_suggests_available_index(monkeypatch):
    monkeypatch.setattr(video_source, "_try_open_camera", lambda i: FakeCapture(i) if i == 0 else None)
    with pytest.raises(RuntimeError) as excinfo:
        video_source._open_webcam(1, None)
    message = str(excinfo.value)
    assert "Could not open webcam 1" in message
    assert "pick index 0" in message


def test_open_webcam_failure_without_cameras(monkeypatch):
    monkeypatch.setattr(video_source, "_try_open_camera", lambda i: None)
    with pytest.raises(RuntimeError) as excinfo:
        video_source._open_webcam(0, None)
    assert "No camera answered" in str(excinfo.value)


def test_open_source_digit_string_uses_webcam(monkeypatch):
    cam = FakeCapture(0)
    monkeypatch.setattr(video_source, "_try_open_camera", lambda i: cam if i == 0 else None)
    src = video_source.open_source("0", None)
    assert src.label == "webcam:0"
    assert src.is_live is True
    src.close()
    assert cam.released
