from pathlib import Path

import pytest

from src.config import available_gpu, load_config, project_root, resolve_device, resolve_path


def test_profiles_have_expected_defaults():
    webcam = load_config("webcam")
    assert webcam.profile == "webcam"
    assert webcam.model_path == "yolo11n.pt"
    assert webcam.tracker == "bytetrack.yaml"
    assert webcam.imgsz == 640
    assert webcam.reid.enabled is True
    assert webcam.reid.classes == ["person"]
    assert webcam.storage.sqlite_path == "data/skysight.db"

    aerial = load_config("aerial")
    assert aerial.profile == "aerial"
    assert aerial.conf < webcam.conf
    assert aerial.imgsz > webcam.imgsz
    assert aerial.reid.min_box_height < webcam.reid.min_box_height
    assert aerial.trajectory.max_points > webcam.trajectory.max_points
    # Unspecified values are inherited from defaults.
    assert aerial.model_path == webcam.model_path
    assert aerial.storage.enabled == webcam.storage.enabled


def test_overrides_merge_nested_sections():
    cfg = load_config(
        "aerial",
        overrides={"conf": 0.42, "reid": {"threshold": 0.7, "enabled": False}, "storage": {"enabled": False}},
    )
    assert cfg.conf == 0.42
    assert cfg.reid.threshold == 0.7 and cfg.reid.enabled is False
    assert cfg.reid.min_box_height == 14  # profile value survives a partial reid override
    assert cfg.storage.enabled is False
    assert cfg.storage.sqlite_path == "data/skysight.db"
    # The module-level config object must not be mutated by overrides.
    assert load_config("aerial").reid.threshold == 0.50


def test_unknown_profile_raises():
    with pytest.raises(ValueError):
        load_config("space-telescope")


def test_resolve_device_explicit_and_auto():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda:1") == "cuda:1"
    assert resolve_device("auto") in ("cpu", "cuda:0", "mps")


def test_default_device_is_cpu():
    for profile in ("webcam", "aerial"):
        cfg = load_config(profile)
        assert cfg.device == "cpu"
        assert resolve_device(cfg.device) == "cpu"


def test_available_gpu_returns_string_or_none():
    gpu = available_gpu()
    assert gpu is None or gpu.startswith("cuda") or gpu == "mps"


def test_resolve_device_auto_uses_available_gpu(monkeypatch):
    import src.config as config

    monkeypatch.setattr(config, "available_gpu", lambda: "cuda:0")
    assert config.resolve_device("auto") == "cuda:0"
    monkeypatch.setattr(config, "available_gpu", lambda: None)
    assert config.resolve_device("auto") == "cpu"
    # Explicit selections always win over auto detection.
    assert config.resolve_device("mps") == "mps"


def test_project_root_override_redirects_relative_paths(tmp_path, monkeypatch):
    """The desktop app points SKYSIGHT_ROOT at its per-user data folder."""
    monkeypatch.setenv("SKYSIGHT_ROOT", str(tmp_path))
    assert project_root() == tmp_path.resolve()
    assert resolve_path("data/skysight.db") == tmp_path.resolve() / "data" / "skysight.db"
    assert resolve_path(Path("models/weights")) == tmp_path.resolve() / "models" / "weights"
    assert resolve_path("C:/absolute/path.mp4").is_absolute()
