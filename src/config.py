"""Typed configuration loaded from ``config.yaml`` with profile support."""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def project_root() -> Path:
    """Directory that holds ``config.yaml``, ``data/`` and ``models/``.

    ``SKYSIGHT_ROOT`` wins (the desktop build points it at a per-user folder),
    then the executable folder when frozen, then the source checkout.
    """
    override = os.environ.get("SKYSIGHT_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return ROOT


def default_config_path() -> Path:
    root = project_root()
    candidate = root / "config.yaml"
    return candidate if candidate.is_file() else ROOT / "config.yaml"


DEFAULT_CONFIG_PATH = default_config_path()



@dataclass
class ReidConfig:
    enabled: bool = True
    model: str = "osnet_x0_25_msmt17"
    threshold: float = 0.55
    ttl_s: float = 30.0
    ema: float = 0.85
    classes: list[str] = field(default_factory=lambda: ["person"])
    min_box_height: int = 40
    weights_dir: str = "models/weights"
    color_fallback: bool = True


@dataclass
class TrajectoryConfig:
    max_points: int = 80
    min_step_px: float = 2.0
    speed_window_s: float = 1.0
    speed_smooth: int = 5


@dataclass
class StorageConfig:
    enabled: bool = True
    every_n_frames: int = 5
    flush_interval_s: float = 2.0
    sqlite_path: str = "data/skysight.db"


@dataclass
class PipelineConfig:
    profile: str = "webcam"
    model_path: str = "yolo11n.pt"
    tracker: str = "bytetrack.yaml"
    device: str = "cpu"
    conf: float = 0.30
    iou: float = 0.50
    imgsz: int = 640
    classes: list[int] | None = None
    camera_width: int | None = 1280
    camera_height: int | None = 720
    reid: ReidConfig = field(default_factory=ReidConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)


def resolve_path(path: str | Path) -> Path:
    """Resolve relative paths against the active project root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else project_root() / p


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(
    profile: str = "webcam",
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> PipelineConfig:
    """Load the YAML config, apply the selected profile and optional overrides.

    ``overrides`` mirrors the YAML structure (nested dicts for reid/trajectory/storage).
    """
    cfg_path = Path(path) if path else default_config_path()
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    merged = _deep_merge(raw.get("defaults", {}), {})
    profiles = raw.get("profiles", {})
    if profile not in profiles:
        raise ValueError(f"Unknown profile '{profile}'. Available: {sorted(profiles)}")
    merged = _deep_merge(merged, profiles[profile])
    if overrides:
        merged = _deep_merge(merged, overrides)

    reid = ReidConfig(**merged.pop("reid", {}))
    trajectory = TrajectoryConfig(**merged.pop("trajectory", {}))
    storage = StorageConfig(**merged.pop("storage", {}))
    merged["profile"] = profile
    return PipelineConfig(reid=reid, trajectory=trajectory, storage=storage, **merged)


def available_gpu() -> str | None:
    """Return the best GPU accelerator available to torch (CUDA or Apple MPS), or None."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return None


def resolve_device(preference: str = "auto") -> str:
    """Resolve a device preference: explicit values win, ``auto`` picks GPU > CPU."""
    pref = (preference or "auto").lower()
    if pref != "auto":
        return pref
    return available_gpu() or "cpu"


def device_label(device: str) -> str:
    """Human friendly device name, e.g. ``CUDA - NVIDIA RTX 4060``."""
    if device.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                idx = int(device.split(":")[1]) if ":" in device else 0
                return f"CUDA - {torch.cuda.get_device_name(idx)}"
        except Exception:
            pass
        return device.upper()
    if device == "mps":
        return "Apple MPS"
    return "CPU" + (f" ({device})" if device not in ("cpu", "") else "")
