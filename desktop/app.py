"""SkySight AI desktop launcher.

Starts the FastAPI backend on a free localhost port and shows the built React
dashboard inside a native window (Edge WebView2 through pywebview). Everything
runs offline: models, sample clips and the SQLite database live in a per-user
folder so the packaged app never needs a terminal or an internet connection.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

APP_NAME = "SkySight AI"
HOME_ENV = "SKYSIGHT_HOME"
DEFAULT_SIZE = (1500, 960)


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def bundle_root() -> Path:
    """Folder that holds the bundled (read-only) resources."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent


def data_home() -> Path:
    """Writable per-user folder for the database, recordings and uploads."""
    override = os.environ.get(HOME_ENV)
    if override:
        return Path(override).expanduser().resolve()
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME") or str(Path.home())
    return Path(base) / APP_NAME


def _seed(src: Path, dst: Path) -> None:
    if src.is_file() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def prepare_environment() -> tuple[Path, Path]:
    """Seed config/models/samples into the user folder and point the app at it."""
    resources = bundle_root()
    home = data_home()
    home.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("SKYSIGHT_ROOT", str(home))
    os.environ.setdefault("SKYSIGHT_FRONTEND", str(resources / "frontend" / "dist"))
    # Keep optional tooling caches inside the app folder instead of the user profile.
    os.environ.setdefault("YOLO_CONFIG_DIR", str(home / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(home / "matplotlib"))

    _seed(resources / "config.yaml", home / "config.yaml")
    for weights in (resources / "models" / "weights").glob("*"):
        _seed(weights, home / "models" / "weights" / weights.name)
    for clip in (resources / "data" / "samples").glob("*.mp4"):
        _seed(clip, home / "data" / "samples" / clip.name)
    for folder in ("recordings", "uploads"):
        (home / "data" / folder).mkdir(parents=True, exist_ok=True)

    # ultralytics writes settings/plots here; make sure the folders exist.
    (home / "ultralytics").mkdir(exist_ok=True)
    return resources, home


def setup_logging(home: Path) -> Path:
    """Send stdout/stderr to a log file (the packaged app has no console)."""
    log_dir = home / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "desktop.log"
    if getattr(sys, "frozen", False) and sys.stdout is None:
        stream = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stdout = stream
        sys.stderr = stream
    return log_path


# --------------------------------------------------------------------------- #
# Server
# --------------------------------------------------------------------------- #
def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_server(port: int, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/api/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("The SkySight AI backend did not start in time.")


def start_server(port: int):
    import uvicorn

    from server.main import app

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
        ws_ping_interval=20,
        ws_ping_timeout=30,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="skysight-api", daemon=True)
    thread.start()
    return server


def error_dialog(message: str) -> None:
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, f"{APP_NAME} - startup error", 0x10)
            return
        except Exception:
            pass
    print(message, file=sys.stderr)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"{APP_NAME} desktop app")
    parser.add_argument("--browser", action="store_true", help="open the default browser instead of a native window")
    parser.add_argument("--port", type=int, default=0, help="fixed backend port (default: pick a free one)")
    parser.add_argument("--no-window", action="store_true", help="start the backend only")
    args = parser.parse_args(argv)

    resources, home = prepare_environment()
    setup_logging(home)

    port = args.port or free_port()
    server = None
    try:
        server = start_server(port)
        wait_for_server(port)
        url = f"http://127.0.0.1:{port}/"
        print(f"{APP_NAME} running at {url} (data: {home})", flush=True)

        if args.no_window:
            while True:
                time.sleep(1)

        if args.browser or os.environ.get("SKYSIGHT_BROWSER") == "1":
            webbrowser.open(url)
            while True:
                time.sleep(1)

        import webview

        window = webview.create_window(
            APP_NAME,
            url,
            width=DEFAULT_SIZE[0],
            height=DEFAULT_SIZE[1],
            min_size=(1024, 680),
            background_color="#060a13",
            text_select=False,
        )

        def on_loaded() -> None:
            print("[desktop] dashboard loaded in the app window", flush=True)

        def on_closing() -> None:
            print("[desktop] window closing, shutting down", flush=True)

        if window is not None:
            window.events.loaded += on_loaded
            window.events.closing += on_closing

        webview.start()
        return 0
    except Exception as exc:  # pragma: no cover - desktop only
        traceback.print_exc()
        error_dialog(
            f"{APP_NAME} could not start.\n\n{exc}\n\n"
            f"Log file: {home / 'logs' / 'desktop.log'}"
        )
        return 1
    finally:
        try:
            from server.live import manager

            manager.stop()
        except Exception:
            pass
        if server is not None:
            server.should_exit = True
            time.sleep(0.4)


if __name__ == "__main__":
    raise SystemExit(main())
