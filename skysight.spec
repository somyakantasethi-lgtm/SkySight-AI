# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the SkySight AI desktop app (one-folder build).

Build with:
    python -m PyInstaller skysight.spec --noconfirm --clean

Output: dist/SkySight AI/SkySight AI.exe
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs, copy_metadata

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "config.yaml"), "."),
    (str(ROOT / "frontend" / "dist"), "frontend/dist"),
    (str(ROOT / "models" / "weights"), "models/weights"),
    (str(ROOT / "data" / "samples"), "data/samples"),
    (str(ROOT / "db" / "schema.sql"), "db"),
]

binaries = []
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "webview.platforms.edgechromium",
    "clr",
    "pythonnet",
    "clr_loader",
    "lap",
    "torchvision.ops",
    "torchvision.models",
    "ultralytics",
    "ultralytics.trackers.byte_tracker",
    "PIL._tkinter_finder",
]

# ultralytics ships YAML configs (trackers, models) that must be on disk.
for package in ("ultralytics", "webview", "pythonnet", "clr_loader", "uvicorn"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

datas += collect_data_files("torch", includes=["**/*.json", "**/*.yaml", "**/*.txt"])
binaries += collect_dynamic_libs("torch")
binaries += collect_dynamic_libs("torchvision")

for distribution in ("fastapi", "starlette", "pydantic", "ultralytics", "torch", "torchvision"):
    try:
        datas += copy_metadata(distribution)
    except Exception:
        pass

a = Analysis(
    [str(ROOT / "desktop" / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "pytest", "streamlit", "IPython", "notebook", "tensorboard"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SkySight AI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "build" / "icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SkySight AI",
)
