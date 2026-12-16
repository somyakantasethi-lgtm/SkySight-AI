# Build the SkySight AI Windows desktop app (one-folder PyInstaller build).
# Usage: powershell -ExecutionPolicy Bypass -File scripts\build_desktop.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    $python = Join-Path $root ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) { throw "Missing .venv - create it and install requirements-desktop.txt first." }

    # 1. Cache the models and sample clips so the app is usable offline.
    & $python -m scripts.run_cli --source sample --max-frames 1 --no-display --no-save 2>&1 | Out-Null

    # 2. Build the React dashboard if it is missing or stale.
    if (-not (Test-Path "frontend\dist\index.html")) {
        Write-Host "frontend/dist missing - run 'npm install && npm run build' in frontend/ first."
        exit 1
    }

    # 3. Icon + executable.
    & $python scripts\make_icon.py
    & $python -m PyInstaller skysight.spec --noconfirm --clean

    Write-Host ""
    Write-Host "Built: $root\dist\SkySight AI\SkySight AI.exe"
} finally {
    Pop-Location
}
