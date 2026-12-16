"""Run the SkySight AI web app (FastAPI + built React frontend).

    python -m scripts.run_web                  # http://localhost:8000
    python -m scripts.run_web --port 9000
    python -m scripts.run_web --reload         # backend development

The React frontend is served from ``frontend/dist`` once built with::

    cd frontend && npm install && npm run build
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the SkySight AI web app")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument("--reload", action="store_true", help="auto-reload the backend on code changes")
    args = parser.parse_args(argv)

    dist = ROOT / "frontend" / "dist" / "index.html"
    if not dist.is_file():
        print(
            "! frontend/dist not found - the API will run, but the UI needs a build:\n"
            "    cd frontend\n"
            "    npm install\n"
            "    npm run build\n"
        )
    print(f"SkySight AI -> http://localhost:{args.port}")
    uvicorn.run(
        "server.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        reload_dirs=[str(ROOT / "server"), str(ROOT / "src")] if args.reload else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
