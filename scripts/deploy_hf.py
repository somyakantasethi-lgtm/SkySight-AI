"""Publish this project as a free Hugging Face Space (Streamlit SDK).

One-time setup
--------------
1. Create a (free) account at https://huggingface.co/join
2. Create a Write access token at https://huggingface.co/settings/tokens
3. Install the client and expose the token::

       pip install huggingface_hub
       $env:HF_TOKEN = "hf_xxxxxxxxxxxxxxxxx"     # PowerShell
       # export HF_TOKEN=hf_xxx                   # bash

Then run::

       python -m scripts.deploy_hf                       # Space = <your-username>/skysight-ai
       python -m scripts.deploy_hf --space my-name       # custom Space name
       python -m scripts.deploy_hf --private             # private Space

The Space page is https://huggingface.co/spaces/<owner>/<name>; the app itself
is served at https://<owner>-<name>.hf.space (first build takes a few minutes).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Hugging Face reads this YAML header from README.md to configure the Space.
SPACE_FRONT_MATTER = """---
title: SkySight AI
emoji: 🎯
colorFrom: indigo
colorTo: blue
sdk: streamlit
app_file: app.py
pinned: false
---

"""

# Only what the app needs at runtime - no virtualenv, weights, data, tests or .env.
INCLUDE_FILES = ["app.py", "config.yaml", "requirements.txt", "packages.txt", ".env.example", ".gitignore"]
INCLUDE_DIRS = ["src", "scripts", "db", ".streamlit"]


def stage_project(stage_dir: Path) -> None:
    for name in INCLUDE_FILES:
        shutil.copy2(ROOT / name, stage_dir / name)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.part", ".env", "deploy_hf.py")
    for name in INCLUDE_DIRS:
        shutil.copytree(ROOT / name, stage_dir / name, ignore=ignore)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if not readme.startswith("---"):
        readme = SPACE_FRONT_MATTER + readme
    (stage_dir / "README.md").write_text(readme, encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Deploy SkySight AI to Hugging Face Spaces")
    parser.add_argument("--space", default="skysight-ai", help="Space name, or 'owner/name' (default: skysight-ai)")
    parser.add_argument("--private", action="store_true", help="create a private Space instead of a public one")
    parser.add_argument("--token", default=None, help="Hugging Face write token (default: HF_TOKEN env var / saved login)")
    parser.add_argument("--stage-only", action="store_true", help="only build the upload folder, do not upload")
    args = parser.parse_args(argv)

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("huggingface_hub is not installed. Run:  pip install huggingface_hub")
        return 1

    token = args.token or os.getenv("HF_TOKEN") or None
    api = HfApi(token=token) if token else HfApi()

    stage_dir = Path(tempfile.mkdtemp(prefix="skysight_hf_"))
    try:
        stage_project(stage_dir)
        print(f"Staged {sum(1 for _ in stage_dir.rglob('*') if _.is_file())} files in {stage_dir}")
        if args.stage_only:
            return 0

        try:
            user = api.whoami()["name"]
        except Exception as exc:
            print("Not signed in to Hugging Face.\n"
                  "  1. Create a Write token at https://huggingface.co/settings/tokens\n"
                  "  2. Run:  $env:HF_TOKEN = \"hf_...\"   (or:  hf auth login)\n"
                  f"Details: {exc}")
            return 1

        space = args.space if "/" in args.space else f"{user}/{args.space}"
        api.create_repo(repo_id=space, repo_type="space", space_sdk="streamlit", private=args.private, exist_ok=True)
        print(f"Uploading to Hugging Face Space {space} ...")
        api.upload_folder(folder_path=str(stage_dir), repo_id=space, repo_type="space", commit_message="Deploy SkySight AI")
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    owner, name = space.split("/", 1)
    subdomain = f"{owner}-{name}".lower().replace("_", "-").replace(".", "-")
    print("\nDone! The Space is building now (first build usually takes 2-5 minutes).")
    print(f"  Space page : https://huggingface.co/spaces/{space}")
    print(f"  Live app   : https://{subdomain}.hf.space")
    print("\nNext: add SUPABASE_URL and SUPABASE_KEY under Space Settings -> Variables and secrets,")
    print("then restart the Space to store sessions in Supabase instead of the ephemeral local SQLite file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
