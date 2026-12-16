"""One-off helper: vendor the Google fonts used by the dashboard into frontend/public/fonts."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

CSS_URL = (
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800"
    "&family=JetBrains+Mono:wght@400;500&display=swap"
)
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
OUT = Path("frontend/public/fonts")
OUT.mkdir(parents=True, exist_ok=True)

req = urllib.request.Request(CSS_URL, headers={"User-Agent": UA})
css = urllib.request.urlopen(req, timeout=60).read().decode()

blocks = re.findall(r"/\*\s*([\w-]+)\s*\*/\s*(@font-face\s*\{.*?\})", css, re.S)
latin = [(subset, block) for subset, block in blocks if subset == "latin"]
if not latin:
    raise SystemExit("no latin blocks found")

rules: list[str] = []
for _subset, block in latin:
    family = re.search(r"font-family:\s*'([^']+)'", block).group(1)
    weight = re.search(r"font-weight:\s*(\d+)", block).group(1)
    url = re.search(r"url\((https://[^)]+\.woff2)\)", block).group(1)
    slug = family.lower().replace(" ", "-")
    name = f"{slug}-{weight}.woff2"
    target = OUT / name
    if not target.exists():
        data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60).read()
        target.write_bytes(data)
        print(f"downloaded {name} ({len(data) / 1024:.0f} KB)")
    block = block.replace(url, f"/fonts/{name}")
    block = block.replace("font-display: swap;", "font-display: swap;")
    rules.append(block)

(Path("frontend") / "fonts.css").write_text("\n".join(rules) + "\n", encoding="utf-8")
print(f"wrote {len(rules)} @font-face rules to frontend/fonts.css")
