"""Generate build/icon.ico for the desktop app (no external assets needed)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path("build/icon.ico")
SIZE = 256


def rounded(size: int) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, size - 1, size - 1), radius=int(size * 0.22), fill=(11, 18, 32, 255))

    center = size / 2
    outer = size * 0.34
    for i in range(int(size * 0.09), 0, -1):
        alpha = int(90 * (i / (size * 0.09)))
        draw.ellipse(
            (center - outer - i, center - outer - i, center + outer + i, center + outer + i),
            outline=(56, 189, 248, alpha),
            width=1,
        )
    draw.ellipse(
        (center - outer, center - outer, center + outer, center + outer),
        outline=(56, 189, 248, 255),
        width=int(size * 0.045),
    )
    draw.ellipse(
        (center - outer * 0.32, center - outer * 0.32, center + outer * 0.32, center + outer * 0.32),
        fill=(129, 140, 248, 255),
    )
    return image


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    base = rounded(SIZE)
    base.save(OUT, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
