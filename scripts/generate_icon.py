"""Generate crisp zero-radius Swiss-instrument application icons (assets/icon.png & icon.ico)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw


def generate_icons() -> None:
    root = Path(__file__).resolve().parent.parent
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    size = 256
    img = Image.new("RGBA", (size, size), (22, 22, 20, 255))  # Carbon obsidian square
    draw = ImageDraw.Draw(img)

    # Outer 4px bone hairline frame (strict 90-degree corners!)
    draw.rectangle([8, 8, size - 9, size - 9], outline=(243, 241, 235, 255), width=4)

    # Subtle internal architectural crosshair axes
    draw.line([(48, 36), (48, 212)], fill=(120, 117, 108, 255), width=4)
    draw.line([(44, 208), (220, 208)], fill=(120, 117, 108, 255), width=4)

    # Precision curve path in bone white
    pts = [
        (56, 188),
        (84, 152),
        (114, 92),
        (146, 118),
        (180, 74),
        (212, 56),
    ]
    draw.line(pts, fill=(243, 241, 235, 255), width=10)

    # Sharp square vermilion stolen data dots
    vermilion = (209, 56, 21, 255)
    for cx, cy in (pts[0], pts[2], pts[4], pts[5]):
        r = 12
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=vermilion, outline=(22, 22, 20, 255), width=3)

    png_path = assets / "icon.png"
    ico_path = assets / "icon.ico"
    img.save(png_path, format="PNG")
    img.save(ico_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])

    # Crisp 9x6 geometric arrows for flat comboboxes & spinboxes
    ink = (22, 22, 20, 255)
    down = Image.new("RGBA", (9, 6), (0, 0, 0, 0))
    dd = ImageDraw.Draw(down)
    dd.polygon([(1, 1), (7, 1), (4, 5)], fill=ink)
    down.save(assets / "arrow_down.png", format="PNG")

    up = Image.new("RGBA", (9, 6), (0, 0, 0, 0))
    ud = ImageDraw.Draw(up)
    ud.polygon([(4, 0), (7, 4), (1, 4)], fill=ink)
    up.save(assets / "arrow_up.png", format="PNG")

    print(f"Generated {png_path}, {ico_path}, and crisp UI arrows")


if __name__ == "__main__":
    generate_icons()
