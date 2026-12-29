"""Generate crisp zero-radius Swiss-instrument application icons (assets/icon.png & icon.ico)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw


def generate_icons() -> None:
    root = Path(__file__).resolve().parent.parent
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    # Option A — RETICLE CURVE (supersampled 512 -> 256 for razor-sharp edges)
    sz = 512
    ink = (22, 22, 20, 255)
    paper = (243, 241, 235, 255)
    slate = (112, 108, 99, 255)
    vermilion = (209, 56, 21, 255)

    hi = Image.new("RGBA", (sz, sz), ink)
    draw = ImageDraw.Draw(hi)

    # Outer bone hairline frame (strict 90-degree corners)
    draw.rectangle([16, 16, sz - 17, sz - 17], outline=paper, width=8)

    # Crisp L-axes with inward scientific ticks
    draw.line([(92, 74), (92, 424)], fill=slate, width=8)
    draw.line([(84, 416), (438, 416)], fill=slate, width=8)
    for t in (156, 242, 328):
        draw.line([(92, t), (112, t)], fill=slate, width=6)
    for t in (180, 270, 360):
        draw.line([(t, 416), (t, 396)], fill=slate, width=6)

    # Precision curve path in archival paper bone
    pts = [(108, 372), (168, 304), (228, 176), (294, 234), (364, 146), (426, 108)]
    draw.line(pts, fill=paper, width=20, joint="curve")

    # 4 sharp square vermilion stolen data dots
    for cx, cy in (pts[0], pts[2], pts[4], pts[5]):
        r = 24
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=vermilion, outline=ink, width=6)

    img = hi.resize((256, 256), Image.Resampling.LANCZOS)

    png_path = assets / "icon.png"
    ico_path = assets / "icon.ico"
    icns_path = assets / "icon.icns"
    img.save(png_path, format="PNG")
    img.save(ico_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    hi.save(
        icns_path,
        format="ICNS",
        sizes=[(512, 512), (256, 256), (128, 128), (64, 64), (32, 32), (16, 16)],
    )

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

    print(f"Generated {png_path}, {ico_path}, {icns_path}, and crisp UI arrows")


if __name__ == "__main__":
    generate_icons()
