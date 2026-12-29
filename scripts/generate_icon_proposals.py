"""Generate 4 distinct zero-AI-slop Swiss-instrument icon proposals for dotstealer.

Outputs individual 256x256 PNGs (plus .ico) into `assets/icon_proposals/` and a
labeled 2x2 comparison contact sheet into the conversation artifact directory.
"""

from __future__ import annotations

from pathlib import Path
import shutil
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "icon_proposals"
ARTIFACT_DIR = Path(r"C:\Users\pc\.gemini\antigravity\brain\75b354b6-470c-4c6f-b7bb-b91843d2795d")

INK = (22, 22, 20, 255)
PAPER = (243, 241, 235, 255)
ALABASTER = (250, 249, 245, 255)
RULE = (182, 177, 166, 255)
SLATE = (112, 108, 99, 255)
VERMILION = (209, 56, 21, 255)
VERDIGRIS = (14, 110, 88, 255)


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    fp = ROOT / "assets" / "fonts" / name
    return ImageFont.truetype(str(fp), size)


def make_option_a(sz: int = 512) -> Image.Image:
    """Option A — RETICLE CURVE: Obsidian square, crisp axes, rising bone curve, vermilion square dots."""
    img = Image.new("RGBA", (sz, sz), INK)
    d = ImageDraw.Draw(img)

    # Outer hairline frame
    d.rectangle([16, 16, sz - 17, sz - 17], outline=PAPER, width=8)
    # L-axes
    d.line([(92, 74), (92, 424)], fill=SLATE, width=8)
    d.line([(84, 416), (438, 416)], fill=SLATE, width=8)
    # Subtle axis ticks
    for t in (156, 242, 328):
        d.line([(92, t), (112, t)], fill=SLATE, width=6)
    for t in (180, 270, 360):
        d.line([(t, 416), (t, 396)], fill=SLATE, width=6)

    # Bold scientific curve
    pts = [(108, 372), (168, 304), (228, 176), (294, 234), (364, 146), (426, 108)]
    d.line(pts, fill=PAPER, width=20, joint="curve")

    # 4 sharp vermilion stolen data squares
    for cx, cy in (pts[0], pts[2], pts[4], pts[5]):
        r = 24
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=VERMILION, outline=INK, width=6)

    return img.resize((256, 256), Image.Resampling.LANCZOS)


def make_option_b(sz: int = 512) -> Image.Image:
    """Option B — VERMILION TARGET: Signal vermilion field, bold ink wave, alabaster peak crosshair."""
    img = Image.new("RGBA", (sz, sz), VERMILION)
    d = ImageDraw.Draw(img)

    # Architectural inner border
    d.rectangle([20, 20, sz - 21, sz - 21], outline=INK, width=10)

    # Stark oscilloscope/scientific pulse curve in deep carbon ink
    pts = [
        (56, 344),
        (132, 336),
        (188, 286),
        (246, 148),
        (308, 294),
        (372, 244),
        (454, 236),
    ]
    d.line(pts, fill=INK, width=26, joint="curve")

    # Precision alabaster reticle locked onto the main peak (246, 148)
    px, py = 246, 148
    # Full crosshair hairlines
    d.line([(px, 44), (px, py - 44)], fill=ALABASTER, width=8)
    d.line([(px, py + 44), (px, 468)], fill=ALABASTER, width=8)
    d.line([(44, py), (px - 44, py)], fill=ALABASTER, width=8)
    d.line([(px + 44, py), (468, py)], fill=ALABASTER, width=8)

    # Target square bracket around peak + stolen square dot
    r = 44
    d.rectangle([px - r, py - r, px + r, py + r], outline=ALABASTER, width=10)
    d.rectangle([px - 16, py - 16, px + 16, py + 16], fill=ALABASTER)

    return img.resize((256, 256), Image.Resampling.LANCZOS)


def make_option_c(sz: int = 512) -> Image.Image:
    """Option C — DRAFTING TABLE: Archival bone paper, fine grid, bold ink curve, vermilion stolen point."""
    img = Image.new("RGBA", (sz, sz), PAPER)
    d = ImageDraw.Draw(img)

    # Subtle drafting grid
    for g in range(96, 448, 64):
        d.line([(g, 32), (g, 480)], fill=(214, 210, 200, 255), width=4)
        d.line([(32, g), (480, g)], fill=(214, 210, 200, 255), width=4)

    # Strong carbon architectural border
    d.rectangle([14, 14, sz - 15, sz - 15], outline=INK, width=14)

    # Thick carbon plot axes
    d.line([(88, 68), (88, 424)], fill=INK, width=12)
    d.line([(82, 424), (444, 424)], fill=INK, width=12)

    # Diagonal rising curve with crisp square sampled dots
    pts = [(112, 392), (176, 328), (240, 240), (304, 192), (368, 136), (424, 104)]
    d.line(pts, fill=INK, width=18, joint="curve")

    for cx, cy in (pts[1], pts[3], pts[5]):
        r = 16
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=INK)

    # Highlighted "stolen" vermilion data point + precision corner brackets at (240, 240)
    sx, sy = 240, 240
    # Vermilion extraction reticle brackets (L corners)
    b = 58
    t = 22
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        x0, y0 = sx + dx * b, sy + dy * b
        d.line([(x0, y0), (x0 - dx * t, y0)], fill=VERMILION, width=12)
        d.line([(x0, y0), (x0, y0 - dy * t)], fill=VERMILION, width=12)
    d.rectangle([sx - 24, sy - 24, sx + 24, sy + 24], fill=VERMILION)

    # Subtle verdigris calibration mark in bottom-left origin
    d.rectangle([72, 408, 104, 440], fill=VERDIGRIS)

    return img.resize((256, 256), Image.Resampling.LANCZOS)


def make_option_d(sz: int = 512) -> Image.Image:
    """Option D — SWISS MONOGRAM DS: Split Bauhaus/Braun badge with IBM Plex Mono DS + vermilion precision dot."""
    img = Image.new("RGBA", (sz, sz), INK)
    d = ImageDraw.Draw(img)

    # Top-right split archival paper quadrant (strictly inside outer carbon border)
    d.rectangle([0, 0, sz, sz], fill=INK)
    d.rectangle([sz // 2, 20, sz - 21, sz // 2], fill=PAPER)

    # Crisp 2px-scaled divider hairlines across the center
    d.line([(sz // 2, 20), (sz // 2, sz - 20)], fill=SLATE, width=6)
    d.line([(20, sz // 2), (sz - 20, sz // 2)], fill=SLATE, width=6)

    # Clean outer carbon & inner bone registration frame
    d.rectangle([20, 20, sz - 21, sz - 21], outline=PAPER, width=6)
    d.rectangle([0, 0, sz - 1, sz - 1], outline=INK, width=20)

    # Top-right miniature precision curve inside the paper quadrant
    c_pts = [(286, 214), (332, 174), (376, 118), (426, 134), (464, 72)]
    d.line(c_pts, fill=INK, width=14, joint="curve")
    for cx, cy in (c_pts[0], c_pts[2], c_pts[4]):
        d.rectangle([cx - 12, cy - 12, cx + 12, cy + 12], fill=VERMILION)

    # Bold IBM Plex Mono "DS" in lower band
    f_big = _font("IBMPlexMono-SemiBold.ttf", 196)
    d.text((52, 260), "D", fill=PAPER, font=f_big)
    d.text((284, 260), "S", fill=PAPER, font=f_big)

    # Small technical marker in top-left quadrant
    f_sm = _font("IBMPlexMono-SemiBold.ttf", 48)
    d.text((54, 58), "X,Y", fill=SLATE, font=f_sm)

    # Stark vermilion square precision center lock
    c = sz // 2
    d.rectangle([c - 26, c - 26, c + 26, c + 26], fill=VERMILION, outline=INK, width=6)

    return img.resize((256, 256), Image.Resampling.LANCZOS)


def build_contact_sheet(icons: list[tuple[str, str, str, Image.Image]]) -> Image.Image:
    """Render a clean 2x2 Swiss comparison sheet showing 256px + 48px + 24px taskbar previews."""
    cw, ch = 1040, 820
    sheet = Image.new("RGB", (cw, ch), (243, 241, 235))
    d = ImageDraw.Draw(sheet)

    f_title = _font("IBMPlexMono-SemiBold.ttf", 22)
    f_sub = _font("IBMPlexSans-Regular.ttf", 14)
    f_tag = _font("IBMPlexMono-SemiBold.ttf", 16)
    f_small = _font("IBMPlexMono-Regular.ttf", 12)

    d.text((36, 24), "DOTSTEALER — ICON PROPOSALS", fill=(22, 22, 20), font=f_title)
    d.text((36, 54), "0px corners · Swiss drafting aesthetic · shown at 192px, 48px & 24px taskbar scale", fill=(94, 90, 81), font=f_sub)
    d.line([(36, 84), (cw - 36, 84)], fill=(196, 191, 179), width=1)

    cell_w, cell_h = 472, 336
    positions = [(36, 104), (532, 104), (36, 462), (532, 462)]

    for (code, title, desc, icon_img), (bx, by) in zip(icons, positions):
        # Sharp flat card frame
        d.rectangle([bx, by, bx + cell_w, by + cell_h], fill=(250, 249, 245), outline=(196, 191, 179), width=1)

        # Header band
        d.rectangle([bx, by, bx + cell_w, by + 38], fill=(230, 226, 216), outline=(196, 191, 179), width=1)
        d.rectangle([bx, by, bx + 42, by + 38], fill=(209, 56, 21))
        d.text((bx + 15, by + 9), code, fill=(250, 249, 245), font=f_tag)
        d.text((bx + 54, by + 10), title, fill=(22, 22, 20), font=f_tag)

        # Main 192x192 preview on subtle dark-board backing
        d.rectangle([bx + 24, by + 58, bx + 236, by + 270], fill=(27, 27, 25))
        main_p = icon_img.resize((192, 192), Image.Resampling.LANCZOS)
        sheet.paste(main_p, (bx + 34, by + 68), main_p)

        # Taskbar / small scale previews (48px & 24px on dark & light backgrounds)
        px = bx + 260
        d.text((px, by + 58), "SMALL SCALE CHECK", fill=(94, 90, 81), font=f_small)
        # Dark taskbar preview
        d.rectangle([px, by + 82, px + 186, by + 152], fill=(27, 27, 25))
        i48 = icon_img.resize((48, 48), Image.Resampling.LANCZOS)
        i24 = icon_img.resize((24, 24), Image.Resampling.LANCZOS)
        sheet.paste(i48, (px + 18, by + 93), i48)
        sheet.paste(i24, (px + 92, by + 105), i24)
        d.text((px + 130, by + 110), "DARK", fill=(160, 156, 146), font=f_small)

        # Light explorer preview
        d.rectangle([px, by + 164, px + 186, by + 234], fill=(243, 241, 235), outline=(196, 191, 179), width=1)
        sheet.paste(i48, (px + 18, by + 175), i48)
        sheet.paste(i24, (px + 92, by + 187), i24)
        d.text((px + 130, by + 192), "LIGHT", fill=(94, 90, 81), font=f_small)

        # Short description line
        d.text((bx + 24, by + 292), desc, fill=(94, 90, 81), font=f_sub)

    return sheet


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    proposals = [
        ("A", "RETICLE CURVE", "Obsidian square · rising curve · vermilion square dots", make_option_a()),
        ("B", "VERMILION TARGET", "Signal vermilion field · bold ink pulse · peak crosshair", make_option_b()),
        ("C", "DRAFTING TABLE", "Archival paper · technical grid · vermilion stolen point", make_option_c()),
        ("D", "SWISS MONOGRAM DS", "Split Bauhaus tile · IBM Plex Mono DS · center lock", make_option_d()),
    ]

    for code, _, _, im in proposals:
        p_png = OUT_DIR / f"icon_option_{code.lower()}.png"
        p_ico = OUT_DIR / f"icon_option_{code.lower()}.ico"
        im.save(p_png, format="PNG")
        im.save(p_ico, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
        shutil.copy2(p_png, ARTIFACT_DIR / p_png.name)

    sheet = build_contact_sheet(proposals)
    sheet_repo = OUT_DIR / "icon_proposals_sheet.png"
    sheet_art = ARTIFACT_DIR / "icon_proposals_sheet.png"
    sheet.save(sheet_repo, format="PNG")
    sheet.save(sheet_art, format="PNG")
    print(f"Saved 4 proposals and contact sheet to {OUT_DIR} and {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
