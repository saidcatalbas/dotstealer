"""Torture tests for window-agnostic plot localization on full Windows desktop / browser / PDF screenshots."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dotstealer.core.curve_tracer import auto_detect_curves
from dotstealer.core.exporter import generate_demo_plot_image
from dotstealer.core.models import TraceParams
from dotstealer.core.plot_detector import analyze_page_subplots
from dotstealer.resources import asset_path


def _font(size: int = 13):
    fp = asset_path("fonts", "IBMPlexSans-Regular.ttf")
    return ImageFont.truetype(str(fp), size) if fp.exists() else ImageFont.load_default()


def _build_full_dark_desktop_screenshot() -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Build a realistic 1920x1080 dark-mode Windows 11 desktop + Chrome + PDF viewer + paper + table + plot.

    Returns `(rgb, (gt_left, gt_top, gt_right, gt_bottom))` of the embedded scientific plot spines.
    """
    W, H = 1920, 1080
    img = Image.new("RGB", (W, H), (24, 29, 38))  # Dark desktop wallpaper
    d = ImageDraw.Draw(img)
    f_sm = _font(13)
    f_xs = _font(11)

    # Desktop shortcut icons on the left
    for i, col in enumerate([(62, 142, 224), (218, 165, 32), (46, 170, 110), (200, 72, 54), (150, 90, 210)]):
        iy = 46 + i * 96
        d.rectangle([34, iy, 82, iy + 48], fill=col, outline=(220, 220, 220), width=1)
        d.text((28, iy + 54), f"App_{i + 1}", fill=(225, 228, 234), font=f_xs)

    # Bottom Windows 11 dark taskbar
    d.rectangle([0, H - 48, W, H], fill=(20, 22, 27))
    d.line([(0, H - 48), (W, H - 48)], fill=(65, 68, 76), width=1)
    for j in range(6):
        tx = 760 + j * 48
        d.rectangle([tx, H - 38, tx + 28, H - 10], fill=(70 + 25 * j, 110, 180))
    d.text((W - 95, H - 34), "11:24 AM", fill=(220, 220, 220), font=f_sm)

    # Large Chrome / Edge browser window with crisp outer frame
    wx0, wy0, wx1, wy1 = 210, 28, 1875, 1012
    d.rectangle([wx0, wy0, wx1, wy1], fill=(38, 41, 48), outline=(110, 115, 125), width=2)
    # Tab bar + address bar
    d.rectangle([wx0 + 2, wy0 + 2, wx1 - 2, wy0 + 38], fill=(30, 33, 39))
    d.rectangle([wx0 + 18, wy0 + 6, wx0 + 260, wy0 + 38], fill=(52, 56, 65), outline=(95, 100, 110), width=1)
    d.text((wx0 + 30, wy0 + 14), "Journal_Paper_2026.pdf", fill=(235, 235, 235), font=f_xs)
    d.rectangle([wx0 + 2, wy0 + 38, wx1 - 2, wy0 + 78], fill=(52, 56, 65))
    d.rectangle([wx0 + 110, wy0 + 45, wx1 - 140, wy0 + 71], fill=(32, 35, 42), outline=(95, 100, 110), width=1)
    d.text((wx0 + 124, wy0 + 51), "https://sciencedirect.com/science/article/pii/S0017931026", fill=(195, 200, 210), font=f_xs)

    # Left PDF thumbnail sidebar
    sb_x1 = wx0 + 220
    d.rectangle([wx0 + 2, wy0 + 78, sb_x1, wy1 - 2], fill=(44, 47, 54), outline=(85, 90, 98), width=1)
    for k in range(4):
        ty = wy0 + 102 + k * 210
        d.rectangle([wx0 + 38, ty, sb_x1 - 38, ty + 182], fill=(245, 245, 245), outline=(140, 140, 140), width=1)
        for ln in range(6):
            d.line([(wx0 + 50, ty + 20 + ln * 18), (sb_x1 - 50, ty + 20 + ln * 18)], fill=(120, 120, 120), width=2)

    # Main white PDF page canvas inside the dark PDF viewer
    px0, py0, px1, py1 = sb_x1 + 52, wy0 + 96, wx1 - 52, wy1 - 18
    d.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(170, 170, 170), width=1)

    # Paper text paragraphs at top of PDF page
    para_lines = [
        "3. Experimental Results and Thermal Validation",
        "The transient heat transfer coefficient was measured across the full Reynolds number range using flush-mounted",
        "micro-thermocouples sampled at 2 kHz. Figure 4 compares the resonance model against saturation and decay baselines.",
        "Good agreement is observed across the entire dimensionless time domain with maximum deviation below 1.8%.",
    ]
    for i, txt in enumerate(para_lines):
        d.text((px0 + 42, py0 + 24 + i * 22), txt, fill=(25, 25, 25), font=f_sm)

    # Framed LaTeX data table on the right side of the paper (MUST NOT be mistaken for a plot!)
    tx0, ty0, tx1, ty1 = px0 + 820, py0 + 165, px1 - 36, py0 + 410
    d.rectangle([tx0, ty0, tx1, ty1], fill=(255, 255, 255), outline=(25, 25, 25), width=2)
    d.line([(tx0, ty0 + 36), (tx1, ty0 + 36)], fill=(25, 25, 25), width=1)
    d.text((tx0 + 14, ty0 + 10), "Case     Re       Nu      Err (%)", fill=(20, 20, 20), font=f_sm)
    for row_i, rtxt in enumerate(
        [
            "Run 1    1200    14.2     0.81",
            "Run 2    2400    22.7     1.12",
            "Run 3    4800    36.9     1.45",
            "Run 4    9600    58.4     1.74",
            "Run 5   19200    91.3     1.62",
        ]
    ):
        d.text((tx0 + 14, ty0 + 50 + row_i * 36), rtxt, fill=(30, 30, 30), font=f_sm)

    # Dense natural-texture synthetic microscope photo below the table (MUST NOT be mistaken for a plot!)
    ph_x0, ph_y0, ph_x1, ph_y1 = px0 + 820, py0 + 455, px1 - 36, py0 + 675
    rng = np.random.default_rng(42)
    photo_arr = rng.integers(35, 220, size=(ph_y1 - ph_y0, ph_x1 - ph_x0, 3), dtype=np.uint8)
    img.paste(Image.fromarray(photo_arr), (ph_x0, ph_y0))
    d.rectangle([ph_x0, ph_y0, ph_x1, ph_y1], outline=(25, 25, 25), width=2)

    # Embed our real scientific plot (scaled cleanly to 740x498) inside the PDF page
    demo_rgb, demo_cal = generate_demo_plot_image()
    scale = 0.80
    demo_im = Image.fromarray(demo_rgb)
    nw, nh = int(round(demo_im.width * scale)), int(round(demo_im.height * scale))
    demo_im = demo_im.resize((nw, nh), Image.Resampling.LANCZOS)
    plot_ox, plot_oy = px0 + 36, py0 + 150
    img.paste(demo_im, (plot_ox, plot_oy))

    # More paper text paragraphs below the figure
    for i in range(4):
        d.text(
            (px0 + 42, py0 + 685 + i * 24),
            "Fig. 4. Dimensionless thermal response curves extracted from transient wall-temperature telemetry.",
            fill=(25, 25, 25),
            font=f_sm,
        )

    gt_spines = (
        int(round(plot_ox + demo_cal.x1_px[0] * scale)),
        int(round(plot_oy + demo_cal.y2_px[1] * scale)),
        int(round(plot_ox + demo_cal.x2_px[0] * scale)),
        int(round(plot_oy + demo_cal.x1_px[1] * scale)),
    )
    return np.asarray(img, dtype=np.uint8), gt_spines


def test_dark_windows_desktop_with_browser_table_photo_picks_only_plot() -> None:
    rgb, (gt_l, gt_t, gt_r, gt_b) = _build_full_dark_desktop_screenshot()
    page = analyze_page_subplots(rgb)

    assert len(page.subplots) == 1, f"Expected ONLY the 1 real scientific plot, got {len(page.subplots)}"
    sp = page.subplots[0]

    assert abs(sp.bounds.spine_left - gt_l) <= 4.0
    assert abs(sp.bounds.spine_right - gt_r) <= 4.0
    assert abs(sp.bounds.spine_top - gt_t) <= 4.0
    assert abs(sp.bounds.spine_bottom - gt_b) <= 4.0

    # Local subplot background MUST be pure white even though global desktop screenshot is dark!
    assert sp.bg_rgb is not None and min(sp.bg_rgb) >= 240, f"Expected local white bg, got {sp.bg_rgb}"
    # Interior framed legend MUST be auto-detected!
    assert len(sp.exclusions) >= 1, "Legend inside desktop-embedded plot was not detected!"

    # Auto-detect all 3 curves cleanly inside the embedded plot!
    analysis = sp.to_plot_analysis(page.image_width, page.image_height, page.bg_rgb, page.bg_lab)
    curves = auto_detect_curves(rgb, analysis, TraceParams())
    assert len(curves) == 3, f"Expected 3 curves inside embedded plot, got {len(curves)}"


def test_full_pdf_window_with_4_subplots_and_table_picks_only_4_plots() -> None:
    """Light-mode browser + PDF page containing paragraphs, a LaTeX table, and 4 subplots (2x2)."""
    W, H = 1920, 1080
    img = Image.new("RGB", (W, H), (225, 228, 232))
    d = ImageDraw.Draw(img)
    f_sm = _font(13)
    f_xs = _font(11)

    # Browser window + toolbar
    d.rectangle([120, 20, 1800, 1020], fill=(240, 242, 245), outline=(120, 125, 132), width=2)
    d.rectangle([122, 22, 1798, 72], fill=(215, 218, 224))
    d.rectangle([240, 32, 1550, 62], fill=(255, 255, 255), outline=(150, 155, 162), width=1)

    # White PDF page
    px0, py0, px1, py1 = 220, 96, 1700, 995
    d.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(160, 160, 160), width=1)

    # Paragraphs on left half + LaTeX table on left bottom
    for i in range(10):
        d.text(
            (px0 + 36, py0 + 32 + i * 26),
            "Heat flux correlation analysis for multi-channel turbulent flow regimes in Section 4.",
            fill=(25, 25, 25),
            font=f_sm,
        )
    # Framed table (must be ignored!)
    tx0, ty0, tx1, ty1 = px0 + 36, py0 + 360, px0 + 510, py0 + 620
    d.rectangle([tx0, ty0, tx1, ty1], fill=(255, 255, 255), outline=(25, 25, 25), width=2)
    d.line([(tx0, ty0 + 34), (tx1, ty0 + 34)], fill=(25, 25, 25), width=1)
    d.text((tx0 + 16, ty0 + 9), "Model        RMSE      R2      Time(s)", fill=(20, 20, 20), font=f_sm)
    for r in range(5):
        d.text((tx0 + 16, ty0 + 48 + r * 38), f"Method {r + 1}     0.01{r}     0.99{r}    12.{r}", fill=(25, 25, 25), font=f_sm)

    # 2x2 (4 subplots) on the right half of the PDF page
    xs = np.linspace(0.0, 1.0, 180)
    pw, ph = 350, 280
    for row in range(2):
        for col in range(2):
            l = px0 + 600 + col * 430
            t = py0 + 90 + row * 385
            ri, b = l + pw, t + ph
            idx = row * 2 + col
            d.rectangle([l, t, ri, b], outline=(18, 18, 18), width=2)
            # Inward ticks + tick labels
            for k in range(5):
                tx = l + int(k * pw / 4)
                ty = b - int(k * ph / 4)
                d.line([(tx, b), (tx, b - 6)], fill=(18, 18, 18), width=1)
                d.line([(l, ty), (l + 6, ty)], fill=(18, 18, 18), width=1)
                d.text((tx - 6, b + 6), str(k * 25), fill=(25, 25, 25), font=f_xs)
                d.text((l - 28, ty - 6), f"{k * 0.25:.2f}", fill=(25, 25, 25), font=f_xs)

            # Distinct colored curve inside each panel
            y_v = 0.2 + 0.6 * np.exp(-((xs - (0.3 + 0.15 * idx)) / 0.24) ** 2)
            pts = [(l + float(x) * pw, b - float(y) * ph) for x, y in zip(xs, y_v)]
            d.line(pts, fill=(204, 41, 41) if idx % 2 == 0 else (24, 90, 178), width=3)

    page = analyze_page_subplots(np.asarray(img, dtype=np.uint8))
    assert len(page.subplots) == 4, f"Expected ONLY the 4 real subplots, got {len(page.subplots)}"


def test_dark_theme_plot_inside_white_webpage() -> None:
    """Dark-mode scientific plot (dark canvas, bright white axes & curves) inside a white webpage."""
    W, H = 1440, 900
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_sm = _font(13)

    # Webpage top bar & paragraphs
    d.rectangle([0, 0, W, 56], fill=(242, 242, 242))
    d.line([(0, 56), (W, 56)], fill=(180, 180, 180), width=1)
    for i in range(4):
        d.text((120, 82 + i * 24), "Dark-theme oscilloscope telemetry embedded inside a light documentation page.", fill=(30, 30, 30), font=f_sm)

    # Dark-mode plot card sitting in the middle of the white webpage
    cx0, cy0, cx1, cy1 = 260, 210, 1140, 790
    d.rectangle([cx0, cy0, cx1, cy1], fill=(24, 26, 30))

    # Bright white axes frame inside dark plot card
    l, t, ri, b = cx0 + 80, cy0 + 50, cx1 - 45, cy1 - 70
    pw, ph = ri - l, b - t
    d.rectangle([l, t, ri, b], outline=(235, 235, 235), width=2)
    for k in range(5):
        tx = l + int(k * pw / 4)
        ty = b - int(k * ph / 4)
        d.line([(tx, b), (tx, b - 6)], fill=(235, 235, 235), width=1)
        d.line([(l, ty), (l + 6, ty)], fill=(235, 235, 235), width=1)
        d.text((tx - 8, b + 8), str(k * 25), fill=(225, 225, 225), font=f_sm)
        d.text((l - 38, ty - 7), f"{k * 0.25:.2f}", fill=(225, 225, 225), font=f_sm)

    xs = np.linspace(0.0, 1.0, 260)
    y1 = 0.25 + 0.55 * np.sin(xs * np.pi * 1.4) ** 2
    y2 = 0.80 * np.exp(-2.2 * xs) + 0.12
    d.line([(l + float(x) * pw, b - float(y) * ph) for x, y in zip(xs, y1)], fill=(64, 210, 240), width=3)
    d.line([(l + float(x) * pw, b - float(y) * ph) for x, y in zip(xs, y2)], fill=(255, 145, 40), width=3)

    rgb = np.asarray(img, dtype=np.uint8)
    page = analyze_page_subplots(rgb)
    assert len(page.subplots) == 1, f"Expected ONLY the 1 dark-theme plot, got {len(page.subplots)}"
    sp = page.subplots[0]
    assert abs(sp.bounds.spine_left - l) <= 4.0
    assert abs(sp.bounds.spine_right - ri) <= 4.0
    assert sp.bg_rgb is not None and max(sp.bg_rgb) <= 45, f"Expected local dark plot bg, got {sp.bg_rgb}"

    analysis = sp.to_plot_analysis(page.image_width, page.image_height, page.bg_rgb, page.bg_lab)
    curves = auto_detect_curves(rgb, analysis, TraceParams())
    assert len(curves) == 2, f"Expected 2 curves inside dark-theme plot, got {len(curves)}"
