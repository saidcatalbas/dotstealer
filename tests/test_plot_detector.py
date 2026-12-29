"""Tests for automatic plot-box detection, gridline suppression, and framed/frameless legend rejection."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dotstealer.core.exporter import generate_demo_plot_image
from dotstealer.core.plot_detector import analyze_plot_image
from dotstealer.resources import asset_path


def _load_font(size: int = 14):
    fp = asset_path("fonts", "IBMPlexSans-Regular.ttf")
    return ImageFont.truetype(str(fp), size) if fp.exists() else ImageFont.load_default()


def test_demo_plot_frame_and_framed_legend_detection() -> None:
    rgb, gt_cal = generate_demo_plot_image()
    analysis = analyze_plot_image(rgb)

    assert analysis.bounds.is_auto
    assert abs(analysis.bounds.spine_left - gt_cal.x1_px[0]) <= 2.5
    assert abs(analysis.bounds.spine_right - gt_cal.x2_px[0]) <= 2.5
    assert abs(analysis.bounds.spine_bottom - gt_cal.x1_px[1]) <= 2.5
    assert abs(analysis.bounds.spine_top - gt_cal.y2_px[1]) <= 2.5

    # The demo plot has a framed legend at (590, 92, 834, 198)
    excl_mask = analysis.build_exclusion_mask(include_auto=True)
    # Check all three legend swatches inside (606..642, y=114,144,174) are masked!
    assert excl_mask[114, 624], "Legend swatch 1 must be excluded"
    assert excl_mask[144, 624], "Legend swatch 2 must be excluded"
    assert excl_mask[174, 624], "Legend swatch 3 must be excluded"
    # Check a point clearly on the data curve outside legend is NOT masked
    assert not excl_mask[250, 350], "Main plot curve interior must NOT be masked"


def test_open_axes_and_frameless_legend_rejection() -> None:
    """Open L-axes plot (no top/right spines) + frameless legend (`frameon=False`)."""
    w, h = 860, 560
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    left, top, right, bottom = 95, 55, 810, 485
    # Open axes: ONLY left and bottom spines
    draw.line([(left, top), (left, bottom)], fill=(15, 15, 15), width=2)
    draw.line([(left, bottom), (right, bottom)], fill=(15, 15, 15), width=2)

    # Curve across full plot
    xs = np.linspace(left + 5, right - 5, 300)
    ys = bottom - 60 - 260 * np.exp(-((xs - 340.0) / 140.0) ** 2)
    draw.line([(float(x), float(y)) for x, y in zip(xs, ys)], fill=(196, 36, 36), width=3)

    # Frameless legend (NO box border!) in upper-right with colored swatches + text
    font = _load_font(15)
    lx, ly = 560, 95
    draw.line([(lx, ly + 8), (lx + 34, ly + 8)], fill=(196, 36, 36), width=3)
    draw.text((lx + 44, ly), "Experiment A", fill=(20, 20, 20), font=font)
    draw.line([(lx, ly + 36), (lx + 34, ly + 36)], fill=(25, 90, 185), width=3)
    draw.text((lx + 44, ly + 28), "Model Fit B", fill=(20, 20, 20), font=font)

    rgb = np.asarray(img, dtype=np.uint8)
    analysis = analyze_plot_image(rgb)

    assert analysis.bounds.is_auto
    assert abs(analysis.bounds.spine_left - left) <= 3.0
    assert abs(analysis.bounds.spine_bottom - bottom) <= 3.0
    assert abs(analysis.bounds.spine_right - right) <= 4.0
    assert abs(analysis.bounds.spine_top - top) <= 4.0

    excl_mask = analysis.build_exclusion_mask(include_auto=True)
    # Both frameless legend swatches MUST be covered by auto-exclusion!
    assert excl_mask[ly + 8, lx + 17], "Frameless legend swatch 1 must be auto-excluded"
    assert excl_mask[ly + 36, lx + 17], "Frameless legend swatch 2 must be auto-excluded"
    # Peak of real curve at x=340, y=bottom-320=165 must remain unmasked!
    assert not excl_mask[165, 340]
