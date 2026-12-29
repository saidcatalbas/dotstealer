"""Tests for 1-click curve tracing, auto-detect all curves, black curves, dashed curves, and scatter markers."""

import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dotstealer.core.calibration import CalibrationTransform
from dotstealer.core.curve_tracer import (
    auto_detect_curves,
    detect_markers_from_seed,
    trace_curve_from_seed,
)
from dotstealer.core.exporter import generate_demo_plot_image
from dotstealer.core.models import TraceParams
from dotstealer.core.plot_detector import analyze_plot_image
from dotstealer.resources import asset_path


def _demo_gt_functions():
    def y1(x: np.ndarray) -> np.ndarray:
        return 0.18 + 0.86 * np.exp(-((x - 34.0) / 18.0) ** 2) + 0.08 * np.sin(x * 0.18) * np.exp(-x / 70.0)

    def y2(x: np.ndarray) -> np.ndarray:
        return 0.94 * (1.0 - np.exp(-x / 28.0)) + 0.05

    def y3(x: np.ndarray) -> np.ndarray:
        return 0.78 * np.exp(-x / 48.0) + 0.12

    return y1, y2, y3


def test_direct_click_traces_crossing_and_dashed_curves_without_legend_dots() -> None:
    rgb, gt_cal = generate_demo_plot_image()
    analysis = analyze_plot_image(rgb)
    tr_cal = CalibrationTransform(gt_cal)
    f1, f2, f3 = _demo_gt_functions()

    # Legend region in demo plot: (590, 92) .. (834, 198)
    def assert_no_legend_dots(pts):
        for p in pts:
            in_legend = 588 <= p.px_x <= 836 and 90 <= p.px_y <= 200
            assert not in_legend, f"Point ({p.px_x:.1f}, {p.px_y:.1f}) leaked into legend box!"

    # 1. Click on Crimson curve near peak x=34
    sx1, sy1 = tr_cal.data_to_pixel(34.0, float(f1(np.array([34.0]))[0]))
    res1 = trace_curve_from_seed(rgb, sx1, sy1, analysis, TraceParams(sampling_mode="uniform_x", target_points=90))
    assert res1 is not None and len(res1.sampled_points) >= 60
    assert_no_legend_dots(res1.sampled_points)
    xy1 = tr_cal.pixels_to_data(np.array([[p.px_x, p.px_y] for p in res1.sampled_points]))
    rms1 = float(np.sqrt(np.mean((xy1[:, 1] - f1(xy1[:, 0])) ** 2)))
    assert rms1 < 0.015, f"Crimson curve RMS error too high: {rms1}"
    assert xy1[:, 0].max() - xy1[:, 0].min() > 85.0

    # 2. Click on Cobalt crossing curve at x=60 (must sail straight across crimson crossing!)
    sx2, sy2 = tr_cal.data_to_pixel(60.0, float(f2(np.array([60.0]))[0]))
    res2 = trace_curve_from_seed(rgb, sx2, sy2, analysis, TraceParams(sampling_mode="uniform_x", target_points=90))
    assert res2 is not None and len(res2.sampled_points) >= 60
    assert_no_legend_dots(res2.sampled_points)
    xy2 = tr_cal.pixels_to_data(np.array([[p.px_x, p.px_y] for p in res2.sampled_points]))
    rms2 = float(np.sqrt(np.mean((xy2[:, 1] - f2(xy2[:, 0])) ** 2)))
    assert rms2 < 0.015, f"Cobalt crossing curve RMS error too high: {rms2}"

    # 3. Click on Green DASHED curve at x=20 (must bridge all dash gaps cleanly!)
    sx3, sy3 = tr_cal.data_to_pixel(20.0, float(f3(np.array([20.0]))[0]))
    res3 = trace_curve_from_seed(rgb, sx3, sy3, analysis, TraceParams(sampling_mode="uniform_x", target_points=90))
    assert res3 is not None and len(res3.sampled_points) >= 50
    assert_no_legend_dots(res3.sampled_points)
    xy3 = tr_cal.pixels_to_data(np.array([[p.px_x, p.px_y] for p in res3.sampled_points]))
    rms3 = float(np.sqrt(np.mean((xy3[:, 1] - f3(xy3[:, 0])) ** 2)))
    assert rms3 < 0.018, f"Green dashed curve RMS error too high: {rms3}"
    assert xy3[:, 0].max() - xy3[:, 0].min() > 80.0


def test_auto_detect_all_curves_ignores_legend() -> None:
    rgb, gt_cal = generate_demo_plot_image()
    analysis = analyze_plot_image(rgb)
    results = auto_detect_curves(rgb, analysis, TraceParams())

    # Must discover all 3 benchmark curves cleanly!
    assert len(results) == 3, f"Expected 3 curves, got {len(results)}"
    for res in results:
        assert len(res.sampled_points) >= 20
        for p in res.sampled_points:
            assert not (588 <= p.px_x <= 836 and 90 <= p.px_y <= 200), "Auto-detect leaked into legend!"


def test_black_monochrome_curve_with_black_axes_and_legend() -> None:
    """Journal-style monochrome black curve on black axes with gray gridlines and black legend."""
    w, h = 840, 560
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    left, top, right, bottom = 100, 50, 790, 490

    # Light gray gridlines
    for gx in range(200, 750, 110):
        draw.line([(gx, top), (gx, bottom)], fill=(215, 215, 215), width=1)
    for gy in range(130, 480, 90):
        draw.line([(left, gy), (right, gy)], fill=(215, 215, 215), width=1)

    # Pure black axes box
    draw.rectangle([left, top, right, bottom], outline=(10, 10, 10), width=2)

    # Pure black smooth curve
    xs = np.linspace(left + 6, right - 6, 360)
    ys = bottom - 70 - 270 * np.sin(np.pi * (xs - left) / (right - left)) ** 1.4
    draw.line([(float(x), float(y)) for x, y in zip(xs, ys)], fill=(12, 12, 12), width=3)

    # Framed black legend inside upper right
    fp = asset_path("fonts", "IBMPlexSans-Regular.ttf")
    font = ImageFont.truetype(str(fp), 14) if fp.exists() else ImageFont.load_default()
    draw.rectangle([575, 76, 765, 134], fill=(255, 255, 255), outline=(40, 40, 40), width=1)
    draw.line([(590, 105), (628, 105)], fill=(12, 12, 12), width=3)
    draw.text((638, 96), "Solid Theory", fill=(15, 15, 15), font=font)

    rgb = np.asarray(img, dtype=np.uint8)
    analysis = analyze_plot_image(rgb)

    # Click directly on the black curve near x=445
    seed_x = 445.0
    seed_y = float(bottom - 70 - 270 * math.sin(math.pi * (seed_x - left) / (right - left)) ** 1.4)
    res = trace_curve_from_seed(rgb, seed_x, seed_y, analysis, TraceParams(sampling_mode="uniform_x", target_points=80))
    assert res is not None and len(res.sampled_points) >= 50
    for p in res.sampled_points:
        assert not (572 <= p.px_x <= 768 and 73 <= p.px_y <= 137), "Black curve leaked into legend!"
        # Must not drift onto axis borders
        assert p.px_y < bottom - 4 and p.px_y > top + 4


def test_scatter_marker_detection_ignores_legend_marker() -> None:
    w, h = 820, 540
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    left, top, right, bottom = 90, 50, 770, 470
    draw.rectangle([left, top, right, bottom], outline=(20, 20, 20), width=2)

    # 12 true red square markers
    gt_centers = [(150 + i * 50, int(410 - 24 * i + 25 * math.sin(i))) for i in range(12)]
    for cx, cy in gt_centers:
        draw.rectangle([cx - 5, cy - 5, cx + 5, cy + 5], fill=(210, 40, 30))

    # Legend with the SAME red square marker inside upper-left
    fp = asset_path("fonts", "IBMPlexSans-Regular.ttf")
    font = ImageFont.truetype(str(fp), 14) if fp.exists() else ImageFont.load_default()
    draw.rectangle([115, 72, 310, 128], fill=(255, 255, 255), outline=(140, 140, 140), width=1)
    draw.rectangle([135 - 5, 100 - 5, 135 + 5, 100 + 5], fill=(210, 40, 30))
    draw.text((155, 92), "Measured Data", fill=(20, 20, 20), font=font)

    rgb = np.asarray(img, dtype=np.uint8)
    analysis = analyze_plot_image(rgb)
    res = detect_markers_from_seed(rgb, float(gt_centers[4][0]), float(gt_centers[4][1]), analysis, TraceParams())
    assert res is not None
    assert len(res.sampled_points) == len(gt_centers), f"Expected {len(gt_centers)} markers, got {len(res.sampled_points)}"

    for p in res.sampled_points:
        assert not (112 <= p.px_x <= 313 and 70 <= p.px_y <= 130), "Scatter detector picked legend marker!"
