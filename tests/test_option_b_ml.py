"""Tests for Option B ML constants, tick OCR decoding, RANSAC auto-calibration, and ONNX runtime."""

from __future__ import annotations

import math
import numpy as np
from PIL import Image, ImageDraw

from dotstealer.core.auto_calibrator import (
    TickReading,
    auto_calibrate_page,
    auto_calibrate_subplot,
    extract_tick_candidates,
    fit_axis_ransac,
)
from dotstealer.core.calibration import CalibrationTransform
from dotstealer.core.ml_constants import (
    OCR_CHAR_TO_IDX,
    OCR_IMG_H,
    OCR_IMG_W,
    OCR_VOCAB,
    SEG_INPUT_SIZE,
    ctc_greedy_decode,
    normalize_ocr_label,
    parse_tick_value,
    preprocess_ocr_crop,
    preprocess_seg_rgb,
)
from dotstealer.core.ml_engine import MLPlotEngine
from dotstealer.core.models import PlotBounds


def test_parse_tick_value_all_scientific_formats():
    assert math.isclose(parse_tick_value("0.78"), 0.78)
    assert math.isclose(parse_tick_value("\u22122.5"), -2.5)
    assert math.isclose(parse_tick_value("650"), 650.0)
    assert math.isclose(parse_tick_value("53.7%"), 53.7)
    assert math.isclose(parse_tick_value("1e-3"), 1e-3)
    assert math.isclose(parse_tick_value("2.5E+4"), 2.5e4)
    assert math.isclose(parse_tick_value("10^-3"), 1e-3)
    assert math.isclose(parse_tick_value("10^0"), 1.0)
    assert math.isclose(parse_tick_value("2x10^4"), 2e4)
    assert math.isclose(parse_tick_value("-10^2"), -100.0)
    assert parse_tick_value("") is None
    assert parse_tick_value("Axial") is None
    assert parse_tick_value("1..2") is None


def test_ctc_greedy_decode_and_preprocess():
    # Encode "0.78" with repeated timesteps and blanks
    T = 16
    C = len(OCR_VOCAB)
    logits = np.full((T, C), -10.0, dtype=np.float32)
    seq = [0, OCR_CHAR_TO_IDX["0"], OCR_CHAR_TO_IDX["0"], 0, OCR_CHAR_TO_IDX["."],
           OCR_CHAR_TO_IDX["7"], 0, OCR_CHAR_TO_IDX["8"], OCR_CHAR_TO_IDX["8"], 0]
    for t, idx in enumerate(seq):
        logits[t, idx] = 10.0
    for t in range(len(seq), T):
        logits[t, 0] = 10.0

    txt, conf = ctc_greedy_decode(logits)
    assert txt == "0.78"
    assert conf > 0.99

    # Dark-theme tick crop should auto-invert to dark ink on light background
    dark_crop = np.full((18, 40), 22, dtype=np.uint8)
    dark_crop[5:13, 10:30] = 240
    tensor = preprocess_ocr_crop(dark_crop)
    assert tensor.shape == (1, 1, OCR_IMG_H, OCR_IMG_W)
    assert tensor.dtype == np.float32
    # Border/padding should be bright (~+1.0) after polarity inversion
    assert float(tensor[0, 0, 0, -1]) > 0.7

    seg_t = preprocess_seg_rgb(np.full((180, 260, 3), 255, dtype=np.uint8))
    assert seg_t.shape == (1, 3, SEG_INPUT_SIZE, SEG_INPUT_SIZE)
    assert seg_t.dtype == np.float32


def test_ransac_linear_rejects_ocr_outlier():
    # True mapping: x_val = (px - 100) / 500 * 1.0  (0.0 at 100, 1.0 at 600)
    ticks = [
        TickReading("x", 100.0, (90, 255, 110, 270), "0.0", 0.0, 0.98),
        TickReading("x", 200.0, (190, 255, 210, 270), "0.2", 0.2, 0.97),
        TickReading("x", 300.0, (290, 255, 310, 270), "8.4", 8.4, 0.90),  # blatant OCR outlier!
        TickReading("x", 400.0, (390, 255, 410, 270), "0.6", 0.6, 0.96),
        TickReading("x", 600.0, (590, 255, 610, 270), "1.0", 1.0, 0.99),
    ]
    fit = fit_axis_ransac(ticks, axis="x")
    assert fit.valid
    assert not fit.is_log
    assert fit.n_inliers == 4
    assert fit.rmse_px < 0.1
    assert math.isclose(fit.p1_val, 0.0) and math.isclose(fit.p2_val, 1.0)
    assert not ticks[2].inlier  # outlier rejected!


def test_ransac_detects_log10_axis_automatically():
    # Y decreases upward: 10^-2 at y=400, 10^-1 at y=320, 10^0 at y=240, 10^1 at y=160, 10^2 at y=80
    ticks = [
        TickReading("y", 400.0, (10, 392, 45, 408), "10^-2", 1e-2, 0.96),
        TickReading("y", 320.0, (10, 312, 45, 328), "10^-1", 1e-1, 0.97),
        TickReading("y", 240.0, (10, 232, 45, 248), "10^0", 1.0, 0.98),
        TickReading("y", 160.0, (10, 152, 45, 168), "10^1", 10.0, 0.97),
        TickReading("y", 80.0, (10, 72, 45, 88), "10^2", 100.0, 0.99),
    ]
    fit = fit_axis_ransac(ticks, axis="y")
    assert fit.valid
    assert fit.is_log
    assert fit.n_inliers == 5
    assert fit.rmse_px < 0.1
    assert math.isclose(fit.p1_val, 1e-2) and math.isclose(fit.p2_val, 100.0)


def test_auto_calibrate_page_propagates_shared_x_across_stacked_subplots():
    # Render a clean 2-panel vertically stacked plot where ONLY the bottom panel has X-tick labels
    img = Image.new("RGB", (520, 420), (255, 255, 255))
    dr = ImageDraw.Draw(img)

    b1 = PlotBounds(82, 32, 478, 178, 80.0, 480.0, 30.0, 180.0, 1.0)
    b2 = PlotBounds(82, 222, 478, 368, 80.0, 480.0, 220.0, 370.0, 1.0)

    for b in (b1, b2):
        dr.rectangle([b.spine_left, b.spine_top, b.spine_right, b.spine_bottom], outline=(0, 0, 0), width=2)
        for tx in [100, 200, 300, 400]:
            dr.line([(tx, b.spine_bottom), (tx, b.spine_bottom - 5)], fill=(0, 0, 0), width=1)
        for ty in [int(b.spine_top) + 20, int(b.spine_top) + 75, int(b.spine_top) + 130]:
            dr.line([(b.spine_left, ty), (b.spine_left + 5, ty)], fill=(0, 0, 0), width=1)
            dr.text((48, ty - 5), "100", fill=(0, 0, 0))

    # Bottom panel X tick labels
    for tx, lbl in [(100, "0.0"), (200, "0.2"), (300, "0.4"), (400, "0.6")]:
        dr.text((tx - 8, 376), lbl, fill=(0, 0, 0))

    rgb = np.array(img)
    # Use a deterministic mock OCR reader returning exact values for each detected tick crop
    def _mock_reader(crops):
        out = []
        for idx, _ in enumerate(crops):
            out.append(("", None, 0.0))
        return out

    # Verify tick candidate extraction finds both panels' Y ticks and bottom panel's 4 X ticks
    rds1, _ = extract_tick_candidates(rgb, b1, bg_rgb=(255, 255, 255), max_below_y=200)
    rds2, _ = extract_tick_candidates(rgb, b2, bg_rgb=(255, 255, 255))
    assert len([r for r in rds1 if r.axis == "y"]) == 3
    assert len([r for r in rds1 if r.axis == "x"]) == 0
    assert len([r for r in rds2 if r.axis == "x"]) == 4
    assert len([r for r in rds2 if r.axis == "y"]) == 3

    # Full page calibration with exact tick oracle per bbox center
    def _oracle_reader(crops):
        return [("0.0", 0.0, 0.99)] * len(crops)  # replaced by axis-aware call below

    # Inject per-subplot values via coordinate-aware test wrapper
    call_counter = [0]
    expected_per_call = [
        # P1: 3 Y ticks (top->bottom: 300, 200, 100)
        [("300", 300.0, 0.99), ("200", 200.0, 0.99), ("100", 100.0, 0.99)],
        # P2: 4 X ticks + 3 Y ticks
        [("0.0", 0.0, 0.99), ("0.2", 0.2, 0.99), ("0.4", 0.4, 0.99), ("0.6", 0.6, 0.99),
         ("30", 30.0, 0.99), ("20", 20.0, 0.99), ("10", 10.0, 0.99)],
    ]
    def _seq_reader(crops):
        res = expected_per_call[call_counter[0]]
        call_counter[0] += 1
        assert len(crops) == len(res)
        return res

    page_cals = auto_calibrate_page(rgb, [b1, b2], bg_rgb=(255, 255, 255), ocr_reader=_seq_reader)
    assert page_cals[0].is_complete
    assert page_cals[1].is_complete
    # P1 inherited exact X calibration [0.0..0.6] from P2!
    tf1 = CalibrationTransform(page_cals[0].calibration)
    dx, dy = tf1.pixel_to_data(250.0, 105.0)
    assert abs(dx - 0.30) < 0.015
    assert abs(dy - 200.0) < 2.0


def test_ml_engine_graceful_fallback_when_models_missing(tmp_path):
    eng = MLPlotEngine(seg_path=tmp_path / "missing_seg.onnx", ocr_path=tmp_path / "missing_ocr.onnx")
    assert not eng.is_seg_available()
    assert not eng.is_ocr_available()
    assert eng.status_summary() == "CLASSIC"
    assert eng.segment_subplot(np.zeros((64, 64, 3), dtype=np.uint8)) is None
    assert eng.read_tick_crops([np.zeros((20, 40), dtype=np.uint8)]) == [("", None, 0.0)]
