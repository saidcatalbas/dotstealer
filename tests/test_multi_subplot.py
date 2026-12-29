"""Tests for multi-subplot detection (8-subplot grids), ROI box tracing, multi-subplot export, and i18n."""

import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from dotstealer.core.curve_tracer import auto_detect_curves, trace_curve_in_box
from dotstealer.core.exporter import (
    export_all_subplots_csv,
    export_all_subplots_json,
    export_subplots_to_folder,
    generate_demo_multi_subplot_image,
    generate_demo_plot_image,
)
from dotstealer.core.models import TraceParams
from dotstealer.core.plot_detector import analyze_page_subplots, analyze_plot_image
from dotstealer.ui.i18n import STRINGS


def test_detect_8_subplots_2x4_with_legends_and_batch_extract(tmp_path: Path) -> None:
    rgb, gt_cals = generate_demo_multi_subplot_image()
    page = analyze_page_subplots(rgb)

    assert len(page.subplots) == 8, f"Expected 8 subplots, detected {len(page.subplots)}"

    # Verify reading-order alignment against ground-truth 2x4 panel coordinates
    for idx, (sp, gt) in enumerate(zip(page.subplots, gt_cals)):
        assert abs(sp.bounds.spine_left - gt.x1_px[0]) <= 3.0, f"Plot {idx + 1} left spine mismatch"
        assert abs(sp.bounds.spine_right - gt.x2_px[0]) <= 3.0, f"Plot {idx + 1} right spine mismatch"
        assert abs(sp.bounds.spine_bottom - gt.x1_px[1]) <= 3.0, f"Plot {idx + 1} bottom spine mismatch"
        assert abs(sp.bounds.spine_top - gt.y2_px[1]) <= 3.0, f"Plot {idx + 1} top spine mismatch"

        # Every one of the 8 panels has an interior framed legend -> must be detected!
        assert len(sp.exclusions) >= 1, f"Plot {idx + 1} legend box not detected!"

        # Batch trace all curves in each subplot cleanly with ZERO legend dots
        analysis = sp.to_plot_analysis(page.image_width, page.image_height, page.bg_rgb, page.bg_lab)
        results = auto_detect_curves(rgb, analysis, TraceParams())
        assert len(results) == 2, f"Plot {idx + 1}: expected 2 curves, got {len(results)}"

        excl_mask = analysis.build_exclusion_mask(include_auto=True)
        for tr_res in results:
            assert len(tr_res.sampled_points) >= 15
            for pt in tr_res.sampled_points:
                assert not excl_mask[int(round(pt.px_y)), int(round(pt.px_x))], (
                    f"Plot {idx + 1}: point leaked into legend!"
                )
            # Attach series so we can test multi-subplot export below
            from dotstealer.core.models import CurveSeries

            sp.series.append(
                CurveSeries(
                    id=f"s{len(sp.series) + 1}",
                    name=f"Curve {len(sp.series) + 1}",
                    color_rgb=tr_res.color_rgb,
                    points=tr_res.sampled_points,
                )
            )

    # Test combined multi-subplot CSV and JSON export
    csv_out = tmp_path / "all_8_subplots.csv"
    export_all_subplots_csv(csv_out, page.subplots)
    with open(csv_out, "r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows[0]) == 8 * 2 * 2  # 8 subplots * 2 curves * (X, Y)
    assert len(rows) > 20

    json_out = tmp_path / "all_8_subplots.json"
    export_all_subplots_json(json_out, page.subplots)
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(payload["subplots"]) == 8
    assert all(len(sp_d["series"]) == 2 for sp_d in payload["subplots"])

    # Test 1-click separate CSV export per subplot
    sep_dir = tmp_path / "separate_csvs"
    written = export_subplots_to_folder(sep_dir, page.subplots)
    assert len(written) == 8
    assert all(p.exists() and p.suffix == ".csv" for p in written)


def test_detect_8_subplots_open_l_axes_4x2() -> None:
    """Detect all 8 subplots in a 4x2 open-axes (left+bottom spines only) figure."""
    w, h = 1100, 1400
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pw, ph = 420, 240
    for r in range(4):
        for c in range(2):
            l = 70 + c * 520
            t = 55 + r * 325
            ri, b = l + pw, t + ph
            # Open L-axes only (no top or right border!)
            draw.line([(l, t), (l, b)], fill=(18, 18, 18), width=2)
            draw.line([(l, b), (ri, b)], fill=(18, 18, 18), width=2)
            draw.line([(l + 10, b - 30), (ri - 10, t + 40)], fill=(200, 40, 40), width=3)

    page = analyze_page_subplots(np.asarray(img, dtype=np.uint8))
    assert len(page.subplots) == 8, f"Expected 8 open-axes subplots, got {len(page.subplots)}"


def test_detect_shared_spine_zero_spacing_2x4() -> None:
    """Detect all 8 subplots in a zero-spacing `wspace=0, hspace=0` shared-spine 2x4 grid."""
    w, h = 1400, 760
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    x0, y0, cell_w, cell_h = 80, 60, 300, 300
    x_edges = [x0 + c * cell_w for c in range(5)]
    y_edges = [y0 + r * cell_h for r in range(3)]

    # Draw shared continuous spines (5 vertical, 3 horizontal)
    for xe in x_edges:
        draw.line([(xe, y_edges[0]), (xe, y_edges[-1])], fill=(15, 15, 15), width=2)
    for ye in y_edges:
        draw.line([(x_edges[0], ye), (x_edges[-1], ye)], fill=(15, 15, 15), width=2)

    # Put a colored curve inside each of the 8 shared-grid cells
    for r in range(2):
        for c in range(4):
            draw.line(
                [(x_edges[c] + 15, y_edges[r + 1] - 40), (x_edges[c + 1] - 15, y_edges[r] + 50)],
                fill=(24, 90, 178),
                width=2,
            )

    page = analyze_page_subplots(np.asarray(img, dtype=np.uint8))
    assert len(page.subplots) == 8, f"Expected 8 shared-spine cells, got {len(page.subplots)}"


def test_box_roi_trace_isolates_segment() -> None:
    rgb, _ = generate_demo_plot_image()
    analysis = analyze_plot_image(rgb)
    # Draw ROI box strictly around peak of crimson curve x in [240..440], y in [80..260]
    res = trace_curve_in_box(rgb, 240, 80, 440, 260, analysis, TraceParams())
    assert res is not None and len(res.sampled_points) >= 15
    for p in res.sampled_points:
        assert 238 <= p.px_x <= 442
        assert 78 <= p.px_y <= 262


def test_i18n_en_tr_keys_complete() -> None:
    en_keys = set(STRINGS["en"].keys())
    tr_keys = set(STRINGS["tr"].keys())
    assert en_keys == tr_keys, f"Mismatched i18n keys: {en_keys ^ tr_keys}"
