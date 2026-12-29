"""Tests for CSV, aligned multi-series CSV, TSV, JSON, Python snippet, and project I/O."""

import csv
import json
from pathlib import Path

from dotstealer.core.calibration import CalibrationTransform
from dotstealer.core.exporter import (
    export_csv,
    export_json,
    format_python_snippet,
    format_tsv,
    load_project,
    save_project,
)
from dotstealer.core.models import AxisCalibration, CurveSeries, DataPoint, ExclusionBox, PlotBounds


def _sample_state():
    cal = AxisCalibration(
        x1_px=(0.0, 100.0),
        x2_px=(100.0, 100.0),
        y1_px=(0.0, 100.0),
        y2_px=(0.0, 0.0),
        x1_val=0.0,
        x2_val=10.0,
        y1_val=0.0,
        y2_val=100.0,
    )
    tr = CalibrationTransform(cal)
    s1 = CurveSeries(
        id="s1",
        name="Curve A",
        color_rgb=(209, 56, 21),
        points=[DataPoint(0.0, 100.0), DataPoint(50.0, 50.0), DataPoint(100.0, 0.0)],
    )
    s2 = CurveSeries(
        id="s2",
        name="Curve B",
        color_rgb=(20, 90, 180),
        points=[DataPoint(0.0, 80.0), DataPoint(100.0, 20.0)],
    )
    return cal, tr, [s1, s2]


def test_tsv_and_python_exports() -> None:
    _, tr, series = _sample_state()
    tsv = format_tsv(series, tr)
    lines = [ln for ln in tsv.strip().splitlines()]
    assert lines[0] == "Curve A_X\tCurve A_Y\tCurve B_X\tCurve B_Y"
    assert len(lines) == 4

    snippet = format_python_snippet(series, tr)
    assert "curve_a_x = np.array([0, 5, 10])" in snippet
    assert "curve_a_y = np.array([0, 50, 100])" in snippet


def test_aligned_csv_and_json_and_project_roundtrip(tmp_path: Path) -> None:
    cal, tr, series = _sample_state()
    csv_path = tmp_path / "aligned.csv"
    export_csv(csv_path, series, tr, aligned_common_x=True, common_points=11)
    with open(csv_path, "r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["X", "Curve A", "Curve B"]
    assert len(rows) == 12
    assert float(rows[6][0]) == 5.0
    assert float(rows[6][1]) == 50.0
    assert float(rows[6][2]) == 50.0

    json_path = tmp_path / "out.json"
    export_json(json_path, series, tr)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["calibrated"] is True
    assert len(data["series"]) == 2

    proj_path = tmp_path / "test.dotstealer.json"
    bounds = PlotBounds(2, 2, 98, 98, 0.0, 100.0, 0.0, 100.0)
    excls = [ExclusionBox(60, 10, 95, 30)]
    save_project(proj_path, "plot.png", cal, bounds, excls, series)
    loaded = load_project(proj_path)
    assert loaded["image_path"] == "plot.png"
    assert len(loaded["series"]) == 2
    assert len(loaded["exclusions"]) == 1
    assert loaded["calibration"].x2_val == 10.0
