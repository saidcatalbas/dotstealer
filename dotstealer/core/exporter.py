"""Data export (CSV, TSV, aligned multi-series CSV, JSON, Python/NumPy), project I/O, and demo plot."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .calibration import CalibrationTransform
from .models import AxisCalibration, CurveSeries, ExclusionBox, PlotBounds


def series_calibrated_xy(
    series: CurveSeries,
    transform: CalibrationTransform,
) -> list[tuple[float, float]]:
    """Return calibrated (X, Y) coordinates for a series (or raw pixel coords if uncalibrated)."""
    if not series.points:
        return []
    pts = np.array([[p.px_x, p.px_y] for p in series.points], dtype=np.float64)
    if transform.is_valid:
        cal = transform.pixels_to_data(pts)
        if cal is not None:
            return [(float(x), float(y)) for x, y in cal]
    return [(float(x), float(y)) for x, y in pts]


def format_tsv(series_list: list[CurveSeries], transform: CalibrationTransform, precision: int = 6) -> str:
    """Format one or more series as tab-separated values ready to paste into Excel/Origin."""
    visible = [s for s in series_list if s.visible and s.points]
    if not visible:
        return ""
    fmt = f"{{:.{precision}g}}"
    tables = [series_calibrated_xy(s, transform) for s in visible]
    max_len = max(len(t) for t in tables)

    buf = io.StringIO()
    if len(visible) == 1:
        buf.write("X\tY\n")
        for x, y in tables[0]:
            buf.write(f"{fmt.format(x)}\t{fmt.format(y)}\n")
    else:
        headers = []
        for s in visible:
            headers.extend([f"{s.name}_X", f"{s.name}_Y"])
        buf.write("\t".join(headers) + "\n")
        for row_i in range(max_len):
            cells = []
            for t in tables:
                if row_i < len(t):
                    cells.append(fmt.format(t[row_i][0]))
                    cells.append(fmt.format(t[row_i][1]))
                else:
                    cells.extend(["", ""])
            buf.write("\t".join(cells) + "\n")
    return buf.getvalue()


def export_csv(
    path: str | Path,
    series_list: list[CurveSeries],
    transform: CalibrationTransform,
    aligned_common_x: bool = False,
    common_points: int = 100,
    precision: int = 6,
) -> None:
    """Write visible series to a standard CSV (or common-X interpolated CSV)."""
    visible = [s for s in series_list if s.visible and s.points]
    fmt = f"{{:.{precision}g}}"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if not visible:
            return

        if aligned_common_x and len(visible) >= 1:
            tables = []
            for s in visible:
                xy = np.asarray(series_calibrated_xy(s, transform), dtype=np.float64)
                order = np.argsort(xy[:, 0])
                xy = xy[order]
                uniq_x, uniq_idx = np.unique(xy[:, 0], return_index=True)
                tables.append((s.name, uniq_x, xy[uniq_idx, 1]))

            x_lo = min(float(t[1][0]) for t in tables if t[1].size > 0)
            x_hi = max(float(t[1][-1]) for t in tables if t[1].size > 0)
            if transform.is_valid and transform.cal.x_log and x_lo > 0 and x_hi > 0:
                x_grid = np.geomspace(x_lo, x_hi, max(10, common_points))
            else:
                x_grid = np.linspace(x_lo, x_hi, max(10, common_points))

            writer.writerow(["X"] + [t[0] for t in tables])
            for xv in x_grid:
                row = [fmt.format(float(xv))]
                for _, ux, uy in tables:
                    if ux.size >= 2 and ux[0] <= xv <= ux[-1]:
                        yv = float(np.interp(xv, ux, uy))
                        row.append(fmt.format(yv))
                    else:
                        row.append("")
                writer.writerow(row)
            return

        tables = [series_calibrated_xy(s, transform) for s in visible]
        if len(visible) == 1:
            writer.writerow(["X", "Y"])
            for x, y in tables[0]:
                writer.writerow([fmt.format(x), fmt.format(y)])
        else:
            headers = []
            for s in visible:
                headers.extend([f"{s.name}_X", f"{s.name}_Y"])
            writer.writerow(headers)
            max_len = max(len(t) for t in tables)
            for i in range(max_len):
                row = []
                for t in tables:
                    if i < len(t):
                        row.extend([fmt.format(t[i][0]), fmt.format(t[i][1])])
                    else:
                        row.extend(["", ""])
                writer.writerow(row)


def export_json(
    path: str | Path,
    series_list: list[CurveSeries],
    transform: CalibrationTransform,
) -> None:
    """Export digitized series data and calibration metadata as structured JSON."""
    payload = {
        "generator": "dotstealer",
        "calibrated": transform.is_valid,
        "calibration": transform.cal.to_dict(),
        "series": [
            {
                "name": s.name,
                "color": s.color_hex,
                "kind": s.kind,
                "points": [{"x": x, "y": y} for x, y in series_calibrated_xy(s, transform)],
            }
            for s in series_list
            if s.visible and s.points
        ],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def format_python_snippet(series_list: list[CurveSeries], transform: CalibrationTransform) -> str:
    """Generate a clean NumPy snippet reproducing all visible digitized series."""
    lines = ["import numpy as np", ""]
    for idx, s in enumerate(series_list, start=1):
        if not s.visible or not s.points:
            continue
        safe = "".join(ch if ch.isalnum() else "_" for ch in s.name.lower()).strip("_") or f"series_{idx}"
        if safe[0].isdigit():
            safe = f"s_{safe}"
        xy = series_calibrated_xy(s, transform)
        xs = ", ".join(f"{x:.6g}" for x, _ in xy)
        ys = ", ".join(f"{y:.6g}" for _, y in xy)
        lines.append(f"# {s.name} ({s.color_hex}, {len(xy)} pts)")
        lines.append(f"{safe}_x = np.array([{xs}])")
        lines.append(f"{safe}_y = np.array([{ys}])")
        lines.append("")
    return "\n".join(lines)


def save_project(
    path: str | Path,
    image_path: str | None,
    calibration: AxisCalibration,
    bounds: PlotBounds | None,
    exclusions: list[ExclusionBox],
    series_list: list[CurveSeries],
) -> None:
    """Save full workspace state as `.dotstealer.json`."""
    payload = {
        "format": "dotstealer-project",
        "version": 1,
        "image_path": image_path,
        "calibration": calibration.to_dict(),
        "bounds": bounds.to_dict() if bounds else None,
        "exclusions": [e.to_dict() for e in exclusions],
        "series": [s.to_dict() for s in series_list],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def load_project(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {
        "image_path": raw.get("image_path"),
        "calibration": AxisCalibration.from_dict(raw.get("calibration", {})),
        "bounds": PlotBounds.from_dict(raw["bounds"]) if raw.get("bounds") else None,
        "exclusions": [ExclusionBox.from_dict(e) for e in raw.get("exclusions", [])],
        "series": [CurveSeries.from_dict(s) for s in raw.get("series", [])],
    }


def generate_demo_plot_image() -> tuple[np.ndarray, AxisCalibration]:
    """Generate a crisp, realistic scientific journal plot (with framed legend & crossing curves).

    Built purely with Pillow + NumPy so the standalone `.exe` needs zero Matplotlib.
    Returns `(rgb_array, ground_truth_calibration)` so users can test dotstealer immediately.
    """
    w, h = 920, 620
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Plot rectangle
    left, top, right, bottom = 110, 60, 860, 530
    pw, ph = right - left, bottom - top

    def to_px(x_val: float, y_val: float) -> tuple[float, float]:
        px = left + (x_val / 100.0) * pw
        py = bottom - (y_val / 1.2) * ph
        return (px, py)

    # Subtle light-gray gridlines
    grid_color = (224, 224, 224)
    for xv in range(20, 100, 20):
        gx, _ = to_px(xv, 0)
        draw.line([(gx, top), (gx, bottom)], fill=grid_color, width=1)
    for yv_i in range(2, 12, 2):
        _, gy = to_px(0, yv_i * 0.1)
        draw.line([(left, gy), (right, gy)], fill=grid_color, width=1)

    # Draw 3 scientific curves (2 colored crossing curves + 1 dashed curve)
    xs = np.linspace(0.0, 100.0, 420)
    # Curve 1: Crimson damped oscillation / resonance peak
    y1 = 0.18 + 0.86 * np.exp(-((xs - 34.0) / 18.0) ** 2) + 0.08 * np.sin(xs * 0.18) * np.exp(-xs / 70.0)
    pts1 = [to_px(float(x), float(y)) for x, y in zip(xs, y1)]
    draw.line(pts1, fill=(204, 41, 41), width=3)

    # Curve 2: Cobalt saturation growth crossing Curve 1 cleanly
    y2 = 0.94 * (1.0 - np.exp(-xs / 28.0)) + 0.05
    pts2 = [to_px(float(x), float(y)) for x, y in zip(xs, y2)]
    draw.line(pts2, fill=(24, 90, 178), width=3)

    # Curve 3: Forest green dashed decay curve
    y3 = 0.78 * np.exp(-xs / 48.0) + 0.12
    pts3 = [to_px(float(x), float(y)) for x, y in zip(xs, y3)]
    for i in range(0, len(pts3) - 8, 13):
        draw.line(pts3[i : i + 8], fill=(22, 138, 72), width=3)

    # Crisp black plot frame + inward ticks
    draw.rectangle([left, top, right, bottom], outline=(20, 20, 20), width=2)
    for xv in range(0, 101, 20):
        tx, _ = to_px(xv, 0)
        draw.line([(tx, bottom), (tx, bottom - 7)], fill=(20, 20, 20), width=2)
        draw.line([(tx, top), (tx, top + 7)], fill=(20, 20, 20), width=2)
    for yv_i in range(0, 13, 2):
        _, ty = to_px(0, yv_i * 0.1)
        draw.line([(left, ty), (left + 7, ty)], fill=(20, 20, 20), width=2)
        draw.line([(right, ty), (right - 7, ty)], fill=(20, 20, 20), width=2)

    # Load clean default font for labels and legend
    try:
        from ..resources import asset_path

        font_path = asset_path("fonts", "IBMPlexSans-Regular.ttf")
        font_sm = ImageFont.truetype(str(font_path), 14)
        font_md = ImageFont.truetype(str(font_path), 16)
    except Exception:
        font_sm = ImageFont.load_default()
        font_md = ImageFont.load_default()

    # Axis tick labels & titles
    for xv in range(0, 101, 20):
        tx, _ = to_px(xv, 0)
        draw.text((tx - 10, bottom + 10), f"{xv}", fill=(25, 25, 25), font=font_sm)
    for yv_i in range(0, 13, 2):
        _, ty = to_px(0, yv_i * 0.1)
        draw.text((left - 44, ty - 8), f"{yv_i * 0.1:.1f}", fill=(25, 25, 25), font=font_sm)

    draw.text((left + pw // 2 - 90, bottom + 40), "Dimensionless Time  t*", fill=(20, 20, 20), font=font_md)
    draw.text((left + 4, top - 34), "Transient Thermal Response — Benchmark Validation Plot", fill=(20, 20, 20), font=font_md)

    # Framed Legend INSIDE the plot (upper-right) — exact test case for legend rejection!
    lx0, ly0, lx1, ly1 = 590, 92, 834, 198
    draw.rectangle([lx0, ly0, lx1, ly1], fill=(255, 255, 255), outline=(170, 170, 170), width=1)

    legend_entries = [
        ((204, 41, 41), False, "Resonance Model A"),
        ((24, 90, 178), False, "Saturation Fit B"),
        ((22, 138, 72), True, "Decay Baseline C"),
    ]
    for idx, (col, dashed, text) in enumerate(legend_entries):
        cy = ly0 + 22 + idx * 30
        if dashed:
            draw.line([(lx0 + 16, cy), (lx0 + 30, cy)], fill=col, width=3)
            draw.line([(lx0 + 36, cy), (lx0 + 50, cy)], fill=col, width=3)
        else:
            draw.line([(lx0 + 16, cy), (lx0 + 52, cy)], fill=col, width=3)
        draw.text((lx0 + 64, cy - 9), text, fill=(25, 25, 25), font=font_sm)

    cal = AxisCalibration(
        x1_px=(float(left), float(bottom)),
        x2_px=(float(right), float(bottom)),
        y1_px=(float(left), float(bottom)),
        y2_px=(float(left), float(top)),
        x1_val=0.0,
        x2_val=100.0,
        y1_val=0.0,
        y2_val=1.2,
    )
    return np.asarray(img, dtype=np.uint8), cal
