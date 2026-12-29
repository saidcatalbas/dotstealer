"""Tests for linear, log10, and rotated/skewed 2D affine calibration."""

import math
import numpy as np
import pytest

from dotstealer.core.calibration import (
    CalibrationTransform,
    snap_calibration_to_bounds,
    snap_point_to_spines,
)
from dotstealer.core.models import AxisCalibration, PlotBounds


def test_linear_calibration_roundtrip() -> None:
    cal = AxisCalibration(
        x1_px=(100.0, 500.0),
        x2_px=(700.0, 500.0),
        y1_px=(100.0, 500.0),
        y2_px=(100.0, 100.0),
        x1_val=10.0,
        x2_val=70.0,
        y1_val=-2.0,
        y2_val=6.0,
    )
    tr = CalibrationTransform(cal)
    assert tr.is_valid
    assert tr.skew_degrees < 1e-6

    # Midpoint check
    dx, dy = tr.pixel_to_data(400.0, 300.0)
    assert dx == pytest.approx(40.0, abs=1e-9)
    assert dy == pytest.approx(2.0, abs=1e-9)

    px, py = tr.data_to_pixel(25.0, 0.0)
    assert px == pytest.approx(250.0, abs=1e-9)
    assert py == pytest.approx(400.0, abs=1e-9)


def test_log_log_calibration_accuracy() -> None:
    cal = AxisCalibration(
        x1_px=(100.0, 600.0),
        x2_px=(500.0, 600.0),
        y1_px=(100.0, 600.0),
        y2_px=(100.0, 200.0),
        x1_val=1.0,
        x2_val=10000.0,  # 4 decades -> 100 px per decade
        y1_val=0.01,
        y2_val=100.0,    # 4 decades -> 100 px per decade
        x_log=True,
        y_log=True,
    )
    tr = CalibrationTransform(cal)
    assert tr.is_valid

    # Exactly 2 decades in X and 3 decades in Y
    dx, dy = tr.pixel_to_data(300.0, 300.0)
    assert dx == pytest.approx(100.0, rel=1e-9)
    assert dy == pytest.approx(10.0, rel=1e-9)


def test_rotated_skewed_scan_calibration() -> None:
    """Verify full 2D affine mapping handles a 6-degree rotated scanned paper plot."""
    theta = math.radians(6.0)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    origin = np.array([120.0, 540.0])
    ux = np.array([cos_t, -sin_t]) * 500.0  # X axis rotated 6 deg CCW
    uy = np.array([-sin_t, -cos_t]) * 360.0  # Y axis perpendicular to rotated X

    # Also test offset pins: X1 placed at X=20% along axis, Y1 placed at Y=25% along axis!
    x1_px = tuple(origin + 0.2 * ux)
    x2_px = tuple(origin + 1.0 * ux)
    y1_px = tuple(origin + 0.25 * uy)
    y2_px = tuple(origin + 1.0 * uy)

    cal = AxisCalibration(
        x1_px=x1_px,
        x2_px=x2_px,
        y1_px=y1_px,
        y2_px=y2_px,
        x1_val=20.0,
        x2_val=100.0,
        y1_val=2.5,
        y2_val=10.0,
    )
    tr = CalibrationTransform(cal)
    assert tr.is_valid
    assert tr.skew_degrees < 1e-6

    # True point at (X=50, Y=6.0) -> (0.5 * ux + 0.6 * uy)
    test_px = origin + 0.5 * ux + 0.6 * uy
    dx, dy = tr.pixel_to_data(float(test_px[0]), float(test_px[1]))
    assert dx == pytest.approx(50.0, abs=1e-7)
    assert dy == pytest.approx(6.0, abs=1e-7)


def test_magnetic_spine_snap() -> None:
    b = PlotBounds(112, 62, 858, 528, 110.0, 860.0, 60.0, 530.0, confidence=0.95, is_auto=True)
    cal = snap_calibration_to_bounds(b)
    assert cal.x1_px == (110.0, 530.0)
    assert cal.x2_px == (860.0, 530.0)
    assert cal.y2_px == (110.0, 60.0)

    sx, sy = snap_point_to_spines(113.0, 526.0, b, snap_radius_px=6.0)
    assert (sx, sy) == (110.0, 530.0)
