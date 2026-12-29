"""Coordinate calibration transforming sub-pixel coordinates <-> calibrated data values.

Supports:
- Linear and Log10 axes independently on X and Y
- Full 2D affine projection from 4 calibration pins (handles rotated/skewed scans)
- Automatic snap-to-detected-plot-spines initialization
"""

from __future__ import annotations

import math
import numpy as np

from .models import AxisCalibration, PlotBounds


class CalibrationTransform:
    """Bijective pixel <-> data coordinate mapper built from an AxisCalibration."""

    def __init__(self, cal: AxisCalibration) -> None:
        self.cal = cal
        self._valid = False
        self._skew_deg = 0.0
        self._origin = np.zeros(2, dtype=np.float64)
        self._basis = np.eye(2, dtype=np.float64)
        self._basis_inv = np.eye(2, dtype=np.float64)
        self._x_s1 = 0.0
        self._x_s2 = 1.0
        self._y_s1 = 0.0
        self._y_s2 = 1.0
        self._solve()

    @property
    def is_valid(self) -> bool:
        return self._valid

    @property
    def skew_degrees(self) -> float:
        """Deviation from 90-degree orthogonality between calibrated X and Y axes."""
        return self._skew_deg

    def _solve(self) -> None:
        c = self.cal
        if not c.is_complete():
            self._valid = False
            return

        x1 = np.array(c.x1_px, dtype=np.float64)
        x2 = np.array(c.x2_px, dtype=np.float64)
        y1 = np.array(c.y1_px, dtype=np.float64)
        y2 = np.array(c.y2_px, dtype=np.float64)

        vx = x2 - x1  # pixel vector for X1 -> X2
        vy = y2 - y1  # pixel vector for Y1 -> Y2

        det = vx[0] * vy[1] - vx[1] * vy[0]
        if abs(det) < 1e-3:
            self._valid = False
            return

        # Compute intersection of line(x1, vx) and line(y1, vy) as calibration origin
        # x1 + alpha * vx = y1 + beta * vy  =>  [vx, -vy] [alpha, beta]^T = y1 - x1
        # Wait: even simpler, any pixel p satisfies:
        # p - origin = u * vx + v * vy
        # where u=0 at x1, u=1 at x2, v=0 at y1, v=1 at y2!
        # Let's solve directly via the linear basis M = [vx, vy]:
        # For any point p: [u_raw, v_raw]^T = M^-1 @ p
        # Notice u(x1) = (M^-1 @ x1)[0], u(x2) = (M^-1 @ x2)[0] = u(x1) + 1
        # and    v(y1) = (M^-1 @ y1)[1], v(y2) = (M^-1 @ y2)[1] = v(y1) + 1!
        # That works EVEN WHEN X1 != Y1 (e.g., X1 at x=10, Y1 at y=5) AND when axes are tilted!
        basis = np.column_stack((vx, vy))
        basis_inv = np.linalg.inv(basis)

        u0 = (basis_inv @ x1)[0]
        v0 = (basis_inv @ y1)[1]
        self._origin = basis @ np.array([u0, v0], dtype=np.float64)
        self._basis = basis
        self._basis_inv = basis_inv

        self._x_s1 = math.log10(c.x1_val) if c.x_log else float(c.x1_val)
        self._x_s2 = math.log10(c.x2_val) if c.x_log else float(c.x2_val)
        self._y_s1 = math.log10(c.y1_val) if c.y_log else float(c.y1_val)
        self._y_s2 = math.log10(c.y2_val) if c.y_log else float(c.y2_val)

        # Measure orthogonality angle for UI telemetry
        cos_ang = np.dot(vx, vy) / (np.linalg.norm(vx) * np.linalg.norm(vy) + 1e-12)
        angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(cos_ang)))))
        self._skew_deg = abs(90.0 - angle_deg)
        self._valid = True

    def pixel_to_data(self, px_x: float, px_y: float) -> tuple[float, float] | None:
        """Map a single image pixel coordinate to calibrated (X, Y) data value."""
        if not self._valid:
            return None
        p = np.array([px_x, px_y], dtype=np.float64) - self._origin
        uv = self._basis_inv @ p
        sx = self._x_s1 + uv[0] * (self._x_s2 - self._x_s1)
        sy = self._y_s1 + uv[1] * (self._y_s2 - self._y_s1)
        x = (10.0 ** sx) if self.cal.x_log else sx
        y = (10.0 ** sy) if self.cal.y_log else sy
        return (float(x), float(y))

    def pixels_to_data(self, pixels: np.ndarray) -> np.ndarray | None:
        """Vectorized conversion of (N, 2) pixel array to (N, 2) data array."""
        if not self._valid:
            return None
        pts = np.asarray(pixels, dtype=np.float64)
        if pts.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        uv = (pts - self._origin) @ self._basis_inv.T
        sx = self._x_s1 + uv[:, 0] * (self._x_s2 - self._x_s1)
        sy = self._y_s1 + uv[:, 1] * (self._y_s2 - self._y_s1)
        x = np.power(10.0, sx) if self.cal.x_log else sx
        y = np.power(10.0, sy) if self.cal.y_log else sy
        return np.column_stack((x, y))

    def data_to_pixel(self, x: float, y: float) -> tuple[float, float] | None:
        """Map calibrated data coordinates back to image pixel space."""
        if not self._valid:
            return None
        if (self.cal.x_log and x <= 0) or (self.cal.y_log and y <= 0):
            return None
        sx = math.log10(x) if self.cal.x_log else float(x)
        sy = math.log10(y) if self.cal.y_log else float(y)
        u = (sx - self._x_s1) / (self._x_s2 - self._x_s1)
        v = (sy - self._y_s1) / (self._y_s2 - self._y_s1)
        p = self._origin + self._basis @ np.array([u, v], dtype=np.float64)
        return (float(p[0]), float(p[1]))


def snap_calibration_to_bounds(bounds: PlotBounds, existing: AxisCalibration | None = None) -> AxisCalibration:
    """Create or update calibration pins snapped cleanly to detected plot spines."""
    cal = AxisCalibration(
        x1_px=(bounds.spine_left, bounds.spine_bottom),
        x2_px=(bounds.spine_right, bounds.spine_bottom),
        y1_px=(bounds.spine_left, bounds.spine_bottom),
        y2_px=(bounds.spine_left, bounds.spine_top),
        x1_val=existing.x1_val if existing else 0.0,
        x2_val=existing.x2_val if existing else 100.0,
        y1_val=existing.y1_val if existing else 0.0,
        y2_val=existing.y2_val if existing else 1.0,
        x_log=existing.x_log if existing else False,
        y_log=existing.y_log if existing else False,
    )
    return cal


def snap_point_to_spines(
    px_x: float,
    px_y: float,
    bounds: PlotBounds | None,
    snap_radius_px: float = 6.0,
) -> tuple[float, float]:
    """Magnetically snap a cursor coordinate to nearby detected axis spines."""
    if bounds is None:
        return (px_x, px_y)
    sx, sy = px_x, px_y
    if abs(px_x - bounds.spine_left) <= snap_radius_px:
        sx = bounds.spine_left
    elif abs(px_x - bounds.spine_right) <= snap_radius_px:
        sx = bounds.spine_right

    if abs(px_y - bounds.spine_bottom) <= snap_radius_px:
        sy = bounds.spine_bottom
    elif abs(px_y - bounds.spine_top) <= snap_radius_px:
        sy = bounds.spine_top
    return (sx, sy)
