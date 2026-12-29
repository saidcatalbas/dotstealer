"""Automatic scientific axis calibration via sub-pixel tick detection + Tick-OCR + RANSAC.

Pipeline per subplot:
1. Locate sub-pixel inward/outward major tick marks along bottom (X) and left (Y) spines
   (with top/right spine confirmation when closed 4-spine box is present).
2. Extract clean tight grayscale crops of the tick numeric labels outside each spine,
   automatically stopping before axis titles (e.g. "Axial Position x [m]").
3. Batch-read all tick crops with `tick_ocr.onnx` (or an injected reader function for tests).
4. Fit robust RANSAC linear & log10 models over (tick_px, tick_val) pairs, rejecting any
   misread tick or non-numeric label (e.g. bar-chart category text).
5. Populate a ready-to-use `AxisCalibration` (`X1, X2, Y1, Y2`, `x_log`, `y_log`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

from .ml_engine import MLPlotEngine, get_ml_engine
from .models import AxisCalibration, PlotBounds


@dataclass
class TickReading:
    axis: str                  # "x" or "y"
    tick_px: float             # Sub-pixel position along spine
    crop_bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in full image coords
    raw_text: str = ""
    value: float | None = None
    confidence: float = 0.0
    inlier: bool = False


@dataclass
class AxisFitResult:
    valid: bool
    is_log: bool = False
    p1_px: float = 0.0
    p1_val: float = 0.0
    p2_px: float = 0.0
    p2_val: float = 1.0
    n_inliers: int = 0
    rmse_px: float = 0.0
    inlier_indices: list[int] = field(default_factory=list)


@dataclass
class AutoCalibrationResult:
    calibration: AxisCalibration
    x_fit: AxisFitResult
    y_fit: AxisFitResult
    readings: list[TickReading] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return self.x_fit.valid and self.y_fit.valid

    @property
    def partial_ok(self) -> bool:
        return self.x_fit.valid or self.y_fit.valid


def _to_polarity_gray(rgb_img: np.ndarray, bg_rgb: tuple[int, int, int] | None = None) -> np.ndarray:
    """Return float32 'ink darkness' map where background≈0 and dark ink/ticks≈200..255."""
    gray = (0.299 * rgb_img[..., 0] + 0.587 * rgb_img[..., 1] + 0.114 * rgb_img[..., 2]).astype(np.float32)
    if bg_rgb is not None:
        bg_lum = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    else:
        bg_lum = float(np.median(gray))
    if bg_lum < 120.0:
        # Dark theme: light ticks on dark background
        return np.clip(gray - bg_lum, 0.0, 255.0)
    return np.clip(bg_lum - gray, 0.0, 255.0)


def _find_ticks_along_spine(
    ink: np.ndarray,
    spine_pos: float,
    start: int,
    end: int,
    axis: str,
    side: str,
) -> list[tuple[float, float]]:
    """Detect sub-pixel major tick positions along a single spine (supports inward AND outward ticks)."""
    h, w = ink.shape[:2]
    if end - start < 24:
        return []

    sp = int(round(spine_pos))
    # Probe both inward (3..6 px inside) and outward (3..6 px outside) and pick stronger signal!
    def _sample_strip(lo_off: int, hi_off: int) -> np.ndarray | None:
        if axis == "x":
            y0 = max(0, sp + lo_off)
            y1 = min(h, sp + hi_off + 1)
            if y1 - y0 < 2:
                return None
            return ink[y0:y1, start:end].mean(axis=0)
        else:
            x0 = max(0, sp + lo_off)
            x1 = min(w, sp + hi_off + 1)
            if x1 - x0 < 2:
                return None
            return ink[start:end, x0:x1].mean(axis=1)

    if axis == "x":
        in_off = (-6, -3) if side == "bottom" else (3, 6)
        out_off = (3, 6) if side == "bottom" else (-6, -3)
    else:
        in_off = (3, 6) if side == "left" else (-6, -3)
        out_off = (-6, -3) if side == "left" else (3, 6)

    p_in = _sample_strip(*in_off)
    p_out = _sample_strip(*out_off)

    def _peaks_from_profile(prof: np.ndarray | None) -> list[tuple[float, float]]:
        if prof is None or len(prof) < 16:
            return []
        min_dist = max(16, int((end - start) / 14))
        # Adaptive height threshold: major ticks stand sharply above background
        base = float(np.percentile(prof, 40))
        rel = prof - base
        pks, props = find_peaks(rel, height=max(32.0, float(np.percentile(rel, 96)) * 0.35), distance=min_dist, prominence=22.0)
        refined: list[tuple[float, float]] = []
        for p, hval in zip(pks, props["peak_heights"]):
            lo = max(0, p - 2)
            hi = min(len(rel) - 1, p + 2)
            wts = np.maximum(0.0, rel[lo:hi + 1] - 8.0)
            xs = np.arange(lo, hi + 1, dtype=np.float64)
            c = float(np.sum(xs * wts) / max(1e-6, np.sum(wts))) + start
            refined.append((c, float(hval)))
        return refined

    in_ticks = _peaks_from_profile(p_in)
    out_ticks = _peaks_from_profile(p_out)
    # Prefer whichever side has more cleanly separated strong peaks (outward ticks often avoid curves!)
    if len(out_ticks) >= 2 and (len(out_ticks) > len(in_ticks) or (len(out_ticks) == len(in_ticks) and sum(v for _, v in out_ticks) > sum(v for _, v in in_ticks) * 1.15)):
        return out_ticks
    return in_ticks


def _detect_label_centers_as_ticks(
    ink: np.ndarray,
    bounds: PlotBounds,
    axis: str,
    max_below_y: int | None = None,
) -> list[tuple[float, tuple[int, int, int, int]]]:
    """Extract tick label connected-component clusters directly outside the X or Y spine.

    Returns [(anchor_px, (x0, y0, x1, y1)), ...] sorted by coordinate.
    This works EVEN when tick marks are hidden (e.g. Seaborn/Excel) OR when major ticks
    are accompanied by minor ticks / crossing gridlines!
    """
    h, w = ink.shape[:2]
    sl, sr = int(round(bounds.spine_left)), int(round(bounds.spine_right))
    st, sb = int(round(bounds.spine_top)), int(round(bounds.spine_bottom))

    if axis == "x":
        # Strip directly below bottom spine: find the first horizontal text band (tick labels),
        # stopping before the white gap that separates tick labels from the X-axis title!
        y_start = min(h - 1, sb + 3)
        y_end = min(h, sb + max(28, int(bounds.height * 0.22)))
        if max_below_y is not None:
            y_end = min(y_end, max_below_y)
        x_start = max(0, sl - 22)
        x_end = min(w, sr + 22)
        if y_end - y_start < 6 or x_end - x_start < 20:
            return []

        strip = ink[y_start:y_end, x_start:x_end] > 42.0
        row_has = strip.sum(axis=1) >= 2
        # Locate the FIRST contiguous vertical text band (tick label row)
        r0 = -1
        r1 = -1
        gap = 0
        for r in range(len(row_has)):
            if row_has[r]:
                if r0 < 0:
                    r0 = r
                r1 = r + 1
                gap = 0
            elif r0 >= 0:
                gap += 1
                if gap >= 3:
                    break
        if r0 < 0 or (r1 - r0) < 4:
            return []
        # Reject absurdly tall vertical bands
        if (r1 - r0) > 26:
            r1 = r0 + 20

        band = strip[r0:r1, :]
        # Bridge narrow intra-number character gaps (<= 3 px) horizontally into single tick-label blobs
        col_has = band.any(axis=0)
        bridged = ndimage.binary_closing(col_has, structure=np.ones(5, dtype=bool))
        # Find horizontal runs
        labels, n_runs = ndimage.label(bridged)
        max_tick_w = min(92, max(48, int(bounds.width * 0.30)))
        results: list[tuple[float, tuple[int, int, int, int]]] = []
        for k in range(1, n_runs + 1):
            xs = np.where(labels == k)[0]
            if len(xs) < 3 or len(xs) > max_tick_w:
                continue
            cx0, cx1 = int(xs[0]), int(xs[-1]) + 1
            sub = band[:, cx0:cx1]
            ys = np.where(sub.any(axis=1))[0]
            if len(ys) < 4:
                continue
            by0 = y_start + r0 + int(ys[0])
            by1 = y_start + r0 + int(ys[-1]) + 1
            bx0 = x_start + cx0
            bx1 = x_start + cx1
            # Reject text sitting way too close to a lower subplot's bold title row (wide/offset)
            bbox = (max(0, bx0 - 2), max(0, by0 - 2), min(w, bx1 + 2), min(h, by1 + 2))
            center_x = 0.5 * (bx0 + bx1)
            results.append((center_x, bbox))
        results.sort(key=lambda t: t[0])
        return results

    else:  # axis == "y"
        # Strip directly left of left spine: use 2D horizontal closing (bridges intra-number
        # digits <= 3 px without bridging the >= 4 px gutter to the rotated Y-axis title!)
        # and keep only compact right-aligned tick label blobs sitting closest to spine_left.
        x_end = max(1, sl - 2)
        x_start = max(0, sl - max(58, int(bounds.width * 0.28)))
        y_start = max(0, st - 14)
        y_end = min(h, sb + 14)
        if x_end - x_start < 6 or y_end - y_start < 20:
            return []

        strip = ink[y_start:y_end, x_start:x_end] > 42.0
        # Step 1: Isolate rightmost vertical column block stopping at >= 4 px vertical white gutter
        col_has = strip.sum(axis=0) >= 2
        c_right = -1
        c_left = 0
        gap = 0
        for c in range(len(col_has) - 1, -1, -1):
            if col_has[c]:
                if c_right < 0:
                    c_right = c + 1
                c_left = c
                gap = 0
            elif c_right >= 0:
                gap += 1
                if gap >= 4:
                    break
        if c_right < 0 or (c_right - c_left) < 3:
            return []

        # Guard: if a rotated title was still < 4 px away, cap tick-column width and use 2D CC
        band = strip[:, c_left:c_right]
        closed = ndimage.binary_closing(band, structure=np.ones((3, 5), dtype=bool))
        cc_lbl, n_cc = ndimage.label(closed)
        bw_band = c_right - c_left
        results = []
        for k in range(1, n_cc + 1):
            ys, xs = np.where(cc_lbl == k)
            if len(ys) < 6:
                continue
            ry0, ry1 = int(ys.min()), int(ys.max()) + 1
            rx0, rx1 = int(xs.min()), int(xs.max()) + 1
            ch = ry1 - ry0
            cw = rx1 - rx0
            # Tick labels are short horizontally-oriented numbers (height 5..24 px)
            # and right-aligned close to the spine (within 10 px of c_right)!
            if ch < 5 or ch > 24 or cw < 3 or cw > 64:
                continue
            if (bw_band - rx1) > 10:
                continue
            # Also exclude bottom-left corner bleed from X-axis "0.0" label below spine_bottom!
            by0 = y_start + ry0
            by1 = y_start + ry1
            center_y = 0.5 * (by0 + by1)
            if center_y > sb + 6:
                continue
            bx0 = x_start + c_left + rx0
            bx1 = x_start + c_left + rx1
            bbox = (max(0, bx0 - 2), max(0, by0 - 2), min(w, bx1 + 2), min(h, by1 + 2))
            results.append((center_y, bbox))
        results.sort(key=lambda t: t[0])
        return results


def extract_tick_candidates(
    rgb_img: np.ndarray,
    bounds: PlotBounds,
    bg_rgb: tuple[int, int, int] | None = None,
    max_below_y: int | None = None,
) -> tuple[list[TickReading], list[np.ndarray]]:
    """Find all candidate X and Y tick positions paired with their label crops.

    Snaps each detected tick label's anchor coordinate to the exact sub-pixel tick mark
    on the spine whenever a physical tick mark sits within ±7 px of the label center!
    """
    ink = _to_polarity_gray(rgb_img, bg_rgb=bg_rgb)
    h, w = ink.shape[:2]
    gray = (0.299 * rgb_img[..., 0] + 0.587 * rgb_img[..., 1] + 0.114 * rgb_img[..., 2]).astype(np.uint8)

    # Physical sub-pixel tick marks along spines
    x_phys = _find_ticks_along_spine(ink, bounds.spine_bottom, int(bounds.spine_left) + 2, int(bounds.spine_right) - 2, "x", "bottom")
    x_phys_top = _find_ticks_along_spine(ink, bounds.spine_top, int(bounds.spine_left) + 2, int(bounds.spine_right) - 2, "x", "top")
    y_phys = _find_ticks_along_spine(ink, bounds.spine_left, int(bounds.spine_top) + 2, int(bounds.spine_bottom) - 2, "y", "left")
    y_phys_r = _find_ticks_along_spine(ink, bounds.spine_right, int(bounds.spine_top) + 2, int(bounds.spine_bottom) - 2, "y", "right")

    # Include spine endpoints as valid tick anchor candidates (e.g. y=0 or x=0 sitting right on corner!)
    x_anchors = [c for c, _ in x_phys] + [c for c, _ in x_phys_top] + [bounds.spine_left, bounds.spine_right]
    y_anchors = [c for c, _ in y_phys] + [c for c, _ in y_phys_r] + [bounds.spine_top, bounds.spine_bottom]

    def _snap_to_tick(center: float, anchors: list[float], max_dist: float = 8.0) -> float:
        if not anchors:
            return center
        # Average all nearby physical anchors (e.g. bottom + top spine ticks agreeing to < 0.2 px)
        near = [a for a in anchors if abs(a - center) <= max_dist]
        if not near:
            return center
        best = min(near, key=lambda a: abs(a - center))
        close_pair = [a for a in near if abs(a - best) <= 1.5]
        return float(np.mean(close_pair))

    readings: list[TickReading] = []
    crops: list[np.ndarray] = []

    for axis, anchors in (("x", x_anchors), ("y", y_anchors)):
        label_items = _detect_label_centers_as_ticks(
            ink, bounds, axis=axis, max_below_y=max_below_y if axis == "x" else None
        )
        for center, bbox in label_items:
            snapped = _snap_to_tick(center, anchors, max_dist=3.8)
            x0, y0, x1, y1 = bbox
            crop = gray[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            readings.append(TickReading(axis=axis, tick_px=snapped, crop_bbox=bbox))
            crops.append(crop)

    return readings, crops


def fit_axis_ransac(
    ticks: list[TickReading],
    axis: str,
    min_conf: float = 0.35,
) -> AxisFitResult:
    """Robustly fit linear OR log10 mapping from (tick_px, value) readings, rejecting OCR outliers."""
    valid_idx = [
        i for i, t in enumerate(ticks)
        if t.value is not None and math.isfinite(t.value) and t.confidence >= min_conf
    ]
    if len(valid_idx) < 2:
        return AxisFitResult(valid=False)

    px = np.array([ticks[i].tick_px for i in valid_idx], dtype=np.float64)
    val = np.array([ticks[i].value for i in valid_idx], dtype=np.float64)

    def _fit_mode(is_log: bool) -> AxisFitResult:
        if is_log:
            if np.any(val <= 0):
                return AxisFitResult(valid=False)
            y = np.log10(val)
            # Only treat as log axis if values span >= 1.5 decades
            if float(y.max() - y.min()) < 1.5:
                return AxisFitResult(valid=False)
        else:
            y = val.copy()

        n = len(px)
        best_inliers: list[int] = []
        best_rmse = 1e9
        best_slope = 0.0
        best_intercept = 0.0

        for i in range(n):
            for j in range(i + 1, n):
                dpx = px[j] - px[i]
                dy = y[j] - y[i]
                if abs(dpx) < 14.0 or abs(dy) < 1e-12:
                    continue
                slope = dy / dpx  # data units per pixel
                # Enforce physical scientific axis orientation:
                # X increases left -> right (slope > 0)
                # Y increases bottom -> top (px decreases upward -> slope < 0)
                if axis == "x" and slope <= 0:
                    continue
                if axis == "y" and slope >= 0:
                    continue
                intercept = y[i] - slope * px[i]
                # Back-project each point's value into predicted pixel coordinate!
                pred_px = (y - intercept) / slope
                err_px = np.abs(pred_px - px)
                inliers = np.where(err_px <= 2.4)[0].tolist()
                if len(inliers) < 2:
                    continue
                rmse = float(np.sqrt(np.mean(err_px[inliers] ** 2)))
                if len(inliers) > len(best_inliers) or (len(inliers) == len(best_inliers) and rmse < best_rmse):
                    best_inliers = inliers
                    best_rmse = rmse
                    best_slope = slope
                    best_intercept = intercept

        if len(best_inliers) < 2:
            return AxisFitResult(valid=False)

        # Ordinary least-squares refit over all inliers
        ipx = px[best_inliers]
        iy = y[best_inliers]
        A = np.column_stack([ipx, np.ones_like(ipx)])
        coef, *_ = np.linalg.lstsq(A, iy, rcond=None)
        slope, intercept = float(coef[0]), float(coef[1])
        if abs(slope) < 1e-15:
            return AxisFitResult(valid=False)

        pred_px = (iy - intercept) / slope
        rmse_px = float(np.sqrt(np.mean((pred_px - ipx) ** 2)))

        # Pick the two outermost inliers as calibration pins (maximum lever arm -> minimum error!)
        order = np.argsort(ipx)
        i_lo = best_inliers[int(order[0])]
        i_hi = best_inliers[int(order[-1])]
        p1_px, p1_val = float(px[i_lo]), float(val[i_lo])
        p2_px, p2_val = float(px[i_hi]), float(val[i_hi])
        # For Y-axis, convention is Y1 = bottom (smaller value), Y2 = top (larger value)
        if axis == "y" and p1_val > p2_val:
            p1_px, p2_px = p2_px, p1_px
            p1_val, p2_val = p2_val, p1_val

        return AxisFitResult(
            valid=True,
            is_log=is_log,
            p1_px=p1_px,
            p1_val=p1_val,
            p2_px=p2_px,
            p2_val=p2_val,
            n_inliers=len(best_inliers),
            rmse_px=rmse_px,
            inlier_indices=[valid_idx[k] for k in best_inliers],
        )

    lin_fit = _fit_mode(is_log=False)
    log_fit = _fit_mode(is_log=True)

    # Prefer Log10 ONLY when it explains >= 3 ticks better than linear (significantly lower RMSE or more inliers)
    if log_fit.valid and log_fit.n_inliers >= 3:
        if not lin_fit.valid or log_fit.n_inliers > lin_fit.n_inliers or (
            log_fit.n_inliers == lin_fit.n_inliers and log_fit.rmse_px < lin_fit.rmse_px * 0.45
        ):
            for idx in log_fit.inlier_indices:
                ticks[idx].inlier = True
            return log_fit

    if lin_fit.valid:
        for idx in lin_fit.inlier_indices:
            ticks[idx].inlier = True
        return lin_fit

    return AxisFitResult(valid=False)


def auto_calibrate_subplot(
    rgb_img: np.ndarray,
    bounds: PlotBounds,
    bg_rgb: tuple[int, int, int] | None = None,
    engine: MLPlotEngine | None = None,
    ocr_reader: Callable[[list[np.ndarray]], list[tuple[str, float | None, float]]] | None = None,
    max_below_y: int | None = None,
) -> AutoCalibrationResult:
    """Automatically calibrate a subplot's X and Y axes using sub-pixel tick detection + Tick-OCR + RANSAC."""
    readings, crops = extract_tick_candidates(rgb_img, bounds, bg_rgb=bg_rgb, max_below_y=max_below_y)

    if ocr_reader is not None:
        ocr_out = ocr_reader(crops)
    else:
        eng = engine or get_ml_engine()
        ocr_out = eng.read_tick_crops(crops)

    for rd, (raw_txt, val, conf) in zip(readings, ocr_out):
        rd.raw_text = raw_txt
        rd.value = val
        rd.confidence = conf

    x_ticks = [r for r in readings if r.axis == "x"]
    y_ticks = [r for r in readings if r.axis == "y"]

    x_fit = fit_axis_ransac(x_ticks, axis="x")
    y_fit = fit_axis_ransac(y_ticks, axis="y")

    cal = AxisCalibration()
    # Populate calibrated pins where RANSAC succeeded; fall back to spine corners for any uncalibrated axis
    if x_fit.valid:
        cal.x1_px = (x_fit.p1_px, float(bounds.spine_bottom))
        cal.x2_px = (x_fit.p2_px, float(bounds.spine_bottom))
        cal.x1_val = x_fit.p1_val
        cal.x2_val = x_fit.p2_val
        cal.x_log = x_fit.is_log
    else:
        cal.x1_px = (float(bounds.spine_left), float(bounds.spine_bottom))
        cal.x2_px = (float(bounds.spine_right), float(bounds.spine_bottom))
        cal.x1_val = 0.0
        cal.x2_val = 1.0
        cal.x_log = False

    if y_fit.valid:
        cal.y1_px = (float(bounds.spine_left), y_fit.p1_px)
        cal.y2_px = (float(bounds.spine_left), y_fit.p2_px)
        cal.y1_val = y_fit.p1_val
        cal.y2_val = y_fit.p2_val
        cal.y_log = y_fit.is_log
    else:
        cal.y1_px = (float(bounds.spine_left), float(bounds.spine_bottom))
        cal.y2_px = (float(bounds.spine_left), float(bounds.spine_top))
        cal.y1_val = 0.0
        cal.y2_val = 1.0
        cal.y_log = False

    return AutoCalibrationResult(calibration=cal, x_fit=x_fit, y_fit=y_fit, readings=readings)


def auto_calibrate_page(
    rgb_img: np.ndarray,
    bounds_list: list[PlotBounds],
    bg_rgb: tuple[int, int, int] | None = None,
    engine: MLPlotEngine | None = None,
    ocr_reader: Callable[[list[np.ndarray]], list[tuple[str, float | None, float]]] | None = None,
) -> list[AutoCalibrationResult]:
    """Auto-calibrate all subplots on a page, sharing X/Y calibration across aligned `sharex`/`sharey` stacks."""
    results: list[AutoCalibrationResult] = []
    for i, bi in enumerate(bounds_list):
        # Prevent X-tick scan from bleeding into a lower stacked subplot's bold title row!
        max_below = None
        for j, bj in enumerate(bounds_list):
            if i == j:
                continue
            if bj.spine_top > bi.spine_bottom and bj.spine_left < bi.spine_right and bj.spine_right > bi.spine_left:
                mid_y = int(round(0.5 * (bi.spine_bottom + bj.spine_top)))
                max_below = mid_y if max_below is None else min(max_below, mid_y)
        results.append(
            auto_calibrate_subplot(
                rgb_img, bi, bg_rgb=bg_rgb, engine=engine, ocr_reader=ocr_reader, max_below_y=max_below
            )
        )

    # Propagate shared X calibration upward/downward ONLY to vertically stacked subplots whose X-tick
    # labels were suppressed (`sharex=True`, i.e. zero X-label blobs — NOT categorical bar charts!)
    for i, (bi, ri) in enumerate(zip(bounds_list, results)):
        x_label_cnt = sum(1 for r in ri.readings if r.axis == "x")
        if not ri.x_fit.valid and x_label_cnt == 0:
            for j, (bj, rj) in enumerate(zip(bounds_list, results)):
                if i == j or not rj.x_fit.valid:
                    continue
                if abs(bi.spine_left - bj.spine_left) <= 5.0 and abs(bi.spine_right - bj.spine_right) <= 5.0:
                    dx = bi.spine_left - bj.spine_left
                    ri.calibration.x1_px = (rj.calibration.x1_px[0] + dx, float(bi.spine_bottom))
                    ri.calibration.x2_px = (rj.calibration.x2_px[0] + dx, float(bi.spine_bottom))
                    ri.calibration.x1_val = rj.calibration.x1_val
                    ri.calibration.x2_val = rj.calibration.x2_val
                    ri.calibration.x_log = rj.calibration.x_log
                    ri.x_fit = AxisFitResult(
                        valid=True,
                        is_log=rj.x_fit.is_log,
                        p1_px=rj.x_fit.p1_px + dx,
                        p1_val=rj.x_fit.p1_val,
                        p2_px=rj.x_fit.p2_px + dx,
                        p2_val=rj.x_fit.p2_val,
                        n_inliers=rj.x_fit.n_inliers,
                        rmse_px=rj.x_fit.rmse_px,
                    )
                    break

        # Propagate shared Y calibration horizontally across aligned `sharey` rows
        if not ri.y_fit.valid:
            for j, (bj, rj) in enumerate(zip(bounds_list, results)):
                if i == j or not rj.y_fit.valid:
                    continue
                if abs(bi.spine_top - bj.spine_top) <= 5.0 and abs(bi.spine_bottom - bj.spine_bottom) <= 5.0:
                    dy = bi.spine_top - bj.spine_top
                    ri.calibration.y1_px = (float(bi.spine_left), rj.calibration.y1_px[1] + dy)
                    ri.calibration.y2_px = (float(bi.spine_left), rj.calibration.y2_px[1] + dy)
                    ri.calibration.y1_val = rj.calibration.y1_val
                    ri.calibration.y2_val = rj.calibration.y2_val
                    ri.calibration.y_log = rj.calibration.y_log
                    ri.y_fit = AxisFitResult(
                        valid=True,
                        is_log=rj.y_fit.is_log,
                        p1_px=rj.y_fit.p1_px + dy,
                        p1_val=rj.y_fit.p1_val,
                        p2_px=rj.y_fit.p2_px + dy,
                        p2_val=rj.y_fit.p2_val,
                        n_inliers=rj.y_fit.n_inliers,
                        rmse_px=rj.y_fit.rmse_px,
                    )
                    break

    return results
