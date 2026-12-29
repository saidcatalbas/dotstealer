"""Intelligent 1-click direct curve tracer, auto-curve discovery, and scatter marker detector.

Key advantages over WebPlotDigitizer:
1. Click directly on any curve -> traces ONLY that curve along its connected/tangent
   trajectory with sub-pixel centerline precision. Never sprays dots on legends or labels.
2. Momentum-guided crossing disambiguation & dashed/dotted gap bridging.
3. Anti-aliasing-aware CIELAB line-projection color scoring (works cleanly on thin
   anti-aliased colored lines AND solid/dashed black scientific curves).
4. One-click "Auto-Detect All Curves" discovers distinct curves inside the plot frame
   automatically while respecting legend/text/gridline exclusions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy import ndimage
from scipy.signal import savgol_filter

from .color import compute_curve_score_map, delta_e, rgb_to_lab, rgb_tuple_to_lab
from .models import DataPoint, PlotAnalysis, TraceParams


@dataclass
class TraceResult:
    """Output of tracing a single curve or scatter series."""

    color_rgb: tuple[int, int, int]
    color_lab: tuple[float, float, float]
    seed_px: tuple[float, float]
    raw_points: list[tuple[float, float]]
    sampled_points: list[DataPoint]


def _sample_seed_color(
    rgb_img: np.ndarray,
    lab_img: np.ndarray,
    seed_x: float,
    seed_y: float,
    analysis: PlotAnalysis,
    snap_radius: int = 10,
) -> tuple[tuple[int, int], tuple[int, int, int], tuple[float, float, float]]:
    """Snap seed to nearest foreground curve core pixel and extract un-blended core color."""
    h, w = rgb_img.shape[:2]
    cx = int(round(np.clip(seed_x, 0, w - 1)))
    cy = int(round(np.clip(seed_y, 0, h - 1)))

    x0 = max(0, cx - snap_radius)
    x1 = min(w, cx + snap_radius + 1)
    y0 = max(0, cy - snap_radius)
    y1 = min(h, cy + snap_radius + 1)

    patch_lab = lab_img[y0:y1, x0:x1]
    patch_rgb = rgb_img[y0:y1, x0:x1]
    b_lab = np.array(analysis.bg_lab, dtype=np.float32)
    de_bg = np.sqrt(np.sum((patch_lab - b_lab) ** 2, axis=-1))

    # Avoid snapping onto axis spines or light gridlines when a real curve is nearby
    forbidden = np.zeros(de_bg.shape, dtype=bool)
    if analysis.axis_mask is not None:
        forbidden |= analysis.axis_mask[y0:y1, x0:x1]
    if analysis.grid_mask is not None:
        forbidden |= analysis.grid_mask[y0:y1, x0:x1]

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx - seed_x, yy - seed_y)

    # Prefer high contrast close to click point (ridge core)
    valid = (de_bg >= 12.0) & (~forbidden)
    if not np.any(valid):
        valid = de_bg >= 8.0
    if not np.any(valid):
        rgb_t = tuple(int(c) for c in rgb_img[cy, cx])
        return (cx, cy), rgb_t, tuple(float(v) for v in lab_img[cy, cx])

    # Proximity-weighted contrast picks the exact curve user clicked rather than a neighboring curve
    snap_score = np.where(valid, de_bg / (1.0 + 0.45 * dist), -1.0)
    flat_idx = int(np.argmax(snap_score))
    py, px = np.unravel_index(flat_idx, snap_score.shape)
    sx, sy = x0 + int(px), y0 + int(py)

    # Sample core pixels within a tiny 5x5 neighborhood around snapped ridge center
    rx0, rx1 = max(0, sx - 2), min(w, sx + 3)
    ry0, ry1 = max(0, sy - 2), min(h, sy + 3)
    core_lab = lab_img[ry0:ry1, rx0:rx1].reshape(-1, 3)
    core_rgb = rgb_img[ry0:ry1, rx0:rx1].reshape(-1, 3)
    core_de = np.sqrt(np.sum((core_lab - b_lab) ** 2, axis=-1))

    # Take top 35% highest-contrast pixels (eliminates anti-aliased washed-out edge pixels!)
    thresh = float(np.percentile(core_de, 65))
    keep = core_de >= max(thresh, 10.0)
    if not np.any(keep):
        keep = core_de >= float(np.max(core_de)) - 1e-3

    med_rgb = np.median(core_rgb[keep], axis=0)
    med_lab = np.median(core_lab[keep], axis=0)
    rgb_tuple = (int(round(med_rgb[0])), int(round(med_rgb[1])), int(round(med_rgb[2])))
    lab_tuple = (float(med_lab[0]), float(med_lab[1]), float(med_lab[2]))
    return (sx, sy), rgb_tuple, lab_tuple


def _extract_column_runs(col_scores: np.ndarray, score_thresh: float) -> list[tuple[float, int, int, float]]:
    """Return list of (centroid_y, y_start, y_end, peak_score) for active runs in a column."""
    active = col_scores >= score_thresh
    if not np.any(active):
        return []
    idx = np.flatnonzero(active)
    gaps = np.diff(idx)
    splits = np.flatnonzero(gaps > 2)  # merge 1px vertical micro-glitches inside thick stroke
    starts = np.concatenate(([0], splits + 1))
    ends = np.concatenate((splits, [idx.size - 1]))
    runs: list[tuple[float, int, int, float]] = []
    for s, e in zip(starts, ends):
        y0 = int(idx[s])
        y1 = int(idx[e])
        w_slice = col_scores[y0 : y1 + 1]
        # Sharpen weights with power 1.5 so sub-pixel centroid locks tightly onto curve core!
        weights = np.power(np.maximum(w_slice, 1e-5), 1.5)
        ys = np.arange(y0, y1 + 1, dtype=np.float64)
        cy = float(np.sum(ys * weights) / np.sum(weights))
        runs.append((cy, y0, y1, float(np.max(w_slice))))
    return runs


def _trace_single_valued(
    score_roi: np.ndarray,
    seed_rx: int,
    seed_ry: int,
    max_gap_px: int,
    smooth_centerline: bool,
    excl_roi: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Bidirectional momentum-guided sub-pixel y(x) tracer anchored at (seed_rx, seed_ry).

    Handles:
    - Smooth curves and sharp peaks
    - Crossing curves (follows tangent momentum + consistent stroke thickness)
    - Dashed / dotted / grid-interrupted curves (coasts across gaps <= max_gap_px)
    - Steep vertical segments (captures full vertical stroke span cleanly)
    - Complete topological immunity to disconnected distant legend swatches!
    """
    ph, pw = score_roi.shape
    score_thresh = 0.28

    # Find exact run containing seed_ry at seed_rx
    init_runs = _extract_column_runs(score_roi[:, seed_rx], score_thresh)
    if not init_runs:
        # Try immediate neighbors ±2 cols
        for dx in (1, -1, 2, -2):
            nx = seed_rx + dx
            if 0 <= nx < pw:
                init_runs = _extract_column_runs(score_roi[:, nx], score_thresh)
                if init_runs:
                    seed_rx = nx
                    break
    if not init_runs:
        return []

    # Pick run closest to seed_ry
    seed_run = min(init_runs, key=lambda r: abs(r[0] - seed_ry))
    seed_y_sub = seed_run[0]
    seed_y0, seed_y1 = seed_run[1], seed_run[2]
    seed_thickness = float(seed_y1 - seed_y0 + 1)

    def _march(direction: int) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = [(float(seed_rx), seed_y_sub)]
        slope = 0.0
        cur_y = seed_y_sub
        prev_ry0, prev_ry1 = seed_y0, seed_y1
        cur_thick = max(1.0, seed_thickness)
        gap_count = 0
        excl_coast = 0
        x = seed_rx + direction

        while 0 <= x < pw:
            if len(pts) >= 4:
                recent = pts[-min(7, len(pts)) :]
                xs_r = np.array([p[0] for p in recent], dtype=np.float64)
                ys_r = np.array([p[1] for p in recent], dtype=np.float64)
                dx_span = xs_r[-1] - xs_r[0]
                if abs(dx_span) >= 2.0:
                    w_r = np.linspace(0.4, 1.0, len(recent))
                    xm = np.sum(w_r * xs_r) / np.sum(w_r)
                    ym = np.sum(w_r * ys_r) / np.sum(w_r)
                    denom = float(np.sum(w_r * (xs_r - xm) ** 2))
                    if denom > 1e-6:
                        raw_slope = float(np.sum(w_r * (xs_r - xm) * (ys_r - ym)) / denom)
                        slope = float(np.clip(raw_slope, -18.0, 18.0))
            elif len(pts) >= 2:
                dx_s = pts[-1][0] - pts[0][0]
                if abs(dx_s) >= 1.0:
                    slope = float(np.clip((pts[-1][1] - pts[0][1]) / dx_s, -12.0, 12.0))

            total_gap = gap_count + excl_coast
            eff_slope = slope * (0.95 ** min(total_gap, 40))
            y_pred = cur_y + eff_slope * direction * (total_gap + 1)

            in_excluded_box = False
            if excl_roi is not None:
                yp_i = int(np.clip(round(y_pred), 0, ph - 1))
                y_band_lo = max(0, yp_i - 8)
                y_band_hi = min(ph, yp_i + 9)
                in_excluded_box = bool(np.any(excl_roi[y_band_lo:y_band_hi, x]))

            runs = _extract_column_runs(score_roi[:, x], score_thresh)
            matched_run = None

            if runs:
                steep_pad = min(22.0, abs(slope) * 2.5)
                base_radius = max(7.0, cur_thick * 1.8 + steep_pad)
                search_radius = base_radius + 0.35 * gap_count + (0.22 * excl_coast if excl_coast > 0 else 0.0)
                search_radius = min(search_radius, 65.0)

                best_cost = 1e9
                for r in runs:
                    cy, ry0, ry1, peak = r
                    r_thick = float(ry1 - ry0 + 1)

                    # Direct pixel-interval adjacency between column x-1 and column x handles arbitrary
                    # near-vertical cliffs (e.g. dy/dx = 15 on rapid step rises!)
                    vert_adjacent = (gap_count == 0) and (ry0 <= prev_ry1 + 3) and (ry1 >= prev_ry0 - 3)

                    if ry0 - 1.5 <= y_pred <= ry1 + 1.5:
                        dist_pred = abs(cy - y_pred) * 0.45
                    else:
                        dist_pred = min(abs(cy - y_pred), abs(ry0 - y_pred), abs(ry1 - y_pred))

                    if vert_adjacent:
                        dist_eff = min(dist_pred, abs(cy - cur_y) * 0.35, 3.0)
                    elif gap_count == 0 and (ry0 - 2 <= cur_y <= ry1 + 2):
                        dist_eff = min(dist_pred, abs(cy - cur_y) * 0.55)
                    else:
                        dist_eff = dist_pred

                    if not vert_adjacent and dist_eff > search_radius:
                        continue

                    thick_penalty = 0.0
                    if r_thick > max(6.0, cur_thick * 2.8) and abs(slope) < 2.0 and not vert_adjacent:
                        thick_penalty = 0.25 * (r_thick - cur_thick)

                    cost = dist_eff + thick_penalty - 1.5 * peak
                    if cost < best_cost:
                        best_cost = cost
                        matched_run = r

            if matched_run is not None:
                cy, ry0, ry1, _ = matched_run
                r_thick = float(ry1 - ry0 + 1)

                if r_thick > max(8.0, cur_thick * 2.6) and abs(slope) < 1.8 and (ry0 <= y_pred <= ry1):
                    y_accept = 0.70 * y_pred + 0.30 * cy
                else:
                    y_accept = cy
                    cur_thick = 0.85 * cur_thick + 0.15 * min(r_thick, cur_thick * 1.8)

                pts.append((float(x), float(y_accept)))
                cur_y = y_accept
                prev_ry0, prev_ry1 = ry0, ry1
                gap_count = 0
                excl_coast = 0
            else:
                if in_excluded_box and excl_coast < int(0.55 * pw):
                    # Coast cleanly behind an excluded legend/text box without placing dots inside it!
                    excl_coast += 1
                else:
                    gap_count += 1
                    if gap_count > max_gap_px:
                        break

            x += direction

        return pts

    left_pts = _march(-1)
    right_pts = _march(+1)

    # Combine left (reversed, excluding duplicate seed) + right
    combined = list(reversed(left_pts[1:])) + right_pts
    if len(combined) < 2:
        return combined

    # Gentle edge-preserving Savitzky-Golay smoothing on contiguous spans to remove 0.2px quantization ripple
    if smooth_centerline and len(combined) >= 9:
        xs = np.array([p[0] for p in combined], dtype=np.float64)
        ys = np.array([p[1] for p in combined], dtype=np.float64)
        # Smooth only contiguous runs (don't blur across big gaps or sharp corners)
        gaps = np.diff(xs)
        splits = np.flatnonzero(gaps > 4.0)
        seg_starts = np.concatenate(([0], splits + 1))
        seg_ends = np.concatenate((splits + 1, [len(xs)]))
        ys_out = ys.copy()
        for s, e in zip(seg_starts, seg_ends):
            seg_len = e - s
            if seg_len >= 7:
                win = min(7, seg_len if seg_len % 2 == 1 else seg_len - 1)
                if win >= 5:
                    ys_out[s:e] = savgol_filter(ys[s:e], window_length=win, polyorder=2)
        combined = [(float(x), float(y)) for x, y in zip(xs, ys_out)]

    return combined


def _trace_parametric(
    score_roi: np.ndarray,
    seed_rx: int,
    seed_ry: int,
    max_gap_px: int,
) -> list[tuple[float, float]]:
    """Trace multi-valued curves, hysteresis loops, or phase portraits via ridge ordering."""
    ph, pw = score_roi.shape
    mask = score_roi >= 0.30
    if not np.any(mask):
        return []

    # Morphological closing by 1px heals micro-pinholes before connected labeling
    closed = ndimage.binary_closing(mask, structure=np.ones((3, 3)))
    labeled, n_lbl = ndimage.label(closed, structure=np.ones((3, 3)))
    if n_lbl == 0:
        return []

    # Find label at (or nearest to) seed
    seed_lbl = int(labeled[seed_ry, seed_rx])
    if seed_lbl == 0:
        ys, xs = np.nonzero(labeled > 0)
        if ys.size == 0:
            return []
        d2 = (xs - seed_rx) ** 2 + (ys - seed_ry) ** 2
        best = int(np.argmin(d2))
        if d2[best] > 144:
            return []
        seed_lbl = int(labeled[ys[best], xs[best]])

    comp = (labeled == seed_lbl) & mask
    # Extract ridge / centerline pixels using distance transform local maxima
    dist = ndimage.distance_transform_edt(comp)
    max_filt = ndimage.maximum_filter(dist, size=3)
    ridge = comp & (dist >= np.maximum(0.9, max_filt - 0.35))
    ry, rx = np.nonzero(ridge)
    if rx.size < 3:
        ry, rx = np.nonzero(comp)
    if rx.size < 2:
        return []

    # Downsample dense ridge pixels into clean spatial nodes (~3px grid buckets with score-weighted centroids)
    cell = 3
    buckets: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    for y_i, x_i in zip(ry, rx):
        key = (int(x_i) // cell, int(y_i) // cell)
        buckets.setdefault(key, []).append((float(x_i), float(y_i), float(score_roi[y_i, x_i])))

    nodes = []
    for vals in buckets.values():
        ws = np.array([v[2] for v in vals], dtype=np.float64)
        wx = float(np.sum(np.array([v[0] for v in vals]) * ws) / np.sum(ws))
        wy = float(np.sum(np.array([v[1] for v in vals]) * ws) / np.sum(ws))
        nodes.append((wx, wy))

    if len(nodes) < 2:
        return nodes

    pts_arr = np.array(nodes, dtype=np.float64)
    # Start near seed and walk bidirectionally using minimum turning-angle nearest neighbor
    d_seed = np.hypot(pts_arr[:, 0] - seed_rx, pts_arr[:, 1] - seed_ry)
    start_idx = int(np.argmin(d_seed))
    visited = np.zeros(len(nodes), dtype=bool)
    visited[start_idx] = True
    step_limit = max(12.0, float(min(max_gap_px, 28)))

    def _walk(init_vec: np.ndarray | None) -> list[int]:
        path = [start_idx]
        vec = init_vec
        while True:
            cur = pts_arr[path[-1]]
            rem_idx = np.flatnonzero(~visited)
            if rem_idx.size == 0:
                break
            diffs = pts_arr[rem_idx] - cur
            dists = np.hypot(diffs[:, 0], diffs[:, 1])
            near_mask = dists <= step_limit
            if not np.any(near_mask):
                break
            cand_idx = rem_idx[near_mask]
            cand_diffs = diffs[near_mask]
            cand_dists = dists[near_mask]

            if vec is not None:
                v_norm = float(np.linalg.norm(vec))
                if v_norm > 1e-6:
                    unit_v = vec / v_norm
                    cos_a = np.sum((cand_diffs / (cand_dists[:, None] + 1e-9)) * unit_v, axis=1)
                    # Prefer continuing straight ahead over sharp turns
                    cost = cand_dists * (1.5 - 0.75 * cos_a)
                else:
                    cost = cand_dists
            else:
                cost = cand_dists

            pick_local = int(np.argmin(cost))
            nxt = int(cand_idx[pick_local])
            new_vec = pts_arr[nxt] - cur
            vec = new_vec if vec is None else (0.5 * vec + 0.5 * new_vec)
            visited[nxt] = True
            path.append(nxt)
        return path

    fwd = _walk(None)
    init_bwd = -(pts_arr[fwd[1]] - pts_arr[fwd[0]]) if len(fwd) >= 2 else None
    bwd = _walk(init_bwd)
    ordered_idx = list(reversed(bwd[1:])) + fwd
    return [(float(pts_arr[i, 0]), float(pts_arr[i, 1])) for i in ordered_idx]


def _rdp_indices(pts: np.ndarray, epsilon: float) -> list[int]:
    """Iterative Ramer-Douglas-Peucker polyline simplification returning kept indices."""
    n = pts.shape[0]
    if n <= 2:
        return list(range(n))
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e <= s + 1:
            continue
        p0 = pts[s]
        p1 = pts[e]
        seg = p1 - p0
        seg_len_sq = float(np.dot(seg, seg))
        sub = pts[s + 1 : e]
        if seg_len_sq < 1e-12:
            dists = np.linalg.norm(sub - p0, axis=1)
        else:
            cross = np.abs(seg[0] * (sub[:, 1] - p0[1]) - seg[1] * (sub[:, 0] - p0[0]))
            dists = cross / math.sqrt(seg_len_sq)
        rel_max = int(np.argmax(dists))
        if float(dists[rel_max]) > epsilon:
            mid = s + 1 + rel_max
            keep[mid] = True
            stack.append((s, mid))
            stack.append((mid, e))
    return list(np.flatnonzero(keep))


def resample_raw_points(
    raw_points: list[tuple[float, float]],
    sampling_mode: str = "adaptive",
    target_points: int = 80,
) -> list[DataPoint]:
    """Resample raw traced pixel polyline cleanly according to user strategy."""
    if not raw_points:
        return []
    n = len(raw_points)
    target = max(5, int(target_points))

    if sampling_mode == "raw" or n <= 3:
        return [DataPoint(px_x=float(x), px_y=float(y), source="traced") for x, y in raw_points]

    pts = np.asarray(raw_points, dtype=np.float64)

    if sampling_mode == "uniform_x":
        # Resample evenly by X (if mostly monotonic in X) or by arclength otherwise,
        # strictly skipping large occluded gaps (e.g., where a curve passes behind a legend box!)
        xs = pts[:, 0]
        if np.all(np.diff(xs) >= -0.5) and (xs[-1] - xs[0]) > 2.0:
            uniq_x, uniq_idx = np.unique(xs, return_index=True)
            uniq_y = pts[uniq_idx, 1]
            if uniq_x.size >= 2:
                # Split into contiguous traced segments (do not interpolate across >42px legend occlusions)
                big_gaps = np.flatnonzero(np.diff(uniq_x) > 42.0)
                seg_starts = np.concatenate(([0], big_gaps + 1))
                seg_ends = np.concatenate((big_gaps + 1, [uniq_x.size]))
                total_traced_span = sum(
                    max(0.0, float(uniq_x[e - 1] - uniq_x[s])) for s, e in zip(seg_starts, seg_ends) if e - s >= 2
                )
                out_pts: list[DataPoint] = []
                for s, e in zip(seg_starts, seg_ends):
                    if e - s < 2:
                        out_pts.append(DataPoint(px_x=float(uniq_x[s]), px_y=float(uniq_y[s]), source="traced"))
                        continue
                    span = float(uniq_x[e - 1] - uniq_x[s])
                    seg_n = max(2, int(round(target * (span / max(total_traced_span, 1e-6)))))
                    seg_n = min(seg_n, e - s)
                    xg = np.linspace(uniq_x[s], uniq_x[e - 1], seg_n)
                    yg = np.interp(xg, uniq_x[s:e], uniq_y[s:e])
                    for x_v, y_v in zip(xg, yg):
                        out_pts.append(DataPoint(px_x=float(x_v), px_y=float(y_v), source="traced"))
                return out_pts

        # Parametric arclength fallback
        seg_lens = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum[-1])
        if total_len < 1e-6:
            return [DataPoint(px_x=float(pts[0, 0]), px_y=float(pts[0, 1]), source="traced")]
        s_grid = np.linspace(0.0, total_len, min(target, n))
        gx = np.interp(s_grid, cum, pts[:, 0])
        gy = np.interp(s_grid, cum, pts[:, 1])
        return [DataPoint(px_x=float(x), px_y=float(y), source="traced") for x, y in zip(gx, gy)]

    # Adaptive curvature-preserving sampling: binary search RDP epsilon + max-segment subdivision
    # so long straight lines still get evenly spaced guide points while peaks stay razor-sharp!
    if n <= target:
        return [DataPoint(px_x=float(x), px_y=float(y), source="traced") for x, y in raw_points]

    lo, hi = 0.05, 18.0
    best_idx = list(range(n))
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        idx = _rdp_indices(pts, mid)
        if len(idx) > target:
            lo = mid
        else:
            best_idx = idx
            hi = mid

    # Ensure no excessively long gap between consecutive kept points on flat linear curves
    seg_lens = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    total_len = float(np.sum(seg_lens))
    max_step = max(8.0, (total_len / max(8, target)) * 2.1)

    final_idx: list[int] = [best_idx[0]]
    for nxt in best_idx[1:]:
        prev = final_idx[-1]
        span = float(np.hypot(pts[nxt, 0] - pts[prev, 0], pts[nxt, 1] - pts[prev, 1]))
        if span > max_step and (nxt - prev) > 1:
            n_sub = int(math.ceil(span / max_step))
            sub_indices = np.linspace(prev, nxt, n_sub + 1, dtype=int)[1:]
            for si in sub_indices:
                if int(si) != final_idx[-1]:
                    final_idx.append(int(si))
        else:
            final_idx.append(nxt)

    return [DataPoint(px_x=float(pts[i, 0]), px_y=float(pts[i, 1]), source="traced") for i in final_idx]


def trace_curve_from_seed(
    rgb_img: np.ndarray,
    seed_x: float,
    seed_y: float,
    analysis: PlotAnalysis,
    params: TraceParams | None = None,
    lab_img: np.ndarray | None = None,
) -> TraceResult | None:
    """Trace a single scientific curve directly from one user click on the curve."""
    if params is None:
        params = TraceParams()
    if lab_img is None:
        lab_img = rgb_to_lab(rgb_img)

    bounds = analysis.bounds
    (sx, sy), color_rgb, color_lab = _sample_seed_color(rgb_img, lab_img, seed_x, seed_y, analysis)

    # Ensure seed lies inside plot interior
    if not bounds.contains(sx, sy):
        return None

    x0, x1 = bounds.x_min, bounds.x_max
    y0, y1 = bounds.y_min, bounds.y_max
    roi_lab = lab_img[y0:y1, x0:x1]

    score_roi = compute_curve_score_map(roi_lab, color_lab, analysis.bg_lab, tolerance=params.color_tolerance)

    # Zero out exclusion regions (auto-detected legend boxes + user boxes)
    excl_mask = analysis.build_exclusion_mask(include_auto=params.use_auto_exclusions)
    score_roi[excl_mask[y0:y1, x0:x1]] = 0.0

    # Zero out pixel-level AI text & reference-line masks unless the user deliberately clicked on one
    seed_ix = int(np.clip(round(sx), 0, analysis.image_width - 1))
    seed_iy = int(np.clip(round(sy), 0, analysis.image_height - 1))
    if params.use_auto_exclusions and analysis.text_mask is not None:
        if not bool(analysis.text_mask[seed_iy, seed_ix]):
            score_roi[analysis.text_mask[y0:y1, x0:x1]] = 0.0

    # Zero out axis spines/ticks
    if analysis.axis_mask is not None:
        score_roi[analysis.axis_mask[y0:y1, x0:x1]] = 0.0

    # Zero out gridlines (especially crucial for gray/black curves; colored curves are already protected in grid_mask)
    if params.suppress_gridlines and analysis.grid_mask is not None:
        target_chroma = float(math.hypot(color_lab[1], color_lab[2]))
        if target_chroma < 14.0:
            score_roi[analysis.grid_mask[y0:y1, x0:x1]] = 0.0
        else:
            # For colored curves, only suppress grid pixels with low curve score
            score_roi[analysis.grid_mask[y0:y1, x0:x1] & (score_roi < 0.45)] = 0.0

    seed_rx = int(np.clip(sx - x0, 0, (x1 - x0) - 1))
    seed_ry = int(np.clip(sy - y0, 0, (y1 - y0) - 1))

    if params.mode == "parametric":
        roi_pts = _trace_parametric(score_roi, seed_rx, seed_ry, max_gap_px=params.max_gap_px)
    else:
        roi_pts = _trace_single_valued(
            score_roi,
            seed_rx,
            seed_ry,
            max_gap_px=params.max_gap_px,
            smooth_centerline=params.smooth_centerline,
            excl_roi=excl_mask[y0:y1, x0:x1],
        )

    if len(roi_pts) < 3:
        return None

    raw_pts = [(float(px + x0), float(py + y0)) for px, py in roi_pts]
    sampled = resample_raw_points(raw_pts, sampling_mode=params.sampling_mode, target_points=params.target_points)

    return TraceResult(
        color_rgb=color_rgb,
        color_lab=color_lab,
        seed_px=(float(sx), float(sy)),
        raw_points=raw_pts,
        sampled_points=sampled,
    )


def detect_bar_chart_series(
    rgb_img: np.ndarray,
    analysis: PlotAnalysis,
    lab_img: np.ndarray | None = None,
) -> list[TraceResult]:
    """Automatically detect vertical bar charts and extract exact bar top-center coordinates grouped by color.

    Returns an empty list if the plot is not a bar chart so line-curve tracing proceeds normally.
    """
    if lab_img is None:
        lab_img = rgb_to_lab(rgb_img)

    b = analysis.bounds
    x0, x1 = b.x_min, b.x_max
    y0, y1 = b.y_min, b.y_max
    pw, ph = x1 - x0, y1 - y0
    if pw < 50 or ph < 40:
        return []

    roi_lab = lab_img[y0:y1, x0:x1]
    roi_rgb = rgb_img[y0:y1, x0:x1]
    b_lab = np.array(analysis.bg_lab, dtype=np.float32)
    de_bg = np.sqrt(np.sum((roi_lab - b_lab) ** 2, axis=-1))

    # A vertical bar rests on the bottom baseline (within 5px of y1) and has solid uniform interior.
    # Split touching bars of DIFFERENT colors at horizontal Lab jumps (>= 16) before opening!
    fg = de_bg >= 16.0
    lab_dx = np.zeros((ph, pw), dtype=np.float32)
    lab_dx[:, 1:] = np.sqrt(np.sum((roi_lab[:, 1:, :] - roi_lab[:, :-1, :]) ** 2, axis=-1))
    color_seam = lab_dx >= 18.0
    fg_split = fg & (~color_seam)

    # Opening with (4, 4) wipes out thin 1-3px curves/text while keeping even short 8px bars!
    solid = ndimage.binary_opening(fg_split, structure=np.ones((4, 4), dtype=bool))
    if not np.any(solid):
        return []

    labeled, n_lbl = ndimage.label(solid, structure=np.ones((3, 3), dtype=np.int32))
    if n_lbl == 0:
        return []

    slices = ndimage.find_objects(labeled)
    bars: list[tuple[float, float, int, int, tuple[int, int, int], tuple[float, float, float]]] = []
    # Each bar: (cx, top_y, bw, bh, rgb, lab)
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        ry, rx = slc
        bh = ry.stop - ry.start
        bw = rx.stop - rx.start
        if bw < 6 or bw > int(0.40 * pw) or bh < 5:
            continue
        # Must sit cleanly anchored on bottom baseline
        if (ph - ry.stop) > 6:
            continue
        comp = labeled[ry, rx] == idx
        fill = float(np.sum(comp)) / float(max(1, bw * bh))
        if fill < 0.76:
            continue
        # Refine exact top edge on un-opened `fg` inside the bar's central columns
        c_lo = rx.start + max(1, bw // 4)
        c_hi = max(c_lo + 1, rx.stop - max(1, bw // 4))
        col_fg = fg[max(0, ry.start - 4) : ry.stop, c_lo:c_hi]
        row_occ = np.mean(col_fg, axis=1)
        top_hits = np.flatnonzero(row_occ >= 0.65)
        exact_top_ry = (max(0, ry.start - 4) + int(top_hits[0])) if top_hits.size else ry.start
        cx = x0 + 0.5 * (rx.start + rx.stop - 1)
        top_y = float(y0 + exact_top_ry)

        # Sample pure interior bar color (avoid edges/borders)
        ir0, ir1 = ry.start + max(1, bh // 4), max(ry.start + max(1, bh // 4) + 1, ry.stop - max(1, bh // 4))
        ic0, ic1 = rx.start + max(1, bw // 4), max(rx.start + max(1, bw // 4) + 1, rx.stop - max(1, bw // 4))
        med_rgb = np.median(roi_rgb[ir0:ir1, ic0:ic1].reshape(-1, 3), axis=0)
        med_lab = np.median(roi_lab[ir0:ir1, ic0:ic1].reshape(-1, 3), axis=0)
        bars.append(
            (
                cx,
                top_y,
                bw,
                bh,
                (int(round(med_rgb[0])), int(round(med_rgb[1])), int(round(med_rgb[2]))),
                (float(med_lab[0]), float(med_lab[1]), float(med_lab[2])),
            )
        )

    # Require >= 3 bottom-anchored solid bars covering >= 20% of plot width to confirm a bar chart
    if len(bars) < 3:
        return []
    total_bar_w = sum(bar[2] for bar in bars)
    if total_bar_w < 0.20 * pw:
        return []

    # Group bars by CIELAB color (e.g., Coarse blue / Medium red / Fine green)
    groups: list[tuple[tuple[int, int, int], tuple[float, float, float], list[tuple[float, float]]]] = []
    for cx, top_y, _, _, rgb_t, lab_t in sorted(bars, key=lambda t: t[0]):
        matched = False
        for g_rgb, g_lab, pts in groups:
            if delta_e(lab_t, g_lab) < 28.0:
                pts.append((cx, top_y))
                matched = True
                break
        if not matched:
            groups.append((rgb_t, lab_t, [(cx, top_y)]))

    results: list[TraceResult] = []
    for g_rgb, g_lab, pts in groups:
        pts.sort(key=lambda p: p[0])
        sampled = [DataPoint(px_x=px, px_y=py, source="marker") for px, py in pts]
        results.append(
            TraceResult(
                color_rgb=g_rgb,
                color_lab=g_lab,
                seed_px=pts[0],
                raw_points=pts,
                sampled_points=sampled,
            )
        )
    return results


def auto_detect_curves(
    rgb_img: np.ndarray,
    analysis: PlotAnalysis,
    params: TraceParams | None = None,
    lab_img: np.ndarray | None = None,
    max_curves: int = 8,
) -> list[TraceResult]:
    """Automatically discover and trace all distinct curves (or bar-chart tops) inside the plot frame.

    Automatically excludes legends, text labels, axis spines, ticks, and gridlines!
    """
    if params is None:
        params = TraceParams()
    if lab_img is None:
        lab_img = rgb_to_lab(rgb_img)

    # First check if this subplot is a vertical bar chart (e.g., flow split / grouped bar chart)
    bar_series = detect_bar_chart_series(rgb_img, analysis, lab_img=lab_img)
    if bar_series:
        return bar_series

    bounds = analysis.bounds
    x0, x1 = bounds.x_min, bounds.x_max
    y0, y1 = bounds.y_min, bounds.y_max
    pw, ph = x1 - x0, y1 - y0
    if pw < 40 or ph < 40:
        return []

    roi_lab = lab_img[y0:y1, x0:x1]
    roi_rgb = rgb_img[y0:y1, x0:x1]
    b_lab = np.array(analysis.bg_lab, dtype=np.float32)
    de_bg = np.sqrt(np.sum((roi_lab - b_lab) ** 2, axis=-1))
    chroma = np.hypot(roi_lab[..., 1], roi_lab[..., 2])

    excl_mask = analysis.build_exclusion_mask(include_auto=params.use_auto_exclusions)
    valid = ~excl_mask[y0:y1, x0:x1]
    if analysis.axis_mask is not None:
        valid &= ~analysis.axis_mask[y0:y1, x0:x1]
    if params.suppress_gridlines and analysis.grid_mask is not None:
        valid &= ~analysis.grid_mask[y0:y1, x0:x1]
    if analysis.text_mask is not None and params.use_auto_exclusions:
        valid &= ~analysis.text_mask[y0:y1, x0:x1]

    # Collect strong foreground curve candidate pixels; isolate un-blended curve cores via
    # local contrast ridge filtering (eliminates anti-aliased fringes WITHOUT penalizing muted hues!)
    local_max_de = ndimage.maximum_filter(de_bg, size=3)
    is_core = (de_bg >= 20.0) & (de_bg >= 0.80 * local_max_de)
    fg = valid & is_core
    if not np.any(fg):
        fg = valid & (de_bg >= 18.0)
    if not np.any(fg):
        return []

    # Step 1: Discover distinct curve color prototypes (chromatic hues + strong achromatic)
    prototypes: list[tuple[float, float, float]] = []

    # 1a. Chromatic curve prototypes via quantized Lab core histogram peaks (zero global chroma bias)
    chrom_mask = fg & (chroma >= 14.0)
    if int(np.sum(chrom_mask)) >= 16:
        core_lab = roi_lab[chrom_mask]

        # Coarse quantization in Lab (bin size 12) + greedy peak picking with Lab separation >= 20
        q = np.round(core_lab / 12.0).astype(np.int32)
        keys = (q[:, 0] + 100) * 10000 + (q[:, 1] + 100) * 100 + (q[:, 2] + 100)
        uniq, counts = np.unique(keys, return_counts=True)
        order = np.argsort(counts)[::-1]
        min_pix = max(14, int(0.025 * pw))
        for idx in order:
            if int(counts[idx]) < min_pix:
                break
            k = uniq[idx]
            med = np.median(core_lab[keys == k], axis=0)
            cand = (float(med[0]), float(med[1]), float(med[2]))
            if all(delta_e(cand, p) >= 20.0 for p in prototypes):
                prototypes.append(cand)
            if len(prototypes) >= max_curves:
                break

    # 1b. Achromatic curve prototype (e.g., black/dark-gray scientific curve)
    achrom_mask = fg & (chroma < 14.0) & (de_bg >= 34.0)
    if int(np.sum(achrom_mask)) >= max(30, int(0.10 * pw)):
        a_lab = roi_lab[achrom_mask]
        med_a = np.median(a_lab, axis=0)
        cand_a = (float(med_a[0]), float(med_a[1]), float(med_a[2]))
        if all(delta_e(cand_a, p) >= 22.0 for p in prototypes):
            prototypes.append(cand_a)

    # Step 2: For each color prototype, find strongest interior curve component(s) and trace them
    results: list[TraceResult] = []
    claimed_mask = np.zeros((ph, pw), dtype=bool)
    min_span_px = max(28.0, 0.14 * pw)

    for proto_lab in prototypes:
        if len(results) >= max_curves:
            break
        score_roi = compute_curve_score_map(roi_lab, proto_lab, analysis.bg_lab, tolerance=params.color_tolerance)
        score_roi[~valid] = 0.0

        # Suppress pixels already claimed by an earlier traced curve
        avail = (score_roi >= 0.35) & (~claimed_mask)
        if not np.any(avail):
            continue

        # Label connected components to find cleanest seed(s) — reject tiny isolated specks
        labeled, n_lbl = ndimage.label(avail, structure=np.ones((3, 3)))
        if n_lbl == 0:
            continue

        slices = ndimage.find_objects(labeled)
        comp_info: list[tuple[float, int, int, int]] = []  # (span_score, lbl, width, count)
        for lbl_i, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            ry, rx = slc
            cw = rx.stop - rx.start
            ch = ry.stop - ry.start
            cnt = int(np.sum(labeled[ry, rx] == lbl_i))
            if cnt < 6:
                continue
            # Prefer horizontally extended or tall curve segments over isolated dots
            span_score = float(max(cw, ch)) + 0.15 * cnt
            comp_info.append((span_score, lbl_i, cw, cnt))

        comp_info.sort(key=lambda t: t[0], reverse=True)

        # Allow up to 2 distinct curves of the same color (e.g. solid + dashed black curves!)
        traced_for_proto = 0
        for _, lbl_i, _, _ in comp_info:
            if traced_for_proto >= 2 or len(results) >= max_curves:
                break
            comp_mask = (labeled == lbl_i) & (~claimed_mask)
            if int(np.sum(comp_mask)) < 6:
                continue

            # Pick a strong ridge seed pixel near the middle of this component
            ys, xs = np.nonzero(comp_mask)
            med_x = float(np.median(xs))
            # Pick point closest to median x with highest curve score
            scores_at = score_roi[ys, xs]
            seed_rank = scores_at - 0.004 * np.abs(xs - med_x)
            best_i = int(np.argmax(seed_rank))
            srx, sry = int(xs[best_i]), int(ys[best_i])

            tr = trace_curve_from_seed(
                rgb_img,
                float(srx + x0),
                float(sry + y0),
                analysis,
                params=params,
                lab_img=lab_img,
            )
            if tr is None or len(tr.raw_points) < 8:
                continue

            # Structural filter: reject short flat stray artifacts (e.g., missed mini-swatch)
            raw_arr = np.asarray(tr.raw_points, dtype=np.float64)
            span_x = float(raw_arr[:, 0].max() - raw_arr[:, 0].min())
            span_y = float(raw_arr[:, 1].max() - raw_arr[:, 1].min())
            if max(span_x, span_y) < min_span_px:
                continue

            # Deduplicate against already-found traces (average distance < 4px over overlap)
            is_dup = False
            for prev in results:
                prev_arr = np.asarray(prev.raw_points, dtype=np.float64)
                # Fast overlap check via subsampled points
                sub = raw_arr[:: max(1, len(raw_arr) // 30)]
                dmat = np.hypot(
                    sub[:, 0:1] - prev_arr[:: max(1, len(prev_arr) // 60), 0][None, :],
                    sub[:, 1:2] - prev_arr[:: max(1, len(prev_arr) // 60), 1][None, :],
                )
                min_d = np.min(dmat, axis=1)
                if float(np.mean(min_d < 4.5)) > 0.72:
                    is_dup = True
                    break
            if is_dup:
                continue

            results.append(tr)
            traced_for_proto += 1

            # Mark traced ribbon on claimed_mask so same curve isn't rediscovered
            for px, py in tr.raw_points:
                ix = int(round(px)) - x0
                iy = int(round(py)) - y0
                if 0 <= ix < pw and 0 <= iy < ph:
                    claimed_mask[max(0, iy - 4) : min(ph, iy + 5), max(0, ix - 3) : min(pw, ix + 4)] = True

    # Sort discovered curves cleanly by mean Y (top-to-bottom on plot)
    results.sort(key=lambda r: float(np.mean([p[1] for p in r.raw_points])))
    return results


def detect_markers_from_seed(
    rgb_img: np.ndarray,
    seed_x: float,
    seed_y: float,
    analysis: PlotAnalysis,
    params: TraceParams | None = None,
    lab_img: np.ndarray | None = None,
) -> TraceResult | None:
    """Detect all scatter-plot markers matching a single clicked sample marker.

    Automatically excludes legend markers, text labels, axes, and gridlines!
    """
    if params is None:
        params = TraceParams()
    if lab_img is None:
        lab_img = rgb_to_lab(rgb_img)

    bounds = analysis.bounds
    (sx, sy), color_rgb, color_lab = _sample_seed_color(rgb_img, lab_img, seed_x, seed_y, analysis, snap_radius=12)
    if not bounds.contains(sx, sy):
        return None

    x0, x1 = bounds.x_min, bounds.x_max
    y0, y1 = bounds.y_min, bounds.y_max
    roi_lab = lab_img[y0:y1, x0:x1]

    score_roi = compute_curve_score_map(roi_lab, color_lab, analysis.bg_lab, tolerance=params.color_tolerance)
    excl_mask = analysis.build_exclusion_mask(include_auto=params.use_auto_exclusions)
    score_roi[excl_mask[y0:y1, x0:x1]] = 0.0
    if analysis.axis_mask is not None:
        score_roi[analysis.axis_mask[y0:y1, x0:x1]] = 0.0
    if params.suppress_gridlines and analysis.grid_mask is not None:
        score_roi[analysis.grid_mask[y0:y1, x0:x1] & (score_roi < 0.5)] = 0.0

    mask = score_roi >= 0.34
    labeled, n_lbl = ndimage.label(mask, structure=np.ones((3, 3)))
    if n_lbl == 0:
        return None

    srx = int(np.clip(sx - x0, 0, (x1 - x0) - 1))
    sry = int(np.clip(sy - y0, 0, (y1 - y0) - 1))
    seed_lbl = int(labeled[sry, srx])
    if seed_lbl == 0:
        return None

    # Measure sample marker bounding size and area
    slices = ndimage.find_objects(labeled)
    s_slc = slices[seed_lbl - 1]
    if s_slc is None:
        return None
    s_h = s_slc[0].stop - s_slc[0].start
    s_w = s_slc[1].stop - s_slc[1].start
    s_area = int(np.sum(labeled[s_slc] == seed_lbl))
    ref_dim = max(3, max(s_w, s_h))

    centers: list[tuple[float, float]] = []
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        ry, rx = slc
        ch = ry.stop - ry.start
        cw = rx.stop - rx.start
        comp = labeled[ry, rx] == idx
        area = int(np.sum(comp))

        # Allow single markers (0.35x .. 2.4x sample area) and handle slightly touching pairs gracefully
        if area < max(4, int(0.32 * s_area)):
            continue
        if max(cw, ch) > max(26, int(3.2 * ref_dim)):
            continue

        if area <= int(2.6 * s_area) and max(cw, ch) <= int(1.9 * ref_dim) + 3:
            w_patch = np.where(comp, score_roi[ry, rx], 0.0)
            yy, xx = np.mgrid[ry.start : ry.stop, rx.start : rx.stop]
            w_sum = float(np.sum(w_patch))
            if w_sum > 1e-6:
                cx = float(np.sum(xx * w_patch) / w_sum) + x0
                cy = float(np.sum(yy * w_patch) / w_sum) + y0
                centers.append((cx, cy))
        else:
            # Split touching pair of markers using distance transform local peaks
            dt = ndimage.distance_transform_edt(comp)
            min_sep = max(3, int(0.6 * ref_dim))
            peaks = (dt == ndimage.maximum_filter(dt, size=min_sep)) & (dt >= max(1.2, 0.35 * np.max(dt)))
            py_i, px_i = np.nonzero(peaks)
            for p_y, p_x in zip(py_i, px_i):
                centers.append((float(rx.start + p_x + x0), float(ry.start + p_y + y0)))

    if not centers:
        return None

    centers.sort(key=lambda p: (p[0], p[1]))
    sampled = [DataPoint(px_x=x, px_y=y, source="marker") for x, y in centers]
    return TraceResult(
        color_rgb=color_rgb,
        color_lab=color_lab,
        seed_px=(float(sx), float(sy)),
        raw_points=centers,
        sampled_points=sampled,
    )


def trace_curve_in_box(
    rgb_img: np.ndarray,
    box_x0: int,
    box_y0: int,
    box_x1: int,
    box_y1: int,
    analysis: PlotAnalysis,
    params: TraceParams | None = None,
    lab_img: np.ndarray | None = None,
) -> TraceResult | None:
    """Trace the dominant curve strictly inside a user-drawn ROI box.

    Ideal for noisy scanned plots or isolating one specific segment without touching
    surrounding curves or annotations.
    """
    if params is None:
        params = TraceParams()
    if lab_img is None:
        lab_img = rgb_to_lab(rgb_img)

    h, w = rgb_img.shape[:2]
    b = analysis.bounds
    rx0 = max(b.x_min, min(w - 1, min(box_x0, box_x1)))
    rx1 = min(b.x_max, max(rx0 + 2, max(box_x0, box_x1)))
    ry0 = max(b.y_min, min(h - 1, min(box_y0, box_y1)))
    ry1 = min(b.y_max, max(ry0 + 2, max(box_y0, box_y1)))
    if (rx1 - rx0) < 6 or (ry1 - ry0) < 6:
        return None

    roi_lab = lab_img[ry0:ry1, rx0:rx1]
    roi_rgb = rgb_img[ry0:ry1, rx0:rx1]
    b_lab = np.array(analysis.bg_lab, dtype=np.float32)
    de_bg = np.sqrt(np.sum((roi_lab - b_lab) ** 2, axis=-1))

    excl_mask = analysis.build_exclusion_mask(include_auto=params.use_auto_exclusions)
    valid = ~excl_mask[ry0:ry1, rx0:rx1]
    if analysis.axis_mask is not None:
        valid &= ~analysis.axis_mask[ry0:ry1, rx0:rx1]
    if params.suppress_gridlines and analysis.grid_mask is not None:
        valid &= ~analysis.grid_mask[ry0:ry1, rx0:rx1]

    local_max = ndimage.maximum_filter(de_bg, size=3)
    fg = valid & (de_bg >= 18.0) & (de_bg >= 0.78 * local_max)
    if not np.any(fg):
        fg = valid & (de_bg >= 14.0)
    if not np.any(fg):
        return None

    # Pick dominant core color inside the drawn ROI box
    c_lab = roi_lab[fg]
    c_rgb = roi_rgb[fg]
    q = np.round(c_lab / 10.0).astype(np.int32)
    keys = (q[:, 0] + 100) * 10000 + (q[:, 1] + 100) * 100 + (q[:, 2] + 100)
    uniq, counts = np.unique(keys, return_counts=True)
    dom_key = uniq[int(np.argmax(counts))]
    dom_mask = keys == dom_key
    med_lab = np.median(c_lab[dom_mask], axis=0)
    med_rgb = np.median(c_rgb[dom_mask], axis=0)
    color_lab = (float(med_lab[0]), float(med_lab[1]), float(med_lab[2]))
    color_rgb = (int(round(med_rgb[0])), int(round(med_rgb[1])), int(round(med_rgb[2])))

    score_roi = compute_curve_score_map(roi_lab, color_lab, analysis.bg_lab, tolerance=params.color_tolerance)
    score_roi[~valid] = 0.0

    ys, xs = np.nonzero(score_roi >= 0.34)
    if xs.size < 4:
        return None
    med_x = float(np.median(xs))
    best_i = int(np.argmax(score_roi[ys, xs] - 0.005 * np.abs(xs - med_x)))
    srx, sry = int(xs[best_i]), int(ys[best_i])

    if params.mode == "parametric":
        roi_pts = _trace_parametric(score_roi, srx, sry, max_gap_px=params.max_gap_px)
    else:
        roi_pts = _trace_single_valued(
            score_roi,
            srx,
            sry,
            max_gap_px=params.max_gap_px,
            smooth_centerline=params.smooth_centerline,
            excl_roi=excl_mask[ry0:ry1, rx0:rx1],
        )
    if len(roi_pts) < 3:
        return None

    raw_pts = [(float(px + rx0), float(py + ry0)) for px, py in roi_pts]
    sampled = resample_raw_points(raw_pts, sampling_mode=params.sampling_mode, target_points=params.target_points)
    return TraceResult(
        color_rgb=color_rgb,
        color_lab=color_lab,
        seed_px=(float(srx + rx0), float(sry + ry0)),
        raw_points=raw_pts,
        sampled_points=sampled,
    )
