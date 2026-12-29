"""Automatic multi-subplot detection, axes spine snapping, gridline suppression, and legend/text rejection.

Handles:
- Single full-page plots (closed box, open L-axes, frameless distinct background)
- Multi-subplot pages (e.g., 2x2, 2x4, 4x2, 3x3 — 8+ subplots on a single page!)
- Zero-spacing shared-axis grids (`wspace=0` / `hspace=0`)
- Independent per-subplot legend rejection (framed + frameless), gridline masking, and axis snapping
"""

from __future__ import annotations

import uuid
import numpy as np
from scipy import ndimage

from .calibration import snap_calibration_to_bounds
from .color import estimate_background_rgb, rgb_to_lab
from .models import ExclusionBox, PageAnalysis, PlotAnalysis, PlotBounds, SubplotContext


def _max_gap_1d(arr: np.ndarray) -> int:
    """Return length of the longest contiguous False gap in a 1D boolean array."""
    if arr.size == 0:
        return 0
    if np.all(arr):
        return 0
    idx = np.flatnonzero(arr)
    if idx.size == 0:
        return int(arr.size)
    gaps = [int(idx[0]), int(arr.size - 1 - idx[-1])]
    if idx.size >= 2:
        gaps.append(int(np.max(np.diff(idx)) - 1))
    return max(gaps)


def _all_runs_1d(arr: np.ndarray, min_len: int, max_gap: int = 2, min_density: float = 0.72) -> list[tuple[int, int]]:
    """Return all (start, end_inclusive) runs with span >= min_len allowing <= max_gap bridge."""
    idx = np.flatnonzero(arr)
    if idx.size < 2:
        return []
    gaps = np.diff(idx)
    splits = np.flatnonzero(gaps > (max_gap + 1))
    starts = np.concatenate(([0], splits + 1))
    ends = np.concatenate((splits, [idx.size - 1]))
    out: list[tuple[int, int]] = []
    for s, e in zip(starts, ends):
        x0 = int(idx[s])
        x1 = int(idx[e])
        span = x1 - x0 + 1
        if span >= min_len:
            density = float(e - s + 1) / float(span)
            if density >= min_density:
                out.append((x0, x1))
    return out


def _collapse_segments(
    raw_segs: list[tuple[int, int, int, float]],
) -> list[tuple[float, int, int, int, float]]:
    """Merge adjacent 1-3px thick parallel line runs with matching endpoints into sub-pixel segments.

    Input tuples: `(coord, start, end, mean_de)`
    Output tuples: `(sub_coord, start, end, span, max_de)`
    """
    if not raw_segs:
        return []
    raw_segs.sort(key=lambda t: (t[0], t[1]))
    groups: list[list[tuple[int, int, int, float]]] = []
    for seg in raw_segs:
        c, s0, s1, de = seg
        placed = False
        for g in reversed(groups):
            gc, gs0, gs1, _ = g[-1]
            if c - gc > 3:
                break
            if abs(s0 - gs0) <= 8 and abs(s1 - gs1) <= 8:
                g.append(seg)
                placed = True
                break
        if not placed:
            groups.append([seg])

    collapsed: list[tuple[float, int, int, int, float]] = []
    for g in groups:
        weights = np.array([item[3] for item in g], dtype=np.float64)
        pos = float(np.sum(np.array([item[0] for item in g], dtype=np.float64) * weights) / np.sum(weights))
        s0 = min(item[1] for item in g)
        s1 = max(item[2] for item in g)
        max_de = max(item[3] for item in g)
        collapsed.append((pos, s0, s1, s1 - s0 + 1, max_de))
    return collapsed


def _make_bounds(sl: float, st: float, sr: float, sb: float, w: int, h: int, conf: float, is_auto: bool = True) -> PlotBounds:
    inset = 2
    x_min = min(w - 2, max(0, int(np.ceil(sl)) + inset))
    x_max = max(x_min + 2, min(w - 1, int(np.floor(sr)) - inset))
    y_min = min(h - 2, max(0, int(np.ceil(st)) + inset))
    y_max = max(y_min + 2, min(h - 1, int(np.floor(sb)) - inset))
    return PlotBounds(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        spine_left=float(sl),
        spine_right=float(sr),
        spine_top=float(st),
        spine_bottom=float(sb),
        confidence=float(conf),
        is_auto=is_auto,
    )


def _maybe_subdivide_shared_grid(
    box: tuple[float, float, float, float, float],
    spine_fg: np.ndarray,
    de_bg: np.ndarray,
) -> list[tuple[float, float, float, float, float]]:
    """Detect zero-spacing shared-axis grids (`wspace=0` / `hspace=0`) inside a single outer frame."""
    sl, st, sr, sb, outer_de = box
    x0, x1 = int(round(sl)), int(round(sr))
    y0, y1 = int(round(st)), int(round(sb))
    bw = x1 - x0
    bh = y1 - y0
    if bw < 140 and bh < 140:
        return [box]

    # Look for full-span internal vertical spines matching outer spine darkness
    v_cuts: list[float] = []
    if bw >= 160:
        inner_x_lo = x0 + max(30, int(0.10 * bw))
        inner_x_hi = x1 - max(30, int(0.10 * bw))
        raw_v = []
        for x in range(inner_x_lo, inner_x_hi + 1):
            col = spine_fg[y0 + 2 : y1 - 1, x]
            if col.size > 0 and float(np.mean(col)) >= 0.90:
                m_de = float(np.mean(de_bg[y0 + 2 : y1 - 1, x][col]))
                if m_de >= max(28.0, 0.82 * outer_de):
                    raw_v.append((x, y0, y1, m_de))
        for pos, _, _, _, _ in _collapse_segments(raw_v):
            v_cuts.append(pos)

    h_cuts: list[float] = []
    if bh >= 160:
        inner_y_lo = y0 + max(30, int(0.10 * bh))
        inner_y_hi = y1 - max(30, int(0.10 * bh))
        raw_h = []
        for y in range(inner_y_lo, inner_y_hi + 1):
            row = spine_fg[y, x0 + 2 : x1 - 1]
            if row.size > 0 and float(np.mean(row)) >= 0.90:
                m_de = float(np.mean(de_bg[y, x0 + 2 : x1 - 1][row]))
                if m_de >= max(28.0, 0.82 * outer_de):
                    raw_h.append((y, x0, x1, m_de))
        for pos, _, _, _, _ in _collapse_segments(raw_h):
            h_cuts.append(pos)

    def _is_regular_partition(lo: float, hi: float, cuts: list[float]) -> bool:
        if not cuts:
            return False
        edges = [lo] + sorted(cuts) + [hi]
        spans = np.diff(edges)
        if np.any(spans < 45.0):
            return False
        ratio = float(np.max(spans) / max(float(np.min(spans)), 1e-6))
        return ratio <= 1.08

    use_v = _is_regular_partition(sl, sr, v_cuts)
    use_h = _is_regular_partition(st, sb, h_cuts)

    # Guard against a single black reference line (axhline(0)) splitting 1 plot in half:
    # Require >= 2 cuts OR both horizontal & vertical cuts OR exact equal half (< 3% tolerance)
    if use_v and not use_h and len(v_cuts) == 1:
        edges = [sl, v_cuts[0], sr]
        if abs((edges[1] - edges[0]) - (edges[2] - edges[1])) / max(bw, 1) > 0.03:
            use_v = False
    if use_h and not use_v and len(h_cuts) == 1:
        edges = [st, h_cuts[0], sb]
        if abs((edges[1] - edges[0]) - (edges[2] - edges[1])) / max(bh, 1) > 0.03:
            use_h = False

    if not use_v and not use_h:
        return [box]

    xs = [sl] + (sorted(v_cuts) if use_v else []) + [sr]
    ys = [st] + (sorted(h_cuts) if use_h else []) + [sb]

    cells: list[tuple[float, float, float, float, float]] = []
    for r in range(len(ys) - 1):
        for c in range(len(xs) - 1):
            cells.append((xs[c], ys[r], xs[c + 1], ys[r + 1], outer_de))
    return cells


def _sort_reading_order(boxes: list[PlotBounds]) -> list[PlotBounds]:
    """Sort subplots in clean row-major reading order (top-to-bottom rows, left-to-right)."""
    if len(boxes) <= 1:
        return boxes
    remaining = sorted(boxes, key=lambda b: (b.spine_top, b.spine_left))
    rows: list[list[PlotBounds]] = []
    for b in remaining:
        yc = 0.5 * (b.spine_top + b.spine_bottom)
        placed = False
        for row in rows:
            ref = row[0]
            ref_yc = 0.5 * (ref.spine_top + ref.spine_bottom)
            min_h = min(b.spine_bottom - b.spine_top, ref.spine_bottom - ref.spine_top)
            if abs(yc - ref_yc) <= 0.48 * max(20.0, min_h):
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    rows.sort(key=lambda r: min(b.spine_top for b in r))
    ordered: list[PlotBounds] = []
    for r in rows:
        r.sort(key=lambda b: b.spine_left)
        ordered.extend(r)
    return ordered


def detect_all_plot_bounds(
    lab_img: np.ndarray,
    bg_lab: tuple[float, float, float],
) -> list[PlotBounds]:
    """Detect ALL plot / subplot axis frames on a single- or multi-panel figure page."""
    h, w = lab_img.shape[:2]
    b_lab = np.array(bg_lab, dtype=np.float32)
    diff = lab_img - b_lab
    de_bg = np.sqrt(np.sum(diff * diff, axis=-1))
    chroma = np.hypot(lab_img[..., 1], lab_img[..., 2])

    # Neutral strong foreground (classic black / dark-gray plot spines)
    spine_fg = (de_bg >= 18.0) & (chroma <= 26.0)
    margin = 2 if (h > 40 and w > 40) else 0
    if margin > 0:
        spine_fg[:margin, :] = False
        spine_fg[-margin:, :] = False
        spine_fg[:, :margin] = False
        spine_fg[:, -margin:] = False

    # Adaptive minimum subplot spine size: supports up to 4x4 / 2x5 multi-panel pages!
    min_seg_w = max(44, int(0.075 * w))
    min_seg_h = max(38, int(0.075 * h))

    # Vectorized pre-filter: only scan rows/cols with enough foreground pixels
    row_counts = np.sum(spine_fg, axis=1)
    col_counts = np.sum(spine_fg, axis=0)

    raw_h: list[tuple[int, int, int, float]] = []
    for y in np.flatnonzero(row_counts >= min_seg_w):
        yi = int(y)
        if yi < margin or yi >= h - margin:
            continue
        for x0, x1 in _all_runs_1d(spine_fg[yi], min_len=min_seg_w, max_gap=2, min_density=0.78):
            # Reject thick filled solid bands (not thin 1-5px axis spines)
            if yi > 4 and yi < h - 5:
                if np.mean(spine_fg[yi - 4, x0 : x1 + 1]) > 0.65 and np.mean(spine_fg[yi + 4, x0 : x1 + 1]) > 0.65:
                    continue
            m_de = float(np.mean(de_bg[yi, x0 : x1 + 1][spine_fg[yi, x0 : x1 + 1]]))
            raw_h.append((yi, x0, x1, m_de))

    raw_v: list[tuple[int, int, int, float]] = []
    for x in np.flatnonzero(col_counts >= min_seg_h):
        xi = int(x)
        if xi < margin or xi >= w - margin:
            continue
        for y0, y1 in _all_runs_1d(spine_fg[:, xi], min_len=min_seg_h, max_gap=2, min_density=0.78):
            if xi > 4 and xi < w - 5:
                if np.mean(spine_fg[y0 : y1 + 1, xi - 4]) > 0.65 and np.mean(spine_fg[y0 : y1 + 1, xi + 4]) > 0.65:
                    continue
            m_de = float(np.mean(de_bg[y0 : y1 + 1, xi][spine_fg[y0 : y1 + 1, xi]]))
            raw_v.append((xi, y0, y1, m_de))

    h_lines = _collapse_segments(raw_h)
    v_lines = _collapse_segments(raw_v)

    # Filter out pale gridlines when strong dark axis spines exist
    if h_lines:
        max_h_de = max(l[4] for l in h_lines)
        strong_h = [l for l in h_lines if l[4] >= max(24.0, 0.52 * max_h_de)]
        if strong_h:
            h_lines = strong_h
    if v_lines:
        max_v_de = max(l[4] for l in v_lines)
        strong_v = [l for l in v_lines if l[4] >= max(24.0, 0.52 * max_v_de)]
        if strong_v:
            v_lines = strong_v

    # ------------------------------------------------------------------
    # Pass A: Closed-Box Subplots (Top + Bottom + Left + Right spines)
    # ------------------------------------------------------------------
    closed_raw: list[tuple[float, float, float, float, float]] = []  # (sl, st, sr, sb, mean_de)
    for i in range(len(h_lines)):
        yt, xts, xte, _, tde = h_lines[i]
        for j in range(i + 1, len(h_lines)):
            yb, xbs, xbe, _, bde = h_lines[j]
            bh = yb - yt
            if bh < min_seg_h or bh > 0.96 * h:
                continue
            if abs(xts - xbs) > 10 or abs(xte - xbe) > 10:
                continue
            x0 = int(round(0.5 * (xts + xbs)))
            x1 = int(round(0.5 * (xte + xbe)))
            bw = x1 - x0
            if bw < min_seg_w or bw > 0.96 * w:
                continue

            # Verify CONTINUOUS vertical left & right spine walls along [yt+2, yb-2]
            # (strict max-gap check prevents fusing vertically stacked subplots across a white gutter!)
            ylo = max(0, int(round(yt)) + 2)
            yhi = min(h, int(round(yb)) - 1)
            if yhi <= ylo + 10:
                continue

            l_band = spine_fg[ylo:yhi, max(0, x0 - 4) : min(w, x0 + 5)]
            r_band = spine_fg[ylo:yhi, max(0, x1 - 4) : min(w, x1 + 5)]
            if l_band.size == 0 or r_band.size == 0:
                continue
            # Collapse 3px band horizontally (OR across ±1px) to tolerate tiny 1px scan skew
            l_col_occ = np.mean(l_band, axis=0)
            r_col_occ = np.mean(r_band, axis=0)
            l_best = int(np.argmax(l_col_occ))
            r_best = int(np.argmax(r_col_occ))
            l_occ = float(l_col_occ[l_best])
            r_occ = float(r_col_occ[r_best])
            if l_occ < 0.80 or r_occ < 0.80:
                continue

            l_wall = np.any(l_band[:, max(0, l_best - 1) : min(l_band.shape[1], l_best + 2)], axis=1)
            r_wall = np.any(r_band[:, max(0, r_best - 1) : min(r_band.shape[1], r_best + 2)], axis=1)
            max_allowed_gap = max(8, int(0.035 * (yhi - ylo)))
            if _max_gap_1d(l_wall) > max_allowed_gap or _max_gap_1d(r_wall) > max_allowed_gap:
                continue

            sl = float(max(0, x0 - 4) + l_best)
            sr = float(max(0, x1 - 4) + r_best)

            # Compute side spine contrast to avoid matching faint legend frames when dark spines exist
            l_de = float(np.mean(de_bg[ylo:yhi, int(sl)]))
            r_de = float(np.mean(de_bg[ylo:yhi, int(sr)]))
            box_de = 0.25 * (tde + bde + l_de + r_de)
            closed_raw.append((sl, yt, sr, yb, box_de))

    # Reject any closed box strictly enclosed inside a larger closed box (framed legend boxes!)
    closed_raw.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    closed_pruned: list[tuple[float, float, float, float, float]] = []
    for cand in closed_raw:
        csl, cst, csr, csb, cde = cand
        c_area = max(1.0, (csr - csl) * (csb - cst))
        skip = False
        for kept in closed_pruned:
            ksl, kst, ksr, ksb, _ = kept
            ix0 = max(csl, ksl)
            iy0 = max(cst, kst)
            ix1 = min(csr, ksr)
            iy1 = min(csb, ksb)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                k_area = max(1.0, (ksr - ksl) * (ksb - kst))
                # Strictly nested inside larger frame (framed legend or grid cell) or near-duplicate
                if inter >= 0.75 * c_area or (inter / (c_area + k_area - inter)) > 0.35:
                    skip = True
                    break
        if not skip:
            closed_pruned.append(cand)

    # Check if any large closed box is actually a zero-spacing shared-axis grid (wspace=0 / hspace=0)
    closed_expanded: list[tuple[float, float, float, float, float]] = []
    for box in closed_pruned:
        closed_expanded.extend(_maybe_subdivide_shared_grid(box, spine_fg, de_bg))

    # ------------------------------------------------------------------
    # Pass B: Open L-Axes Subplots (Left + Bottom spines only)
    # ------------------------------------------------------------------
    open_cands: list[tuple[float, float, float, float, float]] = []
    for by, bx0, bx1, _, bde in h_lines:
        for lx, ly0, ly1, _, lde in v_lines:
            if abs(lx - bx0) <= 12 and abs(by - ly1) <= 12:
                bw = bx1 - lx
                bh = by - ly0
                if bw < min_seg_w or bh < min_seg_h:
                    continue
                if (bw * bh) / float(w * h) > 0.95:
                    continue
                open_cands.append((lx, float(ly0), float(bx1), by, 0.5 * (bde + lde)))

    # Merge Pass A (higher priority) + non-overlapping Pass B open-axes subplots
    final_raw: list[tuple[float, float, float, float, float]] = list(closed_expanded)
    open_cands.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    for cand in open_cands:
        csl, cst, csr, csb, _ = cand
        c_area = max(1.0, (csr - csl) * (csb - cst))
        overlaps = False
        for kept in final_raw:
            ksl, kst, ksr, ksb, _ = kept
            ix0 = max(csl, ksl)
            iy0 = max(cst, kst)
            ix1 = min(csr, ksr)
            iy1 = min(csb, ksb)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                if inter >= 0.35 * min(c_area, max(1.0, (ksr - ksl) * (ksb - kst))):
                    overlaps = True
                    break
        if not overlaps:
            final_raw.append(cand)

    # Filter out accidental giant page-border boxes if they enclose multiple valid subplots
    if final_raw:
        # Remove tiny noisy artifacts if clean much-larger sibling panels exist
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in final_raw]
        max_area = max(areas)
        # Keep subplots that are at least 12% of the largest detected subplot (allows inset/asymmetric panels while dropping noise)
        filtered = [b for b, a in zip(final_raw, areas) if a >= 0.12 * max_area and a >= 0.012 * w * h]
        if filtered:
            bounds_list = [
                _make_bounds(sl, st, sr, sb, w, h, conf=min(1.0, de / 80.0), is_auto=True)
                for sl, st, sr, sb, de in filtered
            ]
            return _sort_reading_order(bounds_list)

    # ------------------------------------------------------------------
    # Pass C: Frameless Distinct-Background Subplots (Seaborn darkgrid / FacetGrid)
    # ------------------------------------------------------------------
    border_pixels = np.concatenate(
        [
            lab_img[: max(4, h // 30), :].reshape(-1, 3),
            lab_img[-max(4, h // 30) :, :].reshape(-1, 3),
            lab_img[:, : max(4, w // 30)].reshape(-1, 3),
            lab_img[:, -max(4, w // 30) :].reshape(-1, 3),
        ],
        axis=0,
    )
    outer_lab = np.median(border_pixels, axis=0)
    if float(np.linalg.norm(outer_lab - b_lab)) >= 3.0:
        inner_like = np.linalg.norm(lab_img - b_lab, axis=-1) <= 4.5
        labeled, n_lbl = ndimage.label(inner_like)
        if n_lbl > 0:
            slices = ndimage.find_objects(labeled)
            facet_bounds: list[PlotBounds] = []
            for idx, slc in enumerate(slices, start=1):
                if slc is None:
                    continue
                ry, rx = slc
                bw = rx.stop - rx.start
                bh = ry.stop - ry.start
                if bw < min_seg_w or bh < min_seg_h:
                    continue
                area = int(np.sum(labeled[ry, rx] == idx))
                if area >= 0.015 * w * h and (area / float(bw * bh)) >= 0.62:
                    facet_bounds.append(
                        _make_bounds(
                            float(rx.start),
                            float(ry.start),
                            float(rx.stop - 1),
                            float(ry.stop - 1),
                            w,
                            h,
                            conf=0.72,
                            is_auto=True,
                        )
                    )
            if facet_bounds:
                return _sort_reading_order(facet_bounds)

    # Fallback: single safe padded interior box
    pad_l = int(0.10 * w)
    pad_r = int(0.94 * w)
    pad_t = int(0.08 * h)
    pad_b = int(0.88 * h)
    return [
        PlotBounds(
            x_min=pad_l,
            y_min=pad_t,
            x_max=pad_r,
            y_max=pad_b,
            spine_left=float(pad_l),
            spine_right=float(pad_r),
            spine_top=float(pad_t),
            spine_bottom=float(pad_b),
            confidence=0.15,
            is_auto=False,
        )
    ]


def _build_axis_and_tick_mask(
    lab_img: np.ndarray,
    bg_lab: tuple[float, float, float],
    bounds: PlotBounds,
) -> np.ndarray:
    """Mask out the 4 axis spines and short inward tick marks protruding from spines."""
    h, w = lab_img.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    b_lab = np.array(bg_lab, dtype=np.float32)

    sl, sr = int(round(bounds.spine_left)), int(round(bounds.spine_right))
    st, sb = int(round(bounds.spine_top)), int(round(bounds.spine_bottom))

    def _clamp_slice(center: int, radius: int, limit: int) -> slice:
        return slice(max(0, center - radius), min(limit, center + radius + 1))

    mask[_clamp_slice(sb, 2, h), max(0, sl - 2) : min(w, sr + 3)] = True
    mask[_clamp_slice(st, 2, h), max(0, sl - 2) : min(w, sr + 3)] = True
    mask[max(0, st - 2) : min(h, sb + 3), _clamp_slice(sl, 2, w)] = True
    mask[max(0, st - 2) : min(h, sb + 3), _clamp_slice(sr, 2, w)] = True

    # Detect inward tick stubs strictly inside this subplot's ROI (fast on multi-subplot pages!)
    x0, x1 = bounds.x_min, bounds.x_max
    y0, y1 = bounds.y_min, bounds.y_max
    pw, ph = x1 - x0, y1 - y0
    if pw < 20 or ph < 20:
        return mask

    roi_lab = lab_img[y0:y1, x0:x1]
    de_bg = np.sqrt(np.sum((roi_lab - b_lab) ** 2, axis=-1))
    chroma = np.hypot(roi_lab[..., 1], roi_lab[..., 2])
    neutral_fg = (de_bg >= 14.0) & (chroma <= 24.0)

    tick_depth = max(5, min(11, int(0.025 * min(pw, ph))))
    strip = np.zeros((ph, pw), dtype=bool)
    strip[: min(ph, tick_depth), :] = True
    strip[max(0, ph - tick_depth) :, :] = True
    strip[:, : min(pw, tick_depth)] = True
    strip[:, max(0, pw - tick_depth) :] = True

    cand_ticks = strip & neutral_fg
    labeled, n_lbl = ndimage.label(cand_ticks)
    if n_lbl > 0:
        slices = ndimage.find_objects(labeled)
        for idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            ry, rx = slc
            bh = ry.stop - ry.start
            bw = rx.stop - rx.start
            is_h_tick = bh <= 3 and bw <= tick_depth and (rx.start <= 2 or rx.stop >= pw - 2)
            is_v_tick = bw <= 3 and bh <= tick_depth and (ry.start <= 2 or ry.stop >= ph - 2)
            if is_h_tick or is_v_tick:
                mask[y0 + ry.start : y0 + ry.stop, x0 + rx.start : x0 + rx.stop] |= labeled[ry, rx] == idx

    return mask


def _detect_gridlines(
    lab_img: np.ndarray,
    bg_lab: tuple[float, float, float],
    bounds: PlotBounds,
    axis_mask: np.ndarray,
) -> np.ndarray:
    """Detect horizontal & vertical interior gridlines without touching colored curves."""
    h, w = lab_img.shape[:2]
    grid_mask = np.zeros((h, w), dtype=bool)

    x0, x1 = bounds.x_min, bounds.x_max
    y0, y1 = bounds.y_min, bounds.y_max
    pw = x1 - x0
    ph = y1 - y0
    if pw < 30 or ph < 30:
        return grid_mask

    roi_lab = lab_img[y0:y1, x0:x1]
    b_lab = np.array(bg_lab, dtype=np.float32)
    de_bg = np.sqrt(np.sum((roi_lab - b_lab) ** 2, axis=-1))
    chroma = np.hypot(roi_lab[..., 1], roi_lab[..., 2])
    neutral = (de_bg >= 4.0) & (chroma <= 16.0) & (~axis_mask[y0:y1, x0:x1])

    q_w = max(1, pw // 4)
    row_occ = np.mean(neutral, axis=1)
    q_presence = np.zeros(ph, dtype=np.int32)
    for qi in range(4):
        qs = qi * q_w
        qe = pw if qi == 3 else (qi + 1) * q_w
        q_presence += (np.mean(neutral[:, qs:qe], axis=1) >= 0.14).astype(np.int32)

    cand_rows = (row_occ >= 0.22) & (q_presence >= 3)
    r_idx = np.flatnonzero(cand_rows)
    if r_idx.size > 0:
        splits = np.flatnonzero(np.diff(r_idx) > 1)
        starts = np.concatenate(([0], splits + 1))
        ends = np.concatenate((splits, [r_idx.size - 1]))
        for s, e in zip(starts, ends):
            r0, r1 = int(r_idx[s]), int(r_idx[e])
            if (r1 - r0 + 1) <= 3:
                band_de = de_bg[r0 : r1 + 1, :][neutral[r0 : r1 + 1, :]]
                med_de = float(np.median(band_de)) if band_de.size else 999.0
                if med_de < 55.0 or float(np.max(row_occ[r0 : r1 + 1])) >= 0.85:
                    grid_pix = neutral[r0 : r1 + 1, :] & (
                        np.abs(de_bg[r0 : r1 + 1, :] - med_de) <= max(14.0, 0.45 * med_de)
                    )
                    grid_mask[y0 + r0 : y0 + r1 + 1, x0:x1] |= grid_pix

    q_h = max(1, ph // 4)
    col_occ = np.mean(neutral, axis=0)
    vq_presence = np.zeros(pw, dtype=np.int32)
    for qi in range(4):
        qs = qi * q_h
        qe = ph if qi == 3 else (qi + 1) * q_h
        vq_presence += (np.mean(neutral[qs:qe, :], axis=0) >= 0.14).astype(np.int32)

    cand_cols = (col_occ >= 0.22) & (vq_presence >= 3)
    c_idx = np.flatnonzero(cand_cols)
    if c_idx.size > 0:
        splits = np.flatnonzero(np.diff(c_idx) > 1)
        starts = np.concatenate(([0], splits + 1))
        ends = np.concatenate((splits, [c_idx.size - 1]))
        for s, e in zip(starts, ends):
            c0, c1 = int(c_idx[s]), int(c_idx[e])
            if (c1 - c0 + 1) <= 3:
                band_de = de_bg[:, c0 : c1 + 1][neutral[:, c0 : c1 + 1]]
                med_de = float(np.median(band_de)) if band_de.size else 999.0
                if med_de < 55.0 or float(np.max(col_occ[c0 : c1 + 1])) >= 0.85:
                    grid_pix = neutral[:, c0 : c1 + 1] & (
                        np.abs(de_bg[:, c0 : c1 + 1] - med_de) <= max(14.0, 0.45 * med_de)
                    )
                    grid_mask[y0:y1, x0 + c0 : x0 + c1 + 1] |= grid_pix

    return grid_mask


def _detect_framed_legend_boxes(
    lab_img: np.ndarray,
    bg_lab: tuple[float, float, float],
    bounds: PlotBounds,
    axis_mask: np.ndarray,
) -> list[ExclusionBox]:
    """Detect enclosed rectangular legend boxes inside a plot / subplot interior."""
    x0, x1 = bounds.x_min, bounds.x_max
    y0, y1 = bounds.y_min, bounds.y_max
    pw = x1 - x0
    ph = y1 - y0
    if pw < 65 or ph < 50:
        return []

    roi_lab = lab_img[y0:y1, x0:x1]
    b_lab = np.array(bg_lab, dtype=np.float32)
    de_bg = np.sqrt(np.sum((roi_lab - b_lab) ** 2, axis=-1))
    chroma = np.hypot(roi_lab[..., 1], roi_lab[..., 2])

    border_fg = (de_bg >= 7.5) & (chroma <= 18.0) & (~axis_mask[y0:y1, x0:x1])

    min_bw = max(28, int(0.06 * pw))
    max_bw = int(0.68 * pw)
    min_bh = max(16, int(0.04 * ph))
    max_bh = int(0.58 * ph)

    h_segs: list[tuple[int, int, int]] = []
    for ry in range(2, ph - 2):
        for xs, xe in _all_runs_1d(border_fg[ry], min_len=min_bw, max_gap=2, min_density=0.70):
            seg_len = xe - xs + 1
            if min_bw <= seg_len <= max_bw:
                if ry >= 3 and ry < ph - 3:
                    if np.mean(border_fg[ry - 3, xs : xe + 1]) > 0.7 and np.mean(border_fg[ry + 3, xs : xe + 1]) > 0.7:
                        continue
                h_segs.append((ry, xs, xe))

    if len(h_segs) < 2:
        return []

    h_segs.sort(key=lambda t: (t[0], t[1]))
    merged_h: list[tuple[int, int, int]] = []
    for seg in h_segs:
        if (
            merged_h
            and abs(seg[0] - merged_h[-1][0]) <= 2
            and abs(seg[1] - merged_h[-1][1]) <= 6
            and abs(seg[2] - merged_h[-1][2]) <= 6
        ):
            py, pxs, pxe = merged_h[-1]
            merged_h[-1] = (py, min(pxs, seg[1]), max(pxe, seg[2]))
        else:
            merged_h.append(seg)

    candidates: list[tuple[float, int, int, int, int]] = []
    for i in range(len(merged_h)):
        yt, xts, xte = merged_h[i]
        for j in range(i + 1, len(merged_h)):
            yb, xbs, xbe = merged_h[j]
            bh = yb - yt
            if bh < min_bh or bh > max_bh:
                continue
            if abs(xts - xbs) > 10 or abs(xte - xbe) > 10:
                continue

            bx0 = min(xts, xbs)
            bx1 = max(xte, xbe)
            bw = bx1 - bx0
            if bw < min_bw or bw > max_bw:
                continue
            if (bw * bh) > 0.42 * (pw * ph):
                continue

            corner_pad = min(6, max(2, bh // 6))
            y_lo = yt + corner_pad
            y_hi = yb - corner_pad + 1
            if y_hi <= y_lo + 4:
                continue

            left_band = border_fg[y_lo:y_hi, max(0, bx0 - 4) : min(pw, bx0 + 5)]
            right_band = border_fg[y_lo:y_hi, max(0, bx1 - 4) : min(pw, bx1 + 5)]
            left_occ = float(np.max(np.mean(left_band, axis=0))) if left_band.size else 0.0
            right_occ = float(np.max(np.mean(right_band, axis=0))) if right_band.size else 0.0
            if left_occ < 0.70 or right_occ < 0.70:
                continue

            lx_off = int(np.argmax(np.mean(left_band, axis=0)))
            rx_off = int(np.argmax(np.mean(right_band, axis=0)))
            exact_x0 = max(0, bx0 - 4) + lx_off
            exact_x1 = max(0, bx1 - 4) + rx_off

            inner_de = de_bg[yt + 3 : yb - 2, exact_x0 + 3 : exact_x1 - 2]
            if inner_de.size < 36:
                continue
            bg_frac = float(np.mean(inner_de < 10.0))
            fg_frac = float(np.mean(inner_de >= 18.0))
            if bg_frac < 0.30 or fg_frac < 0.010:
                continue

            _, n_comp = ndimage.label(inner_de >= 18.0)
            if n_comp < 3:
                continue

            score = (left_occ + right_occ) + min(1.5, n_comp / 12.0)
            candidates.append((score, exact_x0, yt, exact_x1, yb))

    candidates.sort(key=lambda t: t[0], reverse=True)
    kept: list[ExclusionBox] = []
    for _, bx0, by0, bx1, by1 in candidates:
        gx0 = max(bounds.x_min, x0 + bx0 - 3)
        gy0 = max(bounds.y_min, y0 + by0 - 3)
        gx1 = min(bounds.x_max, x0 + bx1 + 3)
        gy1 = min(bounds.y_max, y0 + by1 + 3)

        overlaps = False
        for ex in kept:
            ix0 = max(gx0, ex.x_min)
            iy0 = max(gy0, ex.y_min)
            ix1 = min(gx1, ex.x_max)
            iy1 = min(gy1, ex.y_max)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                min_area = min((gx1 - gx0) * (gy1 - gy0), ex.width * ex.height)
                if inter > 0.30 * max(1, min_area):
                    overlaps = True
                    break
        if not overlaps:
            kept.append(
                ExclusionBox(
                    x_min=gx0,
                    y_min=gy0,
                    x_max=gx1,
                    y_max=gy1,
                    kind="legend_box",
                    label="LEGEND",
                    enabled=True,
                )
            )
    return kept


def _detect_frameless_legends_and_text(
    lab_img: np.ndarray,
    bg_lab: tuple[float, float, float],
    bounds: PlotBounds,
    axis_mask: np.ndarray,
    grid_mask: np.ndarray,
    existing_boxes: list[ExclusionBox],
) -> tuple[list[ExclusionBox], np.ndarray]:
    """Detect frameless legends (`frameon=False`), text annotations, and adjacent swatches."""
    h, w = lab_img.shape[:2]
    text_mask = np.zeros((h, w), dtype=bool)
    x0, x1 = bounds.x_min, bounds.x_max
    y0, y1 = bounds.y_min, bounds.y_max
    pw = x1 - x0
    ph = y1 - y0
    if pw < 55 or ph < 45:
        return [], text_mask

    already = np.zeros((h, w), dtype=bool)
    for box in existing_boxes:
        already[max(0, box.y_min) : min(h, box.y_max), max(0, box.x_min) : min(w, box.x_max)] = True

    roi_lab = lab_img[y0:y1, x0:x1]
    b_lab = np.array(bg_lab, dtype=np.float32)
    de_bg = np.sqrt(np.sum((roi_lab - b_lab) ** 2, axis=-1))
    chroma = np.hypot(roi_lab[..., 1], roi_lab[..., 2])

    valid_zone = (~axis_mask[y0:y1, x0:x1]) & (~grid_mask[y0:y1, x0:x1]) & (~already[y0:y1, x0:x1])
    all_fg = (de_bg >= 18.0) & valid_zone
    text_fg = (de_bg >= 20.0) & (chroma <= 28.0) & valid_zone

    structure = np.ones((3, 3), dtype=np.int32)
    labeled_txt, n_txt = ndimage.label(text_fg, structure=structure)
    if n_txt == 0:
        return [], text_mask

    max_gw = max(20, int(0.055 * pw))
    max_gh = max(24, int(0.075 * ph))
    slices = ndimage.find_objects(labeled_txt)

    glyphs: list[tuple[int, int, int, int, int, float, int]] = []
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        ry, rx = slc
        gh = ry.stop - ry.start
        gw = rx.stop - rx.start
        if gh < 4 or gh > max_gh or gw < 1 or gw > max_gw:
            continue
        if gw / max(1.0, float(gh)) > 2.8:
            continue
        area = int(np.sum(labeled_txt[ry, rx] == idx))
        if area < 4 or area > int(max_gw * max_gh * 0.72):
            continue
        yc = 0.5 * (ry.start + ry.stop)
        glyphs.append((rx.start, ry.start, rx.stop, ry.stop, area, yc, gh))

    if len(glyphs) < 3:
        return [], text_mask

    used = [False] * len(glyphs)
    lines: list[list[tuple[int, int, int, int, int, float, int]]] = []
    order = sorted(range(len(glyphs)), key=lambda i: glyphs[i][0])

    for i in order:
        if used[i]:
            continue
        line = [glyphs[i]]
        used[i] = True
        cur = glyphs[i]
        while True:
            best_j = -1
            best_dx = 1e9
            cur_h = max(g[6] for g in line)
            cur_yc = float(np.median([g[5] for g in line]))
            max_dx = max(14, int(1.65 * cur_h))
            for j in order:
                if used[j]:
                    continue
                g = glyphs[j]
                dx = g[0] - cur[2]
                if dx < -3 or dx > max_dx:
                    continue
                if abs(g[5] - cur_yc) > max(4.5, 0.55 * max(cur_h, g[6])):
                    continue
                h_ratio = min(cur_h, g[6]) / max(1.0, float(max(cur_h, g[6])))
                if h_ratio < 0.30:
                    continue
                if dx < best_dx:
                    best_dx = dx
                    best_j = j
            if best_j < 0:
                break
            line.append(glyphs[best_j])
            used[best_j] = True
            cur = glyphs[best_j]
        if len(line) >= 3:
            line_h = max(g[3] for g in line) - min(g[1] for g in line)
            gaps = [line[k + 1][0] - line[k][2] for k in range(len(line) - 1)]
            tight_gaps = sum(1 for gp in gaps if gp <= max(5, int(0.85 * line_h)))
            total_w = max(g[2] for g in line) - min(g[0] for g in line)
            if tight_gaps >= 2 and total_w >= 14 and line_h <= max_gh + 6:
                lines.append(line)

    if not lines:
        return [], text_mask

    line_boxes: list[tuple[int, int, int, int, int]] = []
    for ln in lines:
        lx0 = min(g[0] for g in ln)
        ly0 = min(g[1] for g in ln)
        lx1 = max(g[2] for g in ln)
        ly1 = max(g[3] for g in ln)
        line_boxes.append((lx0, ly0, lx1, ly1, ly1 - ly0))
        text_mask[y0 + ly0 : y0 + ly1, x0 + lx0 : x0 + lx1] = True

    line_boxes.sort(key=lambda b: (b[1], b[0]))
    l_used = [False] * len(line_boxes)
    blocks: list[list[tuple[int, int, int, int, int]]] = []
    for i in range(len(line_boxes)):
        if l_used[i]:
            continue
        blk = [line_boxes[i]]
        l_used[i] = True
        changed = True
        while changed:
            changed = False
            bx0 = min(b[0] for b in blk)
            by0 = min(b[1] for b in blk)
            bx1 = max(b[2] for b in blk)
            by1 = max(b[3] for b in blk)
            med_h = max(8, int(np.median([b[4] for b in blk])))
            for j in range(len(line_boxes)):
                if l_used[j]:
                    continue
                c = line_boxes[j]
                v_gap = max(c[1] - by1, by0 - c[3])
                h_overlap = min(bx1, c[2]) - max(bx0, c[0])
                left_aligned = abs(c[0] - bx0) <= max(14, int(1.5 * med_h))
                if v_gap <= max(14, int(2.2 * med_h)) and (h_overlap > -12 or left_aligned):
                    blk.append(c)
                    l_used[j] = True
                    changed = True
        blocks.append(blk)

    labeled_all, n_all = ndimage.label(all_fg, structure=structure)
    all_slices = ndimage.find_objects(labeled_all) if n_all > 0 else []

    new_boxes: list[ExclusionBox] = []
    for blk in blocks:
        bx0 = min(b[0] for b in blk)
        by0 = min(b[1] for b in blk)
        bx1 = max(b[2] for b in blk)
        by1 = max(b[3] for b in blk)
        med_h = max(8, int(np.median([b[4] for b in blk])))

        swatch_reach = max(50, int(4.8 * med_h))
        left_zone_x0 = max(0, bx0 - swatch_reach)
        left_zone_x1 = min(pw, bx0 + 4)
        right_zone_x0 = max(0, bx1 - 4)
        right_zone_x1 = min(pw, bx1 + swatch_reach)

        found_swatch = False
        ex0, ey0, ex1, ey1 = bx0, by0, bx1, by1

        for slc in all_slices:
            if slc is None:
                continue
            ry, rx = slc
            cw = rx.stop - rx.start
            ch = ry.stop - ry.start
            if cw > max(72, int(0.18 * pw)) or ch > max(22, int(1.8 * med_h)):
                continue
            aligned_y = any((ry.start >= b[1] - 5 and ry.stop <= b[3] + 5) for b in blk)
            if not aligned_y:
                continue
            in_left = rx.start >= left_zone_x0 and rx.stop <= left_zone_x1
            in_right = rx.start >= right_zone_x0 and rx.stop <= right_zone_x1
            if in_left or in_right:
                found_swatch = True
                ex0 = min(ex0, rx.start)
                ey0 = min(ey0, ry.start)
                ex1 = max(ex1, rx.stop)
                ey1 = max(ey1, ry.stop)

        pad = 3
        gx0 = max(bounds.x_min, x0 + ex0 - pad)
        gy0 = max(bounds.y_min, y0 + ey0 - pad)
        gx1 = min(bounds.x_max, x0 + ex1 + pad)
        gy1 = min(bounds.y_max, y0 + ey1 + pad)

        if (gx1 - gx0) * (gy1 - gy0) > 0.40 * pw * ph:
            continue

        is_legend = found_swatch or len(blk) >= 2
        new_boxes.append(
            ExclusionBox(
                x_min=gx0,
                y_min=gy0,
                x_max=gx1,
                y_max=gy1,
                kind="legend_frameless" if is_legend else "text",
                label="LEGEND" if is_legend else "TEXT",
                enabled=True,
            )
        )

    return new_boxes, text_mask


def analyze_single_subplot(
    lab_img: np.ndarray,
    bg_lab: tuple[float, float, float],
    bounds: PlotBounds,
    name: str,
    subplot_id: str | None = None,
) -> SubplotContext:
    """Run independent structural analysis (ticks, gridlines, legend rejection, snapped axes) for one subplot."""
    axis_mask = _build_axis_and_tick_mask(lab_img, bg_lab, bounds)
    grid_mask = _detect_gridlines(lab_img, bg_lab, bounds, axis_mask)
    framed_boxes = _detect_framed_legend_boxes(lab_img, bg_lab, bounds, axis_mask)
    frameless_boxes, text_mask = _detect_frameless_legends_and_text(
        lab_img, bg_lab, bounds, axis_mask, grid_mask, framed_boxes
    )
    cal = snap_calibration_to_bounds(bounds) if bounds.is_auto else snap_calibration_to_bounds(bounds)
    return SubplotContext(
        id=subplot_id or uuid.uuid4().hex[:8],
        name=name,
        bounds=bounds,
        calibration=cal,
        exclusions=framed_boxes + frameless_boxes,
        axis_mask=axis_mask,
        grid_mask=grid_mask,
        text_mask=text_mask,
    )


def analyze_page_subplots(rgb_img: np.ndarray, lab_img: np.ndarray | None = None) -> PageAnalysis:
    """Detect and analyze ALL subplots on a single- or multi-panel figure page."""
    h, w = rgb_img.shape[:2]
    if lab_img is None:
        lab_img = rgb_to_lab(rgb_img)

    bg_rgb, bg_lab = estimate_background_rgb(rgb_img)
    all_bounds = detect_all_plot_bounds(lab_img, bg_lab)

    subplots: list[SubplotContext] = []
    for idx, b in enumerate(all_bounds, start=1):
        sp = analyze_single_subplot(lab_img, bg_lab, b, name=f"Plot {idx}")
        subplots.append(sp)

    return PageAnalysis(
        image_width=w,
        image_height=h,
        bg_rgb=bg_rgb,
        bg_lab=bg_lab,
        subplots=subplots,
    )


def analyze_plot_image(rgb_img: np.ndarray, lab_img: np.ndarray | None = None) -> PlotAnalysis:
    """Backwards-compatible single-plot analyzer returning the primary detected plot analysis."""
    page = analyze_page_subplots(rgb_img, lab_img=lab_img)
    first = page.subplots[0]
    return first.to_plot_analysis(page.image_width, page.image_height, page.bg_rgb, page.bg_lab)
