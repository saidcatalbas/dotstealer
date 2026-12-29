"""Automatic plot-box (axes spine) detection, gridline suppression, and legend/text rejection.

Designed specifically to eliminate WebPlotDigitizer's worst workflow pain point:
accidental dots sprayed onto legend boxes, legend swatches, axis borders, ticks,
gridlines, and internal text annotations.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .color import estimate_background_rgb, rgb_to_lab
from .models import ExclusionBox, PlotAnalysis, PlotBounds


def _longest_run_1d(arr: np.ndarray, max_gap: int = 2) -> tuple[int, int, int]:
    """Return (length, start, end_inclusive) of longest True run allowing <= max_gap False bridge."""
    n = arr.shape[0]
    if n == 0 or not np.any(arr):
        return (0, 0, 0)
    idx = np.flatnonzero(arr)
    if idx.size == 1:
        i = int(idx[0])
        return (1, i, i)
    gaps = np.diff(idx)
    splits = np.flatnonzero(gaps > (max_gap + 1))
    starts = np.concatenate(([0], splits + 1))
    ends = np.concatenate((splits, [idx.size - 1]))
    run_starts = idx[starts]
    run_ends = idx[ends]
    lengths = run_ends - run_starts + 1
    best = int(np.argmax(lengths))
    return (int(lengths[best]), int(run_starts[best]), int(run_ends[best]))


def _all_runs_1d(arr: np.ndarray, min_len: int, max_gap: int = 2) -> list[tuple[int, int]]:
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
        if (x1 - x0 + 1) >= min_len:
            # Verify actual pixel density within span is solid enough (>= 70%)
            density = float(e - s + 1) / float(x1 - x0 + 1)
            if density >= 0.70:
                out.append((x0, x1))
    return out


def _detect_plot_bounds(
    lab_img: np.ndarray,
    bg_lab: tuple[float, float, float],
) -> PlotBounds:
    """Detect plot axes spines (closed-box or open L-frame) with robust fallbacks."""
    h, w = lab_img.shape[:2]
    b_lab = np.array(bg_lab, dtype=np.float32)
    diff = lab_img - b_lab
    de_bg = np.sqrt(np.sum(diff * diff, axis=-1))
    chroma = np.hypot(lab_img[..., 1], lab_img[..., 2])

    # Neutral strong foreground (classic black/charcoal/gray axes)
    spine_fg = (de_bg >= 18.0) & (chroma <= 26.0)
    # Exclude extreme 2px scanner/screenshot edge frame
    margin = 2 if (h > 40 and w > 40) else 0
    if margin > 0:
        spine_fg[:margin, :] = False
        spine_fg[-margin:, :] = False
        spine_fg[:, :margin] = False
        spine_fg[:, -margin:] = False

    min_h_len = max(40, int(0.30 * w))
    min_v_len = max(35, int(0.25 * h))

    # Collect horizontal and vertical spine line candidates
    h_cands: list[tuple[int, int, int, int, float]] = []  # (y, x0, x1, length, mean_de)
    for y in range(margin, h - margin):
        length, x0, x1 = _longest_run_1d(spine_fg[y], max_gap=2)
        if length >= min_h_len:
            # Reject thick filled solid bands (not thin 1-6px axis lines)
            band_above = int(y > 3 and np.mean(spine_fg[y - 4, x0 : x1 + 1]) > 0.65)
            band_below = int(y < h - 4 and np.mean(spine_fg[y + 4, x0 : x1 + 1]) > 0.65)
            if band_above and band_below:
                continue
            density = float(np.mean(spine_fg[y, x0 : x1 + 1]))
            if density < 0.78:
                continue
            mean_de = float(np.mean(de_bg[y, x0 : x1 + 1]))
            h_cands.append((y, x0, x1, length, mean_de))

    v_cands: list[tuple[int, int, int, int, float]] = []  # (x, y0, y1, length, mean_de)
    for x in range(margin, w - margin):
        length, y0, y1 = _longest_run_1d(spine_fg[:, x], max_gap=2)
        if length >= min_v_len:
            band_left = int(x > 3 and np.mean(spine_fg[y0 : y1 + 1, x - 4]) > 0.65)
            band_right = int(x < w - 4 and np.mean(spine_fg[y0 : y1 + 1, x + 4]) > 0.65)
            if band_left and band_right:
                continue
            density = float(np.mean(spine_fg[y0 : y1 + 1, x]))
            if density < 0.78:
                continue
            mean_de = float(np.mean(de_bg[y0 : y1 + 1, x]))
            v_cands.append((x, y0, y1, length, mean_de))

    # Collapse adjacent 1-3px thick spine rows/cols into single representatives
    def _collapse_lines(
        cands: list[tuple[int, int, int, int, float]],
    ) -> list[tuple[float, int, int, int, float]]:
        if not cands:
            return []
        cands_sorted = sorted(cands, key=lambda t: t[0])
        groups: list[list[tuple[int, int, int, int, float]]] = [[cands_sorted[0]]]
        for item in cands_sorted[1:]:
            if item[0] - groups[-1][-1][0] <= 3:
                groups[-1].append(item)
            else:
                groups.append([item])
        collapsed = []
        for g in groups:
            weights = np.array([item[4] for item in g], dtype=np.float64)
            pos = float(np.sum(np.array([item[0] for item in g]) * weights) / np.sum(weights))
            s0 = min(item[1] for item in g)
            s1 = max(item[2] for item in g)
            max_len = max(item[3] for item in g)
            max_de = max(item[4] for item in g)
            collapsed.append((pos, s0, s1, max_len, max_de))
        return collapsed

    h_lines = _collapse_lines(h_cands)
    v_lines = _collapse_lines(v_cands)

    # Filter out pale gridlines when strong dark spines exist
    if h_lines:
        max_h_de = max(l[4] for l in h_lines)
        strong_h = [l for l in h_lines if l[4] >= max(24.0, 0.55 * max_h_de)]
        if strong_h:
            h_lines = strong_h
    if v_lines:
        max_v_de = max(l[4] for l in v_lines)
        strong_v = [l for l in v_lines if l[4] >= max(24.0, 0.55 * max_v_de)]
        if strong_v:
            v_lines = strong_v

    # Score candidate (left, bottom) pairs that intersect cleanly near a corner
    best_score = -1.0
    best_box: tuple[float, float, float, float] | None = None

    bottom_cands = [l for l in h_lines if l[0] >= 0.45 * h]
    left_cands = [l for l in v_lines if l[0] <= 0.55 * w]

    for b_line in bottom_cands:
        by, bx0, bx1, blen, bde = b_line
        for l_line in left_cands:
            lx, ly0, ly1, llen, lde = l_line
            # Corner agreement: left spine x near bottom spine start, bottom spine y near left spine end
            corner_err = abs(lx - bx0) + abs(by - ly1)
            if corner_err > max(18.0, 0.04 * (w + h)):
                continue
            # Look for matching top spine and right spine
            top_y = float(ly0)
            right_x = float(bx1)
            closed_bonus = 0.0

            for t_line in h_lines:
                ty, tx0, tx1, _, _ = t_line
                if ty < by - min_v_len and abs(tx0 - bx0) <= 12 and abs(tx1 - bx1) <= 12 and abs(ty - ly0) <= 12:
                    top_y = ty
                    closed_bonus += 0.25
                    break

            for r_line in v_lines:
                rx, ry0, ry1, _, _ = r_line
                if rx > lx + min_h_len and abs(ry1 - by) <= 12 and abs(ry0 - top_y) <= 12 and abs(rx - bx1) <= 12:
                    right_x = rx
                    closed_bonus += 0.25
                    break

            area_frac = ((right_x - lx) * (by - top_y)) / float(w * h)
            if area_frac < 0.08 or area_frac > 0.96:
                continue

            contrast_term = min(1.0, (bde + lde) / 140.0)
            corner_term = max(0.0, 1.0 - corner_err / 20.0)
            score = area_frac * 1.4 + closed_bonus + 0.5 * contrast_term + 0.35 * corner_term
            if score > best_score:
                best_score = score
                best_box = (lx, top_y, right_x, by)

    if best_box is not None:
        sl, st, sr, sb = best_box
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
            confidence=float(min(1.0, best_score / 1.8)),
            is_auto=True,
        )

    # Fallback 2: Frameless plot with distinct inner background fill (e.g. Seaborn darkgrid / ggplot2)
    # Check outer border median color vs interior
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
        inner_like = np.linalg.norm(lab_img - b_lab, axis=-1) <= 4.0
        labeled, n_lbl = ndimage.label(inner_like)
        if n_lbl > 0:
            sizes = ndimage.sum(inner_like, labeled, range(1, n_lbl + 1))
            biggest = int(np.argmax(sizes)) + 1
            ys, xs = np.nonzero(labeled == biggest)
            if ys.size > 0.12 * w * h:
                sl, sr = float(xs.min()), float(xs.max())
                st, sb = float(ys.min()), float(ys.max())
                return PlotBounds(
                    x_min=int(sl) + 2,
                    y_min=int(st) + 2,
                    x_max=int(sr) - 2,
                    y_max=int(sb) - 2,
                    spine_left=sl,
                    spine_right=sr,
                    spine_top=st,
                    spine_bottom=sb,
                    confidence=0.72,
                    is_auto=True,
                )

    # Fallback 3: Safe padded interior box
    pad_l = int(0.10 * w)
    pad_r = int(0.94 * w)
    pad_t = int(0.08 * h)
    pad_b = int(0.88 * h)
    return PlotBounds(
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


def _build_axis_and_tick_mask(
    lab_img: np.ndarray,
    bg_lab: tuple[float, float, float],
    bounds: PlotBounds,
) -> np.ndarray:
    """Mask out the 4 axis spines and short inward tick marks protruding from spines."""
    h, w = lab_img.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    b_lab = np.array(bg_lab, dtype=np.float32)
    de_bg = np.sqrt(np.sum((lab_img - b_lab) ** 2, axis=-1))
    chroma = np.hypot(lab_img[..., 1], lab_img[..., 2])
    neutral_fg = (de_bg >= 14.0) & (chroma <= 24.0)

    # Mark exact spine bands (±2 px)
    sl, sr = int(round(bounds.spine_left)), int(round(bounds.spine_right))
    st, sb = int(round(bounds.spine_top)), int(round(bounds.spine_bottom))

    def _clamp_slice(center: int, radius: int, limit: int) -> slice:
        return slice(max(0, center - radius), min(limit, center + radius + 1))

    mask[_clamp_slice(sb, 2, h), max(0, sl - 2) : min(w, sr + 3)] = True
    mask[_clamp_slice(st, 2, h), max(0, sl - 2) : min(w, sr + 3)] = True
    mask[max(0, st - 2) : min(h, sb + 3), _clamp_slice(sl, 2, w)] = True
    mask[max(0, st - 2) : min(h, sb + 3), _clamp_slice(sr, 2, w)] = True

    # Detect inward tick stubs protruding <= 9px from each spine
    tick_depth = max(6, min(12, int(0.015 * min(bounds.width, bounds.height))))
    # Only consider small isolated neutral blobs inside the narrow inner border strip
    strip = np.zeros((h, w), dtype=bool)
    x0, x1 = bounds.x_min, bounds.x_max
    y0, y1 = bounds.y_min, bounds.y_max
    strip[y0 : min(y1, y0 + tick_depth), x0:x1] = True
    strip[max(y0, y1 - tick_depth) : y1, x0:x1] = True
    strip[y0:y1, x0 : min(x1, x0 + tick_depth)] = True
    strip[y0:y1, max(x0, x1 - tick_depth) : x1] = True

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
            # A tick mark is thin (<= 3px) and short (<= tick_depth)
            is_h_tick = bh <= 3 and bw <= tick_depth and (rx.start <= x0 + 2 or rx.stop >= x1 - 2)
            is_v_tick = bw <= 3 and bh <= tick_depth and (ry.start <= y0 + 2 or ry.stop >= y1 - 2)
            if is_h_tick or is_v_tick:
                mask[ry, rx] |= labeled[ry, rx] == idx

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

    # Gridlines are neutral (low chroma) and light-to-medium contrast against background
    # (or thin full-span neutral lines)
    neutral = (de_bg >= 4.0) & (chroma <= 16.0) & (~axis_mask[y0:y1, x0:x1])

    # Horizontal gridlines: present across >= 3 of 4 horizontal quarters, thin band
    q_w = max(1, pw // 4)
    row_occ = np.mean(neutral, axis=1)
    q_presence = np.zeros(ph, dtype=np.int32)
    for qi in range(4):
        qs = qi * q_w
        qe = pw if qi == 3 else (qi + 1) * q_w
        q_presence += (np.mean(neutral[:, qs:qe], axis=1) >= 0.14).astype(np.int32)

    cand_rows = (row_occ >= 0.22) & (q_presence >= 3)
    # Only keep thin horizontal bands (<= 3px thick) whose median contrast looks like a gridline
    # (note: also protects thick black horizontal data curves unless they span >= 85% flat!)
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
                # Light/medium gridlines (med_de < 52) OR very full straight gridlines (>= 85% span)
                if med_de < 55.0 or float(np.max(row_occ[r0 : r1 + 1])) >= 0.85:
                    # Only mask pixels on those rows that match the gridline's neutral luminance!
                    grid_pix = neutral[r0 : r1 + 1, :] & (np.abs(de_bg[r0 : r1 + 1, :] - med_de) <= max(14.0, 0.45 * med_de))
                    grid_mask[y0 + r0 : y0 + r1 + 1, x0:x1] |= grid_pix

    # Vertical gridlines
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
                    grid_pix = neutral[:, c0 : c1 + 1] & (np.abs(de_bg[:, c0 : c1 + 1] - med_de) <= max(14.0, 0.45 * med_de))
                    grid_mask[y0:y1, x0 + c0 : x0 + c1 + 1] |= grid_pix

    return grid_mask


def _detect_framed_legend_boxes(
    lab_img: np.ndarray,
    bg_lab: tuple[float, float, float],
    bounds: PlotBounds,
    axis_mask: np.ndarray,
) -> list[ExclusionBox]:
    """Detect enclosed rectangular legend boxes inside the plot interior.

    Handles both crisp black frames (Origin/MATLAB/Excel) and light-gray rounded
    frames (Matplotlib default `#CCCCCC` fancybox).
    """
    x0, x1 = bounds.x_min, bounds.x_max
    y0, y1 = bounds.y_min, bounds.y_max
    pw = x1 - x0
    ph = y1 - y0
    if pw < 80 or ph < 60:
        return []

    roi_lab = lab_img[y0:y1, x0:x1]
    b_lab = np.array(bg_lab, dtype=np.float32)
    de_bg = np.sqrt(np.sum((roi_lab - b_lab) ** 2, axis=-1))
    chroma = np.hypot(roi_lab[..., 1], roi_lab[..., 2])

    # Legend borders can be light gray (DeltaE >= 7.5 in Matplotlib!) or black
    border_fg = (de_bg >= 7.5) & (chroma <= 18.0) & (~axis_mask[y0:y1, x0:x1])

    min_bw = max(34, int(0.06 * pw))
    max_bw = int(0.62 * pw)
    min_bh = max(18, int(0.04 * ph))
    max_bh = int(0.55 * ph)

    # Extract horizontal border segments
    h_segs: list[tuple[int, int, int]] = []  # (y, xs, xe)
    for ry in range(2, ph - 2):
        for xs, xe in _all_runs_1d(border_fg[ry], min_len=min_bw, max_gap=2):
            seg_len = xe - xs + 1
            if min_bw <= seg_len <= max_bw:
                # Must be thin border (not solid fill block)
                if ry >= 3 and ry < ph - 3:
                    if np.mean(border_fg[ry - 3, xs : xe + 1]) > 0.7 and np.mean(border_fg[ry + 3, xs : xe + 1]) > 0.7:
                        continue
                h_segs.append((ry, xs, xe))

    if len(h_segs) < 2:
        return []

    # Collapse adjacent horizontal segments within 2px vertically
    h_segs.sort(key=lambda t: (t[0], t[1]))
    merged_h: list[tuple[int, int, int]] = []
    for seg in h_segs:
        if merged_h and abs(seg[0] - merged_h[-1][0]) <= 2 and abs(seg[1] - merged_h[-1][1]) <= 6 and abs(seg[2] - merged_h[-1][2]) <= 6:
            py, pxs, pxe = merged_h[-1]
            merged_h[-1] = (py, min(pxs, seg[1]), max(pxe, seg[2]))
        else:
            merged_h.append(seg)

    # Pair top and bottom segments forming rectangles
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
            if (bw * bh) > 0.36 * (pw * ph):
                continue

            # Check vertical left & right side borders (allow small 4px inset for rounded Matplotlib fancybox!)
            corner_pad = min(6, max(2, bh // 6))
            y_lo = yt + corner_pad
            y_hi = yb - corner_pad + 1
            if y_hi <= y_lo + 4:
                continue

            left_band = border_fg[y_lo:y_hi, max(0, bx0 - 4) : min(pw, bx0 + 5)]
            right_band = border_fg[y_lo:y_hi, max(0, bx1 - 4) : min(pw, bx1 + 5)]
            left_occ = float(np.max(np.mean(left_band, axis=0))) if left_band.size else 0.0
            right_occ = float(np.max(np.mean(right_band, axis=0))) if right_band.size else 0.0

            if left_occ < 0.72 or right_occ < 0.72:
                continue

            # Refine exact left/right border x
            lx_off = int(np.argmax(np.mean(left_band, axis=0)))
            rx_off = int(np.argmax(np.mean(right_band, axis=0)))
            exact_x0 = max(0, bx0 - 4) + lx_off
            exact_x1 = max(0, bx1 - 4) + rx_off

            # Validate interior: predominantly background + small glyph/swatch content (not empty grid cell!)
            inner_de = de_bg[yt + 3 : yb - 2, exact_x0 + 3 : exact_x1 - 2]
            if inner_de.size < 40:
                continue
            bg_frac = float(np.mean(inner_de < 10.0))
            fg_frac = float(np.mean(inner_de >= 18.0))
            if bg_frac < 0.35 or fg_frac < 0.012:
                continue

            # Check that interior contains at least 2 small foreground components (text glyphs / legend entries)
            inner_fg = inner_de >= 18.0
            _, n_comp = ndimage.label(inner_fg)
            if n_comp < 3:
                continue

            # Score preferring crisp boxes with rich text component density
            score = (left_occ + right_occ) + min(1.5, n_comp / 12.0)
            candidates.append((score, exact_x0, yt, exact_x1, yb))

    # Non-maximum suppression: keep non-overlapping strongest legend boxes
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
    if pw < 60 or ph < 50:
        return [], text_mask

    already = np.zeros((h, w), dtype=bool)
    for box in existing_boxes:
        already[max(0, box.y_min) : min(h, box.y_max), max(0, box.x_min) : min(w, box.x_max)] = True

    roi_lab = lab_img[y0:y1, x0:x1]
    b_lab = np.array(bg_lab, dtype=np.float32)
    de_bg = np.sqrt(np.sum((roi_lab - b_lab) ** 2, axis=-1))
    chroma = np.hypot(roi_lab[..., 1], roi_lab[..., 2])

    valid_zone = (~axis_mask[y0:y1, x0:x1]) & (~grid_mask[y0:y1, x0:x1]) & (~already[y0:y1, x0:x1])
    # All foreground components inside valid interior
    all_fg = (de_bg >= 18.0) & valid_zone
    # Text is predominantly dark/neutral (or clearly isolated small glyph shapes)
    text_fg = (de_bg >= 20.0) & (chroma <= 28.0) & valid_zone

    structure = np.ones((3, 3), dtype=np.int32)
    labeled_txt, n_txt = ndimage.label(text_fg, structure=structure)
    if n_txt == 0:
        return [], text_mask

    max_gw = max(22, int(0.042 * pw))
    max_gh = max(26, int(0.060 * ph))
    slices = ndimage.find_objects(labeled_txt)

    # Collect glyph-sized components: (gx0, gy0, gx1, gy1, area, yc, gh)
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
        # Ensure this glyph isn't merely a fragment of a huge connected foreground curve
        # (check in all_fg with same coordinates — already disjoint if chromatic, but verify size)
        yc = 0.5 * (ry.start + ry.stop)
        glyphs.append((rx.start, ry.start, rx.stop, ry.stop, area, yc, gh))

    if len(glyphs) < 3:
        return [], text_mask

    # Group glyphs into horizontal text words/lines
    glyphs.sort(key=lambda g: (g[5], g[0]))
    used = [False] * len(glyphs)
    lines: list[list[tuple[int, int, int, int, int, float, int]]] = []

    # Sort by x within y-proximity iteratively
    order = sorted(range(len(glyphs)), key=lambda i: glyphs[i][0])
    for i in order:
        if used[i]:
            continue
        # Start a line from leftmost unused glyph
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
            # Guard against a horizontal row of identical evenly-spaced black scatter markers:
            # real words have tight kerning (at least 2 adjacent gaps <= 0.85 * line_height)
            line_h = max(g[3] for g in line) - min(g[1] for g in line)
            gaps = [line[k + 1][0] - line[k][2] for k in range(len(line) - 1)]
            tight_gaps = sum(1 for gp in gaps if gp <= max(5, int(0.85 * line_h)))
            total_w = max(g[2] for g in line) - min(g[0] for g in line)
            if tight_gaps >= 2 and total_w >= 14 and line_h <= max_gh + 6:
                lines.append(line)

    if not lines:
        return [], text_mask

    # Bounding boxes of text lines: [lx0, ly0, lx1, ly1, line_h]
    line_boxes: list[tuple[int, int, int, int, int]] = []
    for ln in lines:
        lx0 = min(g[0] for g in ln)
        ly0 = min(g[1] for g in ln)
        lx1 = max(g[2] for g in ln)
        ly1 = max(g[3] for g in ln)
        line_boxes.append((lx0, ly0, lx1, ly1, ly1 - ly0))
        text_mask[y0 + ly0 : y0 + ly1, x0 + lx0 : x0 + lx1] = True

    # Group vertically stacked text lines (typical multi-entry frameless legend!)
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
                # Vertically close and horizontally overlapping or left-aligned
                v_gap = max(c[1] - by1, by0 - c[3])
                h_overlap = min(bx1, c[2]) - max(bx0, c[0])
                left_aligned = abs(c[0] - bx0) <= max(14, int(1.5 * med_h))
                if v_gap <= max(14, int(2.2 * med_h)) and (h_overlap > -12 or left_aligned):
                    blk.append(c)
                    l_used[j] = True
                    changed = True
        blocks.append(blk)

    # Label all foreground components (including colored legend line/marker swatches!)
    labeled_all, n_all = ndimage.label(all_fg, structure=structure)
    all_slices = ndimage.find_objects(labeled_all) if n_all > 0 else []

    new_boxes: list[ExclusionBox] = []
    for blk in blocks:
        bx0 = min(b[0] for b in blk)
        by0 = min(b[1] for b in blk)
        bx1 = max(b[2] for b in blk)
        by1 = max(b[3] for b in blk)
        med_h = max(8, int(np.median([b[4] for b in blk])))

        # Search left (and right) swatch zone beside each text line for isolated short legend swatches
        swatch_reach = max(55, int(4.8 * med_h))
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
            # Swatch must be compact (short horizontal line or legend marker symbol — NEVER a full data curve!)
            if cw > max(72, int(0.14 * pw)) or ch > max(22, int(1.8 * med_h)):
                continue
            # Check vertical alignment with any line in this text block
            aligned_y = any(
                (ry.start >= b[1] - 5 and ry.stop <= b[3] + 5)
                for b in blk
            )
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

        # Avoid giant runaway exclusion boxes (must stay compact relative to plot)
        if (gx1 - gx0) * (gy1 - gy0) > 0.34 * pw * ph:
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


def analyze_plot_image(rgb_img: np.ndarray, lab_img: np.ndarray | None = None) -> PlotAnalysis:
    """Run full automatic structural analysis of a scientific plot image.

    Returns background model, detected plot bounds/spines, axis/tick mask,
    gridline mask, and auto-detected legend/text exclusion boxes.
    """
    h, w = rgb_img.shape[:2]
    if lab_img is None:
        lab_img = rgb_to_lab(rgb_img)

    bg_rgb, bg_lab = estimate_background_rgb(rgb_img)
    bounds = _detect_plot_bounds(lab_img, bg_lab)
    axis_mask = _build_axis_and_tick_mask(lab_img, bg_lab, bounds)
    grid_mask = _detect_gridlines(lab_img, bg_lab, bounds, axis_mask)

    framed_boxes = _detect_framed_legend_boxes(lab_img, bg_lab, bounds, axis_mask)
    frameless_boxes, text_mask = _detect_frameless_legends_and_text(
        lab_img, bg_lab, bounds, axis_mask, grid_mask, framed_boxes
    )

    exclusions = framed_boxes + frameless_boxes
    return PlotAnalysis(
        image_width=w,
        image_height=h,
        bg_rgb=bg_rgb,
        bg_lab=bg_lab,
        bounds=bounds,
        exclusions=exclusions,
        axis_mask=axis_mask,
        grid_mask=grid_mask,
        text_mask=text_mask,
    )
