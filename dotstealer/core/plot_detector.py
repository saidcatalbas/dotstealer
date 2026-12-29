"""Window-agnostic automatic plot & multi-subplot localization, legend rejection, and structure analysis.

Works equally well on:
- Cleanly cropped single plots and multi-subplot pages (1 to 8+ panels)
- Full Windows desktop screenshots containing dark/light taskbars, browser chrome,
  PDF viewer sidebars, dense paper paragraphs, LaTeX tables, and embedded plots
- Closed-box frames, open L-axes, zero-spacing shared-spine grids (`wspace=0` / `hspace=0`),
  and frameless distinct-background plots (Seaborn darkgrid / FacetGrid)
- Independent per-subplot local background estimation, axis snapping, gridline masking,
  and 3-layer legend/text rejection.
"""

from __future__ import annotations

from dataclasses import dataclass
import uuid
import numpy as np
from scipy import ndimage

from .calibration import snap_calibration_to_bounds
from .color import estimate_background_rgb, rgb_to_lab, rgb_tuple_to_lab
from .models import ExclusionBox, PageAnalysis, PlotAnalysis, PlotBounds, SubplotContext


def _max_gap_1d(arr: np.ndarray) -> int:
    """Return length of the longest contiguous False gap in a 1D boolean array."""
    if arr.size == 0 or np.all(arr):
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
    """Merge adjacent 1-3px thick parallel line runs with matching endpoints into sub-pixel segments."""
    if not raw_segs:
        return []
    raw_segs.sort(key=lambda t: (t[0], t[1]))
    groups: list[list[tuple[int, int, int, float]]] = []
    for seg in raw_segs:
        c, s0, s1, _ = seg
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


def _estimate_roi_background(
    rgb_img: np.ndarray | None,
    lab_img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    fallback_rgb: tuple[int, int, int],
    fallback_lab: tuple[float, float, float],
) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    """Estimate the local interior background color of a specific plot/subplot rectangle."""
    h, w = lab_img.shape[:2]
    ix0 = max(0, min(w - 1, x0 + 4))
    ix1 = max(ix0 + 1, min(w, x1 - 4))
    iy0 = max(0, min(h - 1, y0 + 4))
    iy1 = max(iy0 + 1, min(h, y1 - 4))
    if (ix1 - ix0) < 8 or (iy1 - iy0) < 8:
        return fallback_rgb, fallback_lab

    if rgb_img is not None:
        return estimate_background_rgb(rgb_img[iy0:iy1, ix0:ix1])

    # Lab-only fallback
    step = max(1, int(np.sqrt((iy1 - iy0) * (ix1 - ix0) / 16000)))
    sample = lab_img[iy0:iy1:step, ix0:ix1:step].reshape(-1, 3)
    q = np.round(sample / 4.0).astype(np.int32)
    keys = (q[:, 0] + 100) * 10000 + (q[:, 1] + 100) * 100 + (q[:, 2] + 100)
    uniq, counts = np.unique(keys, return_counts=True)
    dom = uniq[int(np.argmax(counts))]
    med = np.median(sample[keys == dom], axis=0)
    return fallback_rgb, (float(med[0]), float(med[1]), float(med[2]))


def _compute_directional_ridge_maps(
    lab_img: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute theme- and desktop-invariant thin horizontal/vertical neutral spine ridge maps.

    A thin 1-5px axis spine differs sharply in luminance from BOTH sides (5..8px away),
    whereas solid UI chrome edges (dark taskbars, browser sidebars, solid titlebars) are
    step edges that only differ on ONE side and are therefore suppressed automatically.
    """
    h, w = lab_img.shape[:2]
    L = lab_img[..., 0]
    chroma = np.hypot(lab_img[..., 1], lab_img[..., 2])
    neutral = chroma <= 28.0

    # Horizontal thin ridge: vertical contrast on BOTH above (5, 8px) and below (5, 8px)
    Lp_v = np.pad(L, ((8, 8), (0, 0)), mode="edge")
    up = np.maximum(np.abs(L - Lp_v[3 : 3 + h, :]), np.abs(L - Lp_v[0:h, :]))
    dn = np.maximum(np.abs(L - Lp_v[13 : 13 + h, :]), np.abs(L - Lp_v[16 : 16 + h, :]))
    h_ridge = np.minimum(up, dn)

    # Vertical thin ridge: horizontal contrast on BOTH left (5, 8px) and right (5, 8px)
    Lp_h = np.pad(L, ((0, 0), (8, 8)), mode="edge")
    lf = np.maximum(np.abs(L - Lp_h[:, 3 : 3 + w]), np.abs(L - Lp_h[:, 0:w]))
    rt = np.maximum(np.abs(L - Lp_h[:, 13 : 13 + w]), np.abs(L - Lp_h[:, 16 : 16 + w]))
    v_ridge = np.minimum(lf, rt)

    h_fg = neutral & (h_ridge >= 16.0)
    v_fg = neutral & (v_ridge >= 16.0)

    # Zero out extreme 2px screen/image edge
    if h > 40 and w > 40:
        for arr in (h_fg, v_fg):
            arr[:2, :] = False
            arr[-2:, :] = False
            arr[:, :2] = False
            arr[:, -2:] = False

    return h_fg, v_fg, h_ridge, v_ridge


@dataclass
class _PlotCandidate:
    sl: float
    st: float
    sr: float
    sb: float
    spine_de: float
    is_closed: bool
    plot_score: float = 0.0
    axis_score: float = 0.0
    has_data_signal: bool = False
    is_valid_plot: bool = False
    is_text_only: bool = False

    @property
    def width(self) -> float:
        return max(1.0, self.sr - self.sl)

    @property
    def height(self) -> float:
        return max(1.0, self.sb - self.st)

    @property
    def area(self) -> float:
        return self.width * self.height


def _evaluate_plot_candidate(
    rgb_img: np.ndarray | None,
    lab_img: np.ndarray,
    cand: _PlotCandidate,
    fallback_rgb: tuple[int, int, int],
    fallback_lab: tuple[float, float, float],
) -> _PlotCandidate:
    """Score how strongly a candidate rectangle exhibits genuine scientific plot structure.

    Separates real scientific plots (colored curves, black curves, scatter markers,
    ticks, external tick labels) from browser windows, sidebars, toolbars, LaTeX tables,
    natural photographs, and framed legend boxes.
    """
    h, w = lab_img.shape[:2]
    bw, bh = cand.width, cand.height
    aspect = bw / max(bh, 1.0)
    if aspect > 5.5 or aspect < (1.0 / 4.5):
        cand.is_valid_plot = False
        cand.plot_score = -1.0
        return cand

    x0 = max(0, int(round(cand.sl)) + 3)
    x1 = min(w, int(round(cand.sr)) - 2)
    y0 = max(0, int(round(cand.st)) + 3)
    y1 = min(h, int(round(cand.sb)) - 2)
    pw, ph = x1 - x0, y1 - y0
    if pw < 36 or ph < 30:
        cand.is_valid_plot = False
        cand.plot_score = -1.0
        return cand

    # 1. Local interior background canvas uniformity (completely independent of outer desktop theme!)
    _, bg_loc_lab = _estimate_roi_background(rgb_img, lab_img, x0, y0, x1, y1, fallback_rgb, fallback_lab)
    roi_lab = lab_img[y0:y1, x0:x1]
    b_lab = np.array(bg_loc_lab, dtype=np.float32)
    de_loc = np.sqrt(np.sum((roi_lab - b_lab) ** 2, axis=-1))
    chroma_roi = np.hypot(roi_lab[..., 1], roi_lab[..., 2])

    bg_frac = float(np.mean(de_loc < 11.0))
    fg_mask = de_loc >= 17.0
    fg_frac = float(np.mean(fg_mask))

    # Reject natural photographs / wallpaper (bg_frac < 0.30) and completely blank UI boxes (fg_frac < 0.0018)
    if bg_frac < 0.30 or fg_frac < 0.0018:
        cand.is_valid_plot = False
        cand.plot_score = 0.0
        return cand

    # 2. Chromatic curve / marker evidence
    chrom_fg = fg_mask & (chroma_roi >= 14.0)
    chrom_area_frac = float(np.mean(chrom_fg))
    chrom_col_frac = float(np.mean(np.any(chrom_fg, axis=0))) if np.any(chrom_fg) else 0.0

    # 3. Structural connected-component analysis (curves & scatter vs tables/legends/UI text)
    # Downsample slightly only if huge (e.g. giant 1800x950 browser window candidate!) for speed
    ds = 2 if (pw * ph) > 450_000 else 1
    fg_sub = fg_mask[::ds, ::ds]
    chr_sub = chrom_fg[::ds, ::ds]
    spw, sph = fg_sub.shape[1], fg_sub.shape[0]

    labeled, n_lbl = ndimage.label(fg_sub, structure=np.ones((3, 3), dtype=np.int32))
    slices = ndimage.find_objects(labeled) if n_lbl > 0 else []

    has_sweeping_curve = False
    curve_x_covered = np.zeros(spw, dtype=bool)
    scatter_pts: list[tuple[float, float, int]] = []
    glyph_area = 0
    total_nonrule_area = 0

    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        ry, rx = slc
        ch = ry.stop - ry.start
        cw = rx.stop - rx.start
        area = int(np.sum(labeled[ry, rx] == idx))
        if area < 3:
            continue
        fill = area / float(max(1, cw * ch))

        # Ignore pure flat thin horizontal/vertical table rules spanning nearly full width/height
        is_flat_rule = (ch <= max(2, 3 // ds) and cw >= int(0.82 * spw)) or (
            cw <= max(2, 3 // ds) and ch >= int(0.82 * sph)
        )
        if is_flat_rule:
            continue

        total_nonrule_area += area
        is_chrom_comp = bool(np.any(chr_sub[ry, rx] & (labeled[ry, rx] == idx)))

        # Sweeping 2D curve component (colored OR monochrome black! Must span real 2D extent and NOT be a solid box)
        if (
            cw >= max(18 // ds, int(0.14 * spw))
            and ch >= max(7 // ds, int(0.05 * sph))
            and fill <= 0.56
        ):
            has_sweeping_curve = True
            curve_x_covered[rx.start : rx.stop] = True
        elif (
            is_chrom_comp
            and cw >= max(14 // ds, int(0.10 * spw))
            and fill <= 0.65
            and cw <= int(0.99 * spw)
        ):
            curve_x_covered[rx.start : rx.stop] = True
        elif (
            (cw <= max(18 // ds, int(0.045 * spw)))
            and (ch <= max(20 // ds, int(0.065 * sph)))
        ):
            # Compact glyph OR scatter marker
            if is_chrom_comp and area >= max(4, 9 // (ds * ds)):
                scatter_pts.append((0.5 * (rx.start + rx.stop), 0.5 * (ry.start + ry.stop), area))
            elif not is_chrom_comp and ch >= max(3, 5 // ds):
                glyph_area += area
                if fill >= 0.48 and 0.65 <= (cw / max(1.0, float(ch))) <= 1.55 and area >= max(5, 12 // (ds * ds)):
                    scatter_pts.append((0.5 * (rx.start + rx.stop), 0.5 * (ry.start + ry.stop), area))

    curve_x_frac = float(np.mean(curve_x_covered))

    # Scatter pattern check: >= 5 similar-sized markers distributed across >= 30% of X and >= 12% of Y
    has_scatter = False
    if len(scatter_pts) >= 5:
        sxs = np.array([p[0] for p in scatter_pts], dtype=np.float64)
        sys_ = np.array([p[1] for p in scatter_pts], dtype=np.float64)
        if (sxs.max() - sxs.min()) >= 0.30 * spw and (sys_.max() - sys_.min()) >= 0.12 * sph:
            has_scatter = True

    glyph_ratio = glyph_area / float(max(1, total_nonrule_area))
    is_text_only = (
        (not has_sweeping_curve)
        and (not has_scatter)
        and (chrom_col_frac < 0.16)
        and (glyph_ratio >= 0.45 or total_nonrule_area < 20)
    )

    # 4. External Axis Tick Labels & Spine Tick Stubs (massive discriminator vs browser chrome / tables / legends!)
    axis_score = 0.0

    # 4a. Check bottom & left spine perpendicular tick marks (thin 1-3px stubs, 3..10px depth)
    tick_count = 0
    # Bottom inward ticks
    b_strip = de_loc[max(0, ph - 10) : ph, max(0, 6) : max(7, pw - 6)]
    if b_strip.size > 0:
        b_col_has = np.mean((b_strip >= 18.0) & (chroma_roi[max(0, ph - 10) : ph, max(0, 6) : max(7, pw - 6)] <= 26.0), axis=0) >= 0.35
        b_runs = _all_runs_1d(b_col_has, min_len=1, max_gap=0, min_density=1.0)
        tick_count += sum(1 for rs, re in b_runs if (re - rs + 1) <= 3)

    # Left inward ticks
    l_strip = de_loc[max(0, 6) : max(7, ph - 6), 0 : min(pw, 10)]
    if l_strip.size > 0:
        l_row_has = np.mean((l_strip >= 18.0) & (chroma_roi[max(0, 6) : max(7, ph - 6), 0 : min(pw, 10)] <= 26.0), axis=1) >= 0.35
        l_runs = _all_runs_1d(l_row_has, min_len=1, max_gap=0, min_density=1.0)
        tick_count += sum(1 for rs, re in l_runs if (re - rs + 1) <= 3)

    if tick_count >= 4:
        axis_score += 0.28
    elif tick_count >= 2:
        axis_score += 0.16

    # 4b. Check external tick-label bands directly BELOW bottom spine & LEFT of left spine
    def _has_tick_labels(sy0: int, sy1: int, sx0: int, sx1: int, along_axis: int) -> bool:
        if sy1 - sy0 < 8 or sx1 - sx0 < 20:
            return False
        strip = lab_img[sy0:sy1, sx0:sx1]
        # Background of the label margin strip itself
        med_bg = np.median(strip.reshape(-1, 3), axis=0)
        s_de = np.sqrt(np.sum((strip - med_bg) ** 2, axis=-1))
        # Margin around real tick labels is predominantly clean uniform background (>= 65%)
        s_bg_frac = float(np.mean(s_de < 12.0))
        if s_bg_frac < 0.62:
            return False
        ink = s_de >= 22.0
        if float(np.mean(ink)) < 0.008 or float(np.mean(ink)) > 0.28:
            return False
        # Must have >= 2 separated compact text clusters along the axis (like "0", "20", "40", ...)
        proj = np.any(ink, axis=0) if along_axis == 0 else np.any(ink, axis=1)
        # Allow small 4px kerning gap inside multi-digit labels like "100" or "0.5"
        clusters = _all_runs_1d(proj, min_len=3, max_gap=4, min_density=0.35)
        span_axis = (sx1 - sx0) if along_axis == 0 else (sy1 - sy0)
        compact = [c for c in clusters if (c[1] - c[0] + 1) <= max(46, int(0.24 * span_axis))]
        return len(compact) >= 2

    sb_i, st_i = int(round(cand.sb)), int(round(cand.st))
    sl_i, sr_i = int(round(cand.sl)), int(round(cand.sr))

    b_lbl_ok = _has_tick_labels(
        min(h, sb_i + 3),
        min(h, sb_i + min(34, max(18, int(0.20 * bh)))),
        max(0, sl_i - 10),
        min(w, sr_i + 12),
        along_axis=0,
    )
    l_lbl_ok = _has_tick_labels(
        max(0, st_i - 8),
        min(h, sb_i + 10),
        max(0, sl_i - min(54, max(24, int(0.26 * bw)))),
        max(0, sl_i - 3),
        along_axis=1,
    )
    if b_lbl_ok and l_lbl_ok:
        axis_score += 0.36
    elif b_lbl_ok or l_lbl_ok:
        axis_score += 0.18

    # 5. Aggregate final plot score & validity
    # Note: colored solid fills (like giant colored UI banners) are penalized if chrom_area_frac > 0.35
    chrom_term = min(0.45, chrom_col_frac * 0.55) if chrom_area_frac <= 0.35 else 0.0
    curve_term = (0.35 if has_sweeping_curve else 0.0) + min(0.25, curve_x_frac * 0.30)
    scatter_term = 0.35 if has_scatter else 0.0
    data_term = max(chrom_term, curve_term, scatter_term)

    has_data_signal = (
        has_sweeping_curve
        or has_scatter
        or (chrom_col_frac >= 0.22 and chrom_area_frac <= 0.35)
        or (curve_x_frac >= 0.28 and not is_text_only)
    )

    bg_bonus = 0.12 if (0.52 <= bg_frac <= 0.992) else 0.0
    closed_bonus = 0.08 if cand.is_closed else 0.0
    contrast_bonus = min(0.15, cand.spine_de / 500.0)
    text_penalty = 0.45 if is_text_only else 0.0

    # Slight penalty for giant screen-spanning frames (> 82% of both W & H) unless clean plot
    screen_frac_w = bw / float(max(1, w))
    screen_frac_h = bh / float(max(1, h))
    chrome_penalty = 0.22 if (screen_frac_w > 0.88 and screen_frac_h > 0.82 and axis_score < 0.20) else 0.0

    score = data_term + axis_score + bg_bonus + closed_bonus + contrast_bonus - text_penalty - chrome_penalty

    cand.axis_score = axis_score
    cand.has_data_signal = has_data_signal
    cand.is_text_only = is_text_only
    cand.plot_score = score
    cand.is_valid_plot = bool((not is_text_only) and (has_data_signal or axis_score >= 0.32) and score >= 0.36)
    return cand


def _maybe_subdivide_shared_grid(
    cand: _PlotCandidate,
    v_fg: np.ndarray,
    h_fg: np.ndarray,
    v_ridge: np.ndarray,
    h_ridge: np.ndarray,
) -> list[_PlotCandidate]:
    """Detect zero-spacing shared-axis grids (`wspace=0` / `hspace=0`) inside a single outer frame."""
    sl, st, sr, sb, outer_de = cand.sl, cand.st, cand.sr, cand.sb, cand.spine_de
    x0, x1 = int(round(sl)), int(round(sr))
    y0, y1 = int(round(st)), int(round(sb))
    bw, bh = x1 - x0, y1 - y0
    if bw < 140 and bh < 140:
        return [cand]

    v_cuts: list[float] = []
    if bw >= 160:
        inner_x_lo = x0 + max(30, int(0.10 * bw))
        inner_x_hi = x1 - max(30, int(0.10 * bw))
        raw_v = []
        for x in range(inner_x_lo, inner_x_hi + 1):
            col = v_fg[y0 + 2 : y1 - 1, x]
            if col.size > 0 and float(np.mean(col)) >= 0.90:
                m_de = float(np.mean(v_ridge[y0 + 2 : y1 - 1, x][col]))
                if m_de >= max(26.0, 0.78 * outer_de):
                    raw_v.append((x, y0, y1, m_de))
        for pos, _, _, _, _ in _collapse_segments(raw_v):
            v_cuts.append(pos)

    h_cuts: list[float] = []
    if bh >= 160:
        inner_y_lo = y0 + max(30, int(0.10 * bh))
        inner_y_hi = y1 - max(30, int(0.10 * bh))
        raw_h = []
        for y in range(inner_y_lo, inner_y_hi + 1):
            row = h_fg[y, x0 + 2 : x1 - 1]
            if row.size > 0 and float(np.mean(row)) >= 0.90:
                m_de = float(np.mean(h_ridge[y, x0 + 2 : x1 - 1][row]))
                if m_de >= max(26.0, 0.78 * outer_de):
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
        return float(np.max(spans) / max(float(np.min(spans)), 1e-6)) <= 1.08

    use_v = _is_regular_partition(sl, sr, v_cuts)
    use_h = _is_regular_partition(st, sb, h_cuts)

    if use_v and not use_h and len(v_cuts) == 1:
        edges = [sl, v_cuts[0], sr]
        if abs((edges[1] - edges[0]) - (edges[2] - edges[1])) / max(bw, 1) > 0.03:
            use_v = False
    if use_h and not use_v and len(h_cuts) == 1:
        edges = [st, h_cuts[0], sb]
        if abs((edges[1] - edges[0]) - (edges[2] - edges[1])) / max(bh, 1) > 0.03:
            use_h = False

    if not use_v and not use_h:
        return [cand]

    xs = [sl] + (sorted(v_cuts) if use_v else []) + [sr]
    ys = [st] + (sorted(h_cuts) if use_h else []) + [sb]

    cells: list[_PlotCandidate] = []
    for r in range(len(ys) - 1):
        for c in range(len(xs) - 1):
            cells.append(_PlotCandidate(xs[c], ys[r], xs[c + 1], ys[r + 1], outer_de, is_closed=True))
    return cells


def _resolve_plot_hierarchy(candidates: list[_PlotCandidate], img_w: int, img_h: int) -> list[_PlotCandidate]:
    """Resolve nested rectangles intelligently:
    - Outer browser/PDF/window chrome enclosing real scientific plot(s) -> DROP outer chrome, KEEP real plot(s)!
    - Real scientific plot enclosing a framed legend/text box -> KEEP real plot, DROP inner legend!
    - Stray non-plot UI boxes (tables, sidebars, toolbars) alongside real plots -> DROP non-plots!
    """
    if not candidates:
        return []

    # 1. Deduplicate near-identical overlapping boxes (IoU > 0.60), keeping higher plot_score
    cands = sorted(candidates, key=lambda c: (c.is_valid_plot, c.plot_score, c.area), reverse=True)
    dedup: list[_PlotCandidate] = []
    for c in cands:
        dup = False
        for k in dedup:
            ix0 = max(c.sl, k.sl)
            iy0 = max(c.st, k.st)
            ix1 = min(c.sr, k.sr)
            iy1 = min(c.sb, k.sb)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                iou = inter / max(1.0, c.area + k.area - inter)
                if iou > 0.55:
                    dup = True
                    break
        if not dup:
            dedup.append(c)

    # 2. If any genuine valid plots exist, discard obvious non-plot UI boxes (tables, legends, sidebars)
    valid_pool = [c for c in dedup if c.is_valid_plot]
    pool = valid_pool if valid_pool else dedup

    # 3. Resolve parent/child containment using scientific plot evidence rather than blind area!
    def _contains(outer: _PlotCandidate, inner: _PlotCandidate) -> bool:
        if outer is inner or outer.area <= inner.area * 1.15:
            return False
        ix0 = max(outer.sl, inner.sl)
        iy0 = max(outer.st, inner.st)
        ix1 = min(outer.sr, inner.sr)
        iy1 = min(outer.sb, inner.sb)
        if ix1 <= ix0 or iy1 <= iy0:
            return False
        inter = (ix1 - ix0) * (iy1 - iy0)
        return (inter / max(1.0, inner.area)) >= 0.78

    # First check which outer containers wrap 1+ clearly valid inner plots (e.g., browser/PDF window!)
    dropped = [False] * len(pool)
    for i, outer in enumerate(pool):
        if dropped[i]:
            continue
        children = [j for j, inner in enumerate(pool) if not dropped[j] and _contains(outer, inner)]
        if not children:
            continue

        # Count mutually disjoint valid children inside `outer`
        valid_children = [j for j in children if pool[j].is_valid_plot and pool[j].has_data_signal]
        if len(valid_children) >= 2:
            # Outer box encloses 2+ genuine subplots (e.g. PDF viewer window enclosing 8 subplots!) -> drop outer!
            dropped[i] = True
            continue

        if len(valid_children) == 1:
            child = pool[valid_children[0]]
            # Distinguish (Window/Page Frame enclosing 1 real plot) vs (Real Plot enclosing a tiny inset/legend)
            outer_is_window = (
                (child.axis_score > outer.axis_score + 0.05)
                or (child.plot_score >= outer.plot_score - 0.04 and child.has_data_signal and child.area >= 0.04 * img_w * img_h)
                or (outer.width > 0.84 * img_w and outer.height > 0.78 * img_h and child.axis_score >= 0.16)
            )
            if outer_is_window:
                dropped[i] = True
            else:
                dropped[valid_children[0]] = True
        else:
            # Children are non-plot interior elements (e.g. framed legend boxes) -> drop children!
            for j in children:
                dropped[j] = True

    survivors = [c for idx, c in enumerate(pool) if not dropped[idx]]

    # 4. Final overlap cleanup (keep higher-scoring plot when two partial boxes still collide)
    survivors.sort(key=lambda c: (c.plot_score, c.area), reverse=True)
    kept: list[_PlotCandidate] = []
    for c in survivors:
        collides = False
        for k in kept:
            ix0 = max(c.sl, k.sl)
            iy0 = max(c.st, k.st)
            ix1 = min(c.sr, k.sr)
            iy1 = min(c.sb, k.sb)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                if inter >= 0.35 * min(c.area, k.area):
                    collides = True
                    break
        if not collides:
            kept.append(c)

    # Filter out tiny stray noise fragments if clean sibling subplots exist
    if kept:
        max_area = max(c.area for c in kept)
        max_score = max(c.plot_score for c in kept)
        # Keep genuine plots: reasonable size relative to largest plot AND strong plot score
        filtered = [
            c for c in kept
            if c.area >= 0.12 * max_area and c.area >= 0.008 * img_w * img_h and c.plot_score >= max(0.32, max_score - 0.55)
        ]
        if filtered:
            return filtered
    return kept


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
    rgb_img: np.ndarray | None = None,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> list[PlotBounds]:
    """Detect ALL genuine scientific plot / subplot frames regardless of surrounding windows or desktop theme."""
    h, w = lab_img.shape[:2]

    # Step 1: Theme-invariant local directional ridge maps (ignores solid dark taskbars & sidebars!)
    h_fg, v_fg, h_ridge, v_ridge = _compute_directional_ridge_maps(lab_img)

    min_seg_w = max(44, int(0.065 * w))
    min_seg_h = max(38, int(0.065 * h))

    row_counts = np.sum(h_fg, axis=1)
    col_counts = np.sum(v_fg, axis=0)

    raw_h: list[tuple[int, int, int, float]] = []
    for y in np.flatnonzero(row_counts >= min_seg_w):
        yi = int(y)
        for x0, x1 in _all_runs_1d(h_fg[yi], min_len=min_seg_w, max_gap=2, min_density=0.78):
            m_de = float(np.mean(h_ridge[yi, x0 : x1 + 1][h_fg[yi, x0 : x1 + 1]]))
            raw_h.append((yi, x0, x1, m_de))

    raw_v: list[tuple[int, int, int, float]] = []
    for x in np.flatnonzero(col_counts >= min_seg_h):
        xi = int(x)
        for y0, y1 in _all_runs_1d(v_fg[:, xi], min_len=min_seg_h, max_gap=2, min_density=0.78):
            m_de = float(np.mean(v_ridge[y0 : y1 + 1, xi][v_fg[y0 : y1 + 1, xi]]))
            raw_v.append((xi, y0, y1, m_de))

    h_lines = _collapse_segments(raw_h)
    v_lines = _collapse_segments(raw_v)

    # Filter out pale gridlines when strong dark/crisp spines exist
    if h_lines:
        max_h_de = max(l[4] for l in h_lines)
        strong_h = [l for l in h_lines if l[4] >= max(22.0, 0.48 * max_h_de)]
        if strong_h:
            h_lines = strong_h
    if v_lines:
        max_v_de = max(l[4] for l in v_lines)
        strong_v = [l for l in v_lines if l[4] >= max(22.0, 0.48 * max_v_de)]
        if strong_v:
            v_lines = strong_v

    # ------------------------------------------------------------------
    # Pass A: Closed-Box Candidate Assembly (Continuous 4-wall frames)
    # ------------------------------------------------------------------
    closed_raw: list[_PlotCandidate] = []
    for i in range(len(h_lines)):
        yt, xts, xte, _, tde = h_lines[i]
        for j in range(i + 1, len(h_lines)):
            yb, xbs, xbe, _, bde = h_lines[j]
            bh = yb - yt
            if bh < min_seg_h or bh > 0.98 * h:
                continue
            if abs(xts - xbs) > 10 or abs(xte - xbe) > 10:
                continue
            x0 = int(round(0.5 * (xts + xbs)))
            x1 = int(round(0.5 * (xte + xbe)))
            bw = x1 - x0
            if bw < min_seg_w or bw > 0.98 * w:
                continue

            ylo = max(0, int(round(yt)) + 2)
            yhi = min(h, int(round(yb)) - 1)
            if yhi <= ylo + 10:
                continue

            l_band = v_fg[ylo:yhi, max(0, x0 - 4) : min(w, x0 + 5)]
            r_band = v_fg[ylo:yhi, max(0, x1 - 4) : min(w, x1 + 5)]
            if l_band.size == 0 or r_band.size == 0:
                continue

            l_col_occ = np.mean(l_band, axis=0)
            r_col_occ = np.mean(r_band, axis=0)
            l_best = int(np.argmax(l_col_occ))
            r_best = int(np.argmax(r_col_occ))
            if float(l_col_occ[l_best]) < 0.80 or float(r_col_occ[r_best]) < 0.80:
                continue

            l_wall = np.any(l_band[:, max(0, l_best - 1) : min(l_band.shape[1], l_best + 2)], axis=1)
            r_wall = np.any(r_band[:, max(0, r_best - 1) : min(r_band.shape[1], r_best + 2)], axis=1)
            max_allowed_gap = max(8, int(0.035 * (yhi - ylo)))
            if _max_gap_1d(l_wall) > max_allowed_gap or _max_gap_1d(r_wall) > max_allowed_gap:
                continue

            sl = float(max(0, x0 - 4) + l_best)
            sr = float(max(0, x1 - 4) + r_best)
            l_de = float(np.mean(v_ridge[ylo:yhi, int(sl)]))
            r_de = float(np.mean(v_ridge[ylo:yhi, int(sr)]))
            box_de = 0.25 * (tde + bde + l_de + r_de)
            closed_raw.append(_PlotCandidate(sl, yt, sr, yb, box_de, is_closed=True))

    # Expand zero-spacing shared-axis grids (`wspace=0` / `hspace=0`) before scoring
    all_candidates: list[_PlotCandidate] = []
    for c in closed_raw:
        all_candidates.extend(_maybe_subdivide_shared_grid(c, v_fg, h_fg, v_ridge, h_ridge))

    # ------------------------------------------------------------------
    # Pass B: Open L-Axes Candidate Assembly (Left + Bottom spines only)
    # ------------------------------------------------------------------
    for by, bx0, bx1, _, bde in h_lines:
        for lx, ly0, ly1, _, lde in v_lines:
            if abs(lx - bx0) <= 12 and abs(by - ly1) <= 12:
                bw = bx1 - lx
                bh = by - ly0
                if bw < min_seg_w or bh < min_seg_h:
                    continue
                if (bw * bh) / float(w * h) > 0.96:
                    continue
                all_candidates.append(_PlotCandidate(lx, float(ly0), float(bx1), by, 0.5 * (bde + lde), is_closed=False))

    # ------------------------------------------------------------------
    # Evaluate Plot-Likeness Score & Resolve Window vs Plot vs Legend Hierarchy!
    # ------------------------------------------------------------------
    if all_candidates:
        scored = [
            _evaluate_plot_candidate(rgb_img, lab_img, c, bg_rgb, bg_lab)
            for c in all_candidates
        ]
        # Keep only candidates with non-negative structural validity
        viable = [c for c in scored if c.plot_score > 0.10]
        resolved = _resolve_plot_hierarchy(viable, w, h)
        if resolved:
            bounds_list = [
                _make_bounds(c.sl, c.st, c.sr, c.sb, w, h, conf=min(1.0, max(0.3, c.plot_score)), is_auto=True)
                for c in resolved
            ]
            return _sort_reading_order(bounds_list)

    # ------------------------------------------------------------------
    # Pass C: Frameless Distinct-Background Subplots (Seaborn darkgrid / FacetGrid)
    # ------------------------------------------------------------------
    b_lab = np.array(bg_lab, dtype=np.float32)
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

    # Fallback: safe padded interior box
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

    # Use BOTH contrast against subplot bg AND local ridge contrast (handles shaded plots like Panel (b)
    # where a legend box sits half-on/half-off a yellow shaded Active Core band!)
    L_roi = roi_lab[..., 0]
    Lv = np.pad(L_roi, ((4, 4), (0, 0)), mode="edge")
    Lh = np.pad(L_roi, ((0, 0), (4, 4)), mode="edge")
    r_h = np.minimum(np.abs(L_roi - Lv[:ph, :]), np.abs(L_roi - Lv[8 : 8 + ph, :]))
    r_v = np.minimum(np.abs(L_roi - Lh[:, :pw]), np.abs(L_roi - Lh[:, 8 : 8 + pw]))
    local_border = np.maximum(r_h, r_v) >= 8.0

    border_fg = ((de_bg >= 7.5) | local_border) & (chroma <= 18.0) & (~axis_mask[y0:y1, x0:x1])

    min_bw = max(28, int(0.06 * pw))
    max_bw = int(0.68 * pw)
    min_bh = max(16, int(0.04 * ph))
    max_bh = int(0.58 * ph)

    h_segs: list[tuple[int, int, int]] = []
    for ry in range(1, ph - 1):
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

            # Validate interior using box's OWN local background (works even over shaded Active Core bands!)
            inner_roi = roi_lab[yt + 3 : yb - 2, exact_x0 + 3 : exact_x1 - 2]
            if inner_roi.size < 108:
                continue
            inner_bg = np.median(inner_roi.reshape(-1, 3), axis=0)
            inner_de = np.sqrt(np.sum((inner_roi - inner_bg) ** 2, axis=-1))
            bg_frac = float(np.mean(inner_de < 10.0))
            fg_frac = float(np.mean(inner_de >= 18.0))
            if bg_frac < 0.30 or fg_frac < 0.010:
                continue

            _, n_comp = ndimage.label(inner_de >= 18.0)
            if n_comp < 3:
                continue

            # Reject accidental non-legend boxes formed by crossing gridlines/curves with zero text glyphs:
            # count compact glyph-like dark components inside the box
            inner_chr = np.hypot(inner_roi[..., 1], inner_roi[..., 2])
            inner_dark = (inner_de >= 20.0) & (inner_chr <= 24.0)
            lbl_d, nd_c = ndimage.label(inner_dark, structure=np.ones((3, 3), dtype=np.int32))
            glyph_hits = 0
            if nd_c > 0:
                for d_slc in ndimage.find_objects(lbl_d):
                    if d_slc is None:
                        continue
                    dh = d_slc[0].stop - d_slc[0].start
                    dw = d_slc[1].stop - d_slc[1].start
                    if 4 <= dh <= 20 and 1 <= dw <= 22:
                        glyph_hits += 1
            if glyph_hits < 4:
                continue

            score = (left_occ + right_occ) + min(2.0, glyph_hits / 10.0)
            candidates.append((score, exact_x0, yt, exact_x1, yb))

    candidates.sort(key=lambda t: t[0], reverse=True)
    kept: list[ExclusionBox] = []
    for _, bx0, by0, bx1, by1 in candidates:
        # Pad by 4px to completely swallow dark/gray legend frame borders
        gx0 = max(bounds.x_min, x0 + bx0 - 4)
        gy0 = max(bounds.y_min, y0 + by0 - 4)
        gx1 = min(bounds.x_max, x0 + bx1 + 4)
        gy1 = min(bounds.y_max, y0 + by1 + 4)

        merged_existing = False
        for ex in kept:
            ix0 = max(gx0, ex.x_min)
            iy0 = max(gy0, ex.y_min)
            ix1 = min(gx1, ex.x_max)
            iy1 = min(gy1, ex.y_max)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            min_area = min((gx1 - gx0) * (gy1 - gy0), ex.width * ex.height)
            # Merge overlapping OR vertically stacked halves of the same legend box (same x-span!)
            same_x = abs(gx0 - ex.x_min) <= 10 and abs(gx1 - ex.x_max) <= 10
            v_touch = max(gy0 - ex.y_max, ex.y_min - gy1) <= 10
            if (inter > 0.25 * max(1, min_area)) or (same_x and v_touch):
                ex.x_min = min(ex.x_min, gx0)
                ex.y_min = min(ex.y_min, gy0)
                ex.x_max = max(ex.x_max, gx1)
                ex.y_max = max(ex.y_max, gy1)
                merged_existing = True
                break
        if not merged_existing:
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
    all_fg = (de_bg >= 15.0) & valid_zone
    chrom_fg = (de_bg >= 14.0) & (chroma >= 18.0) & valid_zone
    # Dilate chromatic curve ink by 1px so black-outlined markers attached to colored curves are NEVER treated as text!
    near_chrom = ndimage.binary_dilation(chrom_fg, structure=np.ones((3, 3), dtype=bool))
    text_fg = (de_bg >= 20.0) & (chroma <= 22.0) & valid_zone & (~near_chrom)

    structure = np.ones((3, 3), dtype=np.int32)
    # Label ALL foreground pixels first (curves + markers + text combined) so we can reject
    # any dark piece that is physically connected to an extended curve!
    labeled_all, n_all = ndimage.label(all_fg, structure=structure)
    all_slices = ndimage.find_objects(labeled_all) if n_all > 0 else []

    max_gw = max(20, int(0.055 * pw))
    max_gh = max(24, int(0.075 * ph))

    # Build mask of pixels belonging to large connected components (data curves, solid bars, etc.)
    large_all_mask = np.zeros((ph, pw), dtype=bool)
    for a_idx, a_slc in enumerate(all_slices, start=1):
        if a_slc is None:
            continue
        ah = a_slc[0].stop - a_slc[0].start
        aw = a_slc[1].stop - a_slc[1].start
        if aw > max_gw + 6 or ah > max_gh + 6:
            large_all_mask[a_slc] |= labeled_all[a_slc] == a_idx

    # Text glyphs MUST NOT belong to any extended curve/bar component!
    text_fg &= ~large_all_mask

    labeled_txt, n_txt = ndimage.label(text_fg, structure=structure)
    if n_txt == 0:
        return [], text_mask

    slices = ndimage.find_objects(labeled_txt)

    glyphs: list[tuple[int, int, int, int, int, float, int]] = []
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        ry, rx = slc
        gh = ry.stop - ry.start
        gw = rx.stop - rx.start
        # Real readable text glyphs are >= 6px tall (rejects 2-3px flat dashes of dashed curves!)
        if gh < 6 or gh > max_gh or gw < 1 or gw > max_gw:
            continue
        # Reject wide flat horizontal dashes (w/h > 2.0)
        if gw / max(1.0, float(gh)) > 2.0:
            continue
        area = int(np.sum(labeled_txt[ry, rx] == idx))
        if area < 5 or area > int(max_gw * max_gh * 0.72):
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
            max_dx = max(12, int(1.35 * cur_h))
            for j in order:
                if used[j]:
                    continue
                g = glyphs[j]
                dx = g[0] - cur[2]
                if dx < -2 or dx > max_dx:
                    continue
                # Strict horizontal baseline alignment (real text never slopes diagonally like a curve!)
                if abs(g[5] - cur_yc) > max(3.0, 0.36 * max(cur_h, g[6])):
                    continue
                h_ratio = min(cur_h, g[6]) / max(1.0, float(max(cur_h, g[6])))
                if h_ratio < 0.35:
                    continue
                if dx < best_dx:
                    best_dx = dx
                    best_j = j
            if best_j < 0:
                break
            line.append(glyphs[best_j])
            used[best_j] = True
            cur = glyphs[best_j]
        if len(line) >= 4:
            # Verify genuine flat horizontal word line:
            # 1) Tight kerning (>= 2 gaps <= 0.65 * line_h)
            # 2) Flat horizontal baseline (linear slope |dy/dx| <= 0.045, max deviation <= 3.0px)
            # 3) Character aspect ratio is text-like (median w/h <= 1.35, NOT wide dashes)
            line_h = max(g[3] for g in line) - min(g[1] for g in line)
            gaps = [line[k + 1][0] - line[k][2] for k in range(len(line) - 1)]
            tight_gaps = sum(1 for gp in gaps if gp <= max(4, int(0.65 * line_h)))
            total_w = max(g[2] for g in line) - min(g[0] for g in line)
            xs_c = np.array([0.5 * (g[0] + g[2]) for g in line], dtype=np.float64)
            ys_c = np.array([g[5] for g in line], dtype=np.float64)
            med_ar = float(np.median([(g[2] - g[0]) / max(1.0, float(g[6])) for g in line]))
            span_x = float(xs_c[-1] - xs_c[0])
            slope_ok = True
            if span_x > 8.0:
                slope = abs((ys_c[-1] - ys_c[0]) / span_x)
                y_spread = float(ys_c.max() - ys_c.min())
                slope_ok = slope <= 0.045 and y_spread <= max(3.5, 0.35 * line_h)
            if tight_gaps >= 2 and total_w >= 18 and line_h <= max_gh + 4 and med_ar <= 1.35 and slope_ok:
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

        # If a thin gray/dark legend frame border sits within 7px outside this detected legend text block,
        # expand outward to swallow the entire frame border cleanly (prevents stray dots along legend borders!)
        is_legend = found_swatch or len(blk) >= 2
        if is_legend:
            bw_loc = max(1, gx1 - gx0)
            # Check above for horizontal border line
            for dy in range(1, 8):
                ry_chk = gy0 - dy - y0
                if 0 <= ry_chk < ph:
                    row_de = de_bg[ry_chk, max(0, gx0 - x0) : min(pw, gx1 - x0)]
                    row_ch = chroma[ry_chk, max(0, gx0 - x0) : min(pw, gx1 - x0)]
                    if row_de.size >= 20 and float(np.mean((row_de >= 8.0) & (row_ch <= 18.0))) >= 0.65:
                        gy0 = max(bounds.y_min, y0 + ry_chk - 3)
            # Check below for horizontal border line
            for dy in range(1, 8):
                ry_chk = gy1 + dy - y0
                if 0 <= ry_chk < ph:
                    row_de = de_bg[ry_chk, max(0, gx0 - x0) : min(pw, gx1 - x0)]
                    row_ch = chroma[ry_chk, max(0, gx0 - x0) : min(pw, gx1 - x0)]
                    if row_de.size >= 20 and float(np.mean((row_de >= 8.0) & (row_ch <= 18.0))) >= 0.65:
                        gy1 = min(bounds.y_max, y0 + ry_chk + 3)
            # Check left & right for vertical border lines
            for dx in range(1, 8):
                rx_l = gx0 - dx - x0
                if 0 <= rx_l < pw:
                    col_de = de_bg[max(0, gy0 - y0) : min(ph, gy1 - y0), rx_l]
                    col_ch = chroma[max(0, gy0 - y0) : min(ph, gy1 - y0), rx_l]
                    if col_de.size >= 14 and float(np.mean((col_de >= 8.0) & (col_ch <= 18.0))) >= 0.60:
                        gx0 = max(bounds.x_min, x0 + rx_l - 3)
                rx_r = gx1 + dx - x0
                if 0 <= rx_r < pw:
                    col_de = de_bg[max(0, gy0 - y0) : min(ph, gy1 - y0), rx_r]
                    col_ch = chroma[max(0, gy0 - y0) : min(ph, gy1 - y0), rx_r]
                    if col_de.size >= 14 and float(np.mean((col_de >= 8.0) & (col_ch <= 18.0))) >= 0.60:
                        gx1 = min(bounds.x_max, x0 + rx_r + 3)

        if (gx1 - gx0) * (gy1 - gy0) > 0.42 * pw * ph:
            continue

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
    rgb_img: np.ndarray | None = None,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> SubplotContext:
    """Run independent local-background structural analysis for one subplot."""
    loc_rgb, loc_lab = _estimate_roi_background(
        rgb_img,
        lab_img,
        bounds.x_min,
        bounds.y_min,
        bounds.x_max,
        bounds.y_max,
        bg_rgb,
        bg_lab,
    )
    axis_mask = _build_axis_and_tick_mask(lab_img, loc_lab, bounds)
    grid_mask = _detect_gridlines(lab_img, loc_lab, bounds, axis_mask)
    framed_boxes = _detect_framed_legend_boxes(lab_img, loc_lab, bounds, axis_mask)
    frameless_boxes, text_mask = _detect_frameless_legends_and_text(
        lab_img, loc_lab, bounds, axis_mask, grid_mask, framed_boxes
    )
    exclusions = framed_boxes + frameless_boxes

    # Optional Option-B AI semantic segmentation refinement (plot_seg.onnx)
    if rgb_img is not None:
        from .ml_engine import get_ml_engine
        eng = get_ml_engine()
        if eng.is_seg_available():
            x0, y0, x1, y1 = bounds.x_min, bounds.y_min, bounds.x_max, bounds.y_max
            seg = eng.segment_subplot(rgb_img[y0:y1, x0:x1])
            if seg is not None:
                # 1) Merge AI text/legend mask (covers colored & frameless annotations cleanly)
                ai_txt = ndimage.binary_dilation(seg.text_legend_mask, iterations=2)
                text_mask[y0:y1, x0:x1] |= ai_txt

                # Create crisp editable ExclusionBoxes for newly discovered AI text/legend blocks
                closed_txt = ndimage.binary_closing(seg.text_legend_mask, structure=np.ones((7, 13), dtype=bool))
                cc_lbl, n_cc = ndimage.label(closed_txt)
                for cid in range(1, n_cc + 1):
                    ys, xs = np.where(cc_lbl == cid)
                    if len(ys) < 28:
                        continue
                    bx0 = max(x0, x0 + int(xs.min()) - 2)
                    by0 = max(y0, y0 + int(ys.min()) - 2)
                    bx1 = min(x1, x0 + int(xs.max()) + 3)
                    by1 = min(y1, y0 + int(ys.max()) + 3)
                    area = max(1, (bx1 - bx0) * (by1 - by0))
                    # Skip if already mostly covered by an existing exclusion box
                    covered = False
                    for eb in exclusions:
                        ix0, iy0 = max(bx0, eb.x_min), max(by0, eb.y_min)
                        ix1, iy1 = min(bx1, eb.x_max), min(by1, eb.y_max)
                        if ix1 > ix0 and iy1 > iy0 and ((ix1 - ix0) * (iy1 - iy0)) / area >= 0.55:
                            covered = True
                            break
                    if not covered:
                        exclusions.append(
                            ExclusionBox(
                                x_min=bx0,
                                y_min=by0,
                                x_max=bx1,
                                y_max=by1,
                                kind="legend_frameless",
                                label="AI · TEXT",
                                enabled=True,
                            )
                        )

                # 2) Suppress vertical/horizontal reference lines (1px dilation catches AA fringes
                #    while strictly protecting true curve pixels at crossings!)
                ai_ref = ndimage.binary_dilation(seg.ref_line_mask, iterations=1) & (~seg.curve_mask)
                grid_mask[y0:y1, x0:x1] |= ai_ref
                text_mask[y0:y1, x0:x1] |= ai_ref

    cal = snap_calibration_to_bounds(bounds)
    return SubplotContext(
        id=subplot_id or uuid.uuid4().hex[:8],
        name=name,
        bounds=bounds,
        calibration=cal,
        exclusions=exclusions,
        bg_rgb=loc_rgb,
        bg_lab=loc_lab,
        axis_mask=axis_mask,
        grid_mask=grid_mask,
        text_mask=text_mask,
    )


def analyze_page_subplots(rgb_img: np.ndarray, lab_img: np.ndarray | None = None) -> PageAnalysis:
    """Detect and analyze ALL genuine plots/subplots on any image, PDF page, or full desktop screenshot."""
    h, w = rgb_img.shape[:2]
    if lab_img is None:
        lab_img = rgb_to_lab(rgb_img)

    bg_rgb, bg_lab = estimate_background_rgb(rgb_img)
    all_bounds = detect_all_plot_bounds(lab_img, bg_lab, rgb_img=rgb_img, bg_rgb=bg_rgb)

    subplots: list[SubplotContext] = []
    for idx, b in enumerate(all_bounds, start=1):
        sp = analyze_single_subplot(
            lab_img,
            bg_lab,
            b,
            name=f"Plot {idx}",
            rgb_img=rgb_img,
            bg_rgb=bg_rgb,
        )
        subplots.append(sp)

    # Optional Option-B Automatic OCR Axis Calibration (tick_ocr.onnx)
    from .ml_engine import get_ml_engine
    eng = get_ml_engine()
    if subplots and eng.is_ocr_available():
        from .auto_calibrator import auto_calibrate_page
        cal_results = auto_calibrate_page(
            rgb_img, [sp.bounds for sp in subplots], bg_rgb=bg_rgb, engine=eng
        )
        for sp, cr in zip(subplots, cal_results):
            if cr.partial_ok:
                sp.calibration = cr.calibration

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
