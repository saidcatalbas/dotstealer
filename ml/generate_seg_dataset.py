"""Synthetic scientific plot dataset generator with pixel-exact 5-class semantic masks.

Generates realistic publication-grade scientific figures (ASME, Elsevier, IEEE, MATLAB,
OriginPro, Seaborn, Matplotlib, dark themes) with ZERO manual labeling by toggling
Matplotlib artist visibility on a frozen canvas to produce pixel-accurate ground truth:
  Class 0: Background (white/tinted canvas, shaded regions like Active Core, subtle grids, spines)
  Class 1: Data curves & markers (solid/dashed/dotted, black-outlined markers, scatter, errorbars)
  Class 2: Data bars (grouped/single vertical bars)
  Class 3: Text & legends (framed/frameless legends, stat boxes, COLORED & black annotations, bar % labels)
  Class 4: Reference lines (vertical cutoff lines, horizontal correlation/threshold/zero lines)

Usage:
  python ml/generate_seg_dataset.py --out data/seg_dataset --count 25000 --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import math
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotstealer.core.ml_constants import (
    SEG_CLASS_BAR,
    SEG_CLASS_BG,
    SEG_CLASS_CURVE,
    SEG_CLASS_REF_LINE,
    SEG_CLASS_TEXT_LEGEND,
)

# Diverse scientific color palettes (Matplotlib, Elsevier/ASME, MATLAB, Origin, Okabe-Ito)
PALETTES = [
    ["#12508f", "#c84b31", "#1b7f5c", "#7c3aed", "#b45309", "#111827"],  # Nuclear/ASME style (matches Fig 3 & 4)
    ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"],  # Matplotlib tab10
    ["#0072bd", "#d95319", "#edb120", "#7e2f8e", "#77ac30", "#4dbeee"],  # MATLAB
    ["#000000", "#e60000", "#0000e6", "#008000", "#cc00cc", "#008080"],  # OriginPro
    ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9"],  # Okabe-Ito
    ["#264653", "#2a9d8f", "#e76f51", "#f4a261", "#6d597a", "#355070"],  # Modern journal
]

SCI_LABELS = [
    "Coarse (39.5M)", "Medium (67.0M)", "Fine (90.2M)", "Experiment", "CFD k-ω SST",
    "LES Model", "DNS Ref.", "Interior (24)", "Edge (12)", "Corner (6)",
    "Tw (wall)", "Tb (bulk)", "Inlet", "Outlet", "Case A", "Case B", "Case C",
    "P/D = 1.28", "Re = 5×10⁴", "T = 650 K", "Active Core", "Analytical",
]

CORR_NAMES = [
    "Ushakov", "Mikityuk", "Schad-Mod.", "Kazimi-Carelli", "Subbotin",
    "Dittus-Boelter", "Gnielinski", "Lyon-Martinelli", "Kirillov", "Cheng-Todreas",
    "Limit", "Design Ref.", "Baseline", "Threshold", "Target",
]

STAT_TEMPLATES = [
    "Inlet: {a:.4f} kg/s\nExit drift:\nCoarse: +{b:.2f}%\nMedium: +{c:.2f}%\nFine: +{d:.2f}%",
    "Bundle mean:\nCoarse: {a:.4f}\nMedium: {b:.4f}\nFine: {c:.4f}",
    "Active-core mean Nu:\nCoarse: {a:.3f}\nMedium: {b:.3f}\nFine: {c:.3f}",
    "R² = {a:.4f}\nRMSE = {b:.3f}\nN = {n}",
    "Peak = {a:.2f}\nMean = {b:.2f}\nσ = {c:.3f}",
]

CALLOUT_TEMPLATES = [
    "Active fuel cutoff\n(x = {a:.4f} m)",
    "Transition zone\n(x = {a:.2f} m)",
    "Peak heat flux\nq = {a:.2f} MW/m²",
    "Saturation limit\nT = {a:.0f} K",
    "Critical point\nRe = {n}",
]


def _render_canvas_rgb(fig) -> np.ndarray:
    """Render current Matplotlib figure canvas to HxWx3 uint8 RGB numpy array."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[..., :3].copy()


def _make_curve_y(rng: random.Random, x: np.ndarray, shape: str) -> np.ndarray:
    """Generate diverse realistic physical curve shapes normalized roughly to [0.05, 0.95]."""
    u = (x - x[0]) / max(1e-9, x[-1] - x[0])
    if shape == "linear_drift":
        slope = rng.uniform(0.25, 0.75) * rng.choice([-1, 1])
        base = rng.uniform(0.15, 0.35) if slope > 0 else rng.uniform(0.65, 0.85)
        y = base + slope * u + rng.uniform(-0.015, 0.015) * np.sin(3 * np.pi * u)
    elif shape == "steep_osc":
        # Like Fig 3(d): steep initial rise/drop then periodic oscillations!
        k = rng.uniform(18.0, 45.0)
        freq = rng.uniform(2.0, 5.0)
        amp = rng.uniform(0.04, 0.12)
        base = rng.uniform(0.55, 0.78)
        y0 = rng.uniform(0.05, 0.20)
        y = y0 + (base - y0) * (1.0 - np.exp(-k * u)) + amp * np.sin(2 * np.pi * freq * u) * (1.0 - np.exp(-10 * u))
    elif shape == "sigmoid_plateau":
        # Like Fig 3(b) and Fig 4(a): smooth rise to peak/plateau then gentle decay/flat
        x_cut = rng.uniform(0.45, 0.70)
        y_lo = rng.uniform(0.05, 0.15)
        y_hi = rng.uniform(0.75, 0.92)
        rise = 0.5 * (1.0 + np.tanh(5.0 * (u - x_cut * 0.55) / x_cut))
        decay = rng.uniform(-0.08, 0.05) * np.maximum(0.0, u - x_cut)
        y = y_lo + (y_hi - y_lo) * np.clip(rise / max(1e-6, rise[int(len(u) * x_cut)]), 0, 1.05) + decay
    elif shape == "cosine_cutoff":
        # Like Fig 4(b): chopped cosine heat flux dropping to zero after cutoff!
        x_cut = rng.uniform(0.45, 0.68)
        phase = rng.uniform(0.12, 0.35)
        peak = rng.uniform(0.72, 0.92)
        y = np.where(u <= x_cut, peak * np.sin(phase + (np.pi - 2 * phase) * (u / x_cut)), 0.04)
        # Smooth transition at cutoff
        y = np.convolve(np.pad(y, 1, mode="edge"), [0.2, 0.6, 0.2], mode="valid")
    elif shape == "decay_nu":
        # Like Fig 4(c): steep entrance decay then gradual slope
        a = rng.uniform(0.18, 0.35)
        b = rng.uniform(0.25, 0.45)
        y = 0.12 + a * np.exp(-12.0 * u) + b * (1.0 - u)
    elif shape == "gaussian_peak":
        mu = rng.uniform(0.25, 0.75)
        sig = rng.uniform(0.08, 0.22)
        y = 0.08 + rng.uniform(0.60, 0.84) * np.exp(-0.5 * ((u - mu) / sig) ** 2)
    else:  # poly_wave
        c1 = rng.uniform(-0.8, 0.8)
        c2 = rng.uniform(-0.6, 0.6)
        raw = 0.5 + 0.3 * np.sin(rng.uniform(1.5, 4.0) * np.pi * u + rng.uniform(0, 3)) + c1 * (u - 0.5) + c2 * (u - 0.5) ** 2
        rmin, rmax = raw.min(), raw.max()
        y = 0.10 + 0.80 * (raw - rmin) / max(1e-6, rmax - rmin)
    return np.clip(y, 0.03, 0.96)


def _apply_degradation(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic publication screenshot / PDF rasterization / JPEG degradations."""
    pil = Image.fromarray(rgb, mode="RGB")
    # Occasional slight downscale->upscale (PDF viewer zoom)
    if rng.random() < 0.35:
        w, h = pil.size
        s = rng.uniform(0.75, 0.95)
        pil = pil.resize((max(64, int(w * s)), max(64, int(h * s))), Image.Resampling.BILINEAR)
        pil = pil.resize((w, h), Image.Resampling.BICUBIC)

    # Occasional tiny blur
    if rng.random() < 0.20:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.55)))

    # JPEG compression artifacts (70% of samples — crucial for real JPG screenshots!)
    if rng.random() < 0.70:
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=rng.randint(52, 95))
        buf.seek(0)
        pil = Image.open(buf).convert("RGB")

    return np.asarray(pil, dtype=np.uint8)


def _generate_one_sample(args: tuple[int, int, str]) -> bool:
    idx, seed, out_dir = args
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Pick scenario type
    r = rng.random()
    if r < 0.30:
        scenario = "multi_curve"
    elif r < 0.52:
        scenario = "corr_lines"     # Like Fig 4(c): curves + horizontal corr lines + colored labels
    elif r < 0.72:
        scenario = "bar_chart"      # Like Fig 3(a): grouped bars + vertical/horizontal value labels
    elif r < 0.86:
        scenario = "dual_same_col"  # Like Fig 3(b) & Fig 4(a): solid + dashed pair + cutoff line
    else:
        scenario = "scatter_err"

    dark_theme = rng.random() < 0.08
    bg_hex = "#161920" if dark_theme else "#ffffff"
    fg_hex = "#e5e7eb" if dark_theme else "#111111"

    # Random geometry covering square subplots AND wide short stacked panels (like Fig 4)
    fig_w = rng.uniform(3.4, 7.6)
    fig_h = rng.uniform(2.0, 4.6)
    dpi = rng.randint(85, 165)

    font_family = rng.choice(["serif", "sans-serif", "DejaVu Serif", "DejaVu Sans"])
    plt.rcParams.update({
        "font.family": font_family,
        "font.size": rng.uniform(8.0, 11.0),
        "axes.linewidth": rng.uniform(0.7, 1.3),
        "axes.edgecolor": fg_hex,
        "axes.facecolor": bg_hex,
        "figure.facecolor": bg_hex,
        "text.color": fg_hex,
        "xtick.color": fg_hex,
        "ytick.color": fg_hex,
    })

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    palette = list(rng.choice(PALETTES))
    if dark_theme:
        palette = ["#60a5fa", "#f87171", "#34d399", "#fbbf24", "#c084fc", "#f472b6"]
    rng.shuffle(palette)

    curve_artists = []
    bar_artists = []
    text_artists = []
    ref_artists = []
    bg_patches = []
    legend_obj = None

    # Optional shaded region (like Active Core / Active Fuel warm cream tint!)
    if not dark_theme and rng.random() < 0.45:
        shade_col = rng.choice(["#fef9e7", "#fffbeb", "#f0f9ff", "#f3f4f6", "#fdf2f8"])
        x_cut_shade = rng.uniform(0.35, 0.72)
        if rng.random() < 0.75:
            p_sh = ax.axvspan(0.0, x_cut_shade, color=shade_col, alpha=rng.uniform(0.55, 0.92), zorder=0)
        else:
            p_sh = ax.axvspan(x_cut_shade, 1.0, color=shade_col, alpha=rng.uniform(0.55, 0.92), zorder=0)
        bg_patches.append(p_sh)

    # Optional subtle gridlines
    if rng.random() < 0.75:
        ax.grid(
            True,
            linestyle=rng.choice([":", "--", "-"]),
            linewidth=rng.uniform(0.4, 0.8),
            alpha=rng.uniform(0.18, 0.45),
            color="#9ca3af" if dark_theme else "#cbd5e1",
        )

    # Optional open L-axes vs closed 4-spine box
    open_axes = rng.random() < 0.22
    if open_axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        ax.tick_params(direction="in", top=True, right=True, which="both")
        if rng.random() < 0.65:
            ax.minorticks_on()

    # ---------------------- POPULATE SCENARIO ----------------------
    if scenario == "bar_chart":
        n_groups = rng.randint(3, 6)
        n_series = rng.randint(1, 4)
        gx = np.arange(n_groups, dtype=float)
        total_w = rng.uniform(0.62, 0.82)
        bw = total_w / n_series
        show_vals = rng.random() < 0.75
        vert_vals = rng.random() < 0.65
        edge_col = fg_hex if rng.random() < 0.6 else "none"
        max_h = 0.0
        for s_i in range(n_series):
            heights = np_rng.uniform(6.0, 62.0, size=n_groups)
            if s_i > 0 and rng.random() < 0.6:
                heights = np.clip(prev_h + np_rng.normal(0, 2.2, size=n_groups), 4.0, 68.0)
            prev_h = heights
            max_h = max(max_h, float(heights.max()))
            offset = (s_i - (n_series - 1) / 2.0) * bw
            cont = ax.bar(
                gx + offset,
                heights,
                width=bw * rng.uniform(0.84, 0.96),
                color=palette[s_i % len(palette)],
                edgecolor=edge_col,
                linewidth=rng.uniform(0.5, 0.9),
                label=rng.choice(SCI_LABELS),
                zorder=2,
            )
            bar_artists.extend(list(cont.patches))
            if show_vals:
                for rect, val in zip(cont.patches, heights):
                    txt_s = f"{val:.1f}%" if rng.random() < 0.7 else f"{val:.1f}"
                    t = ax.text(
                        rect.get_x() + rect.get_width() / 2.0,
                        val + max_h * 0.025,
                        txt_s,
                        ha="center",
                        va="bottom",
                        rotation=90 if vert_vals else 0,
                        fontsize=rng.uniform(6.5, 8.5),
                        color=fg_hex if rng.random() < 0.8 else palette[s_i % len(palette)],
                        zorder=5,
                    )
                    text_artists.append(t)
        ax.set_xlim(-0.6, n_groups - 0.4)
        ax.set_ylim(0, max_h * rng.uniform(1.22, 1.38))
        # Optional horizontal threshold ref line
        if rng.random() < 0.30:
            ry = rng.uniform(max_h * 0.25, max_h * 0.85)
            rl = ax.axhline(ry, color=palette[n_series % len(palette)], linestyle="--", linewidth=1.1, zorder=1)
            ref_artists.append(rl)

    elif scenario == "corr_lines":
        # Like Fig 4(c): 2-3 data curves (partial or full x) + 2-5 horizontal correlation lines + colored labels!
        x_end = rng.uniform(0.45, 0.95)
        n_pts = rng.randint(10, 26)
        x = np.linspace(0.02, x_end, n_pts)
        n_curves = rng.randint(2, 4)
        base_shape = rng.choice(["decay_nu", "steep_osc", "sigmoid_plateau"])
        y_base = _make_curve_y(rng, x, base_shape) * 6.0 + 4.5
        markers = ["o", "s", "^", "D", "v"]
        for c_i in range(n_curves):
            shift = (c_i - (n_curves - 1) / 2.0) * rng.uniform(0.25, 0.55)
            yc = y_base + shift + np_rng.normal(0, 0.05, size=n_pts)
            mk = markers[c_i % len(markers)] if rng.random() < 0.85 else None
            (ln,) = ax.plot(
                x, yc,
                color=palette[c_i % len(palette)],
                linewidth=rng.uniform(1.3, 2.1),
                linestyle=rng.choice(["-", "-", "--"]),
                marker=mk,
                markersize=rng.uniform(3.5, 5.5),
                markeredgecolor=fg_hex if rng.random() < 0.8 else palette[c_i % len(palette)],
                markeredgewidth=0.65,
                label=rng.choice(SCI_LABELS),
                zorder=3,
            )
            curve_artists.append(ln)

        # Horizontal correlation/reference lines + matching COLORED or BLACK text labels!
        n_ref = rng.randint(2, 5)
        ref_ys = np.linspace(4.8, 10.6, n_ref) + np_rng.uniform(-0.25, 0.25, size=n_ref)
        corr_sample = rng.sample(CORR_NAMES, n_ref)
        for r_i, (ry, cname) in enumerate(zip(ref_ys, corr_sample)):
            rcol = palette[(n_curves + r_i) % len(palette)] if rng.random() < 0.72 else fg_hex
            rl = ax.axhline(
                ry,
                color=rcol,
                linestyle=rng.choice([":", "--", "-."]),
                linewidth=rng.uniform(0.9, 1.4),
                zorder=2,
            )
            ref_artists.append(rl)
            # Label placed right above or below the line, often in the EXACT SAME COLOR!
            tx = rng.uniform(0.76, 0.98) if x_end < 0.7 else rng.uniform(0.70, 0.97)
            va = "bottom" if rng.random() < 0.65 else "top"
            dy = 0.14 if va == "bottom" else -0.14
            t = ax.text(
                tx, ry + dy,
                f"{cname} ({ry:.2f})",
                ha="right", va=va,
                fontsize=rng.uniform(7.2, 9.2),
                fontweight="bold" if rng.random() < 0.55 else "normal",
                color=rcol,
                zorder=5,
            )
            text_artists.append(t)

        # Optional vertical cutoff line too
        if rng.random() < 0.65:
            vx = min(0.92, x_end + rng.uniform(0.03, 0.08))
            rlv = ax.axvline(vx, color="#991b1b", linestyle="--", linewidth=1.0, zorder=2)
            ref_artists.append(rlv)

        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(4.0, 11.4)

    elif scenario == "dual_same_col":
        # Like Fig 3(b) & Fig 4(a): solid + dashed curves of same/similar color + vertical cutoff + colored callout!
        n_pts = rng.randint(18, 45)
        x = np.linspace(0.02, 0.98, n_pts)
        col = palette[0]
        shape = rng.choice(["sigmoid_plateau", "cosine_cutoff", "linear_drift"])
        y1 = _make_curve_y(rng, x, shape)
        y2 = np.clip(y1 - rng.uniform(0.04, 0.16) * np.sin(np.pi * x), 0.03, 0.95)
        mk = rng.choice(["o", "s", "^", None])
        (l1,) = ax.plot(
            x, y1, color=col, linewidth=rng.uniform(1.5, 2.3), linestyle="-",
            marker=mk, markevery=max(1, n_pts // 14), markersize=4.2,
            markeredgecolor=fg_hex, markeredgewidth=0.6,
            label=rng.choice(SCI_LABELS), zorder=3,
        )
        curve_artists.append(l1)
        if shape != "cosine_cutoff" or rng.random() < 0.5:
            (l2,) = ax.plot(
                x, y2, color=col if rng.random() < 0.7 else palette[1],
                linewidth=rng.uniform(1.3, 2.0), linestyle="--",
                label=rng.choice(SCI_LABELS), zorder=3,
            )
            curve_artists.append(l2)
        else:
            # Red diverging tail on right like Fig 4(b)!
            y_tail = y1.copy()
            mask_r = x > 0.72
            y_tail[mask_r] += rng.uniform(0.08, 0.18) * ((x[mask_r] - 0.72) / 0.28) ** 1.6
            (l2,) = ax.plot(
                x, y_tail, color=palette[1], linewidth=1.6, linestyle="-",
                marker="s", markevery=max(1, n_pts // 14), markersize=4.0,
                markeredgecolor=fg_hex, markeredgewidth=0.6, zorder=2.8,
            )
            curve_artists.append(l2)

        # Vertical dashed cutoff line + optional colored multi-line text callout!
        vx = rng.uniform(0.45, 0.65)
        vcol = rng.choice(["#991b1b", "#b45309", "#475569", palette[1]])
        rlv = ax.axvline(vx, color=vcol, linestyle="--", linewidth=rng.uniform(0.9, 1.3), zorder=2)
        ref_artists.append(rlv)
        if rng.random() < 0.70:
            t_str = rng.choice(CALLOUT_TEMPLATES).format(a=vx * 0.6, n=rng.randint(10, 99))
            t = ax.text(
                min(0.88, vx + 0.04), rng.uniform(0.45, 0.78), t_str,
                color=vcol, fontsize=rng.uniform(7.5, 9.5),
                ha="left", va="center", zorder=5,
            )
            text_artists.append(t)

        # Optional zero baseline
        if rng.random() < 0.45:
            rlh = ax.axhline(0.04, color=fg_hex, linestyle=rng.choice(["-", "--"]), linewidth=0.9, zorder=1.5)
            ref_artists.append(rlh)

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)

    elif scenario == "scatter_err":
        n_series = rng.randint(2, 4)
        markers = ["o", "s", "^", "D", "v", "P"]
        for s_i in range(n_series):
            n_pts = rng.randint(10, 28)
            x = np.sort(np_rng.uniform(0.04, 0.96, size=n_pts))
            y = _make_curve_y(rng, x, rng.choice(["linear_drift", "gaussian_peak", "poly_wave"]))
            y = np.clip(y + np_rng.normal(0, 0.025, size=n_pts), 0.05, 0.95)
            col = palette[s_i % len(palette)]
            if rng.random() < 0.55:
                (ln,) = ax.plot(
                    x, y, linestyle=rng.choice(["none", "-", "--"]),
                    color=col, linewidth=1.2,
                    marker=markers[s_i % len(markers)], markersize=rng.uniform(4.2, 6.2),
                    markerfacecolor=col if rng.random() < 0.7 else bg_hex,
                    markeredgecolor=fg_hex if rng.random() < 0.6 else col,
                    markeredgewidth=0.8, label=rng.choice(SCI_LABELS), zorder=3,
                )
                curve_artists.append(ln)
            else:
                sc = ax.scatter(
                    x, y, s=rng.uniform(18, 42), c=col,
                    marker=markers[s_i % len(markers)],
                    edgecolors=fg_hex if rng.random() < 0.6 else "none",
                    linewidths=0.6, label=rng.choice(SCI_LABELS), zorder=3,
                )
                curve_artists.append(sc)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)

    else:  # multi_curve
        n_series = rng.randint(2, 5)
        n_pts = rng.randint(18, 80)
        x = np.linspace(0.02, 0.98, n_pts)
        family = rng.choice(["linear_drift", "steep_osc", "sigmoid_plateau", "poly_wave", "gaussian_peak"])
        y0 = _make_curve_y(rng, x, family)
        markers = ["o", "s", "^", "D", None, None]
        styles = ["-", "-", "--", "-.", ":"]
        for s_i in range(n_series):
            if rng.random() < 0.72:
                yc = np.clip(y0 + (s_i - n_series / 2.0) * rng.uniform(0.05, 0.12) + np_rng.normal(0, 0.008, size=n_pts), 0.03, 0.97)
            else:
                yc = _make_curve_y(rng, x, rng.choice(["linear_drift", "poly_wave", "gaussian_peak"]))
            mk = markers[s_i % len(markers)]
            (ln,) = ax.plot(
                x, yc,
                color=palette[s_i % len(palette)],
                linewidth=rng.uniform(1.2, 2.2),
                linestyle=rng.choice(styles),
                marker=mk,
                markevery=max(1, n_pts // rng.randint(10, 22)),
                markersize=rng.uniform(3.5, 5.5),
                markeredgecolor=fg_hex if rng.random() < 0.75 else palette[s_i % len(palette)],
                markeredgewidth=0.65,
                label=rng.choice(SCI_LABELS),
                zorder=3,
            )
            curve_artists.append(ln)

        # Optional horizontal dashed baseline (like Fig 3(c) Inlet line!)
        if rng.random() < 0.45:
            rlh = ax.axhline(rng.uniform(0.10, 0.88), color=fg_hex, linestyle="--", linewidth=1.0, zorder=2)
            ref_artists.append(rlh)
        # Optional dotted vertical pitch lines (like Fig 3(d)!)
        if rng.random() < 0.35:
            for vx in [0.25, 0.50, 0.75]:
                rlv = ax.axvline(vx, color="#6b7280", linestyle=":", linewidth=0.75, zorder=1.5)
                ref_artists.append(rlv)

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)

    # ---------------------- LEGENDS & STAT BOXES ----------------------
    has_legend = rng.random() < 0.65 and len(ax.get_legend_handles_labels()[0]) > 0
    if has_legend:
        loc = rng.choice(["upper left", "upper right", "lower left", "lower right", "best"])
        framed = rng.random() < 0.78
        legend_obj = ax.legend(
            loc=loc,
            frameon=framed,
            fancybox=False,
            framealpha=rng.uniform(0.82, 0.96) if framed else 0.0,
            edgecolor="#6b7280" if framed else "none",
            facecolor=bg_hex,
            fontsize=rng.uniform(6.8, 9.0),
        )
        legend_obj.set_zorder(6)

    # Optional framed stat box (like Fig 3c, 3d, 4c!)
    if rng.random() < 0.48:
        st_txt = rng.choice(STAT_TEMPLATES).format(
            a=rng.uniform(0.2, 8.5), b=rng.uniform(0.2, 8.5),
            c=rng.uniform(0.2, 8.5), d=rng.uniform(0.2, 8.5),
            n=rng.randint(15, 250),
        )
        pos_choices = [(0.04, 0.95, "left", "top"), (0.96, 0.05, "right", "bottom"), (0.58, 0.45, "left", "center")]
        tx, ty, ha, va = rng.choice(pos_choices)
        boxed = rng.random() < 0.82
        bbox_kw = dict(boxstyle="square,pad=0.35", facecolor=bg_hex, edgecolor="#6b7280", linewidth=0.8, alpha=0.92) if boxed else None
        t_stat = ax.text(
            tx, ty, st_txt, transform=ax.transAxes,
            ha=ha, va=va, fontsize=rng.uniform(6.8, 8.5),
            color=fg_hex, bbox=bbox_kw, zorder=6,
        )
        text_artists.append(t_stat)

    # Add realistic axes titles/labels outside frame so layout mimics real plots
    ax.set_xlabel("Axial Position x [m]", fontsize=9)
    ax.set_ylabel("Quantity [-]", fontsize=9)
    ax.set_title(f"({rng.choice('abcd')}) Synthetic Scientific Plot", fontsize=9.5, fontweight="bold")
    fig.tight_layout(pad=0.5)

    # ---------------------- RENDER COMPOSITE & EXACT MASKS ----------------------
    full_rgb = _render_canvas_rgb(fig)
    fig_h_px, fig_w_px = full_rgb.shape[:2]

    # Exact pixel bbox of the axes interior (flip Y because Matplotlib display coords are bottom-up)
    ax_bb = ax.get_window_extent(renderer=fig.canvas.get_renderer())
    # Small jitter +/- 0..3 px so model generalizes to minor spine detection offsets
    pad_l = rng.randint(0, 3)
    pad_r = rng.randint(0, 3)
    pad_t = rng.randint(0, 3)
    pad_b = rng.randint(0, 3)
    x0 = max(0, int(round(ax_bb.x0)) - pad_l)
    x1 = min(fig_w_px, int(round(ax_bb.x1)) + pad_r)
    y0 = max(0, int(round(fig_h_px - ax_bb.y1)) - pad_t)
    y1 = min(fig_h_px, int(round(fig_h_px - ax_bb.y0)) + pad_b)
    if (x1 - x0) < 64 or (y1 - y0) < 48:
        plt.close(fig)
        return False

    # Freeze background to pure white & hide axes chrome for clean mask extraction
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False, labeltop=False, labelright=False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")
    for p in bg_patches:
        p.set_visible(False)

    all_groups = [curve_artists, bar_artists, text_artists, ref_artists]
    for grp in all_groups:
        for a in grp:
            a.set_visible(False)
    if legend_obj is not None:
        legend_obj.set_visible(False)

    def _capture_group_mask(artists, thresh=14) -> np.ndarray:
        if not artists:
            return np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for a in artists:
            a.set_visible(True)
        rgb = _render_canvas_rgb(fig)[y0:y1, x0:x1]
        for a in artists:
            a.set_visible(False)
        # Pixel belongs to artist if it differs from pure white (255,255,255)
        diff = np.max(255 - rgb, axis=-1)
        return diff >= thresh

    mask = np.full((y1 - y0, x1 - x0), SEG_CLASS_BG, dtype=np.uint8)

    # Layer order: ref_line -> bar -> curve -> text/legend (topmost!)
    m_ref = _capture_group_mask(ref_artists, thresh=12)
    mask[m_ref] = SEG_CLASS_REF_LINE

    m_bar = _capture_group_mask(bar_artists, thresh=12)
    mask[m_bar] = SEG_CLASS_BAR

    m_curve = _capture_group_mask(curve_artists, thresh=10)
    mask[m_curve] = SEG_CLASS_CURVE

    m_text = _capture_group_mask(text_artists, thresh=10)
    if np.any(m_text):
        from scipy import ndimage
        # Small 1px dilation ensures anti-aliased text halos & tight letters stay cleanly masked
        m_text = ndimage.binary_dilation(m_text, iterations=1)
    mask[m_text] = SEG_CLASS_TEXT_LEGEND

    # Fill entire bounding box of framed legend & framed stat boxes as TEXT_LEGEND
    renderer = fig.canvas.get_renderer()
    if legend_obj is not None:
        legend_obj.set_visible(True)
        m_leg_pix = _capture_group_mask([legend_obj], thresh=10)
        mask[m_leg_pix] = SEG_CLASS_TEXT_LEGEND
        lbb = legend_obj.get_window_extent(renderer=renderer)
        lx0 = max(0, int(math.floor(lbb.x0)) - x0 - 1)
        lx1 = min(x1 - x0, int(math.ceil(lbb.x1)) - x0 + 2)
        ly0 = max(0, int(math.floor(fig_h_px - lbb.y1)) - y0 - 1)
        ly1 = min(y1 - y0, int(math.ceil(fig_h_px - lbb.y0)) - y0 + 2)
        if lx1 > lx0 and ly1 > ly0:
            mask[ly0:ly1, lx0:lx1] = SEG_CLASS_TEXT_LEGEND
        legend_obj.set_visible(False)

    # Also fill full bbox of any framed stat text box so border & interior whitespace are cleanly masked
    for t in text_artists:
        if t.get_bbox_patch() is not None:
            t.set_visible(True)
            tbb = t.get_window_extent(renderer=renderer)
            t.set_visible(False)
            tx0 = max(0, int(math.floor(tbb.x0)) - x0 - 2)
            tx1 = min(x1 - x0, int(math.ceil(tbb.x1)) - x0 + 3)
            ty0 = max(0, int(math.floor(fig_h_px - tbb.y1)) - y0 - 2)
            ty1 = min(y1 - y0, int(math.ceil(fig_h_px - tbb.y0)) - y0 + 3)
            if tx1 > tx0 and ty1 > ty0:
                mask[ty0:ty1, tx0:tx1] = SEG_CLASS_TEXT_LEGEND

    plt.close(fig)

    crop_rgb = _apply_degradation(full_rgb[y0:y1, x0:x1], rng)

    img_dir = os.path.join(out_dir, "images")
    msk_dir = os.path.join(out_dir, "masks")
    Image.fromarray(crop_rgb, mode="RGB").save(os.path.join(img_dir, f"{idx:06d}.png"))
    Image.fromarray(mask, mode="L").save(os.path.join(msk_dir, f"{idx:06d}.png"))
    return True


def generate_dataset(out_dir: str, count: int, workers: int = 4, base_seed: int = 2026) -> None:
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "masks"), exist_ok=True)

    tasks = [(i, base_seed + i * 31, out_dir) for i in range(count)]
    t0 = time.time()
    done = 0
    if workers <= 1:
        for task in tasks:
            if _generate_one_sample(task):
                done += 1
            if done % 250 == 0 or done == count:
                dt = time.time() - t0
                print(f"[seg_gen] {done}/{count} ({done / max(0.1, dt):.1f} img/s)")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for ok in ex.map(_generate_one_sample, tasks, chunksize=16):
                if ok:
                    done += 1
                if done % 500 == 0 or done == count:
                    dt = time.time() - t0
                    print(f"[seg_gen] {done}/{count} ({done / max(0.1, dt):.1f} img/s)")
    print(f"[seg_gen] Finished {done} samples in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True, help="Output directory")
    ap.add_argument("--count", type=int, default=20000, help="Number of synthetic plots")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    generate_dataset(args.out, args.count, workers=args.workers, base_seed=args.seed)
