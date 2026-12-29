"""Fast vectorized sRGB <-> CIELAB color utilities and anti-aliased curve scoring."""

from __future__ import annotations

import numpy as np

# CIE D65 reference white point
_D65_X = 0.95047
_D65_Y = 1.00000
_D65_Z = 1.08883
_EPS = 216.0 / 24389.0  # (6/29)^3
_KAPPA = 24389.0 / 27.0


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 or float [0..255] RGB array (..., 3) to float32 CIELAB (..., 3)."""
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    # sRGB gamma expansion (IEC 61966-2-1)
    linear = np.where(
        arr <= 0.04045,
        arr / 12.92,
        np.power(np.clip((arr + 0.055) / 1.055, 0.0, None), 2.4),
    )

    r = linear[..., 0]
    g = linear[..., 1]
    b = linear[..., 2]

    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / _D65_X
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / _D65_Y
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / _D65_Z

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > _EPS, np.cbrt(np.maximum(t, 0.0)), (_KAPPA * t + 16.0) / 116.0)

    fx = _f(x)
    fy = _f(y)
    fz = _f(z)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack((L, a, b_ch), axis=-1).astype(np.float32)


def rgb_tuple_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    lab = rgb_to_lab(np.array(rgb, dtype=np.float32))
    return (float(lab[0]), float(lab[1]), float(lab[2]))


def estimate_background_rgb(rgb: np.ndarray) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    """Estimate dominant canvas/plot background color via coarse 3D histogram mode.

    Handles white journal pages, off-white scanned paper, light-gray Seaborn
    canvases, and dark-theme plots automatically.
    """
    h, w = rgb.shape[:2]
    # Subsample interior region (avoid extreme 2% scanner margins)
    y0, y1 = int(h * 0.05), max(int(h * 0.95), int(h * 0.05) + 1)
    x0, x1 = int(w * 0.05), max(int(w * 0.95), int(w * 0.05) + 1)
    step = max(1, int(np.sqrt((y1 - y0) * (x1 - x0) / 40000)))
    sample = rgb[y0:y1:step, x0:x1:step].reshape(-1, 3)

    # Quantize to 32 levels per channel (bin size 8) to find dominant background bin
    q = (sample >> 3).astype(np.int32)
    keys = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    dominant_key = uniq[int(np.argmax(counts))]
    mask = keys == dominant_key
    median_rgb = np.median(sample[mask], axis=0)
    bg_rgb = (int(round(median_rgb[0])), int(round(median_rgb[1])), int(round(median_rgb[2])))
    return bg_rgb, rgb_tuple_to_lab(bg_rgb)


def compute_curve_score_map(
    lab_img: np.ndarray,
    target_lab: tuple[float, float, float],
    bg_lab: tuple[float, float, float],
    tolerance: float = 26.0,
) -> np.ndarray:
    """Compute a soft [0, 1] pixel affinity map for a target curve color.

    For chromatic curves, projects each pixel onto the Lab blending line segment
    from `bg_lab` to `target_lab` so anti-aliased curve edges receive smooth,
    monotone scores while unrelated colors and gray gridlines score 0.
    For achromatic (black/dark-gray) curves, matches luminance contrast + low
    chroma cleanly.
    """
    t_lab = np.array(target_lab, dtype=np.float32)
    b_lab = np.array(bg_lab, dtype=np.float32)

    target_chroma = float(np.hypot(t_lab[1], t_lab[2]))
    bg_chroma = float(np.hypot(b_lab[1], b_lab[2]))
    v = t_lab - b_lab
    v_norm_sq = float(np.dot(v, v))
    v_norm = float(np.sqrt(max(v_norm_sq, 1e-6)))

    diff_bg = lab_img - b_lab
    diff_target = lab_img - t_lab
    de_target = np.sqrt(np.sum(diff_target * diff_target, axis=-1))

    if target_chroma >= 12.0 and v_norm >= 12.0:
        # Projection parameter t along bg -> target in CIELAB
        proj = np.sum(diff_bg * v, axis=-1) / max(v_norm_sq, 1e-6)
        proj_clamped = np.clip(proj, 0.0, 1.15)
        closest = b_lab + proj_clamped[..., None] * v
        perp_vec = lab_img - closest
        perp_dist = np.sqrt(np.sum(perp_vec * perp_vec, axis=-1))

        # Tight perpendicular tolerance keeps hue pure while allowing AA blend
        perp_tol = max(10.0, tolerance * 0.62)

        # Require pixels to be clearly distinct from background (t >= 0.22)
        # and close to the blending trajectory (perp_dist < perp_tol)
        # Also prevent neutral gray pixels from leaking into low-saturation chromatic targets
        pix_chroma = np.hypot(lab_img[..., 1], lab_img[..., 2])
        min_chroma = max(4.0, min(target_chroma * 0.20, 10.0)) if bg_chroma < 10.0 else 0.0

        valid = (proj >= 0.22) & (proj <= 1.45) & (perp_dist <= perp_tol) & (pix_chroma >= min_chroma)
        # Also accept direct close Lab matches (e.g., darker shaded center of curve)
        direct = de_target <= tolerance

        # Smooth confidence score peaking at 1.0 near target core
        line_score = np.clip(proj, 0.0, 1.0) * np.clip(1.0 - (perp_dist / (perp_tol + 1e-6)) ** 2, 0.0, 1.0)
        direct_score = np.clip(1.0 - (de_target / (tolerance + 1e-6)) ** 2, 0.0, 1.0)

        score = np.where(valid | direct, np.maximum(line_score * valid, direct_score * direct), 0.0)
        return score.astype(np.float32)

    # Achromatic curve (black / dark gray / white on dark bg)
    pix_chroma = np.hypot(lab_img[..., 1], lab_img[..., 2])
    chroma_tol = max(12.0, tolerance * 0.55)
    # Signed luminance shift relative to background
    bg_l = float(b_lab[0])
    target_l = float(t_lab[0])
    l_span = target_l - bg_l
    if abs(l_span) < 8.0:
        # Fallback to plain DeltaE if target is nearly same luminance as bg
        score = np.clip(1.0 - (de_target / max(tolerance, 8.0)) ** 2, 0.0, 1.0)
        return score.astype(np.float32)

    t_l = (lab_img[..., 0] - bg_l) / l_span
    # Accept pixels that move substantially toward the curve luminance (and even darker than sampled core)
    l_tol_rel = max(0.35, tolerance / max(abs(l_span), 25.0))
    valid_l = (t_l >= max(0.28, 1.0 - l_tol_rel)) & (t_l <= 1.65)
    valid_c = pix_chroma <= chroma_tol

    # Penalize deviation in chroma and reward stronger luminance alignment
    l_score = np.clip(t_l, 0.0, 1.0) * np.clip(1.0 - np.maximum(0.0, np.abs(lab_img[..., 0] - target_l) - 10.0) / max(tolerance * 1.4, 20.0), 0.25, 1.0)
    c_score = np.clip(1.0 - (pix_chroma / (chroma_tol + 1e-6)) ** 2, 0.0, 1.0)
    score = np.where(valid_l & valid_c, l_score * c_score, 0.0)
    return score.astype(np.float32)


def delta_e(lab1: tuple[float, float, float] | np.ndarray, lab2: tuple[float, float, float] | np.ndarray) -> float:
    a = np.asarray(lab1, dtype=np.float32)
    b = np.asarray(lab2, dtype=np.float32)
    return float(np.linalg.norm(a - b))
