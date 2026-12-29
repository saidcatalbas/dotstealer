"""Synthetic scientific axis tick-label OCR dataset generator.

Generates realistic grayscale crops of scientific axis tick numbers across serif, sans,
STIX/LaTeX math, and monospace fonts — including decimals, negative signs, integers,
percentages, e-notation, and true superscript powers of 10 (e.g. 10^-3, 2x10^4).

Saves compact `.npz` shards (images uint8 (N, 32, 128) + string labels) so Google Colab
training loads 200,000+ samples straight into RAM in < 2 seconds with zero disk I/O bottleneck!

Usage:
  python ml/generate_ocr_dataset.py --out data/ocr_dataset --count 200000 --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotstealer.core.ml_constants import (
    OCR_IMG_H,
    OCR_IMG_W,
    normalize_ocr_label,
    preprocess_ocr_crop,
)


def _font_renders_ascii_digits(fpath: str) -> bool:
    """Verify via Pillow that the TTF font actually renders all digits & signs non-blank."""
    try:
        font = ImageFont.truetype(fpath, 18)
    except Exception:
        return False
    for ch in ("0", "1", "2", "5", "8", ".", "-", "+", "%", "e", "x"):
        im = Image.new("L", (28, 28), 255)
        ImageDraw.Draw(im).text((4, 4), ch, fill=0, font=font)
        if np.min(np.asarray(im)) > 200:
            return False
    return True


def _font_has_unicode_minus(fpath: str) -> bool:
    try:
        font = ImageFont.truetype(fpath, 18)
        im = Image.new("L", (28, 28), 255)
        ImageDraw.Draw(im).text((4, 4), "\u2212", fill=0, font=font)
        return int(np.min(np.asarray(im))) < 180
    except Exception:
        return False


def _discover_fonts() -> list[tuple[str, bool]]:
    """Find available academic TrueType fonts on Linux (Colab) or Windows and verify glyph coverage."""
    import matplotlib.font_manager as fm
    candidates: list[str] = []
    preferred_keys = (
        "times", "serif", "dejavu", "liberation", "stix", "arial", "helvetica",
        "calibri", "plex", "nimbus", "freeserif", "freesans", "ubuntu", "cambria", "georgia", "consola",
    )
    for fpath in fm.findSystemFonts(fontpaths=None, fontext="ttf"):
        low = os.path.basename(fpath).lower()
        if any(k in low for k in preferred_keys) and not any(b in low for b in ("emoji", "symbol", "dingbat", "math", "nonuni", "display", "webdings")):
            candidates.append(fpath)
    mpl_font_dir = Path(fm.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
    if mpl_font_dir.exists():
        for p in mpl_font_dir.glob("*.ttf"):
            low = p.name.lower()
            if any(k in low for k in ("dejavu", "stix")) and not any(b in low for b in ("math", "nonuni", "siz", "display")):
                candidates.append(str(p))

    verified: list[tuple[str, bool]] = []
    for fpath in sorted(set(candidates)):
        if _font_renders_ascii_digits(fpath):
            verified.append((fpath, _font_has_unicode_minus(fpath)))
    return verified


def _sample_tick_string(rng: random.Random) -> tuple[str, str, bool]:
    """Return (render_text, canonical_label, is_superscript_pow10)."""
    r = rng.random()
    if r < 0.34:
        # Clean scientific decimals: 0.0, 0.05, 0.78, 0.82, 2.5, -0.45, 0.125
        dec = rng.choices([1, 2, 3], weights=[0.48, 0.40, 0.12])[0]
        mag = rng.choice([rng.uniform(0.0, 1.0), rng.uniform(0.0, 10.0), rng.uniform(0.0, 100.0)])
        val = round(mag, dec)
        sign = "-" if (val > 0 and rng.random() < 0.28) else ""
        s = f"{sign}{val:.{dec}f}"
        render = s.replace("-", "\u2212") if rng.random() < 0.45 else s
        return render, normalize_ocr_label(s), False
    elif r < 0.64:
        # Clean integers: 0, 10, 20, 40, 60, 100, 650, 750, -25, 2000, 10000
        choice = rng.random()
        if choice < 0.12:
            n = 0
        elif choice < 0.45:
            n = rng.randint(1, 20) * rng.choice([1, 2, 5, 10])
        elif choice < 0.80:
            n = rng.randint(1, 99) * rng.choice([5, 10, 25, 50])
        else:
            n = rng.randint(1, 500) * rng.choice([10, 100])
        sign = "-" if (n > 0 and rng.random() < 0.26) else ""
        s = f"{sign}{n}"
        render = s.replace("-", "\u2212") if rng.random() < 0.45 else s
        return render, normalize_ocr_label(s), False
    elif r < 0.82:
        # True superscript powers of 10: 10^-3, 10^2, 10^0, 2x10^-4
        exp = rng.randint(-8, 8)
        if rng.random() < 0.78:
            canon = f"10^{exp}"
            return canon, normalize_ocr_label(canon), True
        else:
            coeff = rng.choice(["1", "2", "3", "5", "1.5", "2.5"])
            canon = f"{coeff}x10^{exp}"
            return canon, normalize_ocr_label(canon), True
    elif r < 0.93:
        # Plain e-notation: 1e-3, 2.5e+4, 1E-05
        exp = rng.randint(-6, 6)
        coeff = rng.choice(["1", "2", "5", "1.0", "2.5", "3.2", "0.5"])
        e_ch = rng.choice(["e", "E"])
        sign_e = "+" if (exp >= 0 and rng.random() < 0.4) else ""
        pad_e = f"{exp:+03d}" if (rng.random() < 0.35) else f"{sign_e}{exp}"
        s = f"{coeff}{e_ch}{pad_e}"
        canon = f"{coeff}e{pad_e}"
        return s, normalize_ocr_label(canon), False
    else:
        # Percentages (bar charts, relative error axes): 0%, 20%, 53.7%, 100%
        if rng.random() < 0.55:
            s = f"{rng.randint(0, 100)}%"
        else:
            s = f"{rng.uniform(0.1, 99.9):.1f}%"
        return s, normalize_ocr_label(s), False


def _render_tick_crop(render_text: str, is_pow10: bool, font_info: tuple[str, bool], rng: random.Random) -> np.ndarray:
    """Render a realistic grayscale tick crop with Pillow (including superscript 10^k layout!)."""
    font_path, has_uminus = font_info
    if not has_uminus:
        render_text = render_text.replace("\u2212", "-")
    font_px = rng.randint(10, 24)
    try:
        font = ImageFont.truetype(font_path, font_px)
        sup_font = ImageFont.truetype(font_path, max(7, int(round(font_px * 0.68))))
    except Exception:
        font = ImageFont.load_default()
        sup_font = font

    dark_theme = rng.random() < 0.06
    bg = rng.randint(18, 40) if dark_theme else rng.randint(235, 255)
    ink = rng.randint(215, 250) if dark_theme else rng.randint(0, 48)

    canvas = Image.new("L", (220, 72), color=bg)
    draw = ImageDraw.Draw(canvas)

    x_cur = 18
    y_base = 22
    if is_pow10 and "^" in render_text:
        base_str, exp_str = render_text.split("^", 1)
        base_disp = base_str.replace("x", "×" if (has_uminus and rng.random() < 0.7) else "x")
        exp_disp = exp_str.replace("-", "\u2212") if (has_uminus and rng.random() < 0.5) else exp_str
        draw.text((x_cur, y_base), base_disp, fill=ink, font=font)
        bb = draw.textbbox((x_cur, y_base), base_disp, font=font)
        draw.text((bb[2] + 1, y_base - int(font_px * 0.34)), exp_disp, fill=ink, font=sup_font)
    else:
        draw.text((x_cur, y_base), render_text, fill=ink, font=font)

    arr = np.asarray(canvas, dtype=np.uint8)
    diff = np.abs(arr.astype(np.int16) - bg)
    ys, xs = np.where(diff > 18)
    if len(ys) == 0:
        return np.full((OCR_IMG_H, OCR_IMG_W), 255, dtype=np.uint8)

    # Tight crop with realistic jitter (matching real connected-component bbox crops)
    pad_l = rng.randint(1, 5)
    pad_r = rng.randint(1, 5)
    pad_t = rng.randint(1, 4)
    pad_b = rng.randint(1, 4)
    y0 = max(0, int(ys.min()) - pad_t)
    y1 = min(arr.shape[0], int(ys.max()) + 1 + pad_b)
    x0 = max(0, int(xs.min()) - pad_l)
    x1 = min(arr.shape[1], int(xs.max()) + 1 + pad_r)
    crop = Image.fromarray(arr[y0:y1, x0:x1], mode="L")

    # Simulate low-res screenshot scaling + JPEG artifacts + slight blur
    if rng.random() < 0.45:
        cw, ch = crop.size
        s = rng.uniform(0.60, 0.92)
        crop = crop.resize((max(6, int(cw * s)), max(7, int(ch * s))), Image.Resampling.BILINEAR)
    if rng.random() < 0.25:
        crop = crop.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.55)))
    if rng.random() < 0.65:
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=rng.randint(48, 95))
        buf.seek(0)
        crop = Image.open(buf).convert("L")

    # Apply exact runtime preprocessing -> convert back to uint8 [0, 255] for compact storage!
    norm = preprocess_ocr_crop(np.asarray(crop, dtype=np.uint8), out_h=OCR_IMG_H, out_w=OCR_IMG_W)[0, 0]
    u8 = np.clip(np.round((norm * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return u8


def _generate_shard(args: tuple[int, int, int, list[tuple[str, bool]], str]) -> str:
    shard_id, n_samples, seed, fonts, out_dir = args
    rng = random.Random(seed)
    imgs = np.empty((n_samples, OCR_IMG_H, OCR_IMG_W), dtype=np.uint8)
    labels: list[str] = []
    for i in range(n_samples):
        rtxt, canon, is_p10 = _sample_tick_string(rng)
        finfo = rng.choice(fonts)
        imgs[i] = _render_tick_crop(rtxt, is_p10, finfo, rng)
        labels.append(canon)
    shard_path = os.path.join(out_dir, f"shard_{shard_id:03d}.npz")
    np.savez_compressed(shard_path, images=imgs, labels=np.array(labels, dtype="<U24"))
    return shard_path


def generate_ocr_dataset(out_dir: str, count: int, shard_size: int = 20000, workers: int = 4, base_seed: int = 4096) -> None:
    os.makedirs(out_dir, exist_ok=True)
    fonts = _discover_fonts()
    if not fonts:
        raise RuntimeError("No TrueType fonts found!")
    print(f"[ocr_gen] Discovered {len(fonts)} academic TTF fonts.")

    n_shards = (count + shard_size - 1) // shard_size
    tasks = []
    rem = count
    for sid in range(n_shards):
        sz = min(shard_size, rem)
        rem -= sz
        tasks.append((sid, sz, base_seed + sid * 1009, fonts, out_dir))

    t0 = time.time()
    if workers <= 1 or len(tasks) == 1:
        for task in tasks:
            p = _generate_shard(task)
            print(f"[ocr_gen] Saved {p}")
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            for p in ex.map(_generate_shard, tasks):
                print(f"[ocr_gen] Saved {p}")
    print(f"[ocr_gen] Generated {count} OCR crops in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--count", type=int, default=200000)
    ap.add_argument("--shard-size", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=4096)
    args = ap.parse_args()
    generate_ocr_dataset(args.out, args.count, shard_size=args.shard_size, workers=args.workers, base_seed=args.seed)
