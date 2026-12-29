"""Shared constants and preprocessing/decoding utilities for dotstealer Option B ONNX models.

Single source of truth imported by BOTH:
- `ml/` (Google Colab dataset generation & PyTorch -> ONNX training)
- `dotstealer/core/` (CPU ONNX Runtime inference & automatic axis calibration)
"""

from __future__ import annotations

import re
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Model 1: Semantic Plot Parser (SegFormer-B0 -> plot_seg.onnx)
# ---------------------------------------------------------------------------
SEG_INPUT_SIZE = 512
SEG_NUM_CLASSES = 5

SEG_CLASS_BG = 0          # Canvas, shaded bands (Active Core), subtle gridlines, spines
SEG_CLASS_CURVE = 1       # Data curves (solid/dashed/dotted), scatter markers, error bars
SEG_CLASS_BAR = 2         # Vertical/horizontal data bars
SEG_CLASS_TEXT_LEGEND = 3 # Framed/frameless legends, stat boxes, colored/black text & bar % labels
SEG_CLASS_REF_LINE = 4    # Vertical cutoff lines, horizontal correlation/threshold/zero lines

SEG_CLASS_NAMES = {
    SEG_CLASS_BG: "background",
    SEG_CLASS_CURVE: "data_curve",
    SEG_CLASS_BAR: "data_bar",
    SEG_CLASS_TEXT_LEGEND: "text_legend",
    SEG_CLASS_REF_LINE: "ref_line",
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_seg_rgb(rgb_crop: np.ndarray, size: int = SEG_INPUT_SIZE) -> np.ndarray:
    """Resize RGB crop to (1, 3, size, size) float32 ImageNet-normalized tensor."""
    pil = Image.fromarray(rgb_crop.astype(np.uint8), mode="RGB")
    if pil.size != (size, size):
        pil = pil.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    return np.ascontiguousarray(arr, dtype=np.float32)


# ---------------------------------------------------------------------------
# Model 2: Scientific Tick-Label Numeric OCR (CRNN+CTC -> tick_ocr.onnx)
# ---------------------------------------------------------------------------
OCR_IMG_H = 32
OCR_IMG_W = 128

# Index 0 is strictly CTC blank!
OCR_VOCAB: tuple[str, ...] = (
    "<blank>",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    ".", "-", "+", "e", "^", "%", "x",
)
OCR_CHAR_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(OCR_VOCAB)}
OCR_IDX_TO_CHAR: dict[int, str] = {i: ch for i, ch in enumerate(OCR_VOCAB)}


def normalize_ocr_label(text: str) -> str:
    """Canonicalize tick label string into OCR_VOCAB characters."""
    s = text.strip()
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace("E", "e").replace("×", "x").replace("*", "x").replace(",", ".")
    s = s.replace(" ", "")
    return "".join(ch for ch in s if ch in OCR_CHAR_TO_IDX and ch != "<blank>")


def preprocess_ocr_crop(gray_or_rgb: np.ndarray, out_h: int = OCR_IMG_H, out_w: int = OCR_IMG_W) -> np.ndarray:
    """Aspect-preserving resize to height `out_h` and right-pad to `out_w` -> (1, 1, H, W) float32 in [-1, 1].

    Automatically ensures dark-ink-on-light-background polarity if the border is dark (dark-theme plots).
    """
    arr = np.asarray(gray_or_rgb)
    if arr.ndim == 3:
        gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.uint8)
    else:
        gray = arr.astype(np.uint8)

    h, w = gray.shape[:2]
    if h < 1 or w < 1:
        return np.ones((1, 1, out_h, out_w), dtype=np.float32)

    # Check border brightness; invert dark-theme light-on-dark tick labels
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_val = float(np.median(border))
    if bg_val < 115.0:
        gray = 255 - gray
        bg_val = 255.0 - bg_val

    # Scale preserving aspect ratio with small 2px vertical breathing room
    target_h = max(8, out_h - 4)
    scale = target_h / float(h)
    new_w = max(4, int(round(w * scale)))
    if new_w > out_w - 4:
        scale = (out_w - 4) / float(w)
        new_w = out_w - 4
        target_h = max(6, int(round(h * scale)))

    pil = Image.fromarray(gray, mode="L").resize((new_w, target_h), Image.Resampling.BICUBIC)
    canvas = np.full((out_h, out_w), int(np.clip(round(bg_val), 220, 255)), dtype=np.uint8)
    y_off = (out_h - target_h) // 2
    x_off = 2
    canvas[y_off:y_off + target_h, x_off:x_off + new_w] = np.asarray(pil, dtype=np.uint8)

    norm = (canvas.astype(np.float32) / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(norm[None, None, :, :], dtype=np.float32)


def ctc_greedy_decode(logits: np.ndarray) -> tuple[str, float]:
    """Greedy CTC decoder for logits shaped (T, C) or (1, T, C). Returns (text, mean_confidence)."""
    if logits.ndim == 3:
        logits = logits[0]
    # Numerically stable softmax
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.maximum(1e-12, np.sum(exp, axis=-1, keepdims=True))

    indices = np.argmax(probs, axis=-1)
    max_probs = np.max(probs, axis=-1)

    chars: list[str] = []
    confs: list[float] = []
    prev = 0
    for idx, prob in zip(indices.tolist(), max_probs.tolist()):
        if idx != 0 and idx != prev:
            ch = OCR_IDX_TO_CHAR.get(idx, "")
            if ch and ch != "<blank>":
                chars.append(ch)
                confs.append(float(prob))
        prev = idx

    text = "".join(chars)
    conf = float(np.mean(confs)) if confs else 0.0
    return text, conf


_POW10_RE = re.compile(r"^(?:([+-]?(?:\d+\.?\d*|\.\d+))x|([+-]))?10\^([+-]?\d+)$")
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$")


def parse_tick_value(raw_text: str) -> float | None:
    """Parse OCR tick string into a float (supports standard numbers, %, 1e-3, 10^-3, 2x10^4)."""
    s = normalize_ocr_label(raw_text)
    if not s:
        return None
    if s.endswith("%"):
        s = s[:-1]
        if not s:
            return None

    # Handle scientific powers like "10^-3", "-10^2", "2.5x10^-4"
    m = _POW10_RE.match(s)
    if m:
        coeff_str, sign_only, exp_str = m.group(1), m.group(2), m.group(3)
        try:
            exp_val = int(exp_str)
            if abs(exp_val) > 30:
                return None
            if coeff_str is not None:
                coeff = float(coeff_str)
            elif sign_only == "-":
                coeff = -1.0
            else:
                coeff = 1.0
            return float(coeff * (10.0 ** exp_val))
        except ValueError:
            return None

    if _PLAIN_NUM_RE.match(s):
        try:
            val = float(s)
            if np.isfinite(val):
                return val
        except ValueError:
            return None
    return None
