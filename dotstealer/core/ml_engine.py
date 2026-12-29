"""Optional CPU ONNX Runtime inference engine for dotstealer Option B models.

Loads:
- `plot_seg.onnx`  (SegFormer-B0 5-class semantic plot parser)
- `tick_ocr.onnx`  (CRNN+BiLSTM+CTC scientific axis tick number OCR)

Search order (works identically in dev checkout AND frozen PyInstaller `.exe`):
1. `DOTSTEALER_MODEL_DIR` environment variable (if set)
2. `<exe_dir>/models/` (allows dropping trained `.onnx` files next to `dotstealer.exe` without rebuilding!)
3. `<bundle_root>/assets/models/` (bundled inside `dotstealer.exe` or repo `assets/models/`)

Gracefully falls back to classical algorithms when `onnxruntime` or `.onnx` files are absent.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image

from .ml_constants import (
    OCR_IMG_H,
    OCR_IMG_W,
    SEG_CLASS_BAR,
    SEG_CLASS_CURVE,
    SEG_CLASS_REF_LINE,
    SEG_CLASS_TEXT_LEGEND,
    SEG_INPUT_SIZE,
    ctc_greedy_decode,
    parse_tick_value,
    preprocess_ocr_crop,
    preprocess_seg_rgb,
)


ENGINE_NAME = "findthedotsAI"


@dataclass
class SegPrediction:
    """Per-pixel semantic prediction resized back to the original subplot crop resolution."""

    class_map: np.ndarray        # (H, W) uint8 in 0..4
    probs: np.ndarray            # (5, H, W) float32
    curve_mask: np.ndarray       # (H, W) bool
    bar_mask: np.ndarray         # (H, W) bool
    text_legend_mask: np.ndarray # (H, W) bool
    ref_line_mask: np.ndarray    # (H, W) bool


def _candidate_model_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("DOTSTEALER_MODEL_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir))

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        dirs.append(exe_dir / "models")
        if sys.platform == "darwin":
            # Support macOS .app bundle Contents/Resources/assets/models and adjacent to .app
            contents_dir = exe_dir.parent
            dirs.append(contents_dir / "Resources" / "assets" / "models")
            dirs.append(contents_dir.parent.parent / "models")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            dirs.append(Path(meipass) / "assets" / "models")
    else:
        repo_root = Path(__file__).resolve().parent.parent.parent
        dirs.append(repo_root / "assets" / "models")
        dirs.append(repo_root / "models")

    return dirs


def find_model_file(filename: str) -> Path | None:
    for d in _candidate_model_dirs():
        p = d / filename
        if p.is_file() and p.stat().st_size > 1024:
            return p
    return None


class MLPlotEngine:
    """Lazy-loaded CPU ONNX Runtime wrapper for Option B models."""

    def __init__(self, seg_path: Path | str | None = None, ocr_path: Path | str | None = None) -> None:
        self._seg_path_override = Path(seg_path) if seg_path else None
        self._ocr_path_override = Path(ocr_path) if ocr_path else None
        self._ort = None
        self._ort_checked = False
        self._seg_sess = None
        self._ocr_sess = None
        self._seg_loaded_path: Path | None = None
        self._ocr_loaded_path: Path | None = None

    def _ensure_ort(self):
        if not self._ort_checked:
            self._ort_checked = True
            try:
                import onnxruntime as ort
                self._ort = ort
            except Exception:
                self._ort = None
        return self._ort

    def _make_session(self, model_path: Path):
        ort = self._ensure_ort()
        if ort is None:
            return None
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def seg_model_path(self) -> Path | None:
        if self._seg_path_override is not None:
            return self._seg_path_override if self._seg_path_override.is_file() else None
        return find_model_file("plot_seg.onnx")

    def ocr_model_path(self) -> Path | None:
        if self._ocr_path_override is not None:
            return self._ocr_path_override if self._ocr_path_override.is_file() else None
        return find_model_file("tick_ocr.onnx")

    def is_seg_available(self) -> bool:
        return self._ensure_ort() is not None and self.seg_model_path() is not None

    def is_ocr_available(self) -> bool:
        return self._ensure_ort() is not None and self.ocr_model_path() is not None

    def status_summary(self) -> str:
        seg_ok = self.is_seg_available()
        ocr_ok = self.is_ocr_available()
        if seg_ok and ocr_ok:
            return f"{ENGINE_NAME} · SEG+OCR"
        if seg_ok:
            return f"{ENGINE_NAME} · SEG"
        if ocr_ok:
            return f"{ENGINE_NAME} · OCR"
        return "CLASSIC"

    def _get_seg_session(self):
        path = self.seg_model_path()
        if path is None:
            return None
        if self._seg_sess is None or self._seg_loaded_path != path:
            self._seg_sess = self._make_session(path)
            self._seg_loaded_path = path
        return self._seg_sess

    def _get_ocr_session(self):
        path = self.ocr_model_path()
        if path is None:
            return None
        if self._ocr_sess is None or self._ocr_loaded_path != path:
            self._ocr_sess = self._make_session(path)
            self._ocr_loaded_path = path
        return self._ocr_sess

    def segment_subplot(
        self,
        rgb_crop: np.ndarray,
        text_thresh: float = 0.45,
        ref_thresh: float = 0.50,
    ) -> SegPrediction | None:
        """Run 5-class SegFormer-B0 on a subplot interior RGB crop."""
        sess = self._get_seg_session()
        if sess is None or rgb_crop.size == 0:
            return None

        orig_h, orig_w = rgb_crop.shape[:2]
        inp = preprocess_seg_rgb(rgb_crop, size=SEG_INPUT_SIZE)
        in_name = sess.get_inputs()[0].name
        logits = sess.run(None, {in_name: inp})[0][0]  # (C, 512, 512)

        # Stable softmax across classes
        shifted = logits - np.max(logits, axis=0, keepdims=True)
        exp = np.exp(shifted)
        probs_512 = exp / np.maximum(1e-12, np.sum(exp, axis=0, keepdims=True))

        # Upsample each probability plane cleanly back to (orig_h, orig_w)
        num_c = probs_512.shape[0]
        probs = np.empty((num_c, orig_h, orig_w), dtype=np.float32)
        for c in range(num_c):
            plane = Image.fromarray(probs_512[c], mode="F").resize((orig_w, orig_h), Image.Resampling.BILINEAR)
            probs[c] = np.asarray(plane, dtype=np.float32)

        class_map = np.argmax(probs, axis=0).astype(np.uint8)
        curve_mask = class_map == SEG_CLASS_CURVE
        bar_mask = class_map == SEG_CLASS_BAR
        text_mask = (class_map == SEG_CLASS_TEXT_LEGEND) | (probs[SEG_CLASS_TEXT_LEGEND] >= text_thresh)
        ref_mask = (class_map == SEG_CLASS_REF_LINE) | (probs[SEG_CLASS_REF_LINE] >= ref_thresh)
        # Never let ref_line mask erase high-confidence curve pixels at crossings
        ref_mask = ref_mask & (~curve_mask) & (probs[SEG_CLASS_CURVE] < 0.35)

        return SegPrediction(
            class_map=class_map,
            probs=probs,
            curve_mask=curve_mask,
            bar_mask=bar_mask,
            text_legend_mask=text_mask,
            ref_line_mask=ref_mask,
        )

    def read_tick_crops(self, crops: list[np.ndarray]) -> list[tuple[str, float | None, float]]:
        """Batch-read scientific axis tick label crops -> [(raw_text, parsed_float, confidence), ...]."""
        if not crops:
            return []
        sess = self._get_ocr_session()
        if sess is None:
            return [("", None, 0.0) for _ in crops]

        batch = np.concatenate(
            [preprocess_ocr_crop(c, out_h=OCR_IMG_H, out_w=OCR_IMG_W) for c in crops],
            axis=0,
        )  # (N, 1, 32, 128)
        in_name = sess.get_inputs()[0].name
        logits = sess.run(None, {in_name: batch})[0]  # (N, T, C)

        out: list[tuple[str, float | None, float]] = []
        for lg in logits:
            raw_txt, conf = ctc_greedy_decode(lg)
            val = parse_tick_value(raw_txt)
            out.append((raw_txt, val, conf))
        return out


_DEFAULT_ENGINE: MLPlotEngine | None = None


def get_ml_engine() -> MLPlotEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = MLPlotEngine()
    return _DEFAULT_ENGINE


def reset_ml_engine() -> None:
    """Clear cached singleton (used in tests or after dropping new `.onnx` files)."""
    global _DEFAULT_ENGINE
    _DEFAULT_ENGINE = None
