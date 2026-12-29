"""Top-level launcher for PyInstaller standalone executable builds (Windows .exe & macOS .app)."""

import json
import os
import platform
import sys


def _run_self_test(out_path: str) -> int:
    import numpy as np
    from dotstealer import __version__
    from dotstealer.core.ml_engine import get_ml_engine

    eng = get_ml_engine()
    seg_ok = eng.is_seg_available()
    ocr_ok = eng.is_ocr_available()
    seg_shape = None
    ocr_out = None
    if seg_ok:
        pred = eng.segment_subplot(np.full((64, 64, 3), 255, dtype=np.uint8))
        seg_shape = list(pred.class_map.shape) if pred is not None else None
    if ocr_ok:
        ocr_out = eng.read_tick_crops([np.full((18, 42), 255, dtype=np.uint8)])

    payload = {
        "version": __version__,
        "platform": sys.platform,
        "arch": platform.machine(),
        "frozen": bool(getattr(sys, "frozen", False)),
        "status": eng.status_summary(),
        "seg_ok": seg_ok,
        "ocr_ok": ocr_ok,
        "seg_shape": seg_shape,
        "ocr_out": ocr_out,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return 0 if (seg_ok and ocr_ok and seg_shape == [64, 64]) else 2


def _run_gui_smoke_test(out_path: str) -> int:
    """Full end-to-end frozen Qt GUI + findthedotsAI + demo extraction + CSV smoke test."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from dotstealer import __app_name__, __version__
    from dotstealer.core.calibration import CalibrationTransform
    from dotstealer.core.exporter import format_tsv
    from dotstealer.ui.main_window import MainWindow
    from dotstealer.ui.theme import build_stylesheet, load_bundled_fonts

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication([sys.argv[0]])
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    sans, mono = load_bundled_fonts(app)
    app.setStyleSheet(build_stylesheet(sans=sans, mono=mono))

    win = MainWindow()
    win.action_load_demo()
    win.action_auto_detect_active()

    sp = win._active_subplot()
    n_subplots = len(win._page.subplots) if win._page else 0
    n_series = len(sp.series) if sp else 0
    total_pts = sum(len(s.points) for s in sp.series) if sp else 0
    tsv_text = format_tsv(sp.series, CalibrationTransform(sp.calibration)) if sp else ""
    tsv_lines = len(tsv_text.strip().splitlines()) if tsv_text else 0

    payload = {
        "version": __version__,
        "platform": sys.platform,
        "arch": platform.machine(),
        "frozen": bool(getattr(sys, "frozen", False)),
        "font_sans": sans,
        "font_mono": mono,
        "engine_badge": win.lbl_engine_stat.text(),
        "n_subplots": n_subplots,
        "n_series": n_series,
        "total_pts": total_pts,
        "tsv_lines": tsv_lines,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    win.close()
    app.quit()
    ok = (
        sans == "IBM Plex Sans"
        and "findthedotsAI" in payload["engine_badge"]
        and n_subplots >= 1
        and n_series >= 2
        and total_pts >= 30
        and tsv_lines >= 10
    )
    return 0 if ok else 3


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        raise SystemExit(_run_self_test(sys.argv[2]))
    if len(sys.argv) == 3 and sys.argv[1] == "--gui-smoke-test":
        raise SystemExit(_run_gui_smoke_test(sys.argv[2]))
    from dotstealer.app import main
    raise SystemExit(main())
