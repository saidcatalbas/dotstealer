"""Top-level launcher for PyInstaller standalone executable builds."""

import json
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


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        raise SystemExit(_run_self_test(sys.argv[2]))
    from dotstealer.app import main
    raise SystemExit(main())
