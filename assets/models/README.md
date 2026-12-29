# Option B AI Models (`plot_seg.onnx`, `tick_ocr.onnx`)

Place your Colab-trained ONNX models here:
- `plot_seg.onnx` — SegFormer-B0 5-class semantic plot parser (~14 MB FP32)
- `tick_ocr.onnx` — Scientific numeric tick-label CRNN+CTC OCR (~5 MB FP32)

How to train them (~1.5–2.5 hr on Google Colab L4, ~6–10 CU):
1. Open `ml/dotstealer_option_b_colab.ipynb` in Google Colab (`Runtime -> Change runtime type -> L4 GPU`).
2. Run all cells — checkpoints and final models save automatically to Google Drive.
3. Extract `dotstealer_models_option_b.zip` into this folder (`assets/models/`), OR into a `models/` folder right beside `dotstealer.exe`.
4. Rebuild `dotstealer.exe` via `powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1` to embed both ONNX models inside the standalone executable.
