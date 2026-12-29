# findthedotsAI — Embedded Option B ONNX Models (`5.18M` params · `19.92 MB`)

Bundled CPU ONNX models powering **findthedotsAI** inside `dotstealer`:
- `plot_seg.onnx` — SegFormer-B0 5-class semantic plot parser (**3.72M parameters**, `14.34 MB` FP32, trained on 20,000 synthetic pixel-exact scientific plots)
- `tick_ocr.onnx` — Custom CRNN+BiLSTM+CTC scientific axis tick OCR (**1.46M parameters**, `5.58 MB` FP32, trained from scratch on 200,000 synthetic scientific tick crops)

How to retrain (`~1.5–2 hr` on Google Colab L4, `~6–10 CU`):
1. Open `ml/dotstealer_option_b_colab.ipynb` in Google Colab (`Runtime -> Change runtime type -> L4 GPU`).
2. Run all cells — checkpoints and final models save automatically to Google Drive.
3. Extract `dotstealer_models_option_b.zip` into this folder (`assets/models/`), OR into a `models/` folder right beside `dotstealer.exe`.
4. Rebuild `dotstealer.exe` via `powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1` to embed both ONNX models inside the standalone executable.
