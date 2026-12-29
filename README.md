# dotstealer

Standalone, zero-dependency Windows precision plot digitizer designed as a faster, smarter alternative to WebPlotDigitizer.

## Highlights (v0.4.0 — Powered by `findthedotsAI`)

- **Zero-dependency standalone `.exe`:** Double-click `dotstealer.exe` on Windows — no Python, browser, GPU, or internet required.
- **Embedded `findthedotsAI` Engine (`5.18M` params · `19.9 MB` ONNX, offline CPU):**
  - **Semantic Plot Parser (`plot_seg.onnx`, 3.72M params / 14.34 MB):** Fine-tuned SegFormer-B0 separating every subplot into 5 layers (`background`, `data_curve`, `data_bar`, `text_legend`, `ref_line`) — automatically masking framed/frameless legends, colored text annotations, and vertical bar `%` labels while excluding vertical/horizontal reference lines.
  - **Zero-Click Axis Calibration (`tick_ocr.onnx`, 1.46M params / 5.58 MB):** Custom CRNN+BiLSTM+CTC scientific numeric OCR (trained from scratch on 200k scientific tick crops) paired with RANSAC linear/Log10 fitting and automatic `sharex`/`sharey` propagation across stacked subplots.
- **Window-Agnostic Full-Screenshot Plot Localization:** Paste an uncropped full Windows desktop, browser, or PDF viewer screenshot (`Ctrl+V`). Theme-invariant directional ridge detection, per-subplot local background estimation, and scientific plot-likeness scoring automatically ignore taskbars, browser chrome, sidebars, paragraphs, LaTeX tables, and photographs—selecting only the real plot(s), even on dark desktops or dark-theme plots inside white webpages.
- **Automatic Multi-Subplot Detection (1 to 8+ Subplots per Page):**
  - Automatically detects single full-page plots as well as multi-panel scientific pages (e.g., `2×4`, `4×2`, `2×2`, `3×3`, closed boxes, open L-axes, and zero-spacing `wspace=0` / `hspace=0` shared-spine grids).
  - Each subplot maintains its **own independent local background, axis calibration (`X1, X2, Y1, Y2`, `Log10`), legend/text exclusion masks, gridline suppression, and extracted series**.
  - Click any subplot badge (`P1..P8`) to switch, double-click (or press `FOCUS`) to zoom directly onto that panel, run **AUTO ALL** to extract curves across all subplots at once, or copy shared axis ranges across all panels.
- **High-Visibility Dot Rendering:** Choose between **White (Black Border)** and **Transparent (Black Border)** sharp square dots so extracted points stand out unmistakably on any curve color.
- **3-Layer Legend & Text Rejection:**
  1. Detects framed legend boxes (both black and light-gray Matplotlib `fancybox` borders) inside every subplot.
  2. Detects frameless legends (`frameon=False`) and internal text annotations via glyph-line clustering + isolated swatch capture.
  3. Direct 1-click curve tracing is topologically anchored to the clicked curve and coasts cleanly behind occluded legend boxes without placing dots inside them.
- **11 Precision Drafting Tools:**
  - `TRACE [T]`, `AXES [A]`, `DOTS [S]` (scatter markers), `BOX [C]` (drag-ROI local curve trace), `POINT [P]` (manual edit), `MASK [E]` (exclusion boxes), `ERASE [X]` (square point brush), `PLOTS [B]` (select/draw/delete custom subplots), `RULER [M]` (calibrated `ΔX`, `ΔY`, slope & distance caliper), `ZOOM [Z]` (drag zoom box), `PAN [H]`.
- **Workspace Controls & Bilingual UI:**
  - Full `UNDO` / `REDO` history, **`CLEAR`** (resets curves/edits while keeping the image), and **`CLEAR ALL`** (full workspace reset).
  - Live **English (default) / Turkish** UI toggle (`EN` / `TR`) and an **Info** dialog.
- **Fast Lab Exports:** Copy TSV (`Ctrl+Shift+C`), Active-Subplot CSV / Aligned Common-X CSV / JSON / Python-NumPy, **All-Subplots Batch CSV & JSON**, and `.dotstealer.json` v2 project save/load.

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Ctrl+O` / `Ctrl+V` | Open image/project / Paste screenshot from clipboard |
| `T` | Direct 1-Click Curve Trace (`Shift+Click` appends; auto-switches subplot) |
| `A` | Calibrate Axes (`Alt+Drag` disables magnetic spine snap) |
| `S` | Scatter Marker Detector |
| `C` | Box ROI Curve Trace (drag box around specific segment) |
| `P` | Manual Point Edit (click add, drag move, right-click delete) |
| `E` | Manual Exclusion Mask (right-click any box to remove) |
| `X` | Square Point Eraser |
| `B` | Subplot Region Tool (click select, drag add, right-click remove) |
| `M` | Precision Caliper (`ΔX`, `ΔY`, slope & distance) |
| `Z` | Drag-to-Zoom Box (double-click resets to Fit) |
| `H` / `Space+Drag` | Pan viewport |
| `0` / `1` | Fit page / 100% actual pixels |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+Shift+C` | Copy TSV to clipboard |

## Download & Run

- **Windows (x64):** Download `dotstealer.exe` from [GitHub Releases](https://github.com/saidcatalbas/dotstealer/releases) and double-click — no installation or Python required.
- **macOS (Apple Silicon M1–M4 & Intel):** Download `dotstealer-macos-arm64.dmg` (Apple Silicon) or `dotstealer-macos-intel.dmg` (Intel) from [GitHub Releases](https://github.com/saidcatalbas/dotstealer/releases), drag `dotstealer.app` to `Applications`, and on first launch run once in Terminal (standard for unsigned open-source macOS apps):
  ```bash
  xattr -cr /Applications/dotstealer.app
  ```

## Build Standalone Executable from Source

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install PySide6-Essentials numpy scipy pillow onnxruntime pyinstaller pytest
.\scripts\build_exe.ps1
```

## Contact & Usage

- **Contact:** `saidcatalbas@gmail.com`
- **Usage:** Developed for personal, academic, and scientific use. No copyright claimed — free to use, modify, and share without restriction.
