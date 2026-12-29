# dotstealer

Standalone, zero-dependency Windows precision plot digitizer designed as a faster, smarter alternative to WebPlotDigitizer.

## Highlights (v0.3.0)

- **Zero-dependency standalone `.exe`:** Double-click `dotstealer.exe` on Windows — no Python, browser, or external runtime required.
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

## Build Standalone `dotstealer.exe` from Source

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install PySide6-Essentials numpy scipy pillow pyinstaller pytest
.\scripts\build_exe.ps1
```

## Contact & Usage

- **Contact:** `saidcatalbas@gmail.com`
- **Usage:** Developed for personal, academic, and scientific use. No copyright claimed — free to use, modify, and share without restriction.
