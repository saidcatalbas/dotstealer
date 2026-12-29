# dotstealer

Standalone, zero-dependency Windows precision plot digitizer designed as a faster, smarter alternative to WebPlotDigitizer.

## Why dotstealer

Traditional plot digitizers spray points blindly across every matching pixel — hitting legends, axis labels, titles, and borders unless you manually paint exclusion masks every time. **dotstealer** automates plot structure understanding before you even click:

- **Zero-dependency standalone `.exe`:** Double-click `dotstealer.exe` on Windows — no Python, browser, or external runtime required.
- **Automatic Plot-Box Detection:** Automatically locates closed-box or open L-frame axis spines, suppresses interior gridlines, and magnetically snaps `X1, X2, Y1, Y2` calibration pins.
- **3-Layer Legend & Text Rejection:**
  1. Detects framed legend boxes (both crisp black and light-gray Matplotlib `fancybox` borders).
  2. Detects frameless legends (`frameon=False`) and internal text annotations via glyph-line clustering + isolated swatch capture.
  3. Direct 1-click curve tracing is topologically anchored to the clicked curve and coasts cleanly behind occluded legend boxes without placing dots inside them.
- **1-Click Direct Curve Tracing & Auto-Detect All:**
  - Click once directly on any solid, dashed, dotted, crossing, or monochrome black curve to extract its sub-pixel centerline via CIELAB anti-aliasing line projection and momentum-guided gap bridging.
  - Or run **Auto-Detect Curves** to discover every distinct data curve in the plot automatically.
- **Scatter Marker Mode & Parametric Loop Mode:** Supports discrete marker centroid extraction and multi-valued curves / hysteresis loops.
- **Full 2D Affine + Log10 Calibration:** Handles linear axes, `Log10` axes independently on X and Y, and rotated/skewed scanned figures.
- **Fast Lab Workflow:** Paste screenshots directly (`Ctrl+V`), inspect pixels in a live 10× reticle loupe, verify extracted curves in the live preview chart, and export via one-click **Copy TSV** (Excel/Origin), **CSV**, **Aligned Common-X CSV**, **JSON**, or **Python/NumPy** snippet.

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Ctrl+O` | Open plot image or `.dotstealer.json` project |
| `Ctrl+V` | Paste screenshot directly from clipboard |
| `T` | Direct 1-Click Curve Trace (`Shift+Click` appends to active series) |
| `A` | Calibrate Axes (`Alt+Drag` disables magnetic spine snap) |
| `S` | Scatter Marker Detector |
| `P` | Manual Point Edit (click to add, drag to move, right-click to delete) |
| `E` | Draw Manual Exclusion Box (right-click any box to remove) |
| `X` | Square Point Eraser |
| `H` / `Space+Drag` | Pan viewport |
| `0` / `1` | Fit to view / 100% actual pixels |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+Shift+C` | Copy TSV to clipboard |

## Build Standalone `dotstealer.exe` from Source

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install PySide6-Essentials numpy scipy pillow pyinstaller pytest
.\scripts\build_exe.ps1
```

The standalone executable is written to `dist\dotstealer.exe`.

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
