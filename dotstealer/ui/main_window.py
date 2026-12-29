"""Main desktop workspace for dotstealer."""

from __future__ import annotations

import copy
from pathlib import Path
import uuid
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..core.calibration import CalibrationTransform, snap_calibration_to_bounds
from ..core.color import rgb_to_lab
from ..core.curve_tracer import (
    auto_detect_curves,
    detect_markers_from_seed,
    resample_raw_points,
    trace_curve_from_seed,
)
from ..core.exporter import (
    export_csv,
    export_json,
    format_python_snippet,
    format_tsv,
    generate_demo_plot_image,
    load_project,
    save_project,
    series_calibrated_xy,
)
from ..core.models import (
    AxisCalibration,
    CurveSeries,
    DataPoint,
    ExclusionBox,
    PlotAnalysis,
    TraceParams,
)
from ..core.plot_detector import analyze_plot_image
from .canvas import PlotCanvasWidget, ToolMode
from .theme import Palette, make_tool_icon, mono_font
from .widgets import MiniPlotPreview, PrecisionLoupePanel, SectionHeader


def _parse_float(text: str, fallback: float) -> float:
    try:
        v = float(text.strip().replace(",", "."))
        if np.isfinite(v):
            return v
    except ValueError:
        pass
    return fallback


def _qimage_to_rgb_array(qimg: QImage) -> np.ndarray:
    conv = qimg.convertToFormat(QImage.Format.Format_RGB888)
    w, h = conv.width(), conv.height()
    bpl = conv.bytesPerLine()
    ptr = conv.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
    rgb = arr[:, : w * 3].reshape((h, w, 3)).copy()
    return rgb


class MainWindow(QMainWindow):
    """Swiss-precision scientific plot digitization studio."""

    def __init__(self, initial_file: str | None = None) -> None:
        super().__init__()
        self.setWindowTitle("dotstealer — Precision Plot Digitizer")
        self.resize(1380, 860)
        self.setMinimumSize(1020, 660)

        # Core document state
        self._image_path: str | None = None
        self._rgb: np.ndarray | None = None
        self._lab: np.ndarray | None = None
        self._analysis: PlotAnalysis | None = None
        self._calibration = AxisCalibration()
        self._transform = CalibrationTransform(self._calibration)
        self._series: list[CurveSeries] = []
        self._active_series_id: str | None = None
        self._params = TraceParams()
        self._series_counter: int = 0

        # Undo / redo snapshots
        self._undo_stack: list[dict] = []
        self._redo_stack: list[dict] = []
        self._syncing_ui: bool = False

        self._build_ui()
        self._bind_shortcuts()
        self._refresh_all()

        if initial_file:
            self.load_path(initial_file)

    # =========================================================================
    # UI Construction
    # =========================================================================

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Instantiate canvas first so top bar & shortcuts can bind cleanly
        self.canvas = PlotCanvasWidget()

        # 1. Top Command Strip
        root.addWidget(self._build_top_bar())

        # 2. Middle Workspace (Tool Rail | Canvas | Inspector)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        body.addWidget(self._build_tool_rail())

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(1)

        # Central viewport + bottom telemetry strip
        center_wrap = QWidget()
        center_lay = QVBoxLayout(center_wrap)
        center_lay.setContentsMargins(0, 0, 0, 0)
        center_lay.setSpacing(0)

        self._connect_canvas_signals()
        center_lay.addWidget(self.canvas, 1)
        center_lay.addWidget(self._build_telemetry_bar())

        self.splitter.addWidget(center_wrap)
        self.splitter.addWidget(self._build_inspector())
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setSizes([980, 356])

        body.addWidget(self.splitter, 1)
        root.addLayout(body, 1)

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(42)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(10, 0, 10, 0)
        lay.setSpacing(6)

        # Brand mark
        wordmark = QLabel("DOTSTEALER")
        wordmark.setObjectName("Wordmark")
        ver = QLabel(f"v{__version__}")
        ver.setObjectName("VersionTag")
        lay.addWidget(wordmark)
        lay.addWidget(ver)
        lay.addWidget(self._vdiv())

        # File & Input
        btn_open = QPushButton("OPEN")
        btn_open.setProperty("mono", True)
        btn_open.setToolTip("Open plot image or project (Ctrl+O)")
        btn_open.clicked.connect(self.action_open_file)
        lay.addWidget(btn_open)

        btn_paste = QPushButton("PASTE")
        btn_paste.setProperty("mono", True)
        btn_paste.setToolTip("Paste screenshot from clipboard (Ctrl+V)")
        btn_paste.clicked.connect(self.action_paste_image)
        lay.addWidget(btn_paste)

        btn_demo = QPushButton("DEMO")
        btn_demo.setProperty("mono", True)
        btn_demo.setToolTip("Load benchmark scientific plot with interior legend")
        btn_demo.clicked.connect(self.action_load_demo)
        lay.addWidget(btn_demo)

        lay.addWidget(self._vdiv())

        # Core Intelligent Actions
        self.btn_auto_all = QPushButton("AUTO-DETECT CURVES")
        self.btn_auto_all.setProperty("primary", True)
        self.btn_auto_all.setToolTip("Automatically detect all curves inside plot box while rejecting legends & gridlines")
        self.btn_auto_all.clicked.connect(self.action_auto_detect_all)
        lay.addWidget(self.btn_auto_all)

        self.btn_snap_axes = QPushButton("SNAP AXES")
        self.btn_snap_axes.setProperty("mono", True)
        self.btn_snap_axes.setToolTip("Snap X1, X2, Y1, Y2 calibration pins to detected plot spines")
        self.btn_snap_axes.clicked.connect(self.action_snap_axes)
        lay.addWidget(self.btn_snap_axes)

        lay.addStretch(1)

        # History & View
        self.btn_undo = QPushButton("UNDO")
        self.btn_undo.setProperty("mono", True)
        self.btn_undo.setToolTip("Undo (Ctrl+Z)")
        self.btn_undo.clicked.connect(self.action_undo)
        lay.addWidget(self.btn_undo)

        self.btn_redo = QPushButton("REDO")
        self.btn_redo.setProperty("mono", True)
        self.btn_redo.setToolTip("Redo (Ctrl+Y)")
        self.btn_redo.clicked.connect(self.action_redo)
        lay.addWidget(self.btn_redo)

        lay.addWidget(self._vdiv())

        btn_fit = QPushButton("FIT")
        btn_fit.setProperty("mono", True)
        btn_fit.setToolTip("Fit plot to viewport (0)")
        btn_fit.clicked.connect(self.canvas.fit_to_view)
        lay.addWidget(btn_fit)

        btn_100 = QPushButton("100%")
        btn_100.setProperty("mono", True)
        btn_100.setToolTip("Actual pixel scale (1)")
        btn_100.clicked.connect(self.canvas.zoom_100)
        lay.addWidget(btn_100)

        lay.addWidget(self._vdiv())

        # Quick Export
        self.btn_copy_tsv = QPushButton("COPY TSV")
        self.btn_copy_tsv.setProperty("mono", True)
        self.btn_copy_tsv.setToolTip("Copy calibrated data as TSV for Excel / Origin (Ctrl+Shift+C)")
        self.btn_copy_tsv.clicked.connect(self.action_copy_tsv)
        lay.addWidget(self.btn_copy_tsv)

        self.btn_export = QPushButton("EXPORT ▾")
        self.btn_export.setProperty("mono", True)
        export_menu = QMenu(self)
        export_menu.addAction("Export CSV...", self.action_export_csv)
        export_menu.addAction("Export Aligned Multi-Series CSV...", self.action_export_aligned_csv)
        export_menu.addAction("Export JSON...", self.action_export_json)
        export_menu.addAction("Copy Python / NumPy Snippet", self.action_copy_python)
        export_menu.addSeparator()
        export_menu.addAction("Save Project (.dotstealer.json)...", self.action_save_project)
        export_menu.addAction("Open Project...", self.action_open_project)
        self.btn_export.setMenu(export_menu)
        lay.addWidget(self.btn_export)

        return bar

    def _build_tool_rail(self) -> QFrame:
        rail = QFrame()
        rail.setObjectName("ToolRail")
        rail.setFixedWidth(54)
        lay = QVBoxLayout(rail)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self._tool_buttons: dict[ToolMode, QToolButton] = {}
        tools: list[tuple[ToolMode, str, str, str]] = [
            ("trace", "TRACE", "T", "1-Click Direct Curve Trace [T] — click any curve to extract it without hitting legends"),
            ("calibrate", "AXES", "A", "Calibrate Axes [A] — place or drag X1, X2, Y1, Y2 pins (Alt disables magnetic snap)"),
            ("scatter", "DOTS", "S", "Scatter Marker Detector [S] — click one data marker to detect all matching points"),
            ("manual", "POINT", "P", "Manual Point Edit [P] — click to add, drag to move, right-click to remove"),
            ("exclude", "MASK", "E", "Exclusion Box [E] — drag to mask extra legends/insets; right-click box to delete"),
            ("erase", "ERASE", "X", "Square Point Eraser [X] — drag to clear stray points from active series"),
            ("pan", "PAN", "H", "Pan Viewport [H] — or hold Space / Middle-click anytime"),
        ]

        for mode, label, key, tip in tools:
            btn = QToolButton()
            btn.setProperty("rail", True)
            btn.setCheckable(True)
            btn.setFixedWidth(53)
            btn.setFixedHeight(52)
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setIcon(make_tool_icon(mode))
            btn.setIconSize(QSize(20, 20))
            btn.setText(label)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked, m=mode: self.set_tool(m))
            lay.addWidget(btn)
            self._tool_buttons[mode] = btn

        lay.addStretch(1)
        self._tool_buttons["trace"].setChecked(True)
        return rail

    def _build_telemetry_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TelemetryBar")
        bar.setFixedHeight(26)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(6, 0, 6, 0)
        lay.setSpacing(0)

        self.lbl_status = QLabel("READY · DROP PLOT IMAGE OR PRESS CTRL+V")
        self.lbl_status.setProperty("telemetry", True)
        lay.addWidget(self.lbl_status, 1)

        lay.addWidget(self._vdiv())
        self.lbl_frame_stat = QLabel("FRAME: —")
        self.lbl_frame_stat.setProperty("telemetry", True)
        lay.addWidget(self.lbl_frame_stat)

        lay.addWidget(self._vdiv())
        self.lbl_excl_stat = QLabel("MASKED: 0")
        self.lbl_excl_stat.setProperty("telemetry", True)
        lay.addWidget(self.lbl_excl_stat)

        lay.addWidget(self._vdiv())
        self.lbl_zoom_stat = QLabel("ZOOM: 100%")
        self.lbl_zoom_stat.setProperty("telemetry", True)
        lay.addWidget(self.lbl_zoom_stat)

        return bar

    def _build_inspector(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Inspector")
        frame.setMinimumWidth(330)
        frame.setMaximumWidth(460)
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # Fixed top precision loupe + reticle telemetry
        self.loupe_panel = PrecisionLoupePanel()
        lay.addWidget(self.loupe_panel)

        # Crisp flat tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_extract_tab(), "EXTRACT")
        self.tabs.addTab(self._build_calibrate_tab(), "CALIBRATE")
        self.tabs.addTab(self._build_data_tab(), "DATA")
        lay.addWidget(self.tabs, 1)

        return frame

    def _build_extract_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(12, 8, 12, 12)
        lay.setSpacing(8)

        # Section 1: Quick Extraction
        lay.addWidget(SectionHeader("DIRECT EXTRACTION"))

        btn_auto = QPushButton("AUTO-DETECT ALL CURVES")
        btn_auto.setProperty("primary", True)
        btn_auto.clicked.connect(self.action_auto_detect_all)
        lay.addWidget(btn_auto)

        row_hint = QLabel("Click directly on any curve in TRACE [T] mode to trace only that curve. Hold Shift to append.")
        row_hint.setWordWrap(True)
        row_hint.setStyleSheet(f"color: {Palette.SLATE}; font-size: 11px;")
        lay.addWidget(row_hint)

        # Section 2: Active Series Quick Switch
        self.hdr_series = SectionHeader("SERIES", "0 SERIES")
        lay.addWidget(self.hdr_series)

        ser_row = QHBoxLayout()
        ser_row.setSpacing(6)
        self.combo_active_series = QComboBox()
        self.combo_active_series.currentIndexChanged.connect(self._on_active_series_combo)
        ser_row.addWidget(self.combo_active_series, 1)

        btn_new_ser = QPushButton("+ NEW")
        btn_new_ser.setProperty("mono", True)
        btn_new_ser.clicked.connect(self.action_new_series)
        ser_row.addWidget(btn_new_ser)
        lay.addLayout(ser_row)

        # Section 3: Curve Tracer Controls
        lay.addWidget(SectionHeader("TRACE ENGINE"))

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        grid.addWidget(self._mono_label("GEOMETRY"), 0, 0)
        self.combo_trace_mode = QComboBox()
        self.combo_trace_mode.addItem("Single-Valued  y(x)", "single_valued")
        self.combo_trace_mode.addItem("Parametric / Loop", "parametric")
        self.combo_trace_mode.currentIndexChanged.connect(self._on_trace_param_changed)
        grid.addWidget(self.combo_trace_mode, 0, 1)

        grid.addWidget(self._mono_label("SAMPLING"), 1, 0)
        self.combo_sampling = QComboBox()
        self.combo_sampling.addItem("Adaptive Curvature", "adaptive")
        self.combo_sampling.addItem("Uniform X Spacing", "uniform_x")
        self.combo_sampling.addItem("Raw Pixel Trace", "raw")
        self.combo_sampling.currentIndexChanged.connect(self._on_sampling_changed)
        grid.addWidget(self.combo_sampling, 1, 1)

        grid.addWidget(self._mono_label("POINTS"), 2, 0)
        pts_row = QHBoxLayout()
        pts_row.setSpacing(6)
        self.slider_pts = QSlider(Qt.Orientation.Horizontal)
        self.slider_pts.setRange(10, 400)
        self.slider_pts.setValue(self._params.target_points)
        self.spin_pts = QSpinBox()
        self.spin_pts.setRange(10, 2000)
        self.spin_pts.setValue(self._params.target_points)
        self.spin_pts.setFixedWidth(64)
        self.slider_pts.valueChanged.connect(self.spin_pts.setValue)
        self.spin_pts.valueChanged.connect(self._on_target_points_changed)
        pts_row.addWidget(self.slider_pts, 1)
        pts_row.addWidget(self.spin_pts)
        grid.addLayout(pts_row, 2, 1)

        grid.addWidget(self._mono_label("COLOR ΔE"), 3, 0)
        tol_row = QHBoxLayout()
        tol_row.setSpacing(6)
        self.slider_tol = QSlider(Qt.Orientation.Horizontal)
        self.slider_tol.setRange(8, 65)
        self.slider_tol.setValue(int(self._params.color_tolerance))
        self.lbl_tol_val = QLabel(f"{int(self._params.color_tolerance)}")
        self.lbl_tol_val.setFont(mono_font(9))
        self.lbl_tol_val.setFixedWidth(28)
        self.slider_tol.valueChanged.connect(self._on_tolerance_changed)
        tol_row.addWidget(self.slider_tol, 1)
        tol_row.addWidget(self.lbl_tol_val)
        grid.addLayout(tol_row, 3, 1)

        grid.addWidget(self._mono_label("GAP BRIDGE"), 4, 0)
        gap_row = QHBoxLayout()
        gap_row.setSpacing(6)
        self.slider_gap = QSlider(Qt.Orientation.Horizontal)
        self.slider_gap.setRange(4, 140)
        self.slider_gap.setValue(self._params.max_gap_px)
        self.lbl_gap_val = QLabel(f"{self._params.max_gap_px}px")
        self.lbl_gap_val.setFont(mono_font(9))
        self.lbl_gap_val.setFixedWidth(36)
        self.slider_gap.valueChanged.connect(self._on_gap_changed)
        gap_row.addWidget(self.slider_gap, 1)
        gap_row.addWidget(self.lbl_gap_val)
        grid.addLayout(gap_row, 4, 1)

        lay.addLayout(grid)

        self.chk_smooth = QCheckBox("Sub-pixel Savitzky-Golay centerline smoothing")
        self.chk_smooth.setChecked(self._params.smooth_centerline)
        self.chk_smooth.toggled.connect(self._on_trace_param_changed)
        lay.addWidget(self.chk_smooth)

        btn_retrace = QPushButton("RE-TRACE ACTIVE SERIES")
        btn_retrace.setProperty("mono", True)
        btn_retrace.clicked.connect(self.action_retrace_active)
        lay.addWidget(btn_retrace)

        # Section 4: Legend Rejection & Plot Structure
        self.hdr_struct = SectionHeader("LEGEND & STRUCTURE", "0 MASKED")
        lay.addWidget(self.hdr_struct)

        self.chk_auto_excl = QCheckBox("Auto-reject legends && internal text blocks")
        self.chk_auto_excl.setChecked(True)
        self.chk_auto_excl.toggled.connect(self._on_overlay_toggle)
        lay.addWidget(self.chk_auto_excl)

        self.chk_suppress_grid = QCheckBox("Suppress interior gridlines")
        self.chk_suppress_grid.setChecked(True)
        self.chk_suppress_grid.toggled.connect(self._on_trace_param_changed)
        lay.addWidget(self.chk_suppress_grid)

        self.chk_show_box = QCheckBox("Show detected plot frame && mask overlays")
        self.chk_show_box.setChecked(True)
        self.chk_show_box.toggled.connect(self._on_overlay_toggle)
        lay.addWidget(self.chk_show_box)

        mask_btns = QHBoxLayout()
        mask_btns.setSpacing(6)
        btn_rescan = QPushButton("RE-SCAN PLOT")
        btn_rescan.setProperty("mono", True)
        btn_rescan.clicked.connect(self.action_rescan_structure)
        btn_clear_masks = QPushButton("CLEAR MASKS")
        btn_clear_masks.setProperty("mono", True)
        btn_clear_masks.clicked.connect(self.action_clear_exclusions)
        mask_btns.addWidget(btn_rescan, 1)
        mask_btns.addWidget(btn_clear_masks, 1)
        lay.addLayout(mask_btns)

        lay.addStretch(1)
        scroll.setWidget(host)
        return scroll

    def _build_calibrate_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(12, 8, 12, 12)
        lay.setSpacing(8)

        self.hdr_cal = SectionHeader("AXIS CALIBRATION", "UNSET")
        lay.addWidget(self.hdr_cal)

        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        # Header row
        grid.addWidget(self._mono_label("PIN"), 0, 0)
        grid.addWidget(self._mono_label("DATA VALUE"), 0, 1)
        grid.addWidget(self._mono_label("PIXEL POS"), 0, 2)

        self.ed_x1 = QLineEdit("0")
        self.ed_x2 = QLineEdit("100")
        self.ed_y1 = QLineEdit("0")
        self.ed_y2 = QLineEdit("1")

        self.lbl_x1_px = QLabel("—")
        self.lbl_x2_px = QLabel("—")
        self.lbl_y1_px = QLabel("—")
        self.lbl_y2_px = QLabel("—")

        pin_rows = [
            ("X1", Palette.VERMILION, self.ed_x1, self.lbl_x1_px),
            ("X2", Palette.VERMILION, self.ed_x2, self.lbl_x2_px),
            ("Y1", Palette.VERDIGRIS, self.ed_y1, self.lbl_y1_px),
            ("Y2", Palette.VERDIGRIS, self.ed_y2, self.lbl_y2_px),
        ]
        for r_idx, (name, col, ed, lbl) in enumerate(pin_rows, start=1):
            tag = QLabel(name)
            tag.setFont(mono_font(9, bold=True))
            tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tag.setFixedSize(28, 24)
            tag.setStyleSheet(f"background-color: {col}; color: {Palette.ALABASTER};")
            grid.addWidget(tag, r_idx, 0)

            ed.editingFinished.connect(self._on_cal_inputs_edited)
            grid.addWidget(ed, r_idx, 1)

            lbl.setFont(mono_font(8))
            lbl.setStyleSheet(f"color: {Palette.SLATE};")
            lbl.setMinimumWidth(86)
            grid.addWidget(lbl, r_idx, 2)

        lay.addLayout(grid)

        # Log toggles
        log_row = QHBoxLayout()
        log_row.setSpacing(16)
        self.chk_x_log = QCheckBox("X AXIS LOG10")
        self.chk_y_log = QCheckBox("Y AXIS LOG10")
        self.chk_x_log.toggled.connect(self._on_cal_inputs_edited)
        self.chk_y_log.toggled.connect(self._on_cal_inputs_edited)
        log_row.addWidget(self.chk_x_log)
        log_row.addWidget(self.chk_y_log)
        log_row.addStretch(1)
        lay.addLayout(log_row)

        lay.addWidget(SectionHeader("PIN PLACEMENT"))

        btn_snap = QPushButton("SNAP PINS TO DETECTED FRAME")
        btn_snap.setProperty("primary", True)
        btn_snap.clicked.connect(self.action_snap_axes)
        lay.addWidget(btn_snap)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        btn_cal_tool = QPushButton("PLACE / DRAG [A]")
        btn_cal_tool.setProperty("mono", True)
        btn_cal_tool.clicked.connect(lambda: self.set_tool("calibrate"))
        btn_clear_cal = QPushButton("CLEAR PINS")
        btn_clear_cal.setProperty("mono", True)
        btn_clear_cal.clicked.connect(self.action_clear_calibration)
        btn_row.addWidget(btn_cal_tool, 1)
        btn_row.addWidget(btn_clear_cal, 1)
        lay.addLayout(btn_row)

        note = QLabel(
            "Supports rotated/skewed plots automatically via full 2D affine projection. "
            "Drag X1, X2, Y1, Y2 directly on the canvas — hold ALT to disable magnetic spine snap."
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {Palette.SLATE}; font-size: 11px; padding-top: 4px;")
        lay.addWidget(note)

        lay.addStretch(1)
        scroll.setWidget(host)
        return scroll

    def _build_data_tab(self) -> QWidget:
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(12, 8, 12, 10)
        lay.setSpacing(7)

        # Series list
        lay.addWidget(SectionHeader("EXTRACTED SERIES"))
        self.list_series = QListWidget()
        self.list_series.setMaximumHeight(124)
        self.list_series.currentRowChanged.connect(self._on_series_list_selected)
        self.list_series.itemChanged.connect(self._on_series_item_changed)
        self.list_series.itemDoubleClicked.connect(self.action_rename_series)
        lay.addWidget(self.list_series)

        ser_actions = QHBoxLayout()
        ser_actions.setSpacing(5)
        btn_ren = QPushButton("RENAME")
        btn_ren.setProperty("mono", True)
        btn_ren.clicked.connect(self.action_rename_series)
        btn_clr = QPushButton("CLEAR PTS")
        btn_clr.setProperty("mono", True)
        btn_clr.clicked.connect(self.action_clear_series_points)
        btn_del = QPushButton("DELETE")
        btn_del.setProperty("mono", True)
        btn_del.setProperty("danger", True)
        btn_del.clicked.connect(self.action_delete_series)
        ser_actions.addWidget(btn_ren, 1)
        ser_actions.addWidget(btn_clr, 1)
        ser_actions.addWidget(btn_del, 1)
        lay.addLayout(ser_actions)

        # Live verification chart
        lay.addWidget(SectionHeader("VERIFICATION PREVIEW"))
        self.mini_plot = MiniPlotPreview()
        lay.addWidget(self.mini_plot)

        # Coordinate Table
        self.hdr_table = SectionHeader("COORDINATES", "0 PTS")
        lay.addWidget(self.hdr_table)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["#", "X", "Y"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.table, 1)

        # Bottom export buttons
        exp_row = QHBoxLayout()
        exp_row.setSpacing(5)
        b_tsv = QPushButton("COPY TSV")
        b_tsv.setProperty("primary", True)
        b_tsv.clicked.connect(self.action_copy_tsv)
        b_csv = QPushButton("CSV")
        b_csv.setProperty("mono", True)
        b_csv.clicked.connect(self.action_export_csv)
        b_py = QPushButton("PYTHON")
        b_py.setProperty("mono", True)
        b_py.clicked.connect(self.action_copy_python)
        exp_row.addWidget(b_tsv, 2)
        exp_row.addWidget(b_csv, 1)
        exp_row.addWidget(b_py, 1)
        lay.addLayout(exp_row)

        return host

    def _vdiv(self) -> QFrame:
        d = QFrame()
        d.setObjectName("VDivider")
        d.setFrameShape(QFrame.Shape.VLine)
        return d

    def _mono_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setFont(mono_font(8, bold=True))
        lbl.setStyleSheet(f"color: {Palette.SLATE};")
        return lbl

    # =========================================================================
    # Connections & Shortcuts
    # =========================================================================

    def _connect_canvas_signals(self) -> None:
        self.canvas.cursorMoved.connect(self._on_cursor_moved)
        self.canvas.curveSeedClicked.connect(self._on_curve_seed_clicked)
        self.canvas.scatterSeedClicked.connect(self._on_scatter_seed_clicked)
        self.canvas.manualPointAdded.connect(self._on_manual_point_added)
        self.canvas.manualPointMoved.connect(self._on_manual_point_moved)
        self.canvas.pointDeleted.connect(self._on_point_deleted)
        self.canvas.pointsErased.connect(self._on_points_erased)
        self.canvas.calibrationPinChanged.connect(self._on_calibration_pin_changed)
        self.canvas.exclusionAdded.connect(self._on_exclusion_added)
        self.canvas.exclusionRemoved.connect(self._on_exclusion_removed)
        self.canvas.fileDropped.connect(self.load_path)
        self.canvas.zoomChanged.connect(lambda z: self.lbl_zoom_stat.setText(f"ZOOM: {int(round(z * 100))}%"))
        self.canvas.requestOpenFile.connect(self.action_open_file)
        self.canvas.requestLoadDemo.connect(self.action_load_demo)

    def _bind_shortcuts(self) -> None:
        def _sc(seq: str, fn) -> None:
            s = QShortcut(QKeySequence(seq), self)
            s.activated.connect(fn)

        _sc("Ctrl+O", self.action_open_file)
        _sc("Ctrl+V", self.action_paste_image)
        _sc("Ctrl+Z", self.action_undo)
        _sc("Ctrl+Y", self.action_redo)
        _sc("Ctrl+Shift+Z", self.action_redo)
        _sc("Ctrl+Shift+C", self.action_copy_tsv)
        _sc("Ctrl+S", self.action_save_project)
        _sc("0", self.canvas.fit_to_view)
        _sc("1", self.canvas.zoom_100)
        _sc("+", lambda: self.canvas.zoom_by(1.25))
        _sc("-", lambda: self.canvas.zoom_by(0.8))

        # Single-letter tool shortcuts (ignored cleanly when typing inside a QLineEdit)
        for key, tool in [
            ("T", "trace"),
            ("A", "calibrate"),
            ("S", "scatter"),
            ("P", "manual"),
            ("E", "exclude"),
            ("X", "erase"),
            ("H", "pan"),
        ]:
            _sc(key, lambda m=tool: self._tool_shortcut(m))

        _sc("Delete", self._on_delete_key)

    def _tool_shortcut(self, mode: ToolMode) -> None:
        if isinstance(QApplication.focusWidget(), (QLineEdit, QSpinBox)):
            return
        self.set_tool(mode)

    def set_tool(self, mode: ToolMode) -> None:
        for m, btn in self._tool_buttons.items():
            btn.setChecked(m == mode)
        self.canvas.set_tool(mode)
        self.loupe_panel.set_mode_hint(f"MODE: {mode}")
        if mode == "calibrate":
            self.tabs.setCurrentIndex(1)

    # =========================================================================
    # State Snapshots (Undo / Redo)
    # =========================================================================

    def _push_undo(self) -> None:
        snap = {
            "calibration": copy.deepcopy(self._calibration),
            "exclusions": copy.deepcopy(self._analysis.exclusions) if self._analysis else [],
            "series": copy.deepcopy(self._series),
            "active_id": self._active_series_id,
        }
        self._undo_stack.append(snap)
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._update_history_buttons()

    def _restore_snapshot(self, snap: dict) -> None:
        self._calibration = copy.deepcopy(snap["calibration"])
        self._transform = CalibrationTransform(self._calibration)
        if self._analysis is not None:
            self._analysis.exclusions = copy.deepcopy(snap["exclusions"])
        self._series = copy.deepcopy(snap["series"])
        self._active_series_id = snap["active_id"]
        self._refresh_all()

    def action_undo(self) -> None:
        if not self._undo_stack:
            return
        cur = {
            "calibration": copy.deepcopy(self._calibration),
            "exclusions": copy.deepcopy(self._analysis.exclusions) if self._analysis else [],
            "series": copy.deepcopy(self._series),
            "active_id": self._active_series_id,
        }
        self._redo_stack.append(cur)
        self._restore_snapshot(self._undo_stack.pop())
        self._set_status("UNDO APPLIED")

    def action_redo(self) -> None:
        if not self._redo_stack:
            return
        cur = {
            "calibration": copy.deepcopy(self._calibration),
            "exclusions": copy.deepcopy(self._analysis.exclusions) if self._analysis else [],
            "series": copy.deepcopy(self._series),
            "active_id": self._active_series_id,
        }
        self._undo_stack.append(cur)
        self._restore_snapshot(self._redo_stack.pop())
        self._set_status("REDO APPLIED")

    def _update_history_buttons(self) -> None:
        self.btn_undo.setEnabled(bool(self._undo_stack))
        self.btn_redo.setEnabled(bool(self._redo_stack))

    # =========================================================================
    # Image & Project Loading
    # =========================================================================

    def load_rgb_image(
        self,
        rgb: np.ndarray,
        source_label: str,
        image_path: str | None = None,
        preset_calibration: AxisCalibration | None = None,
    ) -> None:
        self._image_path = image_path
        self._rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self._lab = rgb_to_lab(self._rgb)
        self._series = []
        self._active_series_id = None
        self._series_counter = 0
        self._undo_stack.clear()
        self._redo_stack.clear()

        # Run full automatic structural analysis (plot frame + gridlines + legend rejection)
        self._analysis = analyze_plot_image(self._rgb, lab_img=self._lab)

        if preset_calibration is not None:
            self._calibration = preset_calibration
        elif self._analysis.bounds.is_auto:
            self._calibration = snap_calibration_to_bounds(self._analysis.bounds)
        else:
            self._calibration = AxisCalibration()
        self._transform = CalibrationTransform(self._calibration)

        self.canvas.set_image(self._rgb)
        self.loupe_panel.set_image(self._rgb)
        self.setWindowTitle(f"dotstealer — {source_label}")

        n_excl = sum(1 for b in self._analysis.exclusions if b.enabled)
        frame_txt = "AUTO FRAME DETECTED" if self._analysis.bounds.is_auto else "MANUAL FRAME"
        self._set_status(f"LOADED {source_label} ({rgb.shape[1]}×{rgb.shape[0]}) · {frame_txt} · {n_excl} LEGEND/TEXT MASKED")
        self._refresh_all()

    def load_path(self, path_str: str) -> None:
        p = Path(path_str)
        if not p.exists():
            return
        if p.suffix.lower() == ".json":
            self._load_project_file(p)
            return
        try:
            with Image.open(p) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            self.load_rgb_image(rgb, p.name, image_path=str(p))
        except Exception as exc:
            QMessageBox.critical(self, "Open Failed", f"Could not open image:\n{exc}")

    def action_open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Plot Image or Project",
            "",
            "Images & Projects (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.json);;All Files (*.*)",
        )
        if path:
            self.load_path(path)

    def action_paste_image(self) -> None:
        cb = QApplication.clipboard()
        qimg = cb.image()
        if qimg.isNull():
            self._set_status("CLIPBOARD DOES NOT CONTAIN AN IMAGE")
            return
        rgb = _qimage_to_rgb_array(qimg)
        self.load_rgb_image(rgb, "Clipboard Image", image_path=None)

    def action_load_demo(self) -> None:
        rgb, cal = generate_demo_plot_image()
        self.load_rgb_image(rgb, "Benchmark Validation Plot (Demo)", image_path=None, preset_calibration=cal)

    def action_save_project(self) -> None:
        if self._rgb is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save dotstealer Project", "plot.dotstealer.json", "dotstealer Project (*.json)"
        )
        if not path:
            return
        save_project(
            path,
            self._image_path,
            self._calibration,
            self._analysis.bounds if self._analysis else None,
            self._analysis.exclusions if self._analysis else [],
            self._series,
        )
        self._set_status(f"SAVED PROJECT: {Path(path).name}")

    def action_open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open dotstealer Project", "", "dotstealer Project (*.json)"
        )
        if path:
            self._load_project_file(Path(path))

    def _load_project_file(self, path: Path) -> None:
        try:
            proj = load_project(path)
        except Exception as exc:
            QMessageBox.critical(self, "Project Load Error", str(exc))
            return
        img_path = proj.get("image_path")
        if img_path and Path(img_path).exists():
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            self.load_rgb_image(rgb, Path(img_path).name, image_path=img_path, preset_calibration=proj["calibration"])
        elif self._rgb is None:
            QMessageBox.warning(self, "Image Missing", "Referenced plot image not found. Open the image first.")
            return
        if self._analysis is not None:
            if proj["bounds"] is not None:
                self._analysis.bounds = proj["bounds"]
            self._analysis.exclusions = proj["exclusions"]
        self._calibration = proj["calibration"]
        self._transform = CalibrationTransform(self._calibration)
        self._series = proj["series"]
        self._active_series_id = self._series[0].id if self._series else None
        self._series_counter = len(self._series)
        self._set_status(f"LOADED PROJECT: {path.name}")
        self._refresh_all()

    # =========================================================================
    # Extraction & Editing Actions
    # =========================================================================

    def _get_active_series(self) -> CurveSeries | None:
        for s in self._series:
            if s.id == self._active_series_id:
                return s
        return None

    def _create_series(
        self,
        name: str | None = None,
        color_rgb: tuple[int, int, int] = (209, 56, 21),
        kind: str = "curve",
    ) -> CurveSeries:
        self._series_counter += 1
        s = CurveSeries(
            id=uuid.uuid4().hex[:8],
            name=name or f"Series {self._series_counter}",
            color_rgb=color_rgb,
            kind=kind,  # type: ignore[arg-type]
        )
        self._series.append(s)
        self._active_series_id = s.id
        return s

    def action_new_series(self) -> None:
        self._push_undo()
        s = self._create_series(kind="manual")
        self._set_status(f"CREATED {s.name.upper()}")
        self._refresh_all()

    def _on_curve_seed_clicked(self, ix: float, iy: float, append_shift: bool) -> None:
        if self._rgb is None or self._analysis is None:
            return
        tr = trace_curve_from_seed(self._rgb, ix, iy, self._analysis, params=self._params, lab_img=self._lab)
        if tr is None:
            self._set_status("NO CURVE DETECTED AT CLICK — CLICK DIRECTLY ON A LINE INSIDE THE PLOT FRAME")
            return

        self._push_undo()
        active = self._get_active_series()
        if append_shift and active is not None:
            active.raw_points.extend(tr.raw_points)
            active.points.extend(tr.sampled_points)
            active.seed_px = tr.seed_px
            target = active
        elif active is not None and len(active.points) == 0:
            active.color_rgb = tr.color_rgb
            active.raw_points = tr.raw_points
            active.points = tr.sampled_points
            active.seed_px = tr.seed_px
            active.kind = "curve"
            target = active
        else:
            target = self._create_series(color_rgb=tr.color_rgb, kind="curve")
            target.raw_points = tr.raw_points
            target.points = tr.sampled_points
            target.seed_px = tr.seed_px

        self._set_status(f"TRACED '{target.name}' · {len(target.points)} PTS · COLOR {target.color_hex}")
        self._refresh_all()

    def _on_scatter_seed_clicked(self, ix: float, iy: float) -> None:
        if self._rgb is None or self._analysis is None:
            return
        tr = detect_markers_from_seed(self._rgb, ix, iy, self._analysis, params=self._params, lab_img=self._lab)
        if tr is None:
            self._set_status("NO MATCHING MARKERS FOUND AT CLICK")
            return

        self._push_undo()
        s = self._create_series(color_rgb=tr.color_rgb, kind="scatter")
        s.raw_points = tr.raw_points
        s.points = tr.sampled_points
        s.seed_px = tr.seed_px
        self._set_status(f"DETECTED {len(s.points)} SCATTER MARKERS IN '{s.name}'")
        self._refresh_all()

    def action_auto_detect_all(self) -> None:
        if self._rgb is None or self._analysis is None:
            return
        results = auto_detect_curves(self._rgb, self._analysis, params=self._params, lab_img=self._lab)
        if not results:
            self._set_status("AUTO-DETECT FOUND NO DISTINCT CURVES — CLICK DIRECTLY ON A CURVE IN TRACE MODE")
            return

        self._push_undo()
        self._series.clear()
        self._series_counter = 0
        for tr in results:
            s = self._create_series(color_rgb=tr.color_rgb, kind="curve")
            s.raw_points = tr.raw_points
            s.points = tr.sampled_points
            s.seed_px = tr.seed_px
        self._active_series_id = self._series[0].id
        total_pts = sum(len(s.points) for s in self._series)
        n_excl = sum(1 for b in self._analysis.exclusions if b.enabled)
        self._set_status(
            f"AUTO-DETECTED {len(self._series)} CURVES ({total_pts} PTS) · {n_excl} LEGEND/TEXT REGIONS IGNORED"
        )
        self.tabs.setCurrentIndex(2)  # Show DATA + verification preview immediately!
        self._refresh_all()

    def action_retrace_active(self) -> None:
        s = self._get_active_series()
        if self._rgb is None or self._analysis is None or s is None or s.seed_px is None:
            self._set_status("SELECT A TRACED SERIES FIRST TO RE-TRACE")
            return
        if s.kind == "scatter":
            tr = detect_markers_from_seed(
                self._rgb, s.seed_px[0], s.seed_px[1], self._analysis, params=self._params, lab_img=self._lab
            )
        else:
            tr = trace_curve_from_seed(
                self._rgb, s.seed_px[0], s.seed_px[1], self._analysis, params=self._params, lab_img=self._lab
            )
        if tr is None:
            self._set_status("RE-TRACE RETURNED NO POINTS — TRY INCREASING COLOR ΔE TOLERANCE")
            return
        self._push_undo()
        s.raw_points = tr.raw_points
        s.points = tr.sampled_points
        self._set_status(f"RE-TRACED '{s.name}' · {len(s.points)} PTS")
        self._refresh_all()

    def _on_manual_point_added(self, ix: float, iy: float) -> None:
        self._push_undo()
        s = self._get_active_series()
        if s is None:
            s = self._create_series(kind="manual")
        s.points.append(DataPoint(px_x=ix, px_y=iy, source="manual"))
        self._refresh_all()

    def _on_manual_point_moved(self, sid: str, idx: int, nx: float, ny: float) -> None:
        for s in self._series:
            if s.id == sid and 0 <= idx < len(s.points):
                s.points[idx].px_x = nx
                s.points[idx].px_y = ny
                s.points[idx].source = "manual"
                self._refresh_canvas_and_data_only()
                break

    def _on_point_deleted(self, sid: str, idx: int) -> None:
        for s in self._series:
            if s.id == sid and 0 <= idx < len(s.points):
                self._push_undo()
                s.points.pop(idx)
                self._refresh_all()
                break

    def _on_points_erased(self, cx: float, cy: float, half_img: float) -> None:
        s = self._get_active_series()
        if s is None or not s.points:
            return
        kept = [
            pt
            for pt in s.points
            if not (abs(pt.px_x - cx) <= half_img and abs(pt.px_y - cy) <= half_img)
        ]
        if len(kept) != len(s.points):
            s.points = kept
            self._refresh_canvas_and_data_only()

    def _on_calibration_pin_changed(self, pin: str, ix: float, iy: float) -> None:
        if pin == "x1":
            self._calibration.x1_px = (ix, iy)
        elif pin == "x2":
            self._calibration.x2_px = (ix, iy)
        elif pin == "y1":
            self._calibration.y1_px = (ix, iy)
        elif pin == "y2":
            self._calibration.y2_px = (ix, iy)
        self._transform = CalibrationTransform(self._calibration)
        self._refresh_all()

    def _on_exclusion_added(self, x0: int, y0: int, x1: int, y1: int) -> None:
        if self._analysis is None:
            return
        self._push_undo()
        self._analysis.exclusions.append(
            ExclusionBox(x_min=x0, y_min=y0, x_max=x1, y_max=y1, kind="manual", label="MANUAL", enabled=True)
        )
        self._set_status("ADDED MANUAL EXCLUSION MASK (RIGHT-CLICK BOX TO REMOVE)")
        self._refresh_all()

    def _on_exclusion_removed(self, idx: int) -> None:
        if self._analysis is None or not (0 <= idx < len(self._analysis.exclusions)):
            return
        self._push_undo()
        removed = self._analysis.exclusions.pop(idx)
        self._set_status(f"REMOVED EXCLUSION MASK ({removed.label})")
        self._refresh_all()

    def action_snap_axes(self) -> None:
        if self._analysis is None:
            return
        self._push_undo()
        self._calibration = snap_calibration_to_bounds(self._analysis.bounds, existing=self._calibration)
        self._transform = CalibrationTransform(self._calibration)
        self._set_status("CALIBRATION PINS SNAPPED TO DETECTED PLOT SPINES")
        self._refresh_all()

    def action_clear_calibration(self) -> None:
        self._push_undo()
        self._calibration.x1_px = None
        self._calibration.x2_px = None
        self._calibration.y1_px = None
        self._calibration.y2_px = None
        self._transform = CalibrationTransform(self._calibration)
        self._set_status("CLEARED CALIBRATION PINS")
        self._refresh_all()

    def action_rescan_structure(self) -> None:
        if self._rgb is None:
            return
        self._push_undo()
        manual_boxes = [b for b in self._analysis.exclusions if b.kind == "manual"] if self._analysis else []
        self._analysis = analyze_plot_image(self._rgb, lab_img=self._lab)
        self._analysis.exclusions.extend(manual_boxes)
        self._set_status(f"RE-SCANNED PLOT STRUCTURE · {len(self._analysis.exclusions)} EXCLUSION MASKS")
        self._refresh_all()

    def action_clear_exclusions(self) -> None:
        if self._analysis is None:
            return
        self._push_undo()
        self._analysis.exclusions.clear()
        self._set_status("CLEARED ALL EXCLUSION MASKS")
        self._refresh_all()

    # =========================================================================
    # Parameter & Series UI Handlers
    # =========================================================================

    def _on_cal_inputs_edited(self) -> None:
        if self._syncing_ui:
            return
        self._calibration.x1_val = _parse_float(self.ed_x1.text(), self._calibration.x1_val)
        self._calibration.x2_val = _parse_float(self.ed_x2.text(), self._calibration.x2_val)
        self._calibration.y1_val = _parse_float(self.ed_y1.text(), self._calibration.y1_val)
        self._calibration.y2_val = _parse_float(self.ed_y2.text(), self._calibration.y2_val)
        self._calibration.x_log = self.chk_x_log.isChecked()
        self._calibration.y_log = self.chk_y_log.isChecked()
        self._transform = CalibrationTransform(self._calibration)
        self._refresh_all()

    def _on_trace_param_changed(self) -> None:
        if self._syncing_ui:
            return
        self._params.mode = self.combo_trace_mode.currentData() or "single_valued"
        self._params.smooth_centerline = self.chk_smooth.isChecked()
        self._params.suppress_gridlines = self.chk_suppress_grid.isChecked()

    def _on_sampling_changed(self) -> None:
        if self._syncing_ui:
            return
        self._params.sampling_mode = self.combo_sampling.currentData() or "adaptive"
        self._live_resample_active()

    def _on_target_points_changed(self, val: int) -> None:
        if self._syncing_ui:
            return
        self._params.target_points = val
        if self.slider_pts.value() != val and val <= self.slider_pts.maximum():
            self.slider_pts.blockSignals(True)
            self.slider_pts.setValue(val)
            self.slider_pts.blockSignals(False)
        self._live_resample_active()

    def _live_resample_active(self) -> None:
        s = self._get_active_series()
        if s is None or not s.raw_points or s.kind == "scatter":
            return
        s.points = resample_raw_points(
            s.raw_points,
            sampling_mode=self._params.sampling_mode,
            target_points=self._params.target_points,
        )
        self._refresh_canvas_and_data_only()

    def _on_tolerance_changed(self, val: int) -> None:
        self._params.color_tolerance = float(val)
        self.lbl_tol_val.setText(str(val))

    def _on_gap_changed(self, val: int) -> None:
        self._params.max_gap_px = int(val)
        self.lbl_gap_val.setText(f"{val}px")

    def _on_overlay_toggle(self) -> None:
        self._params.use_auto_exclusions = self.chk_auto_excl.isChecked()
        if self._analysis is not None:
            for b in self._analysis.exclusions:
                if b.kind != "manual":
                    b.enabled = self._params.use_auto_exclusions
        show_ov = self.chk_show_box.isChecked()
        self.canvas.set_overlay_flags(show_ov, show_ov)
        self._refresh_all()

    def _on_active_series_combo(self, idx: int) -> None:
        if self._syncing_ui or not (0 <= idx < len(self._series)):
            return
        self._active_series_id = self._series[idx].id
        self._refresh_all()

    def _on_series_list_selected(self, row: int) -> None:
        if self._syncing_ui or not (0 <= row < len(self._series)):
            return
        self._active_series_id = self._series[row].id
        self._refresh_all()

    def _on_series_item_changed(self, item: QListWidgetItem) -> None:
        if self._syncing_ui:
            return
        row = self.list_series.row(item)
        if 0 <= row < len(self._series):
            self._series[row].visible = item.checkState() == Qt.CheckState.Checked
            self._refresh_canvas_and_data_only()

    def action_rename_series(self) -> None:
        s = self._get_active_series()
        if s is None:
            return
        new_name, ok = QInputDialog.getText(self, "Rename Series", "Series name:", text=s.name)
        if ok and new_name.strip():
            self._push_undo()
            s.name = new_name.strip()
            self._refresh_all()

    def action_clear_series_points(self) -> None:
        s = self._get_active_series()
        if s is None:
            return
        self._push_undo()
        s.points.clear()
        s.raw_points.clear()
        self._refresh_all()

    def action_delete_series(self) -> None:
        s = self._get_active_series()
        if s is None:
            return
        self._push_undo()
        self._series = [x for x in self._series if x.id != s.id]
        self._active_series_id = self._series[0].id if self._series else None
        self._refresh_all()

    def _on_delete_key(self) -> None:
        if self.table.hasFocus():
            s = self._get_active_series()
            if s is None:
                return
            rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
            if rows:
                self._push_undo()
                for r in rows:
                    if 0 <= r < len(s.points):
                        s.points.pop(r)
                self._refresh_all()

    # =========================================================================
    # Exports
    # =========================================================================

    def action_copy_tsv(self) -> None:
        tsv = format_tsv(self._series, self._transform)
        if not tsv:
            self._set_status("NO DATA TO COPY")
            return
        QApplication.clipboard().setText(tsv)
        self._set_status("COPIED TSV DATA TO CLIPBOARD (READY FOR EXCEL / ORIGIN)")

    def action_copy_python(self) -> None:
        code = format_python_snippet(self._series, self._transform)
        if "np.array" not in code:
            self._set_status("NO DATA TO EXPORT")
            return
        QApplication.clipboard().setText(code)
        self._set_status("COPIED NUMPY PYTHON SNIPPET TO CLIPBOARD")

    def action_export_csv(self) -> None:
        if not any(s.visible and s.points for s in self._series):
            self._set_status("NO DATA TO EXPORT")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "digitized_data.csv", "CSV Files (*.csv)")
        if not path:
            return
        export_csv(path, self._series, self._transform, aligned_common_x=False)
        self._set_status(f"EXPORTED CSV: {Path(path).name}")

    def action_export_aligned_csv(self) -> None:
        if not any(s.visible and s.points for s in self._series):
            self._set_status("NO DATA TO EXPORT")
            return
        n_pts, ok = QInputDialog.getInt(
            self, "Aligned Common-X CSV", "Number of interpolated X grid points:", 100, 10, 5000
        )
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Aligned CSV", "digitized_aligned.csv", "CSV Files (*.csv)"
        )
        if not path:
            return
        export_csv(path, self._series, self._transform, aligned_common_x=True, common_points=n_pts)
        self._set_status(f"EXPORTED ALIGNED CSV ({n_pts} GRID PTS): {Path(path).name}")

    def action_export_json(self) -> None:
        if not any(s.visible and s.points for s in self._series):
            self._set_status("NO DATA TO EXPORT")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export JSON", "digitized_data.json", "JSON Files (*.json)")
        if not path:
            return
        export_json(path, self._series, self._transform)
        self._set_status(f"EXPORTED JSON: {Path(path).name}")

    # =========================================================================
    # Live Cursor & UI Sync
    # =========================================================================

    def _on_cursor_moved(self, ix: float, iy: float) -> None:
        if self._rgb is None:
            return
        h, w = self._rgb.shape[:2]
        rgb_pix = None
        cx, cy = int(round(ix)), int(round(iy))
        if 0 <= cx < w and 0 <= cy < h:
            p = self._rgb[cy, cx]
            rgb_pix = (int(p[0]), int(p[1]), int(p[2]))
        data_xy = self._transform.pixel_to_data(ix, iy) if self._transform.is_valid else None
        self.loupe_panel.update_cursor(ix, iy, data_xy, rgb_pix)

    def _set_status(self, msg: str) -> None:
        self.lbl_status.setText(msg)

    def _refresh_canvas_and_data_only(self) -> None:
        self.canvas.set_series(self._series, self._active_series_id)
        self.mini_plot.set_data(self._series, self._transform, self._active_series_id)
        self._populate_data_table()

    def _refresh_all(self) -> None:
        self._syncing_ui = True
        try:
            has_img = self._rgb is not None
            self.btn_auto_all.setEnabled(has_img)
            self.btn_snap_axes.setEnabled(has_img)
            self._update_history_buttons()

            # Sync canvas
            self.canvas.set_analysis(self._analysis)
            self.canvas.set_calibration(self._calibration, self._transform)
            self.canvas.set_series(self._series, self._active_series_id)

            # Sync calibration tab
            self.ed_x1.setText(f"{self._calibration.x1_val:g}")
            self.ed_x2.setText(f"{self._calibration.x2_val:g}")
            self.ed_y1.setText(f"{self._calibration.y1_val:g}")
            self.ed_y2.setText(f"{self._calibration.y2_val:g}")
            self.chk_x_log.setChecked(self._calibration.x_log)
            self.chk_y_log.setChecked(self._calibration.y_log)

            def _fmt_px(pt: tuple[float, float] | None) -> str:
                return f"({pt[0]:.1f}, {pt[1]:.1f})" if pt else "unset"

            self.lbl_x1_px.setText(_fmt_px(self._calibration.x1_px))
            self.lbl_x2_px.setText(_fmt_px(self._calibration.x2_px))
            self.lbl_y1_px.setText(_fmt_px(self._calibration.y1_px))
            self.lbl_y2_px.setText(_fmt_px(self._calibration.y2_px))

            if self._transform.is_valid:
                skew = self._transform.skew_degrees
                if skew < 0.25:
                    self.hdr_cal.set_right_text("CALIBRATED · ORTHO", Palette.VERDIGRIS)
                else:
                    self.hdr_cal.set_right_text(f"CALIBRATED · SKEW {skew:.1f}°", Palette.AMBER)
            else:
                self.hdr_cal.set_right_text("UNSET", Palette.SLATE)

            # Sync structure counters
            if self._analysis is not None:
                n_excl = sum(1 for b in self._analysis.exclusions if b.enabled)
                self.hdr_struct.set_right_text(f"{n_excl} MASKED", Palette.VERMILION if n_excl else Palette.SLATE)
                self.lbl_excl_stat.setText(f"MASKED: {n_excl}")
                self.lbl_frame_stat.setText(
                    "FRAME: AUTO" if self._analysis.bounds.is_auto else "FRAME: MANUAL"
                )
            else:
                self.lbl_excl_stat.setText("MASKED: 0")
                self.lbl_frame_stat.setText("FRAME: —")

            # Sync series dropdown & list
            self.hdr_series.set_right_text(f"{len(self._series)} SERIES", Palette.SLATE)
            self.combo_active_series.clear()
            self.list_series.clear()
            active_idx = -1
            for idx, s in enumerate(self._series):
                if s.id == self._active_series_id:
                    active_idx = idx
                pm = QPixmap(12, 12)
                pm.fill(QColor(*s.color_rgb))
                ic = QIcon(pm)
                label = f"{s.name}  ({len(s.points)} pts)"
                self.combo_active_series.addItem(ic, label, s.id)

                item = QListWidgetItem(ic, label)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if s.visible else Qt.CheckState.Unchecked)
                self.list_series.addItem(item)

            if active_idx >= 0:
                self.combo_active_series.setCurrentIndex(active_idx)
                self.list_series.setCurrentRow(active_idx)

            # Sync mini preview & coordinate table
            self.mini_plot.set_data(self._series, self._transform, self._active_series_id)
            self._populate_data_table()
        finally:
            self._syncing_ui = False

    def _populate_data_table(self) -> None:
        s = self._get_active_series()
        if s is None or not s.points:
            self.table.setRowCount(0)
            self.hdr_table.set_right_text("0 PTS", Palette.SLATE)
            return

        xy = series_calibrated_xy(s, self._transform)
        self.hdr_table.set_right_text(
            f"{len(xy)} PTS · {'CAL' if self._transform.is_valid else 'PX'}",
            Palette.VERDIGRIS if self._transform.is_valid else Palette.AMBER,
        )
        self.table.setRowCount(len(xy))
        for i, (xv, yv) in enumerate(xy):
            it_i = QTableWidgetItem(str(i + 1))
            it_i.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            it_x = QTableWidgetItem(f"{xv:.6g}")
            it_y = QTableWidgetItem(f"{yv:.6g}")
            self.table.setItem(i, 0, it_i)
            self.table.setItem(i, 1, it_x)
            self.table.setItem(i, 2, it_y)
