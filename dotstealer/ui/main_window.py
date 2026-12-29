"""Main desktop workspace for dotstealer v0.2.0 — multi-subplot, EN/TR i18n, precision drafting tools."""

from __future__ import annotations

import copy
from pathlib import Path
import uuid
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QColor, QIcon, QImage, QKeySequence, QPixmap, QShortcut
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
from ..core.auto_calibrator import auto_calibrate_page, auto_calibrate_subplot
from ..core.calibration import CalibrationTransform, snap_calibration_to_bounds
from ..core.ml_engine import get_ml_engine
from ..core.color import rgb_to_lab
from ..core.curve_tracer import (
    auto_detect_curves,
    detect_markers_from_seed,
    resample_raw_points,
    trace_curve_from_seed,
    trace_curve_in_box,
)
from ..core.exporter import (
    export_all_subplots_csv,
    export_all_subplots_json,
    export_csv,
    export_json,
    export_subplots_to_folder,
    format_python_snippet,
    format_tsv,
    generate_demo_multi_subplot_image,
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
    PageAnalysis,
    PlotAnalysis,
    PlotBounds,
    SubplotContext,
    TraceParams,
)
from ..core.plot_detector import analyze_page_subplots, analyze_single_subplot
from .canvas import PlotCanvasWidget, ToolMode
from .dialogs import InfoDialog
from .i18n import LangCode, tr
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
    return arr[:, : w * 3].reshape((h, w, 3)).copy()


class MainWindow(QMainWindow):
    """Swiss-precision multi-subplot scientific plot digitization studio."""

    def __init__(self, initial_file: str | None = None) -> None:
        super().__init__()
        self._lang: LangCode = "en"
        self.resize(1420, 880)
        self.setMinimumSize(1060, 680)

        # Core document state
        self._image_path: str | None = None
        self._source_label: str | None = None
        self._rgb: np.ndarray | None = None
        self._lab: np.ndarray | None = None
        self._page: PageAnalysis | None = None
        self._active_subplot_id: str | None = None
        self._params = TraceParams()
        self._current_tool: ToolMode = "trace"

        # Undo / redo snapshots (lightweight without large numpy masks)
        self._undo_stack: list[dict] = []
        self._redo_stack: list[dict] = []
        self._syncing_ui: bool = False

        self._build_ui()
        self._bind_shortcuts()
        self._apply_language()
        self._refresh_all()

        if initial_file:
            self.load_path(initial_file)

    # =========================================================================
    # Active Subplot Helpers
    # =========================================================================

    def _active_subplot(self) -> SubplotContext | None:
        if self._page is None or not self._page.subplots:
            return None
        for sp in self._page.subplots:
            if sp.id == self._active_subplot_id:
                return sp
        self._active_subplot_id = self._page.subplots[0].id
        return self._page.subplots[0]

    def _active_analysis(self, sp: SubplotContext | None = None) -> PlotAnalysis | None:
        if self._page is None:
            return None
        target = sp or self._active_subplot()
        if target is None:
            return None
        return target.to_plot_analysis(
            self._page.image_width,
            self._page.image_height,
            self._page.bg_rgb,
            self._page.bg_lab,
        )

    def _active_transform(self, sp: SubplotContext | None = None) -> CalibrationTransform:
        target = sp or self._active_subplot()
        return CalibrationTransform(target.calibration if target else AxisCalibration())

    # =========================================================================
    # UI Construction
    # =========================================================================

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.canvas = PlotCanvasWidget()

        root.addWidget(self._build_top_bar())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        body.addWidget(self._build_tool_rail())

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(1)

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
        self.splitter.setSizes([1010, 368])

        body.addWidget(self.splitter, 1)
        root.addLayout(body, 1)

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(42)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 0, 8, 0)
        lay.setSpacing(5)

        wordmark = QLabel("DOTSTEALER")
        wordmark.setObjectName("Wordmark")
        ver = QLabel(f"v{__version__}")
        ver.setObjectName("VersionTag")
        lay.addWidget(wordmark)
        lay.addWidget(ver)
        lay.addWidget(self._vdiv())

        self.btn_open = QPushButton()
        self.btn_open.setProperty("mono", True)
        self.btn_open.clicked.connect(self.action_open_file)
        lay.addWidget(self.btn_open)

        self.btn_paste = QPushButton()
        self.btn_paste.setProperty("mono", True)
        self.btn_paste.clicked.connect(self.action_paste_image)
        lay.addWidget(self.btn_paste)

        self.btn_demo = QPushButton()
        self.btn_demo.setProperty("mono", True)
        self.menu_demo = QMenu(self)
        self.act_demo_single = self.menu_demo.addAction("", self.action_load_demo)
        self.act_demo_multi = self.menu_demo.addAction("", self.action_load_demo_multi)
        self.btn_demo.setMenu(self.menu_demo)
        lay.addWidget(self.btn_demo)

        lay.addWidget(self._vdiv())

        self.btn_auto_active = QPushButton()
        self.btn_auto_active.setProperty("primary", True)
        self.btn_auto_active.clicked.connect(self.action_auto_detect_active)
        lay.addWidget(self.btn_auto_active)

        self.btn_auto_all_plots = QPushButton()
        self.btn_auto_all_plots.setProperty("mono", True)
        self.btn_auto_all_plots.clicked.connect(self.action_auto_detect_all_subplots)
        lay.addWidget(self.btn_auto_all_plots)

        self.btn_snap_axes = QPushButton()
        self.btn_snap_axes.setProperty("mono", True)
        self.btn_snap_axes.clicked.connect(self.action_snap_axes)
        lay.addWidget(self.btn_snap_axes)

        lay.addStretch(1)

        # History + Clear controls
        self.btn_undo = QPushButton()
        self.btn_undo.setProperty("mono", True)
        self.btn_undo.clicked.connect(self.action_undo)
        lay.addWidget(self.btn_undo)

        self.btn_redo = QPushButton()
        self.btn_redo.setProperty("mono", True)
        self.btn_redo.clicked.connect(self.action_redo)
        lay.addWidget(self.btn_redo)

        self.btn_clear = QPushButton()
        self.btn_clear.setProperty("mono", True)
        self.btn_clear.setProperty("danger", True)
        self.btn_clear.clicked.connect(self.action_clear_annotations)
        lay.addWidget(self.btn_clear)

        self.btn_clear_all = QPushButton()
        self.btn_clear_all.setProperty("mono", True)
        self.btn_clear_all.setProperty("danger", True)
        self.btn_clear_all.clicked.connect(self.action_clear_all)
        lay.addWidget(self.btn_clear_all)

        lay.addWidget(self._vdiv())

        self.btn_fit = QPushButton()
        self.btn_fit.setProperty("mono", True)
        self.btn_fit.clicked.connect(self.canvas.fit_to_view)
        lay.addWidget(self.btn_fit)

        self.btn_100 = QPushButton()
        self.btn_100.setProperty("mono", True)
        self.btn_100.clicked.connect(self.canvas.zoom_100)
        lay.addWidget(self.btn_100)

        lay.addWidget(self._vdiv())

        self.btn_copy_tsv = QPushButton()
        self.btn_copy_tsv.setProperty("mono", True)
        self.btn_copy_tsv.clicked.connect(self.action_copy_tsv)
        lay.addWidget(self.btn_copy_tsv)

        self.btn_export = QPushButton()
        self.btn_export.setProperty("mono", True)
        self.menu_export = QMenu(self)
        self.act_exp_csv = self.menu_export.addAction("", self.action_export_csv)
        self.act_exp_aligned = self.menu_export.addAction("", self.action_export_aligned_csv)
        self.act_exp_json = self.menu_export.addAction("", self.action_export_json)
        self.act_exp_py = self.menu_export.addAction("", self.action_copy_python)
        self.menu_export.addSeparator()
        self.act_exp_sep_csv = self.menu_export.addAction("", self.action_export_separate_subplot_csvs)
        self.act_exp_all_csv = self.menu_export.addAction("", self.action_export_all_subplots_csv)
        self.act_exp_all_json = self.menu_export.addAction("", self.action_export_all_subplots_json)
        self.menu_export.addSeparator()
        self.act_save_proj = self.menu_export.addAction("", self.action_save_project)
        self.act_open_proj = self.menu_export.addAction("", self.action_open_project)
        self.btn_export.setMenu(self.menu_export)
        lay.addWidget(self.btn_export)

        lay.addWidget(self._vdiv())

        # Language switcher (EN default | TR) & Info button
        self.btn_lang = QPushButton("EN")
        self.btn_lang.setProperty("mono", True)
        self.btn_lang.setFixedWidth(38)
        self.btn_lang.clicked.connect(self.action_toggle_language)
        lay.addWidget(self.btn_lang)

        self.btn_info = QPushButton()
        self.btn_info.setProperty("mono", True)
        self.btn_info.clicked.connect(self.action_show_info)
        lay.addWidget(self.btn_info)

        # Apply compact topbar spacing to all top-bar buttons so EN & TR fit cleanly with zero clipping
        for b in (
            self.btn_open,
            self.btn_paste,
            self.btn_demo,
            self.btn_auto_active,
            self.btn_auto_all_plots,
            self.btn_snap_axes,
            self.btn_undo,
            self.btn_redo,
            self.btn_clear,
            self.btn_clear_all,
            self.btn_fit,
            self.btn_100,
            self.btn_copy_tsv,
            self.btn_export,
            self.btn_lang,
            self.btn_info,
        ):
            b.setProperty("topbar", True)

        return bar

    def _build_tool_rail(self) -> QFrame:
        rail = QFrame()
        rail.setObjectName("ToolRail")
        rail.setFixedWidth(56)
        lay = QVBoxLayout(rail)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self._tool_buttons: dict[ToolMode, QToolButton] = {}
        self._tool_order: list[ToolMode] = [
            "trace",
            "calibrate",
            "scatter",
            "box_trace",
            "manual",
            "exclude",
            "erase",
            "subplot",
            "measure",
            "zoom_box",
            "pan",
        ]

        for mode in self._tool_order:
            btn = QToolButton()
            btn.setProperty("rail", True)
            btn.setCheckable(True)
            btn.setFixedWidth(55)
            btn.setFixedHeight(45)
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setIcon(make_tool_icon(mode, size=18))
            btn.setIconSize(QSize(18, 18))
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

        self.lbl_status = QLabel()
        self.lbl_status.setProperty("telemetry", True)
        lay.addWidget(self.lbl_status, 1)

        lay.addWidget(self._vdiv())
        self.lbl_engine_stat = QLabel(get_ml_engine().status_summary())
        self.lbl_engine_stat.setProperty("telemetry", True)
        lay.addWidget(self.lbl_engine_stat)

        lay.addWidget(self._vdiv())
        self.lbl_plots_stat = QLabel("PLOTS: 0")
        self.lbl_plots_stat.setProperty("telemetry", True)
        lay.addWidget(self.lbl_plots_stat)

        lay.addWidget(self._vdiv())
        self.lbl_excl_stat = QLabel("MASKED: 0")
        self.lbl_excl_stat.setProperty("telemetry", True)
        lay.addWidget(self.lbl_excl_stat)

        lay.addWidget(self._vdiv())
        self.lbl_zoom_stat = QLabel("ZOOM: 100%")
        self.lbl_zoom_stat.setProperty("telemetry", True)
        lay.addWidget(self.lbl_zoom_stat)

        # Apply compact topbar spacing to all top-bar buttons so EN & TR fit cleanly with zero clipping
        for b in (
            self.btn_open,
            self.btn_paste,
            self.btn_demo,
            self.btn_auto_active,
            self.btn_auto_all_plots,
            self.btn_snap_axes,
            self.btn_undo,
            self.btn_redo,
            self.btn_clear,
            self.btn_clear_all,
            self.btn_fit,
            self.btn_100,
            self.btn_copy_tsv,
            self.btn_export,
            self.btn_lang,
            self.btn_info,
        ):
            b.setProperty("topbar", True)

        return bar

    def _build_inspector(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Inspector")
        frame.setMinimumWidth(336)
        frame.setMaximumWidth(460)
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.loupe_panel = PrecisionLoupePanel()
        lay.addWidget(self.loupe_panel)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_extract_tab(), "EXTRACT")
        self.tabs.addTab(self._build_calibrate_tab(), "CALIBRATE")
        self.tabs.addTab(self._build_data_tab(), "DATA")
        lay.addWidget(self.tabs, 1)

        return frame

    def _build_extract_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(10, 6, 10, 12)
        lay.setSpacing(7)

        # Section 0: Multi-Subplot Switcher
        self.hdr_subplots = SectionHeader("SUBPLOTS", "0")
        lay.addWidget(self.hdr_subplots)

        sp_row = QHBoxLayout()
        sp_row.setSpacing(5)
        self.combo_subplot = QComboBox()
        self.combo_subplot.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_subplot.setMinimumContentsLength(10)
        self.combo_subplot.currentIndexChanged.connect(self._on_subplot_combo_changed)
        sp_row.addWidget(self.combo_subplot, 1)

        self.btn_focus_subplot = QPushButton()
        self.btn_focus_subplot.setProperty("mono", True)
        self.btn_focus_subplot.clicked.connect(self.action_focus_active_subplot)
        sp_row.addWidget(self.btn_focus_subplot)
        lay.addLayout(sp_row)

        # Section 1: Direct Extraction
        self.hdr_direct = SectionHeader("DIRECT EXTRACTION")
        lay.addWidget(self.hdr_direct)

        ext_btns = QHBoxLayout()
        ext_btns.setSpacing(5)
        self.btn_auto_tab = QPushButton()
        self.btn_auto_tab.setProperty("primary", True)
        self.btn_auto_tab.clicked.connect(self.action_auto_detect_active)
        self.btn_all_plots_tab = QPushButton()
        self.btn_all_plots_tab.setProperty("mono", True)
        self.btn_all_plots_tab.clicked.connect(self.action_auto_detect_all_subplots)
        ext_btns.addWidget(self.btn_auto_tab, 1)
        ext_btns.addWidget(self.btn_all_plots_tab, 1)
        lay.addLayout(ext_btns)

        self.lbl_trace_hint = QLabel()
        self.lbl_trace_hint.setWordWrap(True)
        self.lbl_trace_hint.setStyleSheet(f"color: {Palette.SLATE}; font-size: 11px;")
        lay.addWidget(self.lbl_trace_hint)

        # Section 2: Active Series Quick Switch
        self.hdr_series = SectionHeader("SERIES", "0")
        lay.addWidget(self.hdr_series)

        ser_row = QHBoxLayout()
        ser_row.setSpacing(5)
        self.combo_active_series = QComboBox()
        self.combo_active_series.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_active_series.setMinimumContentsLength(10)
        self.combo_active_series.currentIndexChanged.connect(self._on_active_series_combo)
        ser_row.addWidget(self.combo_active_series, 1)

        self.btn_new_ser = QPushButton()
        self.btn_new_ser.setProperty("mono", True)
        self.btn_new_ser.clicked.connect(self.action_new_series)
        ser_row.addWidget(self.btn_new_ser)
        lay.addLayout(ser_row)

        # Section 3: Curve Tracer Controls
        self.hdr_engine = SectionHeader("TRACE ENGINE")
        lay.addWidget(self.hdr_engine)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        self.lbl_geom = self._mono_label("GEOMETRY")
        grid.addWidget(self.lbl_geom, 0, 0)
        self.combo_trace_mode = QComboBox()
        self.combo_trace_mode.addItem("Single-Valued  y(x)", "single_valued")
        self.combo_trace_mode.addItem("Parametric / Loop", "parametric")
        self.combo_trace_mode.currentIndexChanged.connect(self._on_trace_param_changed)
        grid.addWidget(self.combo_trace_mode, 0, 1)

        self.lbl_samp = self._mono_label("SAMPLING")
        grid.addWidget(self.lbl_samp, 1, 0)
        self.combo_sampling = QComboBox()
        self.combo_sampling.addItem("Adaptive Curvature", "adaptive")
        self.combo_sampling.addItem("Uniform X Spacing", "uniform_x")
        self.combo_sampling.addItem("Raw Pixel Trace", "raw")
        self.combo_sampling.currentIndexChanged.connect(self._on_sampling_changed)
        grid.addWidget(self.combo_sampling, 1, 1)

        self.lbl_pts = self._mono_label("POINTS")
        grid.addWidget(self.lbl_pts, 2, 0)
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

        self.lbl_de = self._mono_label("COLOR ΔE")
        grid.addWidget(self.lbl_de, 3, 0)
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

        self.lbl_gap = self._mono_label("GAP BRIDGE")
        grid.addWidget(self.lbl_gap, 4, 0)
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

        self.lbl_dot_style = self._mono_label("DOT STYLE")
        grid.addWidget(self.lbl_dot_style, 5, 0)
        self.combo_dot_style = QComboBox()
        self.combo_dot_style.addItem("White (Black Border)", "white")
        self.combo_dot_style.addItem("Transparent (Black Border)", "transparent")
        self.combo_dot_style.currentIndexChanged.connect(self._on_dot_style_changed)
        grid.addWidget(self.combo_dot_style, 5, 1)

        lay.addLayout(grid)

        self.chk_smooth = QCheckBox()
        self.chk_smooth.setChecked(self._params.smooth_centerline)
        self.chk_smooth.toggled.connect(self._on_trace_param_changed)
        lay.addWidget(self.chk_smooth)

        self.btn_retrace = QPushButton()
        self.btn_retrace.setProperty("mono", True)
        self.btn_retrace.clicked.connect(self.action_retrace_active)
        lay.addWidget(self.btn_retrace)

        # Section 4: Legend Rejection & Structure
        self.hdr_struct = SectionHeader("LEGEND & STRUCTURE", "0")
        lay.addWidget(self.hdr_struct)

        self.chk_auto_excl = QCheckBox()
        self.chk_auto_excl.setChecked(True)
        self.chk_auto_excl.toggled.connect(self._on_overlay_toggle)
        lay.addWidget(self.chk_auto_excl)

        self.chk_suppress_grid = QCheckBox()
        self.chk_suppress_grid.setChecked(True)
        self.chk_suppress_grid.toggled.connect(self._on_trace_param_changed)
        lay.addWidget(self.chk_suppress_grid)

        self.chk_show_box = QCheckBox()
        self.chk_show_box.setChecked(True)
        self.chk_show_box.toggled.connect(self._on_overlay_toggle)
        lay.addWidget(self.chk_show_box)

        mask_btns = QHBoxLayout()
        mask_btns.setSpacing(6)
        self.btn_rescan = QPushButton()
        self.btn_rescan.setProperty("mono", True)
        self.btn_rescan.clicked.connect(self.action_rescan_structure)
        self.btn_clear_masks = QPushButton()
        self.btn_clear_masks.setProperty("mono", True)
        self.btn_clear_masks.clicked.connect(self.action_clear_exclusions)
        mask_btns.addWidget(self.btn_rescan, 1)
        mask_btns.addWidget(self.btn_clear_masks, 1)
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

        self.lbl_col_pin = self._mono_label("PIN")
        self.lbl_col_val = self._mono_label("DATA VALUE")
        self.lbl_col_px = self._mono_label("PIXEL POS")
        grid.addWidget(self.lbl_col_pin, 0, 0)
        grid.addWidget(self.lbl_col_val, 0, 1)
        grid.addWidget(self.lbl_col_px, 0, 2)

        self.ed_x1 = QLineEdit("0")
        self.ed_x2 = QLineEdit("100")
        self.ed_y1 = QLineEdit("0")
        self.ed_y2 = QLineEdit("1")

        self.lbl_x1_px = QLabel("—")
        self.lbl_x2_px = QLabel("—")
        self.lbl_y1_px = QLabel("—")
        self.lbl_y2_px = QLabel("—")

        for r_idx, (name, col, ed, lbl) in enumerate(
            [
                ("X1", Palette.VERMILION, self.ed_x1, self.lbl_x1_px),
                ("X2", Palette.VERMILION, self.ed_x2, self.lbl_x2_px),
                ("Y1", Palette.VERDIGRIS, self.ed_y1, self.lbl_y1_px),
                ("Y2", Palette.VERDIGRIS, self.ed_y2, self.lbl_y2_px),
            ],
            start=1,
        ):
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

        log_row = QHBoxLayout()
        log_row.setSpacing(16)
        self.chk_x_log = QCheckBox()
        self.chk_y_log = QCheckBox()
        self.chk_x_log.toggled.connect(self._on_cal_inputs_edited)
        self.chk_y_log.toggled.connect(self._on_cal_inputs_edited)
        log_row.addWidget(self.chk_x_log)
        log_row.addWidget(self.chk_y_log)
        log_row.addStretch(1)
        lay.addLayout(log_row)

        self.hdr_pin_place = SectionHeader("PIN PLACEMENT")
        lay.addWidget(self.hdr_pin_place)

        ocr_row = QHBoxLayout()
        ocr_row.setSpacing(6)
        self.btn_auto_cal_ocr = QPushButton()
        self.btn_auto_cal_ocr.setProperty("primary", True)
        self.btn_auto_cal_ocr.clicked.connect(self.action_auto_calibrate_active)
        self.btn_auto_cal_all = QPushButton()
        self.btn_auto_cal_all.setProperty("mono", True)
        self.btn_auto_cal_all.clicked.connect(self.action_auto_calibrate_all)
        ocr_row.addWidget(self.btn_auto_cal_ocr, 1)
        ocr_row.addWidget(self.btn_auto_cal_all, 1)
        lay.addLayout(ocr_row)

        self.btn_snap_tab = QPushButton()
        self.btn_snap_tab.setProperty("mono", True)
        self.btn_snap_tab.clicked.connect(self.action_snap_axes)
        lay.addWidget(self.btn_snap_tab)

        self.btn_copy_cal_all = QPushButton()
        self.btn_copy_cal_all.setProperty("mono", True)
        self.btn_copy_cal_all.clicked.connect(self.action_copy_calibration_values_to_all)
        lay.addWidget(self.btn_copy_cal_all)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_cal_tool = QPushButton()
        self.btn_cal_tool.setProperty("mono", True)
        self.btn_cal_tool.clicked.connect(lambda: self.set_tool("calibrate"))
        self.btn_clear_cal = QPushButton()
        self.btn_clear_cal.setProperty("mono", True)
        self.btn_clear_cal.clicked.connect(self.action_clear_calibration)
        btn_row.addWidget(self.btn_cal_tool, 1)
        btn_row.addWidget(self.btn_clear_cal, 1)
        lay.addLayout(btn_row)

        self.lbl_cal_note = QLabel()
        self.lbl_cal_note.setWordWrap(True)
        self.lbl_cal_note.setStyleSheet(f"color: {Palette.SLATE}; font-size: 11px; padding-top: 4px;")
        lay.addWidget(self.lbl_cal_note)

        lay.addStretch(1)
        scroll.setWidget(host)
        return scroll

    def _build_data_tab(self) -> QWidget:
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(12, 8, 12, 10)
        lay.setSpacing(7)

        # Quick subplot switcher strip right inside DATA tab for multi-panel pages
        self.data_subplot_bar = QWidget()
        self.data_subplot_bar_lay = QHBoxLayout(self.data_subplot_bar)
        self.data_subplot_bar_lay.setContentsMargins(0, 0, 0, 0)
        self.data_subplot_bar_lay.setSpacing(4)
        self.data_subplot_bar.setVisible(False)
        lay.addWidget(self.data_subplot_bar)

        self.hdr_extracted = SectionHeader("EXTRACTED SERIES")
        lay.addWidget(self.hdr_extracted)

        self.list_series = QListWidget()
        self.list_series.setMaximumHeight(120)
        self.list_series.currentRowChanged.connect(self._on_series_list_selected)
        self.list_series.itemChanged.connect(self._on_series_item_changed)
        self.list_series.itemDoubleClicked.connect(self.action_rename_series)
        lay.addWidget(self.list_series)

        ser_actions = QHBoxLayout()
        ser_actions.setSpacing(5)
        self.btn_ren = QPushButton()
        self.btn_ren.setProperty("mono", True)
        self.btn_ren.clicked.connect(self.action_rename_series)
        self.btn_clr_pts = QPushButton()
        self.btn_clr_pts.setProperty("mono", True)
        self.btn_clr_pts.clicked.connect(self.action_clear_series_points)
        self.btn_del_ser = QPushButton()
        self.btn_del_ser.setProperty("mono", True)
        self.btn_del_ser.setProperty("danger", True)
        self.btn_del_ser.clicked.connect(self.action_delete_series)
        ser_actions.addWidget(self.btn_ren, 1)
        ser_actions.addWidget(self.btn_clr_pts, 1)
        ser_actions.addWidget(self.btn_del_ser, 1)
        lay.addLayout(ser_actions)

        self.hdr_preview = SectionHeader("VERIFICATION PREVIEW")
        lay.addWidget(self.hdr_preview)
        self.mini_plot = MiniPlotPreview()
        lay.addWidget(self.mini_plot)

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

        exp_row = QHBoxLayout()
        exp_row.setSpacing(5)
        self.btn_data_tsv = QPushButton()
        self.btn_data_tsv.setProperty("primary", True)
        self.btn_data_tsv.clicked.connect(self.action_copy_tsv)
        self.btn_data_csv = QPushButton()
        self.btn_data_csv.setProperty("mono", True)
        self.btn_data_csv.clicked.connect(self.action_export_csv)
        self.btn_data_all_csvs = QPushButton()
        self.btn_data_all_csvs.setProperty("mono", True)
        self.btn_data_all_csvs.clicked.connect(self.action_export_separate_subplot_csvs)
        self.btn_data_py = QPushButton()
        self.btn_data_py.setProperty("mono", True)
        self.btn_data_py.clicked.connect(self.action_copy_python)
        exp_row.addWidget(self.btn_data_tsv, 1)
        exp_row.addWidget(self.btn_data_csv, 1)
        exp_row.addWidget(self.btn_data_all_csvs, 1)
        exp_row.addWidget(self.btn_data_py, 1)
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
    # Localization (EN default | TR)
    # =========================================================================

    def action_toggle_language(self) -> None:
        self._lang = "tr" if self._lang == "en" else "en"
        self._apply_language()
        self._refresh_all()

    def action_show_info(self) -> None:
        dlg = InfoDialog(lang=self._lang, parent=self)
        dlg.exec()

    def _apply_language(self) -> None:
        L = self._lang
        if self._source_label:
            self.setWindowTitle(f"dotstealer — {self._source_label}")
        else:
            self.setWindowTitle(tr(L, "window_title"))

        # Top bar
        self.btn_open.setText(tr(L, "btn_open"))
        self.btn_open.setToolTip(tr(L, "tip_open"))
        self.btn_paste.setText(tr(L, "btn_paste"))
        self.btn_paste.setToolTip(tr(L, "tip_paste"))
        self.btn_demo.setText(tr(L, "btn_demo"))
        self.btn_demo.setToolTip(tr(L, "tip_demo"))
        self.act_demo_single.setText(tr(L, "menu_demo_single"))
        self.act_demo_multi.setText(tr(L, "menu_demo_multi"))

        self.btn_auto_active.setText(tr(L, "btn_auto_curves"))
        self.btn_auto_active.setToolTip(tr(L, "tip_auto_curves"))
        self.btn_auto_all_plots.setText(tr(L, "btn_auto_all_subplots"))
        self.btn_auto_all_plots.setToolTip(tr(L, "tip_auto_all_subplots"))
        self.btn_snap_axes.setText(tr(L, "btn_snap_axes"))
        self.btn_snap_axes.setToolTip(tr(L, "tip_snap_axes"))

        self.btn_undo.setText(tr(L, "btn_undo"))
        self.btn_undo.setToolTip(tr(L, "tip_undo"))
        self.btn_redo.setText(tr(L, "btn_redo"))
        self.btn_redo.setToolTip(tr(L, "tip_redo"))
        self.btn_clear.setText(tr(L, "btn_clear"))
        self.btn_clear.setToolTip(tr(L, "tip_clear"))
        self.btn_clear_all.setText(tr(L, "btn_clear_all"))
        self.btn_clear_all.setToolTip(tr(L, "tip_clear_all"))

        self.btn_fit.setText(tr(L, "btn_fit"))
        self.btn_fit.setToolTip(tr(L, "tip_fit"))
        self.btn_100.setText(tr(L, "btn_100"))
        self.btn_100.setToolTip(tr(L, "tip_100"))
        self.btn_copy_tsv.setText(tr(L, "btn_copy_tsv"))
        self.btn_copy_tsv.setToolTip(tr(L, "tip_copy_tsv"))
        self.btn_export.setText(tr(L, "btn_export"))

        self.act_exp_csv.setText(tr(L, "exp_csv"))
        self.act_exp_aligned.setText(tr(L, "exp_aligned_csv"))
        self.act_exp_json.setText(tr(L, "exp_json"))
        self.act_exp_py.setText(tr(L, "exp_python"))
        self.act_exp_sep_csv.setText(tr(L, "exp_sep_csv"))
        self.act_exp_all_csv.setText(tr(L, "exp_all_csv"))
        self.act_exp_all_json.setText(tr(L, "exp_all_json"))
        self.act_save_proj.setText(tr(L, "exp_save_proj"))
        self.act_open_proj.setText(tr(L, "exp_open_proj"))

        self.btn_lang.setText("EN" if L == "en" else "TR")
        self.btn_lang.setToolTip(tr(L, "tip_lang"))
        self.btn_info.setText(tr(L, "btn_info"))
        self.btn_info.setToolTip(tr(L, "tip_info"))

        # Tool rail
        for mode, btn in self._tool_buttons.items():
            btn.setText(tr(L, f"tool_{mode}"))
            btn.setToolTip(tr(L, f"tip_tool_{mode}"))

        # Tabs & widgets
        self.tabs.setTabText(0, tr(L, "tab_extract"))
        self.tabs.setTabText(1, tr(L, "tab_calibrate"))
        self.tabs.setTabText(2, tr(L, "tab_data"))

        self.loupe_panel.set_language(L)
        self.loupe_panel.set_mode_hint(f"{tr(L, 'mode_prefix')}: {tr(L, f'tool_{self._current_tool}')}")
        self.canvas.set_language(L)
        self.mini_plot.set_empty_text(tr(L, "preview_empty"))

        # Extract tab
        self.hdr_subplots.set_title(tr(L, "sec_subplots"))
        self.btn_focus_subplot.setText(tr(L, "btn_focus_subplot"))
        self.hdr_direct.set_title(tr(L, "sec_direct_extract"))
        self.btn_auto_tab.setText(tr(L, "btn_auto_detect_active"))
        self.btn_all_plots_tab.setText(tr(L, "btn_all_plots_trace"))
        self.lbl_trace_hint.setText(tr(L, "hint_trace"))
        self.hdr_series.set_title(tr(L, "sec_series"))
        self.btn_new_ser.setText(tr(L, "btn_new_series"))
        self.hdr_engine.set_title(tr(L, "sec_trace_engine"))
        self.lbl_geom.setText(tr(L, "lbl_geometry"))
        self.lbl_samp.setText(tr(L, "lbl_sampling"))
        self.lbl_pts.setText(tr(L, "lbl_points"))
        self.lbl_de.setText(tr(L, "lbl_color_de"))
        self.lbl_gap.setText(tr(L, "lbl_gap_bridge"))
        self.lbl_dot_style.setText(tr(L, "lbl_dot_style"))

        self._syncing_ui = True
        try:
            self.combo_trace_mode.setItemText(0, tr(L, "opt_single_valued"))
            self.combo_trace_mode.setItemText(1, tr(L, "opt_parametric"))
            self.combo_sampling.setItemText(0, tr(L, "opt_adaptive"))
            self.combo_sampling.setItemText(1, tr(L, "opt_uniform_x"))
            self.combo_sampling.setItemText(2, tr(L, "opt_raw"))
            self.combo_dot_style.setItemText(0, tr(L, "opt_dot_white"))
            self.combo_dot_style.setItemText(1, tr(L, "opt_dot_transparent"))
        finally:
            self._syncing_ui = False

        self.chk_smooth.setText(tr(L, "chk_smooth"))
        self.btn_retrace.setText(tr(L, "btn_retrace"))
        self.hdr_struct.set_title(tr(L, "sec_structure"))
        self.chk_auto_excl.setText(tr(L, "chk_auto_excl"))
        self.chk_suppress_grid.setText(tr(L, "chk_suppress_grid"))
        self.chk_show_box.setText(tr(L, "chk_show_box"))
        self.btn_rescan.setText(tr(L, "btn_rescan"))
        self.btn_clear_masks.setText(tr(L, "btn_clear_masks"))

        # Calibrate tab
        self.hdr_cal.set_title(tr(L, "sec_cal"))
        self.lbl_col_pin.setText(tr(L, "col_pin"))
        self.lbl_col_val.setText(tr(L, "col_val"))
        self.lbl_col_px.setText(tr(L, "col_px"))
        self.chk_x_log.setText(tr(L, "chk_x_log"))
        self.chk_y_log.setText(tr(L, "chk_y_log"))
        self.hdr_pin_place.set_title(tr(L, "sec_pin_place"))
        self.btn_auto_cal_ocr.setText(tr(L, "btn_auto_cal_ocr"))
        self.btn_auto_cal_all.setText(tr(L, "btn_auto_cal_all"))
        self.btn_snap_tab.setText(tr(L, "btn_snap_detected"))
        self.btn_copy_cal_all.setText(tr(L, "btn_copy_cal_all"))
        self.btn_cal_tool.setText(tr(L, "btn_place_drag"))
        self.btn_clear_cal.setText(tr(L, "btn_clear_pins"))
        self.lbl_cal_note.setText(tr(L, "cal_note"))

        # Data tab
        self.hdr_extracted.set_title(tr(L, "sec_extracted"))
        self.btn_ren.setText(tr(L, "btn_rename"))
        self.btn_clr_pts.setText(tr(L, "btn_clear_pts"))
        self.btn_del_ser.setText(tr(L, "btn_delete"))
        self.hdr_preview.set_title(tr(L, "sec_preview"))
        self.hdr_table.set_title(tr(L, "sec_coords"))
        self.btn_data_tsv.setText(tr(L, "btn_copy_tsv"))
        self.btn_data_csv.setText(tr(L, "btn_csv"))
        self.btn_data_all_csvs.setText(tr(L, "btn_all_csvs"))
        self.btn_data_py.setText(tr(L, "btn_python"))

        if self._rgb is None:
            self._set_status(tr(L, "stat_ready"))

    # =========================================================================
    # Connections & Shortcuts
    # =========================================================================

    def _connect_canvas_signals(self) -> None:
        self.canvas.cursorMoved.connect(self._on_cursor_moved)
        self.canvas.curveSeedClicked.connect(self._on_curve_seed_clicked)
        self.canvas.scatterSeedClicked.connect(self._on_scatter_seed_clicked)
        self.canvas.boxTraceRequested.connect(self._on_box_trace_requested)
        self.canvas.manualPointAdded.connect(self._on_manual_point_added)
        self.canvas.manualPointMoved.connect(self._on_manual_point_moved)
        self.canvas.pointDeleted.connect(self._on_point_deleted)
        self.canvas.pointsErased.connect(self._on_points_erased)
        self.canvas.calibrationPinChanged.connect(self._on_calibration_pin_changed)
        self.canvas.exclusionAdded.connect(self._on_exclusion_added)
        self.canvas.exclusionRemoved.connect(self._on_exclusion_removed)
        self.canvas.subplotSelected.connect(self._on_subplot_selected)
        self.canvas.subplotFocusRequested.connect(self._on_subplot_focus)
        self.canvas.subplotAdded.connect(self._on_subplot_added)
        self.canvas.subplotRemoved.connect(self._on_subplot_removed)
        self.canvas.measurementUpdated.connect(self._set_status)
        self.canvas.fileDropped.connect(self.load_path)
        self.canvas.zoomChanged.connect(
            lambda z: self.lbl_zoom_stat.setText(f"{tr(self._lang, 'stat_zoom')}: {int(round(z * 100))}%")
        )
        self.canvas.requestOpenFile.connect(self.action_open_file)
        self.canvas.requestLoadDemo.connect(self.action_load_demo)
        self.canvas.requestLoadDemoMulti.connect(self.action_load_demo_multi)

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

        for key, tool in [
            ("T", "trace"),
            ("A", "calibrate"),
            ("S", "scatter"),
            ("C", "box_trace"),
            ("P", "manual"),
            ("E", "exclude"),
            ("X", "erase"),
            ("B", "subplot"),
            ("M", "measure"),
            ("Z", "zoom_box"),
            ("H", "pan"),
        ]:
            _sc(key, lambda m=tool: self._tool_shortcut(m))

        _sc("Delete", self._on_delete_key)

    def _tool_shortcut(self, mode: ToolMode) -> None:
        if isinstance(QApplication.focusWidget(), (QLineEdit, QSpinBox)):
            return
        self.set_tool(mode)

    def set_tool(self, mode: ToolMode) -> None:
        self._current_tool = mode
        for m, btn in self._tool_buttons.items():
            btn.setChecked(m == mode)
        self.canvas.set_tool(mode)
        self.loupe_panel.set_mode_hint(f"{tr(self._lang, 'mode_prefix')}: {tr(self._lang, f'tool_{mode}')}")
        if mode == "calibrate":
            self.tabs.setCurrentIndex(1)

    # =========================================================================
    # State Snapshots (Undo / Redo) + Clear / Clear All
    # =========================================================================

    def _snapshot_state(self) -> dict:
        if self._page is None:
            return {"subplots": [], "active_subplot_id": None}
        return {
            "subplots": [sp.to_dict() for sp in self._page.subplots],
            "active_subplot_id": self._active_subplot_id,
        }

    def _push_undo(self) -> None:
        self._undo_stack.append(self._snapshot_state())
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._update_history_buttons()

    def _restore_snapshot(self, snap: dict) -> None:
        if self._page is None or self._lab is None:
            return
        # Re-hydrate SubplotContext objects, reusing existing masks when bounds unchanged
        old_by_id = {sp.id: sp for sp in self._page.subplots}
        restored: list[SubplotContext] = []
        for sp_dict in snap["subplots"]:
            sp = SubplotContext.from_dict(sp_dict)
            prev = old_by_id.get(sp.id)
            if prev is not None and prev.bounds.to_dict() == sp.bounds.to_dict():
                sp.axis_mask = prev.axis_mask
                sp.grid_mask = prev.grid_mask
                sp.text_mask = prev.text_mask
            else:
                fresh = analyze_single_subplot(
                    self._lab,
                    self._page.bg_lab,
                    sp.bounds,
                    sp.name,
                    subplot_id=sp.id,
                    rgb_img=self._rgb,
                    bg_rgb=self._page.bg_rgb,
                )
                sp.bg_rgb = fresh.bg_rgb
                sp.bg_lab = fresh.bg_lab
                sp.axis_mask = fresh.axis_mask
                sp.grid_mask = fresh.grid_mask
                sp.text_mask = fresh.text_mask
            restored.append(sp)
        self._page.subplots = restored
        self._active_subplot_id = snap["active_subplot_id"]
        self._refresh_all()

    def action_undo(self) -> None:
        if not self._undo_stack:
            return
        self._redo_stack.append(self._snapshot_state())
        self._restore_snapshot(self._undo_stack.pop())
        self._set_status("UNDO APPLIED")

    def action_redo(self) -> None:
        if not self._redo_stack:
            return
        self._undo_stack.append(self._snapshot_state())
        self._restore_snapshot(self._redo_stack.pop())
        self._set_status("REDO APPLIED")

    def action_clear_annotations(self) -> None:
        """CLEAR: wipe all extracted curves, points, and manual edits on the loaded image (image stays!)."""
        if self._page is None or self._rgb is None:
            return
        self._push_undo()
        for sp in self._page.subplots:
            sp.series.clear()
            sp.active_series_id = None
            sp.series_counter = 0
            # Remove manual exclusion boxes while keeping auto-detected legend protection intact
            sp.exclusions = [e for e in sp.exclusions if e.kind != "manual"]
            sp.calibration = snap_calibration_to_bounds(sp.bounds)
        self._set_status(tr(self._lang, "stat_cleared"))
        self._refresh_all()

    def action_clear_all(self) -> None:
        """CLEAR ALL: wipe everything including the loaded image and reset workspace cleanly."""
        self._image_path = None
        self._source_label = None
        self._rgb = None
        self._lab = None
        self._page = None
        self._active_subplot_id = None
        self._undo_stack.clear()
        self._redo_stack.clear()

        self.canvas.set_image(None)
        self.loupe_panel.set_image(None)
        self.setWindowTitle(tr(self._lang, "window_title"))
        self._set_status(tr(self._lang, "stat_cleared_all"))
        self._refresh_all()

    def _update_history_buttons(self) -> None:
        self.btn_undo.setEnabled(bool(self._undo_stack))
        self.btn_redo.setEnabled(bool(self._redo_stack))
        has_img = self._rgb is not None
        self.btn_clear.setEnabled(has_img)
        self.btn_clear_all.setEnabled(has_img)

    # =========================================================================
    # Image & Project Loading
    # =========================================================================

    def load_rgb_image(
        self,
        rgb: np.ndarray,
        source_label: str,
        image_path: str | None = None,
        preset_calibrations: list[AxisCalibration] | None = None,
    ) -> None:
        self._image_path = image_path
        self._source_label = source_label
        self._rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self._lab = rgb_to_lab(self._rgb)
        self._undo_stack.clear()
        self._redo_stack.clear()

        # Full automatic multi-subplot structural detection!
        self._page = analyze_page_subplots(self._rgb, lab_img=self._lab)
        if preset_calibrations:
            for sp, cal in zip(self._page.subplots, preset_calibrations):
                sp.calibration = cal

        self._active_subplot_id = self._page.subplots[0].id if self._page.subplots else None

        self.canvas.set_image(self._rgb)
        self.loupe_panel.set_image(self._rgb)
        self.setWindowTitle(f"dotstealer — {source_label}")

        n_plots = len(self._page.subplots)
        n_excl = sum(sum(1 for b in sp.exclusions if b.enabled) for sp in self._page.subplots)
        self._set_status(
            f"LOADED {source_label} ({rgb.shape[1]}×{rgb.shape[0]}) · {n_plots} SUBPLOT(S) · {n_excl} LEGEND/TEXT MASKED"
        )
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
        qimg = QApplication.clipboard().image()
        if qimg.isNull():
            self._set_status("CLIPBOARD DOES NOT CONTAIN AN IMAGE")
            return
        self.load_rgb_image(_qimage_to_rgb_array(qimg), "Clipboard Image", image_path=None)

    def action_load_demo(self) -> None:
        rgb, cal = generate_demo_plot_image()
        self.load_rgb_image(rgb, "Benchmark Plot (1 Panel)", preset_calibrations=[cal])

    def action_load_demo_multi(self) -> None:
        rgb, cals = generate_demo_multi_subplot_image()
        self.load_rgb_image(rgb, "Benchmark Multi-Subplot (2×4 = 8 Plots)", preset_calibrations=cals)

    def action_save_project(self) -> None:
        sp = self._active_subplot()
        if self._rgb is None or self._page is None or sp is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save dotstealer Project", "plot.dotstealer.json", "dotstealer Project (*.json)"
        )
        if not path:
            return
        save_project(
            path,
            self._image_path,
            sp.calibration,
            sp.bounds,
            sp.exclusions,
            sp.series,
            subplots=self._page.subplots,
            active_subplot_id=self._active_subplot_id,
        )
        self._set_status(f"SAVED PROJECT: {Path(path).name}")

    def action_open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open dotstealer Project", "", "dotstealer Project (*.json)")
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
            self.load_rgb_image(rgb, Path(img_path).name, image_path=img_path)
        elif self._rgb is None or self._page is None:
            QMessageBox.warning(self, "Image Missing", "Referenced plot image not found. Open the image first.")
            return

        if proj.get("subplots") and self._page is not None and self._lab is not None:
            loaded_sps: list[SubplotContext] = []
            for sp in proj["subplots"]:
                fresh = analyze_single_subplot(
                    self._lab,
                    self._page.bg_lab,
                    sp.bounds,
                    sp.name,
                    subplot_id=sp.id,
                    rgb_img=self._rgb,
                    bg_rgb=self._page.bg_rgb,
                )
                sp.bg_rgb = fresh.bg_rgb
                sp.bg_lab = fresh.bg_lab
                sp.axis_mask = fresh.axis_mask
                sp.grid_mask = fresh.grid_mask
                sp.text_mask = fresh.text_mask
                loaded_sps.append(sp)
            self._page.subplots = loaded_sps
            self._active_subplot_id = proj.get("active_subplot_id") or loaded_sps[0].id
        else:
            sp = self._active_subplot()
            if sp is not None:
                if proj["bounds"] is not None:
                    sp.bounds = proj["bounds"]
                sp.exclusions = proj["exclusions"]
                sp.calibration = proj["calibration"]
                sp.series = proj["series"]
                sp.active_series_id = sp.series[0].id if sp.series else None
                sp.series_counter = len(sp.series)

        self._set_status(f"LOADED PROJECT: {path.name}")
        self._refresh_all()

    # =========================================================================
    # Multi-Subplot Operations
    # =========================================================================

    def _on_subplot_selected(self, sp_id: str) -> None:
        if self._page is None:
            return
        if any(sp.id == sp_id for sp in self._page.subplots):
            self._active_subplot_id = sp_id
            sp = self._active_subplot()
            if sp:
                self._set_status(f"ACTIVE SUBPLOT: {sp.name.upper()} ({len(sp.series)} SERIES)")
            self._refresh_all()

    def _on_subplot_focus(self, sp_id: str) -> None:
        self._on_subplot_selected(sp_id)
        self.action_focus_active_subplot()

    def action_focus_active_subplot(self) -> None:
        sp = self._active_subplot()
        if sp is None:
            return
        b = sp.bounds
        self.canvas.zoom_to_rect(b.spine_left, b.spine_top, b.spine_right, b.spine_bottom, pad_frac=0.16)

    def _on_subplot_combo_changed(self, idx: int) -> None:
        if self._syncing_ui or self._page is None or not (0 <= idx < len(self._page.subplots)):
            return
        self._active_subplot_id = self._page.subplots[idx].id
        self._refresh_all()

    def _on_subplot_added(self, x0: int, y0: int, x1: int, y1: int) -> None:
        if self._page is None or self._lab is None:
            return
        self._push_undo()
        b = PlotBounds(
            x_min=x0 + 2,
            y_min=y0 + 2,
            x_max=max(x0 + 4, x1 - 2),
            y_max=max(y0 + 4, y1 - 2),
            spine_left=float(x0),
            spine_right=float(x1),
            spine_top=float(y0),
            spine_bottom=float(y1),
            confidence=1.0,
            is_auto=False,
        )
        new_name = f"Plot {len(self._page.subplots) + 1}"
        sp = analyze_single_subplot(
            self._lab,
            self._page.bg_lab,
            b,
            name=new_name,
            rgb_img=self._rgb,
            bg_rgb=self._page.bg_rgb,
        )
        self._page.subplots.append(sp)
        self._active_subplot_id = sp.id
        self._set_status(f"ADDED CUSTOM SUBPLOT: {sp.name.upper()}")
        self._refresh_all()

    def _on_subplot_removed(self, sp_id: str) -> None:
        if self._page is None or len(self._page.subplots) <= 1:
            return
        self._push_undo()
        self._page.subplots = [sp for sp in self._page.subplots if sp.id != sp_id]
        if self._active_subplot_id == sp_id:
            self._active_subplot_id = self._page.subplots[0].id
        self._set_status("REMOVED SUBPLOT")
        self._refresh_all()

    def action_copy_calibration_values_to_all(self) -> None:
        sp = self._active_subplot()
        if self._page is None or sp is None or len(self._page.subplots) <= 1:
            return
        self._push_undo()
        src = sp.calibration
        for other in self._page.subplots:
            if other.id == sp.id:
                continue
            other.calibration.x1_val = src.x1_val
            other.calibration.x2_val = src.x2_val
            other.calibration.y1_val = src.y1_val
            other.calibration.y2_val = src.y2_val
            other.calibration.x_log = src.x_log
            other.calibration.y_log = src.y_log
            if not other.calibration.is_complete():
                other.calibration = snap_calibration_to_bounds(other.bounds, existing=other.calibration)
        self._set_status(f"COPIED AXIS RANGE ({src.x1_val:g}..{src.x2_val:g}, {src.y1_val:g}..{src.y2_val:g}) TO ALL {len(self._page.subplots)} SUBPLOTS")
        self._refresh_all()

    # =========================================================================
    # Extraction & Editing Actions
    # =========================================================================

    def _create_series(
        self,
        sp: SubplotContext,
        name: str | None = None,
        color_rgb: tuple[int, int, int] = (209, 56, 21),
        kind: str = "curve",
    ) -> CurveSeries:
        sp.series_counter += 1
        s = CurveSeries(
            id=uuid.uuid4().hex[:8],
            name=name or f"Series {sp.series_counter}",
            color_rgb=color_rgb,
            kind=kind,  # type: ignore[arg-type]
        )
        sp.series.append(s)
        sp.active_series_id = s.id
        return s

    def action_new_series(self) -> None:
        sp = self._active_subplot()
        if sp is None:
            return
        self._push_undo()
        s = self._create_series(sp, kind="manual")
        self._set_status(f"CREATED {s.name.upper()} IN {sp.name.upper()}")
        self._refresh_all()

    def _auto_switch_subplot_at(self, ix: float, iy: float) -> SubplotContext | None:
        if self._page is None:
            return None
        hit = self._page.find_subplot_at(ix, iy, pad=4.0)
        if hit is not None:
            self._active_subplot_id = hit.id
            return hit
        return self._active_subplot()

    def _on_curve_seed_clicked(self, ix: float, iy: float, append_shift: bool) -> None:
        if self._rgb is None or self._page is None:
            return
        sp = self._auto_switch_subplot_at(ix, iy)
        analysis = self._active_analysis(sp)
        if sp is None or analysis is None:
            return

        tr_res = trace_curve_from_seed(self._rgb, ix, iy, analysis, params=self._params, lab_img=self._lab)
        if tr_res is None:
            self._set_status("NO CURVE DETECTED AT CLICK — CLICK DIRECTLY ON A LINE INSIDE A SUBPLOT")
            return

        self._push_undo()
        active = sp.get_active_series()
        if append_shift and active is not None:
            active.raw_points.extend(tr_res.raw_points)
            active.points.extend(tr_res.sampled_points)
            active.seed_px = tr_res.seed_px
            target = active
        elif active is not None and len(active.points) == 0:
            active.color_rgb = tr_res.color_rgb
            active.raw_points = tr_res.raw_points
            active.points = tr_res.sampled_points
            active.seed_px = tr_res.seed_px
            active.kind = "curve"
            target = active
        else:
            target = self._create_series(sp, color_rgb=tr_res.color_rgb, kind="curve")
            target.raw_points = tr_res.raw_points
            target.points = tr_res.sampled_points
            target.seed_px = tr_res.seed_px

        self._set_status(f"[{sp.name}] TRACED '{target.name}' · {len(target.points)} PTS · {target.color_hex}")
        self._refresh_all()

    def _on_scatter_seed_clicked(self, ix: float, iy: float) -> None:
        if self._rgb is None or self._page is None:
            return
        sp = self._auto_switch_subplot_at(ix, iy)
        analysis = self._active_analysis(sp)
        if sp is None or analysis is None:
            return

        tr_res = detect_markers_from_seed(self._rgb, ix, iy, analysis, params=self._params, lab_img=self._lab)
        if tr_res is None:
            self._set_status("NO MATCHING MARKERS FOUND AT CLICK")
            return

        self._push_undo()
        s = self._create_series(sp, color_rgb=tr_res.color_rgb, kind="scatter")
        s.raw_points = tr_res.raw_points
        s.points = tr_res.sampled_points
        s.seed_px = tr_res.seed_px
        self._set_status(f"[{sp.name}] DETECTED {len(s.points)} SCATTER MARKERS IN '{s.name}'")
        self._refresh_all()

    def _on_box_trace_requested(self, x0: int, y0: int, x1: int, y1: int) -> None:
        if self._rgb is None or self._page is None:
            return
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        sp = self._auto_switch_subplot_at(cx, cy)
        analysis = self._active_analysis(sp)
        if sp is None or analysis is None:
            return

        tr_res = trace_curve_in_box(self._rgb, x0, y0, x1, y1, analysis, params=self._params, lab_img=self._lab)
        if tr_res is None:
            self._set_status("NO CURVE FOUND INSIDE DRAWN ROI BOX")
            return

        self._push_undo()
        s = self._create_series(sp, color_rgb=tr_res.color_rgb, kind="curve")
        s.raw_points = tr_res.raw_points
        s.points = tr_res.sampled_points
        s.seed_px = tr_res.seed_px
        self._set_status(f"[{sp.name}] BOX-TRACED '{s.name}' · {len(s.points)} PTS")
        self._refresh_all()

    def action_auto_detect_active(self) -> None:
        sp = self._active_subplot()
        analysis = self._active_analysis(sp)
        if self._rgb is None or sp is None or analysis is None:
            return
        results = auto_detect_curves(self._rgb, analysis, params=self._params, lab_img=self._lab)
        if not results:
            self._set_status(f"[{sp.name}] AUTO-DETECT FOUND NO DISTINCT CURVES")
            return

        self._push_undo()
        sp.series.clear()
        sp.series_counter = 0
        for tr_res in results:
            is_bar_or_marker = bool(tr_res.sampled_points) and all(p.source == "marker" for p in tr_res.sampled_points)
            s = self._create_series(sp, color_rgb=tr_res.color_rgb, kind="scatter" if is_bar_or_marker else "curve")
            s.raw_points = tr_res.raw_points
            s.points = tr_res.sampled_points
            s.seed_px = tr_res.seed_px
        sp.active_series_id = sp.series[0].id
        total_pts = sum(len(s.points) for s in sp.series)
        n_excl = sum(1 for b in sp.exclusions if b.enabled)
        self._set_status(f"[{sp.name}] AUTO-DETECTED {len(sp.series)} CURVES ({total_pts} PTS) · {n_excl} MASKS IGNORED")
        self.tabs.setCurrentIndex(2)
        self._refresh_all()

    def action_auto_detect_all_subplots(self) -> None:
        if self._rgb is None or self._page is None or not self._page.subplots:
            return
        self._push_undo()
        total_curves = 0
        total_pts = 0
        for sp in self._page.subplots:
            analysis = self._active_analysis(sp)
            if analysis is None:
                continue
            results = auto_detect_curves(self._rgb, analysis, params=self._params, lab_img=self._lab)
            if results:
                sp.series.clear()
                sp.series_counter = 0
                for tr_res in results:
                    is_bar_or_marker = bool(tr_res.sampled_points) and all(
                        p.source == "marker" for p in tr_res.sampled_points
                    )
                    s = self._create_series(
                        sp, color_rgb=tr_res.color_rgb, kind="scatter" if is_bar_or_marker else "curve"
                    )
                    s.raw_points = tr_res.raw_points
                    s.points = tr_res.sampled_points
                    s.seed_px = tr_res.seed_px
                sp.active_series_id = sp.series[0].id
                total_curves += len(sp.series)
                total_pts += sum(len(s.points) for s in sp.series)

        self._set_status(
            f"BATCH AUTO-DETECT: {len(self._page.subplots)} SUBPLOTS · {total_curves} CURVES · {total_pts} PTS"
        )
        self.tabs.setCurrentIndex(2)
        self._refresh_all()

    def action_retrace_active(self) -> None:
        sp = self._active_subplot()
        analysis = self._active_analysis(sp)
        s = sp.get_active_series() if sp else None
        if self._rgb is None or sp is None or analysis is None or s is None or s.seed_px is None:
            self._set_status("SELECT A TRACED SERIES FIRST TO RE-TRACE")
            return
        if s.kind == "scatter":
            tr_res = detect_markers_from_seed(
                self._rgb, s.seed_px[0], s.seed_px[1], analysis, params=self._params, lab_img=self._lab
            )
        else:
            tr_res = trace_curve_from_seed(
                self._rgb, s.seed_px[0], s.seed_px[1], analysis, params=self._params, lab_img=self._lab
            )
        if tr_res is None:
            self._set_status("RE-TRACE RETURNED NO POINTS — TRY INCREASING COLOR ΔE TOLERANCE")
            return
        self._push_undo()
        s.raw_points = tr_res.raw_points
        s.points = tr_res.sampled_points
        self._set_status(f"[{sp.name}] RE-TRACED '{s.name}' · {len(s.points)} PTS")
        self._refresh_all()

    def _on_manual_point_added(self, ix: float, iy: float) -> None:
        sp = self._auto_switch_subplot_at(ix, iy)
        if sp is None:
            return
        self._push_undo()
        s = sp.get_active_series()
        if s is None:
            s = self._create_series(sp, kind="manual")
        s.points.append(DataPoint(px_x=ix, px_y=iy, source="manual"))
        self._refresh_all()

    def _on_manual_point_moved(self, sid: str, idx: int, nx: float, ny: float) -> None:
        sp = self._active_subplot()
        if sp is None:
            return
        for s in sp.series:
            if s.id == sid and 0 <= idx < len(s.points):
                s.points[idx].px_x = nx
                s.points[idx].px_y = ny
                s.points[idx].source = "manual"
                self._refresh_canvas_and_data_only()
                break

    def _on_point_deleted(self, sid: str, idx: int) -> None:
        sp = self._active_subplot()
        if sp is None:
            return
        for s in sp.series:
            if s.id == sid and 0 <= idx < len(s.points):
                self._push_undo()
                s.points.pop(idx)
                self._refresh_all()
                break

    def _on_points_erased(self, cx: float, cy: float, half_img: float) -> None:
        sp = self._active_subplot()
        s = sp.get_active_series() if sp else None
        if s is None or not s.points:
            return
        kept = [
            pt for pt in s.points if not (abs(pt.px_x - cx) <= half_img and abs(pt.px_y - cy) <= half_img)
        ]
        if len(kept) != len(s.points):
            s.points = kept
            self._refresh_canvas_and_data_only()

    def _on_calibration_pin_changed(self, pin: str, ix: float, iy: float) -> None:
        sp = self._active_subplot()
        if sp is None:
            return
        if pin == "x1":
            sp.calibration.x1_px = (ix, iy)
        elif pin == "x2":
            sp.calibration.x2_px = (ix, iy)
        elif pin == "y1":
            sp.calibration.y1_px = (ix, iy)
        elif pin == "y2":
            sp.calibration.y2_px = (ix, iy)
        self._refresh_all()

    def _on_exclusion_added(self, x0: int, y0: int, x1: int, y1: int) -> None:
        sp = self._active_subplot()
        if sp is None:
            return
        self._push_undo()
        sp.exclusions.append(
            ExclusionBox(x_min=x0, y_min=y0, x_max=x1, y_max=y1, kind="manual", label="MANUAL", enabled=True)
        )
        self._set_status(f"[{sp.name}] ADDED MANUAL EXCLUSION MASK")
        self._refresh_all()

    def _on_exclusion_removed(self, idx: int) -> None:
        sp = self._active_subplot()
        if sp is None or not (0 <= idx < len(sp.exclusions)):
            return
        self._push_undo()
        removed = sp.exclusions.pop(idx)
        self._set_status(f"[{sp.name}] REMOVED MASK ({removed.label})")
        self._refresh_all()

    def action_snap_axes(self) -> None:
        sp = self._active_subplot()
        if sp is None:
            return
        self._push_undo()
        sp.calibration = snap_calibration_to_bounds(sp.bounds, existing=sp.calibration)
        self._set_status(f"[{sp.name}] CALIBRATION PINS SNAPPED TO SUBPLOT SPINES")
        self._refresh_all()

    def action_auto_calibrate_active(self) -> None:
        sp = self._active_subplot()
        if self._rgb is None or sp is None or self._page is None:
            return
        eng = get_ml_engine()
        if not eng.is_ocr_available():
            self._set_status(tr(self._lang, "msg_no_ocr_model"))
            return
        res = auto_calibrate_subplot(self._rgb, sp.bounds, bg_rgb=self._page.bg_rgb, engine=eng)
        if not res.partial_ok:
            self._set_status(f"[{sp.name}] OCR AUTO-CAL FOUND TOO FEW CONSISTENT TICKS")
            return
        self._push_undo()
        sp.calibration = res.calibration
        self._set_status(
            f"[{sp.name}] AI OCR CALIBRATED · X={res.x_fit.n_inliers} ticks ({'LOG' if res.x_fit.is_log else 'LIN'}), "
            f"Y={res.y_fit.n_inliers} ticks ({'LOG' if res.y_fit.is_log else 'LIN'})"
        )
        self._refresh_all()

    def action_auto_calibrate_all(self) -> None:
        if self._rgb is None or self._page is None or not self._page.subplots:
            return
        eng = get_ml_engine()
        if not eng.is_ocr_available():
            self._set_status(tr(self._lang, "msg_no_ocr_model"))
            return
        results = auto_calibrate_page(
            self._rgb, [sp.bounds for sp in self._page.subplots], bg_rgb=self._page.bg_rgb, engine=eng
        )
        self._push_undo()
        ok_cnt = 0
        for sp, r in zip(self._page.subplots, results):
            if r.partial_ok:
                sp.calibration = r.calibration
                ok_cnt += 1
        self._set_status(f"AI OCR AUTO-CALIBRATED {ok_cnt}/{len(self._page.subplots)} SUBPLOTS")
        self._refresh_all()

    def action_clear_calibration(self) -> None:
        sp = self._active_subplot()
        if sp is None:
            return
        self._push_undo()
        sp.calibration.x1_px = None
        sp.calibration.x2_px = None
        sp.calibration.y1_px = None
        sp.calibration.y2_px = None
        self._set_status(f"[{sp.name}] CLEARED CALIBRATION PINS")
        self._refresh_all()

    def action_rescan_structure(self) -> None:
        if self._rgb is None:
            return
        self._push_undo()
        self._page = analyze_page_subplots(self._rgb, lab_img=self._lab)
        self._active_subplot_id = self._page.subplots[0].id if self._page.subplots else None
        n_excl = sum(len(sp.exclusions) for sp in self._page.subplots)
        self._set_status(f"RE-SCANNED PAGE · {len(self._page.subplots)} SUBPLOT(S) · {n_excl} EXCLUSION MASKS")
        self._refresh_all()

    def action_clear_exclusions(self) -> None:
        sp = self._active_subplot()
        if sp is None:
            return
        self._push_undo()
        sp.exclusions.clear()
        self._set_status(f"[{sp.name}] CLEARED EXCLUSION MASKS")
        self._refresh_all()

    # =========================================================================
    # Parameter & Series UI Handlers
    # =========================================================================

    def _on_cal_inputs_edited(self) -> None:
        sp = self._active_subplot()
        if self._syncing_ui or sp is None:
            return
        sp.calibration.x1_val = _parse_float(self.ed_x1.text(), sp.calibration.x1_val)
        sp.calibration.x2_val = _parse_float(self.ed_x2.text(), sp.calibration.x2_val)
        sp.calibration.y1_val = _parse_float(self.ed_y1.text(), sp.calibration.y1_val)
        sp.calibration.y2_val = _parse_float(self.ed_y2.text(), sp.calibration.y2_val)
        sp.calibration.x_log = self.chk_x_log.isChecked()
        sp.calibration.y_log = self.chk_y_log.isChecked()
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
        sp = self._active_subplot()
        s = sp.get_active_series() if sp else None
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

    def _on_dot_style_changed(self) -> None:
        if self._syncing_ui:
            return
        style = self.combo_dot_style.currentData() or "white"
        self.canvas.set_dot_style(style)

    def _on_overlay_toggle(self) -> None:
        self._params.use_auto_exclusions = self.chk_auto_excl.isChecked()
        if self._page is not None:
            for sp in self._page.subplots:
                for b in sp.exclusions:
                    if b.kind != "manual":
                        b.enabled = self._params.use_auto_exclusions
        show_ov = self.chk_show_box.isChecked()
        self.canvas.set_overlay_flags(show_ov, show_ov)
        self._refresh_all()

    def _on_active_series_combo(self, idx: int) -> None:
        sp = self._active_subplot()
        if self._syncing_ui or sp is None or not (0 <= idx < len(sp.series)):
            return
        sp.active_series_id = sp.series[idx].id
        self._refresh_all()

    def _on_series_list_selected(self, row: int) -> None:
        sp = self._active_subplot()
        if self._syncing_ui or sp is None or not (0 <= row < len(sp.series)):
            return
        sp.active_series_id = sp.series[row].id
        self._refresh_all()

    def _on_series_item_changed(self, item: QListWidgetItem) -> None:
        sp = self._active_subplot()
        if self._syncing_ui or sp is None:
            return
        row = self.list_series.row(item)
        if 0 <= row < len(sp.series):
            sp.series[row].visible = item.checkState() == Qt.CheckState.Checked
            self._refresh_canvas_and_data_only()

    def action_rename_series(self) -> None:
        sp = self._active_subplot()
        s = sp.get_active_series() if sp else None
        if s is None:
            return
        new_name, ok = QInputDialog.getText(self, "Rename Series", "Series name:", text=s.name)
        if ok and new_name.strip():
            self._push_undo()
            s.name = new_name.strip()
            self._refresh_all()

    def action_clear_series_points(self) -> None:
        sp = self._active_subplot()
        s = sp.get_active_series() if sp else None
        if s is None:
            return
        self._push_undo()
        s.points.clear()
        s.raw_points.clear()
        self._refresh_all()

    def action_delete_series(self) -> None:
        sp = self._active_subplot()
        s = sp.get_active_series() if sp else None
        if sp is None or s is None:
            return
        self._push_undo()
        sp.series = [x for x in sp.series if x.id != s.id]
        sp.active_series_id = sp.series[0].id if sp.series else None
        self._refresh_all()

    def _on_delete_key(self) -> None:
        if self.table.hasFocus():
            sp = self._active_subplot()
            s = sp.get_active_series() if sp else None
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
        sp = self._active_subplot()
        if sp is None:
            return
        tsv = format_tsv(sp.series, self._active_transform(sp))
        if not tsv:
            self._set_status("NO DATA TO COPY")
            return
        QApplication.clipboard().setText(tsv)
        self._set_status(f"[{sp.name}] COPIED TSV DATA TO CLIPBOARD")

    def action_copy_python(self) -> None:
        sp = self._active_subplot()
        if sp is None:
            return
        code = format_python_snippet(sp.series, self._active_transform(sp))
        if "np.array" not in code:
            self._set_status("NO DATA TO EXPORT")
            return
        QApplication.clipboard().setText(code)
        self._set_status(f"[{sp.name}] COPIED NUMPY PYTHON SNIPPET TO CLIPBOARD")

    def action_export_csv(self) -> None:
        sp = self._active_subplot()
        if sp is None or not any(s.visible and s.points for s in sp.series):
            self._set_status("NO DATA TO EXPORT")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "digitized_data.csv", "CSV Files (*.csv)")
        if path:
            export_csv(path, sp.series, self._active_transform(sp), aligned_common_x=False)
            self._set_status(f"EXPORTED CSV: {Path(path).name}")

    def action_export_aligned_csv(self) -> None:
        sp = self._active_subplot()
        if sp is None or not any(s.visible and s.points for s in sp.series):
            self._set_status("NO DATA TO EXPORT")
            return
        n_pts, ok = QInputDialog.getInt(self, "Aligned Common-X CSV", "Grid points:", 100, 10, 5000)
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Aligned CSV", "digitized_aligned.csv", "CSV Files (*.csv)")
        if path:
            export_csv(path, sp.series, self._active_transform(sp), aligned_common_x=True, common_points=n_pts)
            self._set_status(f"EXPORTED ALIGNED CSV: {Path(path).name}")

    def action_export_json(self) -> None:
        sp = self._active_subplot()
        if sp is None or not any(s.visible and s.points for s in sp.series):
            self._set_status("NO DATA TO EXPORT")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export JSON", "digitized_data.json", "JSON Files (*.json)")
        if path:
            export_json(path, sp.series, self._active_transform(sp))
            self._set_status(f"EXPORTED JSON: {Path(path).name}")

    def action_export_separate_subplot_csvs(self) -> None:
        if self._page is None or not any(
            s.visible and s.points for sp in self._page.subplots for s in sp.series
        ):
            self._set_status("NO DATA ACROSS SUBPLOTS TO EXPORT")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Folder for Separate Subplot CSVs")
        if not folder:
            return
        files = export_subplots_to_folder(folder, self._page.subplots)
        names = ", ".join(p.name for p in files[:4])
        if len(files) > 4:
            names += f" (+{len(files) - 4})"
        self._set_status(f"EXPORTED {len(files)} SEPARATE CSV FILES: {names}")

    def action_export_all_subplots_csv(self) -> None:
        if self._page is None or not any(
            s.visible and s.points for sp in self._page.subplots for s in sp.series
        ):
            self._set_status("NO DATA ACROSS SUBPLOTS TO EXPORT")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export All Subplots CSV", "all_subplots.csv", "CSV Files (*.csv)")
        if path:
            export_all_subplots_csv(path, self._page.subplots)
            self._set_status(f"EXPORTED ALL SUBPLOTS CSV: {Path(path).name}")

    def action_export_all_subplots_json(self) -> None:
        if self._page is None or not any(
            s.visible and s.points for sp in self._page.subplots for s in sp.series
        ):
            self._set_status("NO DATA ACROSS SUBPLOTS TO EXPORT")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export All Subplots JSON", "all_subplots.json", "JSON Files (*.json)")
        if path:
            export_all_subplots_json(path, self._page.subplots)
            self._set_status(f"EXPORTED ALL SUBPLOTS JSON: {Path(path).name}")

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
        # Show calibrated readout using whichever subplot cursor is hovering over (or active subplot)
        sp_hover = self._page.find_subplot_at(ix, iy) if self._page else None
        tr_cal = self._active_transform(sp_hover or self._active_subplot())
        data_xy = tr_cal.pixel_to_data(ix, iy) if tr_cal.is_valid else None
        self.loupe_panel.update_cursor(ix, iy, data_xy, rgb_pix)

    def _set_status(self, msg: str) -> None:
        self.lbl_status.setText(msg)

    def _refresh_canvas_and_data_only(self) -> None:
        sp = self._active_subplot()
        tr_cal = self._active_transform(sp)
        self.canvas.set_subplots(self._page.subplots if self._page else [], self._active_subplot_id, tr_cal)
        self.mini_plot.set_data(sp.series if sp else [], tr_cal, sp.active_series_id if sp else None)
        self._populate_data_table()

    def _refresh_all(self) -> None:
        self._syncing_ui = True
        try:
            has_img = self._rgb is not None
            sp = self._active_subplot()
            tr_cal = self._active_transform(sp)
            subplots = self._page.subplots if self._page else []

            self.btn_auto_active.setEnabled(has_img)
            self.btn_auto_all_plots.setEnabled(has_img)
            self.btn_snap_axes.setEnabled(has_img)
            self.btn_auto_tab.setEnabled(has_img)
            self.btn_all_plots_tab.setEnabled(has_img)
            self.btn_focus_subplot.setEnabled(sp is not None)
            self.btn_copy_cal_all.setEnabled(len(subplots) > 1)
            self._update_history_buttons()

            # Sync canvas
            self.canvas.set_subplots(subplots, self._active_subplot_id, tr_cal)

            # Sync Subplots combo
            self.hdr_subplots.set_right_text(f"{len(subplots)}", Palette.VERDIGRIS if subplots else Palette.SLATE)
            self.combo_subplot.clear()
            sp_sel_idx = -1
            for i, item_sp in enumerate(subplots):
                if item_sp.id == self._active_subplot_id:
                    sp_sel_idx = i
                c_cnt = len(item_sp.series)
                p_cnt = sum(len(s.points) for s in item_sp.series)
                self.combo_subplot.addItem(f"P{i + 1} · {item_sp.name}  ({c_cnt} ser, {p_cnt} pts)", item_sp.id)
            if sp_sel_idx >= 0:
                self.combo_subplot.setCurrentIndex(sp_sel_idx)

            # Rebuild quick subplot switcher buttons in DATA tab when >= 2 subplots exist
            while self.data_subplot_bar_lay.count():
                item = self.data_subplot_bar_lay.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            if len(subplots) >= 2:
                self.data_subplot_bar.setVisible(True)
                for i, item_sp in enumerate(subplots):
                    btn_sp = QPushButton(f"P{i + 1}")
                    btn_sp.setProperty("mono", True)
                    btn_sp.setProperty("topbar", True)
                    if item_sp.id == self._active_subplot_id:
                        btn_sp.setProperty("primary", True)
                    btn_sp.clicked.connect(lambda checked=False, sid=item_sp.id: self._on_subplot_selected(sid))
                    self.data_subplot_bar_lay.addWidget(btn_sp, 1)
            else:
                self.data_subplot_bar.setVisible(False)
            self.btn_data_all_csvs.setVisible(len(subplots) >= 2)

            # Sync calibration tab
            cal = sp.calibration if sp else AxisCalibration()
            self.ed_x1.setText(f"{cal.x1_val:g}")
            self.ed_x2.setText(f"{cal.x2_val:g}")
            self.ed_y1.setText(f"{cal.y1_val:g}")
            self.ed_y2.setText(f"{cal.y2_val:g}")
            self.chk_x_log.setChecked(cal.x_log)
            self.chk_y_log.setChecked(cal.y_log)

            def _fmt_px(pt: tuple[float, float] | None) -> str:
                return f"({pt[0]:.1f}, {pt[1]:.1f})" if pt else "—"

            self.lbl_x1_px.setText(_fmt_px(cal.x1_px))
            self.lbl_x2_px.setText(_fmt_px(cal.x2_px))
            self.lbl_y1_px.setText(_fmt_px(cal.y1_px))
            self.lbl_y2_px.setText(_fmt_px(cal.y2_px))

            if tr_cal.is_valid:
                skew = tr_cal.skew_degrees
                if skew < 0.25:
                    self.hdr_cal.set_right_text(tr(self._lang, "cal_ortho"), Palette.VERDIGRIS)
                else:
                    self.hdr_cal.set_right_text(f"{tr(self._lang, 'cal_skew')} {skew:.1f}°", Palette.AMBER)
            else:
                self.hdr_cal.set_right_text(tr(self._lang, "cal_unset"), Palette.SLATE)

            # Sync telemetry & structure counters
            total_excl = sum(sum(1 for b in item_sp.exclusions if b.enabled) for item_sp in subplots)
            active_excl = sum(1 for b in sp.exclusions if b.enabled) if sp else 0
            self.hdr_struct.set_right_text(f"{active_excl} / {total_excl}", Palette.VERMILION if total_excl else Palette.SLATE)
            self.lbl_plots_stat.setText(f"{tr(self._lang, 'stat_plots')}: {len(subplots)}")
            self.lbl_excl_stat.setText(f"{tr(self._lang, 'stat_masked')}: {total_excl}")

            # Sync series controls
            series_list = sp.series if sp else []
            active_sid = sp.active_series_id if sp else None
            self.hdr_series.set_right_text(f"{len(series_list)}", Palette.SLATE)
            self.combo_active_series.clear()
            self.list_series.clear()
            active_idx = -1
            for idx, s in enumerate(series_list):
                if s.id == active_sid:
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

            self.mini_plot.set_data(series_list, tr_cal, active_sid)
            self._populate_data_table()
        finally:
            self._syncing_ui = False

    def _populate_data_table(self) -> None:
        sp = self._active_subplot()
        s = sp.get_active_series() if sp else None
        if sp is None or s is None or not s.points:
            self.table.setRowCount(0)
            self.hdr_table.set_right_text("0 PTS", Palette.SLATE)
            return

        tr_cal = self._active_transform(sp)
        xy = series_calibrated_xy(s, tr_cal)
        self.hdr_table.set_right_text(
            f"{len(xy)} PTS · {'CAL' if tr_cal.is_valid else 'PX'}",
            Palette.VERDIGRIS if tr_cal.is_valid else Palette.AMBER,
        )
        self.table.setRowCount(len(xy))
        for i, (xv, yv) in enumerate(xy):
            it_i = QTableWidgetItem(str(i + 1))
            it_i.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(i, 0, it_i)
            self.table.setItem(i, 1, QTableWidgetItem(f"{xv:.6g}"))
            self.table.setItem(i, 2, QTableWidgetItem(f"{yv:.6g}"))
