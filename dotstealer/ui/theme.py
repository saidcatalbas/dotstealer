"""Swiss Industrial / Drafting Instrument design system for dotstealer.

Design rules strictly enforced:
- Custom bundled typography: IBM Plex Sans (UI) + IBM Plex Mono (telemetry & numbers)
- Zero gradients, zero AI indigo/purple, zero shadows, zero clutter
- Strict 0px border-radius across every single widget and container
- Warm drafting paper chassis (#F3F1EB), carbon ink (#161614), 1px graphite rules (#C7C2B6),
  matte dark drafting board canvas (#1B1B19), and one intentional vermilion accent (#D13815).
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication

from ..resources import asset_path


class Palette:
    """Flat, intentional technical instrument palette (zero gradients, zero indigo)."""

    PAPER = "#F3F1EB"          # Primary chassis surface
    ALABASTER = "#FAF9F5"      # Input fields, tables, elevated panels
    LINEN = "#E6E2D8"          # Recessed headers, inactive tabs, dividers
    LINEN_HOVER = "#DDD8CC"    # Subtle hover fill
    RULE = "#C4BFB3"           # Standard 1px structural border
    RULE_STRONG = "#161614"    # Active / focused 1px border
    INK = "#161614"            # Primary text & strong strokes
    SLATE = "#5E5A51"          # Secondary technical labels
    MUTED = "#8A8579"          # Disabled / subtle annotations
    BOARD = "#1B1B19"          # Drafting canvas dark viewport background
    BOARD_GRID = "#272724"     # Subtle viewport crosshair ticks
    VERMILION = "#D13815"      # Single intentional signal accent (Braun / Rotring)
    VERMILION_HOVER = "#B22C0D"
    VERMILION_PRESS = "#8F2209"
    VERDIGRIS = "#0E6E58"      # Secondary functional ink (Y-axis, plot frame, valid status)
    AMBER = "#B56A00"          # Warning state


FONT_SANS = "IBM Plex Sans"
FONT_MONO = "IBM Plex Mono"


def load_bundled_fonts(app: QApplication) -> tuple[str, str]:
    """Load bundled IBM Plex Sans & Mono TTF files into Qt font database."""
    fonts_dir = asset_path("fonts")
    loaded_families: set[str] = set()
    if fonts_dir.exists():
        for ttf in sorted(fonts_dir.glob("*.ttf")):
            fid = QFontDatabase.addApplicationFont(str(ttf))
            if fid != -1:
                for fam in QFontDatabase.applicationFontFamilies(fid):
                    loaded_families.add(fam)

    sans = FONT_SANS if FONT_SANS in loaded_families else app.font().family()
    mono = FONT_MONO if FONT_MONO in loaded_families else "Consolas"

    base_font = QFont(sans, 9)
    base_font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(base_font)
    return sans, mono


def mono_font(point_size: int = 9, bold: bool = False) -> QFont:
    f = QFont(FONT_MONO, point_size)
    f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    f.setStyleHint(QFont.StyleHint.Monospace)
    return f


def sans_font(point_size: int = 9, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont(FONT_SANS, point_size)
    f.setWeight(weight)
    return f


def build_stylesheet(sans: str = FONT_SANS, mono: str = FONT_MONO) -> str:
    """Return strict 0px-radius, flat, hairline-structured Qt stylesheet."""
    p = Palette
    arr_down = asset_path("arrow_down.png").as_posix()
    arr_up = asset_path("arrow_up.png").as_posix()
    return f"""
    * {{
        border-radius: 0px;
        outline: none;
    }}

    QMainWindow, QDialog {{
        background-color: {p.PAPER};
        color: {p.INK};
        font-family: "{sans}";
        font-size: 12px;
    }}

    QWidget {{
        color: {p.INK};
        font-family: "{sans}";
        font-size: 12px;
    }}

    /* Top Command Strip */
    QFrame#TopBar {{
        background-color: {p.PAPER};
        border-bottom: 1px solid {p.RULE};
    }}

    QLabel#Wordmark {{
        font-family: "{mono}";
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 2px;
        color: {p.INK};
        padding-left: 4px;
    }}

    QLabel#VersionTag {{
        font-family: "{mono}";
        font-size: 10px;
        color: {p.SLATE};
        border: 1px solid {p.RULE};
        background-color: {p.LINEN};
        padding: 1px 5px;
    }}

    QFrame#VDivider {{
        background-color: {p.RULE};
        max-width: 1px;
        min-width: 1px;
    }}

    QFrame#HDivider {{
        background-color: {p.RULE};
        max-height: 1px;
        min-height: 1px;
    }}

    /* Flat Sharp Buttons */
    QPushButton {{
        background-color: {p.ALABASTER};
        color: {p.INK};
        border: 1px solid {p.RULE};
        padding: 5px 10px;
        font-family: "{sans}";
        font-size: 11px;
        font-weight: 500;
        min-height: 22px;
    }}

    QPushButton:hover {{
        background-color: {p.LINEN};
        border-color: {p.RULE_STRONG};
    }}

    QPushButton:pressed {{
        background-color: {p.LINEN_HOVER};
        border-color: {p.RULE_STRONG};
    }}

    QPushButton:disabled {{
        color: {p.MUTED};
        background-color: {p.PAPER};
        border-color: {p.RULE};
    }}

    QPushButton[primary="true"] {{
        background-color: {p.VERMILION};
        color: {p.ALABASTER};
        border: 1px solid {p.VERMILION};
        font-family: "{mono}";
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.6px;
    }}

    QPushButton[primary="true"]:hover {{
        background-color: {p.VERMILION_HOVER};
        border-color: {p.VERMILION_HOVER};
    }}

    QPushButton[primary="true"]:pressed {{
        background-color: {p.VERMILION_PRESS};
        border-color: {p.VERMILION_PRESS};
    }}

    QPushButton[primary="true"]:disabled {{
        background-color: {p.LINEN};
        color: {p.MUTED};
        border-color: {p.RULE};
    }}

    QPushButton[mono="true"] {{
        font-family: "{mono}";
        font-size: 11px;
        font-weight: 500;
        letter-spacing: 0.4px;
    }}

    QPushButton[topbar="true"] {{
        padding: 4px 7px;
        font-size: 10px;
        letter-spacing: 0.3px;
    }}

    QPushButton[subtle="true"] {{
        background-color: transparent;
        border: 1px solid transparent;
        padding: 4px 8px;
    }}

    QPushButton[subtle="true"]:hover {{
        background-color: {p.LINEN};
        border: 1px solid {p.RULE};
    }}

    QPushButton[danger="true"]:hover {{
        background-color: {p.VERMILION};
        color: {p.ALABASTER};
        border-color: {p.VERMILION};
    }}

    /* Left Tool Rail */
    QFrame#ToolRail {{
        background-color: {p.PAPER};
        border-right: 1px solid {p.RULE};
    }}

    QToolButton[rail="true"] {{
        background-color: {p.PAPER};
        color: {p.INK};
        border: none;
        border-bottom: 1px solid {p.RULE};
        border-left: 3px solid transparent;
        padding: 6px 2px;
        font-family: "{mono}";
        font-size: 9px;
        font-weight: 500;
    }}

    QToolButton[rail="true"]:hover {{
        background-color: {p.LINEN};
    }}

    QToolButton[rail="true"]:checked {{
        background-color: {p.ALABASTER};
        border-left: 3px solid {p.VERMILION};
        color: {p.INK};
        font-weight: 600;
    }}

    /* Right Inspector Panel */
    QFrame#Inspector {{
        background-color: {p.PAPER};
        border-left: 1px solid {p.RULE};
    }}

    QFrame#LoupePanel {{
        background-color: {p.LINEN};
        border-bottom: 1px solid {p.RULE};
    }}

    /* Flat Architectural Tabs */
    QTabWidget::pane {{
        border: none;
        background-color: {p.PAPER};
    }}

    QTabBar {{
        background-color: {p.LINEN};
        border-bottom: 1px solid {p.RULE};
    }}

    QTabBar::tab {{
        background-color: {p.LINEN};
        color: {p.SLATE};
        border: none;
        border-right: 1px solid {p.RULE};
        border-bottom: 2px solid transparent;
        padding: 8px 12px;
        font-family: "{mono}";
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 0.8px;
    }}

    QTabBar::tab:hover {{
        color: {p.INK};
        background-color: {p.PAPER};
    }}

    QTabBar::tab:selected {{
        background-color: {p.PAPER};
        color: {p.INK};
        border-bottom: 2px solid {p.VERMILION};
    }}

    /* Inputs */
    QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{
        background-color: {p.ALABASTER};
        color: {p.INK};
        border: 1px solid {p.RULE};
        padding: 4px 6px;
        font-family: "{mono}";
        font-size: 11px;
        selection-background-color: {p.INK};
        selection-color: {p.ALABASTER};
        min-height: 20px;
    }}

    QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {{
        border: 1px solid {p.RULE_STRONG};
        background-color: #FFFFFF;
    }}

    QDoubleSpinBox::up-button, QDoubleSpinBox::down-button,
    QSpinBox::up-button, QSpinBox::down-button {{
        background-color: {p.LINEN};
        border-left: 1px solid {p.RULE};
        width: 16px;
    }}

    QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {{
        image: url("{arr_up}");
        width: 9px;
        height: 6px;
    }}

    QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {{
        image: url("{arr_down}");
        width: 9px;
        height: 6px;
    }}

    QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover,
    QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
        background-color: {p.LINEN_HOVER};
    }}

    QComboBox::drop-down {{
        border-left: 1px solid {p.RULE};
        background-color: {p.LINEN};
        width: 22px;
    }}

    QComboBox::down-arrow {{
        image: url("{arr_down}");
        width: 9px;
        height: 6px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {p.ALABASTER};
        border: 1px solid {p.RULE_STRONG};
        selection-background-color: {p.INK};
        selection-color: {p.ALABASTER};
        font-family: "{mono}";
        font-size: 11px;
    }}

    /* Sharp Square Checkboxes */
    QCheckBox {{
        spacing: 7px;
        font-size: 11px;
        color: {p.INK};
    }}

    QCheckBox::indicator {{
        width: 13px;
        height: 13px;
        border: 1px solid {p.RULE_STRONG};
        background-color: {p.ALABASTER};
    }}

    QCheckBox::indicator:checked {{
        background-color: {p.INK};
        border-color: {p.INK};
    }}

    QCheckBox::indicator:hover {{
        border-color: {p.VERMILION};
    }}

    /* Flat Precision Slider */
    QSlider::groove:horizontal {{
        height: 2px;
        background-color: {p.RULE};
        border: none;
    }}

    QSlider::sub-page:horizontal {{
        background-color: {p.INK};
    }}

    QSlider::handle:horizontal {{
        width: 10px;
        height: 14px;
        margin: -6px 0px;
        background-color: {p.INK};
        border: 1px solid {p.INK};
    }}

    QSlider::handle:horizontal:hover {{
        background-color: {p.VERMILION};
        border-color: {p.VERMILION};
    }}

    /* Tables & Lists */
    QTableWidget, QListWidget {{
        background-color: {p.ALABASTER};
        border: 1px solid {p.RULE};
        gridline-color: {p.LINEN};
        font-family: "{mono}";
        font-size: 11px;
        alternate-background-color: {p.PAPER};
        selection-background-color: {p.INK};
        selection-color: {p.ALABASTER};
    }}

    QHeaderView::section {{
        background-color: {p.LINEN};
        color: {p.SLATE};
        border: none;
        border-right: 1px solid {p.RULE};
        border-bottom: 1px solid {p.RULE};
        padding: 4px 6px;
        font-family: "{mono}";
        font-size: 10px;
        font-weight: 600;
        text-align: left;
    }}

    QListWidget::item {{
        padding: 5px 6px;
        border-bottom: 1px solid {p.LINEN};
    }}

    QListWidget::item:selected {{
        background-color: {p.INK};
        color: {p.ALABASTER};
    }}

    /* Minimal Hairline Scrollbars */
    QScrollBar:vertical {{
        background-color: {p.PAPER};
        width: 10px;
        border-left: 1px solid {p.RULE};
    }}

    QScrollBar::handle:vertical {{
        background-color: {p.RULE};
        min-height: 24px;
    }}

    QScrollBar::handle:vertical:hover {{
        background-color: {p.SLATE};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        height: 0px;
        width: 0px;
    }}

    QScrollBar:horizontal {{
        background-color: {p.PAPER};
        height: 10px;
        border-top: 1px solid {p.RULE};
    }}

    QScrollBar::handle:horizontal {{
        background-color: {p.RULE};
        min-width: 24px;
    }}

    /* Status / Telemetry Strip */
    QFrame#TelemetryBar {{
        background-color: {p.LINEN};
        border-top: 1px solid {p.RULE};
    }}

    QLabel[telemetry="true"] {{
        font-family: "{mono}";
        font-size: 10px;
        color: {p.INK};
        padding: 0px 8px;
    }}

    QLabel[muted="true"] {{
        font-family: "{mono}";
        font-size: 10px;
        color: {p.SLATE};
    }}

    /* Splitter */
    QSplitter::handle {{
        background-color: {p.RULE};
    }}

    /* Crisp Flat Menu & Tooltip */
    QMenu {{
        background-color: {p.ALABASTER};
        border: 1px solid {p.RULE_STRONG};
        padding: 2px;
    }}

    QMenu::item {{
        padding: 5px 18px 5px 10px;
        font-family: "{sans}";
        font-size: 11px;
    }}

    QMenu::item:selected {{
        background-color: {p.INK};
        color: {p.ALABASTER};
    }}

    QToolTip {{
        background-color: {p.INK};
        color: {p.ALABASTER};
        border: 1px solid {p.INK};
        padding: 4px 7px;
        font-family: "{mono}";
        font-size: 10px;
    }}

    QScrollArea {{
        border: none;
        background-color: {p.PAPER};
    }}
    """


def make_tool_icon(kind: str, color: str = Palette.INK, size: int = 20) -> QIcon:
    """Draw ultra-crisp 1.5px geometric vector icons for the tool rail (zero emoji/bloat)."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), 1.5)
    pen.setCapStyle(Qt.PenCapStyle.SquareCap)
    pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
    painter.setPen(pen)

    if kind == "trace":
        # Clean curve with crisp square sampled nodes
        path = QPainterPath()
        path.moveTo(2.5, 15.5)
        path.cubicTo(6.5, 4.0, 12.5, 14.0, 17.5, 4.5)
        painter.drawPath(path)
        painter.setBrush(QColor(Palette.VERMILION))
        painter.setPen(QPen(QColor(Palette.VERMILION), 1.0))
        for cx, cy in ((2.5, 15.5), (9.5, 9.2), (17.5, 4.5)):
            painter.drawRect(QRectF(cx - 1.8, cy - 1.8, 3.6, 3.6))

    elif kind == "calibrate":
        # L-shaped axes with tick marks and end reticles
        painter.drawLine(QPointF(4.0, 2.5), QPointF(4.0, 16.0))
        painter.drawLine(QPointF(4.0, 16.0), QPointF(17.5, 16.0))
        painter.drawLine(QPointF(2.0, 5.5), QPointF(6.0, 5.5))
        painter.drawLine(QPointF(14.5, 14.0), QPointF(14.5, 18.0))
        painter.setPen(QPen(QColor(Palette.VERMILION), 1.5))
        painter.drawRect(QRectF(2.2, 14.2, 3.6, 3.6))

    elif kind == "scatter":
        # Crisp geometric scatter squares
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for cx, cy in ((4.5, 14.5), (8.5, 9.5), (12.5, 12.0), (15.5, 5.5)):
            painter.drawRect(QRectF(cx - 2.0, cy - 2.0, 4.0, 4.0))

    elif kind == "manual":
        # Precision crosshair reticle
        painter.drawLine(QPointF(10.0, 2.0), QPointF(10.0, 7.0))
        painter.drawLine(QPointF(10.0, 13.0), QPointF(10.0, 18.0))
        painter.drawLine(QPointF(2.0, 10.0), QPointF(7.0, 10.0))
        painter.drawLine(QPointF(13.0, 10.0), QPointF(18.0, 10.0))
        painter.setBrush(QColor(Palette.VERMILION))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(QRectF(8.5, 8.5, 3.0, 3.0))

    elif kind == "exclude":
        # Sharp rectangle with diagonal exclusion hatch
        painter.drawRect(QRectF(3.0, 4.0, 14.0, 12.0))
        painter.setPen(QPen(QColor(Palette.VERMILION), 1.2))
        painter.drawLine(QPointF(3.5, 10.5), QPointF(9.5, 4.5))
        painter.drawLine(QPointF(4.5, 15.5), QPointF(15.5, 4.5))
        painter.drawLine(QPointF(10.5, 15.5), QPointF(16.5, 9.5))

    elif kind == "erase":
        # Square brush with X mark
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawRect(QRectF(3.0, 3.0, 14.0, 14.0))
        painter.setPen(QPen(QColor(Palette.VERMILION), 1.5))
        painter.drawLine(QPointF(6.5, 6.5), QPointF(13.5, 13.5))
        painter.drawLine(QPointF(13.5, 6.5), QPointF(6.5, 13.5))

    elif kind == "pan":
        # Four-way directional orthogonal arrows
        painter.drawLine(QPointF(10.0, 2.5), QPointF(10.0, 17.5))
        painter.drawLine(QPointF(2.5, 10.0), QPointF(17.5, 10.0))
        painter.drawLine(QPointF(7.5, 5.0), QPointF(10.0, 2.5))
        painter.drawLine(QPointF(12.5, 5.0), QPointF(10.0, 2.5))
        painter.drawLine(QPointF(7.5, 15.0), QPointF(10.0, 17.5))
        painter.drawLine(QPointF(12.5, 15.0), QPointF(10.0, 17.5))
        painter.drawLine(QPointF(5.0, 7.5), QPointF(2.5, 10.0))
        painter.drawLine(QPointF(5.0, 12.5), QPointF(2.5, 10.0))
        painter.drawLine(QPointF(15.0, 7.5), QPointF(17.5, 10.0))
        painter.drawLine(QPointF(15.0, 12.5), QPointF(17.5, 10.0))

    elif kind == "subplot":
        # 2x2 architectural subplot grid with active vermilion quadrant
        painter.drawRect(QRectF(2.5, 2.5, 6.5, 6.5))
        painter.drawRect(QRectF(11.0, 2.5, 6.5, 6.5))
        painter.drawRect(QRectF(2.5, 11.0, 6.5, 6.5))
        painter.setPen(QPen(QColor(Palette.VERMILION), 1.5))
        painter.setBrush(QColor(209, 56, 21, 55))
        painter.drawRect(QRectF(11.0, 11.0, 6.5, 6.5))

    elif kind == "box_trace":
        # Dashed ROI box isolating a curve segment
        dash = QPen(QColor(color), 1.3, Qt.PenStyle.DashLine)
        painter.setPen(dash)
        painter.drawRect(QRectF(2.5, 3.5, 15.0, 13.0))
        painter.setPen(QPen(QColor(Palette.VERMILION), 1.7))
        path = QPainterPath()
        path.moveTo(4.5, 14.0)
        path.cubicTo(8.0, 6.0, 12.0, 13.0, 15.5, 6.5)
        painter.drawPath(path)

    elif kind == "measure":
        # Caliper diagonal dimension rule with orthogonal ΔX/ΔY legs
        painter.setPen(QPen(QColor(Palette.SLATE), 1.1, Qt.PenStyle.DotLine))
        painter.drawLine(QPointF(3.5, 15.5), QPointF(16.5, 15.5))
        painter.drawLine(QPointF(16.5, 15.5), QPointF(16.5, 4.5))
        painter.setPen(QPen(QColor(Palette.VERMILION), 1.6))
        painter.drawLine(QPointF(3.5, 15.5), QPointF(16.5, 4.5))
        painter.setBrush(QColor(Palette.INK))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(QRectF(2.0, 14.0, 3.0, 3.0))
        painter.drawRect(QRectF(15.0, 3.0, 3.0, 3.0))

    elif kind == "zoom_box":
        # Corner registration brackets + sharp center crosshair
        t = 4.5
        for bx, by, sx, sy in ((2.5, 2.5, 1, 1), (17.5, 2.5, -1, 1), (2.5, 17.5, 1, -1), (17.5, 17.5, -1, -1)):
            painter.drawLine(QPointF(bx, by), QPointF(bx + sx * t, by))
            painter.drawLine(QPointF(bx, by), QPointF(bx, by + sy * t))
        painter.setPen(QPen(QColor(Palette.VERMILION), 1.5))
        painter.drawLine(QPointF(10.0, 6.5), QPointF(10.0, 13.5))
        painter.drawLine(QPointF(6.5, 10.0), QPointF(13.5, 10.0))

    painter.end()
    return QIcon(pm)
