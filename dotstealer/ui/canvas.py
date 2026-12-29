"""High-precision drafting canvas for dotstealer.

Supports:
- Sub-pixel smooth cursor-centered zoom and middle-click / Space-drag pan
- Pixel grid automatically rendered at zoom >= 8x
- Drag-and-drop image loading
- Sharp 1px overlays: auto-detected plot bounds, diagonally hatched legend exclusion zones,
  magnetic-snap calibration pins (X1, X2, Y1, Y2), active/inactive digitized curves, and
  square eraser brush.
"""

from __future__ import annotations

import math
from typing import Literal
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from ..core.calibration import CalibrationTransform, snap_point_to_spines
from ..core.models import AxisCalibration, CurveSeries, ExclusionBox, PlotAnalysis
from .theme import Palette, mono_font, sans_font

ToolMode = Literal["trace", "calibrate", "scatter", "manual", "exclude", "erase", "pan"]


class PlotCanvasWidget(QWidget):
    """Interactive scientific drafting viewport."""

    cursorMoved = Signal(float, float)
    curveSeedClicked = Signal(float, float, bool)  # x, y, append_shift
    scatterSeedClicked = Signal(float, float)
    manualPointAdded = Signal(float, float)
    manualPointMoved = Signal(str, int, float, float)  # series_id, idx, new_x, new_y
    pointDeleted = Signal(str, int)
    pointsErased = Signal(float, float, float)  # cx, cy, half_size_img_px
    calibrationPinChanged = Signal(str, float, float)  # pin_name (x1/x2/y1/y2), x, y
    exclusionAdded = Signal(int, int, int, int)
    exclusionRemoved = Signal(int)  # index
    fileDropped = Signal(str)
    zoomChanged = Signal(float)
    requestOpenFile = Signal()
    requestLoadDemo = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAcceptDrops(True)

        self._rgb: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self._analysis: PlotAnalysis | None = None
        self._calibration = AxisCalibration()
        self._transform = CalibrationTransform(self._calibration)
        self._series: list[CurveSeries] = []
        self._active_series_id: str | None = None

        self._tool: ToolMode = "trace"
        self._show_plot_box: bool = True
        self._show_exclusions: bool = True
        self._show_grid_overlay: bool = False

        # View transform: screen = image * zoom + offset
        self._zoom: float = 1.0
        self._offset = QPointF(40.0, 40.0)

        # Interaction state
        self._space_down: bool = False
        self._panning: bool = False
        self._pan_last = QPointF()
        self._cursor_widget = QPointF(-100.0, -100.0)
        self._cursor_img: tuple[float, float] | None = None

        self._dragging_pin: str | None = None
        self._dragging_pt: tuple[str, int] | None = None
        self._exclude_drag_start: tuple[float, float] | None = None
        self._exclude_drag_cur: tuple[float, float] | None = None
        self._erasing: bool = False
        self._eraser_radius_screen: float = 16.0

        # Empty-state clickable button rects
        self._empty_open_rect = QRectF()
        self._empty_demo_rect = QRectF()

    # --- Public state setters ---

    def set_image(self, rgb: np.ndarray | None) -> None:
        self._rgb = rgb
        if rgb is None:
            self._pixmap = None
        else:
            h, w = rgb.shape[:2]
            contiguous = np.ascontiguousarray(rgb, dtype=np.uint8)
            qimg = QImage(contiguous.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(qimg)
            self.fit_to_view()
        self.update()

    def set_analysis(self, analysis: PlotAnalysis | None) -> None:
        self._analysis = analysis
        self.update()

    def set_calibration(self, cal: AxisCalibration, transform: CalibrationTransform) -> None:
        self._calibration = cal
        self._transform = transform
        self.update()

    def set_series(self, series_list: list[CurveSeries], active_id: str | None) -> None:
        self._series = series_list
        self._active_series_id = active_id
        self.update()

    def set_tool(self, tool: ToolMode) -> None:
        self._tool = tool
        self._exclude_drag_start = None
        self._exclude_drag_cur = None
        self._dragging_pin = None
        self._dragging_pt = None
        self._erasing = False
        self._update_cursor_shape()
        self.update()

    def set_overlay_flags(self, show_box: bool, show_exclusions: bool) -> None:
        self._show_plot_box = show_box
        self._show_exclusions = show_exclusions
        self.update()

    def zoom_level(self) -> float:
        return self._zoom

    def fit_to_view(self) -> None:
        if self._pixmap is None:
            return
        iw, ih = self._pixmap.width(), self._pixmap.height()
        vw, vh = max(1, self.width() - 48), max(1, self.height() - 48)
        self._zoom = min(vw / max(1, iw), vh / max(1, ih))
        self._zoom = float(np.clip(self._zoom, 0.1, 24.0))
        self._offset = QPointF(
            0.5 * (self.width() - iw * self._zoom),
            0.5 * (self.height() - ih * self._zoom),
        )
        self.zoomChanged.emit(self._zoom)
        self.update()

    def zoom_100(self) -> None:
        if self._pixmap is None:
            return
        iw, ih = self._pixmap.width(), self._pixmap.height()
        self._zoom = 1.0
        self._offset = QPointF(
            0.5 * (self.width() - iw),
            0.5 * (self.height() - ih),
        )
        self.zoomChanged.emit(self._zoom)
        self.update()

    def zoom_by(self, factor: float, anchor_widget: QPointF | None = None) -> None:
        if self._pixmap is None:
            return
        if anchor_widget is None:
            anchor_widget = QPointF(self.width() * 0.5, self.height() * 0.5)
        old_zoom = self._zoom
        new_zoom = float(np.clip(old_zoom * factor, 0.12, 32.0))
        if abs(new_zoom - old_zoom) < 1e-6:
            return
        img_pt = self.widget_to_image(anchor_widget)
        self._zoom = new_zoom
        self._offset = QPointF(
            anchor_widget.x() - img_pt[0] * new_zoom,
            anchor_widget.y() - img_pt[1] * new_zoom,
        )
        self.zoomChanged.emit(self._zoom)
        self.update()

    # --- Coordinate conversions ---

    def image_to_widget(self, ix: float, iy: float) -> QPointF:
        return QPointF(ix * self._zoom + self._offset.x(), iy * self._zoom + self._offset.y())

    def widget_to_image(self, pt: QPointF) -> tuple[float, float]:
        return ((pt.x() - self._offset.x()) / self._zoom, (pt.y() - self._offset.y()) / self._zoom)

    def _update_cursor_shape(self) -> None:
        if self._panning or self._space_down or self._tool == "pan":
            self.setCursor(Qt.CursorShape.OpenHandCursor if not self._panning else Qt.CursorShape.ClosedHandCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)

    # --- Hit tests ---

    def _hit_calibration_pin(self, pos: QPointF, radius: float = 11.0) -> str | None:
        pins = [
            ("x1", self._calibration.x1_px),
            ("x2", self._calibration.x2_px),
            ("y1", self._calibration.y1_px),
            ("y2", self._calibration.y2_px),
        ]
        best_name = None
        best_d = radius
        for name, coord in pins:
            if coord is None:
                continue
            wp = self.image_to_widget(coord[0], coord[1])
            d = math.hypot(pos.x() - wp.x(), pos.y() - wp.y())
            if d <= best_d:
                best_d = d
                best_name = name
        return best_name

    def _hit_active_point(self, pos: QPointF, radius: float = 9.0) -> tuple[str, int] | None:
        if not self._active_series_id:
            return None
        for s in self._series:
            if s.id != self._active_series_id or not s.visible:
                continue
            best_i = -1
            best_d = radius
            for i, pt in enumerate(s.points):
                wp = self.image_to_widget(pt.px_x, pt.px_y)
                d = math.hypot(pos.x() - wp.x(), pos.y() - wp.y())
                if d <= best_d:
                    best_d = d
                    best_i = i
            if best_i >= 0:
                return (s.id, best_i)
        return None

    def _hit_exclusion_box(self, ix: float, iy: float) -> int | None:
        if self._analysis is None:
            return None
        for idx in range(len(self._analysis.exclusions) - 1, -1, -1):
            box = self._analysis.exclusions[idx]
            if box.enabled and box.contains(ix, iy):
                return idx
        return None

    # --- Drag & Drop ---

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            local = urls[0].toLocalFile()
            if local:
                self.fileDropped.emit(local)

    # --- Keyboard & Mouse Events ---

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = True
            self._update_cursor_shape()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = False
            self._update_cursor_shape()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self._pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        self.zoom_by(factor, event.position())

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.setFocus()
        pos = event.position()

        # Empty state actions
        if self._pixmap is None:
            if event.button() == Qt.MouseButton.LeftButton:
                if self._empty_open_rect.contains(pos):
                    self.requestOpenFile.emit()
                elif self._empty_demo_rect.contains(pos):
                    self.requestLoadDemo.emit()
            return

        # Middle button or Space+Left or Pan tool -> Pan
        if (
            event.button() == Qt.MouseButton.MiddleButton
            or (event.button() == Qt.MouseButton.LeftButton and (self._space_down or self._tool == "pan"))
        ):
            self._panning = True
            self._pan_last = pos
            self._update_cursor_shape()
            return

        ix, iy = self.widget_to_image(pos)
        iw, ih = self._pixmap.width(), self._pixmap.height()
        in_image = 0.0 <= ix <= iw and 0.0 <= iy <= ih

        # Right-click context actions
        if event.button() == Qt.MouseButton.RightButton:
            if self._tool == "exclude":
                box_i = self._hit_exclusion_box(ix, iy)
                if box_i is not None:
                    self.exclusionRemoved.emit(box_i)
                    return
            hit_pt = self._hit_active_point(pos, radius=10.0)
            if hit_pt is not None:
                self.pointDeleted.emit(hit_pt[0], hit_pt[1])
                return
            # Right-click on exclusion box even in trace mode removes it for instant frictionless control!
            if self._show_exclusions:
                box_i = self._hit_exclusion_box(ix, iy)
                if box_i is not None:
                    self.exclusionRemoved.emit(box_i)
                    return
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        # Allow dragging calibration pins directly whenever clicked accurately in calibrate mode
        if self._tool == "calibrate":
            pin = self._hit_calibration_pin(pos)
            if pin is not None:
                self._dragging_pin = pin
                return
            if in_image:
                sx, sy = self._maybe_snap(ix, iy, event.modifiers())
                next_pin = self._next_missing_pin()
                self.calibrationPinChanged.emit(next_pin, sx, sy)
                self._dragging_pin = next_pin
            return

        if self._tool == "trace":
            # Also allow grabbing calibration pin if clicked right on top of it with Alt
            if not in_image:
                return
            append_shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.curveSeedClicked.emit(ix, iy, append_shift)
            return

        if self._tool == "scatter":
            if in_image:
                self.scatterSeedClicked.emit(ix, iy)
            return

        if self._tool == "manual":
            hit_pt = self._hit_active_point(pos, radius=9.0)
            if hit_pt is not None:
                self._dragging_pt = hit_pt
                return
            if in_image:
                self.manualPointAdded.emit(ix, iy)
            return

        if self._tool == "exclude":
            if in_image:
                self._exclude_drag_start = (ix, iy)
                self._exclude_drag_cur = (ix, iy)
                self.update()
            return

        if self._tool == "erase":
            self._erasing = True
            self.pointsErased.emit(ix, iy, self._eraser_radius_screen / self._zoom)
            return

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position()
        self._cursor_widget = pos

        if self._pixmap is None:
            return

        if self._panning:
            delta = pos - self._pan_last
            self._offset += delta
            self._pan_last = pos
            self.update()
            return

        ix, iy = self.widget_to_image(pos)
        self._cursor_img = (ix, iy)
        self.cursorMoved.emit(ix, iy)

        if self._dragging_pin is not None:
            iw, ih = self._pixmap.width(), self._pixmap.height()
            cx = float(np.clip(ix, 0.0, iw))
            cy = float(np.clip(iy, 0.0, ih))
            sx, sy = self._maybe_snap(cx, cy, event.modifiers())
            self.calibrationPinChanged.emit(self._dragging_pin, sx, sy)
            return

        if self._dragging_pt is not None:
            iw, ih = self._pixmap.width(), self._pixmap.height()
            cx = float(np.clip(ix, 0.0, iw))
            cy = float(np.clip(iy, 0.0, ih))
            self.manualPointMoved.emit(self._dragging_pt[0], self._dragging_pt[1], cx, cy)
            return

        if self._exclude_drag_start is not None:
            self._exclude_drag_cur = (ix, iy)
            self.update()
            return

        if self._erasing:
            self.pointsErased.emit(ix, iy, self._eraser_radius_screen / self._zoom)
            self.update()
            return

        if self._tool in ("erase", "trace", "calibrate", "manual"):
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._panning:
            self._panning = False
            self._update_cursor_shape()
            return
        if self._dragging_pin is not None:
            self._dragging_pin = None
            return
        if self._dragging_pt is not None:
            self._dragging_pt = None
            return
        if self._exclude_drag_start is not None and self._exclude_drag_cur is not None:
            x0, y0 = self._exclude_drag_start
            x1, y1 = self._exclude_drag_cur
            self._exclude_drag_start = None
            self._exclude_drag_cur = None
            if abs(x1 - x0) >= 6 and abs(y1 - y0) >= 6:
                self.exclusionAdded.emit(
                    int(min(x0, x1)),
                    int(min(y0, y1)),
                    int(max(x0, x1)),
                    int(max(y0, y1)),
                )
            self.update()
            return
        if self._erasing:
            self._erasing = False
            self.update()

    def _maybe_snap(self, ix: float, iy: float, modifiers: Qt.KeyboardModifier) -> tuple[float, float]:
        if modifiers & Qt.KeyboardModifier.AltModifier:
            return (ix, iy)
        bounds = self._analysis.bounds if self._analysis else None
        snap_img_radius = 8.0 / max(self._zoom, 0.25)
        return snap_point_to_spines(ix, iy, bounds, snap_radius_px=snap_img_radius)

    def _next_missing_pin(self) -> str:
        if self._calibration.x1_px is None:
            return "x1"
        if self._calibration.x2_px is None:
            return "x2"
        if self._calibration.y1_px is None:
            return "y1"
        if self._calibration.y2_px is None:
            return "y2"
        return "x1"

    # --- Painting ---

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()

        # Matte charcoal drafting board background
        p.fillRect(0, 0, w, h, QColor(Palette.BOARD))

        # Subtle architectural cross-dot drafting ticks on empty board
        p.setPen(QPen(QColor(Palette.BOARD_GRID), 1))
        step = 28
        for gx in range(step, w, step):
            for gy in range(step, h, step):
                p.drawPoint(gx, gy)

        if self._pixmap is None:
            self._paint_empty_state(p, w, h)
            p.end()
            return

        # Draw plot image crisply (nearest-neighbor when zoomed >= 3x so real pixels stay razor sharp!)
        iw, ih = self._pixmap.width(), self._pixmap.height()
        dest = QRectF(self._offset.x(), self._offset.y(), iw * self._zoom, ih * self._zoom)

        # Stark 1px outer frame around the image
        p.setPen(QPen(QColor("#3E3E3A"), 1))
        p.drawRect(QRectF(dest.x() - 1, dest.y() - 1, dest.width() + 1, dest.height() + 1))

        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 2.8)
        p.drawPixmap(dest, self._pixmap, QRectF(0, 0, iw, ih))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)

        # Sub-pixel grid when zoomed >= 8x
        if self._zoom >= 8.0:
            self._paint_pixel_grid(p, iw, ih)

        # Auto-detected Plot Box overlay
        if self._analysis is not None and self._show_plot_box:
            self._paint_plot_bounds(p)

        # Auto & Manual Exclusion boxes (diagonal drafting hatch!)
        if self._analysis is not None and self._show_exclusions:
            self._paint_exclusions(p)

        # Live exclusion drag rectangle
        if self._exclude_drag_start and self._exclude_drag_cur:
            p0 = self.image_to_widget(*self._exclude_drag_start)
            p1 = self.image_to_widget(*self._exclude_drag_cur)
            rx = QRectF(min(p0.x(), p1.x()), min(p0.y(), p1.y()), abs(p1.x() - p0.x()), abs(p1.y() - p0.y()))
            p.setPen(QPen(QColor(Palette.VERMILION), 1.5))
            p.fillRect(rx, QColor(209, 56, 21, 35))
            p.drawRect(rx)

        # Extracted curves & points
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._paint_series(p)

        # Calibration pins
        self._paint_calibration_pins(p)

        # Square eraser cursor preview
        if self._tool == "erase" and self._cursor_img is not None:
            r = self._eraser_radius_screen
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            p.setPen(QPen(QColor(Palette.VERMILION), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(QColor(209, 56, 21, 28))
            p.drawRect(QRectF(self._cursor_widget.x() - r, self._cursor_widget.y() - r, 2 * r, 2 * r))

        p.end()

    def _paint_empty_state(self, p: QPainter, w: int, h: int) -> None:
        box_w, box_h = min(440, w - 60), 210
        bx = 0.5 * (w - box_w)
        by = 0.5 * (h - box_h)
        rect = QRectF(bx, by, box_w, box_h)

        p.fillRect(rect, QColor("#22221F"))
        p.setPen(QPen(QColor("#43423C"), 1))
        p.drawRect(rect)

        # Crisp vermilion corner registration ticks (architectural blueprint style)
        p.setPen(QPen(QColor(Palette.VERMILION), 2))
        t = 10
        p.drawLine(QPointF(bx, by), QPointF(bx + t, by))
        p.drawLine(QPointF(bx, by), QPointF(bx, by + t))
        p.drawLine(QPointF(bx + box_w, by), QPointF(bx + box_w - t, by))
        p.drawLine(QPointF(bx + box_w, by), QPointF(bx + box_w, by + t))
        p.drawLine(QPointF(bx, by + box_h), QPointF(bx + t, by + box_h))
        p.drawLine(QPointF(bx, by + box_h), QPointF(bx, by + box_h - t))
        p.drawLine(QPointF(bx + box_w, by + box_h), QPointF(bx + box_w - t, by + box_h))
        p.drawLine(QPointF(bx + box_w, by + box_h), QPointF(bx + box_w, by + box_h - t))

        p.setPen(QColor(Palette.ALABASTER))
        p.setFont(mono_font(12, bold=True))
        p.drawText(QRectF(bx, by + 32, box_w, 24), Qt.AlignmentFlag.AlignCenter, "DROP PLOT IMAGE OR PRESS CTRL+V")

        p.setPen(QColor("#9C988D"))
        p.setFont(mono_font(8))
        p.drawText(
            QRectF(bx + 20, by + 64, box_w - 40, 36),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            "PNG · JPG · TIFF · BMP · WEBP\nAUTO PLOT-BOX · AUTO LEGEND REJECTION · 1-CLICK CURVE TRACE",
        )

        # Two crisp flat square buttons inside empty state
        btn_w, btn_h = 152, 34
        gap = 12
        start_x = bx + 0.5 * (box_w - (2 * btn_w + gap))
        btn_y = by + 132

        self._empty_open_rect = QRectF(start_x, btn_y, btn_w, btn_h)
        self._empty_demo_rect = QRectF(start_x + btn_w + gap, btn_y, btn_w, btn_h)

        p.fillRect(self._empty_open_rect, QColor(Palette.VERMILION))
        p.setPen(QColor(Palette.ALABASTER))
        p.setFont(mono_font(9, bold=True))
        p.drawText(self._empty_open_rect, Qt.AlignmentFlag.AlignCenter, "OPEN IMAGE")

        p.fillRect(self._empty_demo_rect, QColor("#2D2D29"))
        p.setPen(QPen(QColor("#66645C"), 1))
        p.drawRect(self._empty_demo_rect)
        p.setPen(QColor(Palette.ALABASTER))
        p.drawText(self._empty_demo_rect, Qt.AlignmentFlag.AlignCenter, "LOAD DEMO PLOT")

    def _paint_pixel_grid(self, p: QPainter, iw: int, ih: int) -> None:
        top_left = self.widget_to_image(QPointF(0, 0))
        bot_right = self.widget_to_image(QPointF(self.width(), self.height()))
        x0 = max(0, int(math.floor(top_left[0])))
        x1 = min(iw, int(math.ceil(bot_right[0])))
        y0 = max(0, int(math.floor(top_left[1])))
        y1 = min(ih, int(math.ceil(bot_right[1])))
        p.setPen(QPen(QColor(0, 0, 0, 45), 1))
        for ix in range(x0, x1 + 1):
            sx = ix * self._zoom + self._offset.x()
            p.drawLine(QPointF(sx, y0 * self._zoom + self._offset.y()), QPointF(sx, y1 * self._zoom + self._offset.y()))
        for iy in range(y0, y1 + 1):
            sy = iy * self._zoom + self._offset.y()
            p.drawLine(QPointF(x0 * self._zoom + self._offset.x(), sy), QPointF(x1 * self._zoom + self._offset.x(), sy))

    def _paint_plot_bounds(self, p: QPainter) -> None:
        b = self._analysis.bounds
        tl = self.image_to_widget(b.spine_left, b.spine_top)
        br = self.image_to_widget(b.spine_right, b.spine_bottom)
        rect = QRectF(tl, br)
        pen = QPen(QColor(Palette.VERDIGRIS), 1.2, Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(rect)

        # Tiny mono tag above top-right corner of plot box (keeps top-left Y2 pin & plot title clear!)
        tag_rect = QRectF(br.x() - 78, max(0.0, tl.y() - 16), 78, 15)
        p.fillRect(tag_rect, QColor(Palette.VERDIGRIS))
        p.setPen(QColor(Palette.ALABASTER))
        p.setFont(mono_font(7, bold=True))
        tag_txt = "PLOT FRAME" if b.is_auto else "PLOT AREA"
        p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag_txt)

    def _paint_exclusions(self, p: QPainter) -> None:
        for box in self._analysis.exclusions:
            if not box.enabled:
                continue
            tl = self.image_to_widget(box.x_min, box.y_min)
            br = self.image_to_widget(box.x_max, box.y_max)
            rect = QRectF(tl, br)

            # Diagonal architectural hatching (BDiagPattern) in muted vermilion
            hatch = QBrush(QColor(209, 56, 21, 95), Qt.BrushStyle.BDiagPattern)
            p.fillRect(rect, QColor(209, 56, 21, 18))
            p.fillRect(rect, hatch)
            p.setPen(QPen(QColor(Palette.VERMILION), 1.0))
            p.drawRect(rect)

            tag = f"EXCL · {box.label}"
            tw = max(72, len(tag) * 6 + 10)
            tag_rect = QRectF(tl.x(), max(0.0, tl.y() - 15), tw, 14)
            p.fillRect(tag_rect, QColor(Palette.VERMILION))
            p.setPen(QColor(Palette.ALABASTER))
            p.setFont(mono_font(7, bold=True))
            p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag)

    def _paint_series(self, p: QPainter) -> None:
        for s in self._series:
            if not s.visible or not s.points:
                continue
            is_active = s.id == self._active_series_id
            col = QColor(*s.color_rgb)
            # If series color is very dark, use high-contrast vermilion/white casing so dots pop cleanly
            lum = 0.299 * s.color_rgb[0] + 0.587 * s.color_rgb[1] + 0.114 * s.color_rgb[2]
            stroke_col = QColor(Palette.VERMILION) if (lum < 45 and is_active) else col

            wpts = [self.image_to_widget(pt.px_x, pt.px_y) for pt in s.points]

            # Connecting trace line (for non-scatter series; skip giant occluded jumps across legend boxes)
            if s.kind != "scatter" and len(wpts) >= 2:
                segs = []
                for i in range(len(wpts) - 1):
                    dx_img = abs(s.points[i + 1].px_x - s.points[i].px_x)
                    if dx_img <= 55.0:
                        segs.append((wpts[i], wpts[i + 1]))
                if is_active:
                    p.setPen(QPen(QColor(255, 255, 255, 175), 3.0))
                    for a, b in segs:
                        p.drawLine(a, b)
                line_pen = QPen(stroke_col, 1.8 if is_active else 1.2)
                p.setPen(line_pen)
                for a, b in segs:
                    p.drawLine(a, b)

            # Crisp square data nodes (strict 0px corners!)
            half = 3.2 if is_active else 2.4
            for wp in wpts:
                r = QRectF(wp.x() - half, wp.y() - half, 2 * half, 2 * half)
                p.setPen(QPen(QColor("#FFFFFF") if lum < 110 else QColor(Palette.INK), 1.0))
                p.setBrush(stroke_col if is_active else QColor(Palette.ALABASTER))
                p.drawRect(r)

    def _paint_calibration_pins(self, p: QPainter) -> None:
        pins = [
            ("X1", self._calibration.x1_px, Palette.VERMILION),
            ("X2", self._calibration.x2_px, Palette.VERMILION),
            ("Y1", self._calibration.y1_px, Palette.VERDIGRIS),
            ("Y2", self._calibration.y2_px, Palette.VERDIGRIS),
        ]

        # Subtle connecting axis calibration vectors when X1-X2 or Y1-Y2 are placed
        if self._calibration.x1_px and self._calibration.x2_px:
            p.setPen(QPen(QColor(209, 56, 21, 120), 1.0, Qt.PenStyle.DotLine))
            p.drawLine(
                self.image_to_widget(*self._calibration.x1_px),
                self.image_to_widget(*self._calibration.x2_px),
            )
        if self._calibration.y1_px and self._calibration.y2_px:
            p.setPen(QPen(QColor(14, 110, 88, 120), 1.0, Qt.PenStyle.DotLine))
            p.drawLine(
                self.image_to_widget(*self._calibration.y1_px),
                self.image_to_widget(*self._calibration.y2_px),
            )

        # Offset labels slightly if X1 and Y1 share exact same origin corner!
        same_origin = (
            self._calibration.x1_px is not None
            and self._calibration.y1_px is not None
            and math.hypot(
                self._calibration.x1_px[0] - self._calibration.y1_px[0],
                self._calibration.x1_px[1] - self._calibration.y1_px[1],
            )
            < 3.0
        )

        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        for label, coord, hex_col in pins:
            if coord is None:
                continue
            wp = self.image_to_widget(coord[0], coord[1])
            col = QColor(hex_col)

            # High-contrast white hairline backing + sharp crosshair
            p.setPen(QPen(QColor("#FFFFFF"), 3.0))
            p.drawLine(QPointF(wp.x() - 10, wp.y()), QPointF(wp.x() + 10, wp.y()))
            p.drawLine(QPointF(wp.x(), wp.y() - 10), QPointF(wp.x(), wp.y() + 10))

            p.setPen(QPen(col, 1.5))
            p.drawLine(QPointF(wp.x() - 10, wp.y()), QPointF(wp.x() + 10, wp.y()))
            p.drawLine(QPointF(wp.x(), wp.y() - 10), QPointF(wp.x(), wp.y() + 10))
            p.setBrush(col)
            p.drawRect(QRectF(wp.x() - 2.5, wp.y() - 2.5, 5.0, 5.0))

            # Sharp square tag positioned cleanly outside axes to avoid overlapping titles or other pins
            if label.startswith("Y"):
                dx_off = -30.0
                dy_off = -7.5
            else:
                dx_off = 6.0 if label == "X1" else -28.0
                dy_off = 7.0
            tag_rect = QRectF(wp.x() + dx_off, wp.y() + dy_off, 22, 15)
            p.fillRect(tag_rect, col)
            p.setPen(QColor(Palette.ALABASTER))
            p.setFont(mono_font(7, bold=True))
            p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, label)
