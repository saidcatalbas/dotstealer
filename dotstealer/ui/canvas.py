"""High-precision multi-subplot drafting canvas for dotstealer.

Supports:
- Multi-subplot rendering with clickable P1..PN badges and double-click focus zoom
- Sub-pixel cursor-centered zoom, zoom-to-box [Z], and Space/Middle-click pan
- Precision calibrated caliper ruler [M] (ΔX, ΔY, slope, distance)
- Box ROI local curve tracing [C]
- Custom subplot drawing & removal [B]
- Hatched legend exclusion overlays, magnetic-snap calibration pins, square eraser brush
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
from ..core.models import PlotBounds, SubplotContext
from .i18n import LangCode, tr
from .theme import Palette, mono_font

ToolMode = Literal[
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

DotStyle = Literal["white", "transparent"]


class PlotCanvasWidget(QWidget):
    """Interactive multi-subplot scientific drafting viewport."""

    cursorMoved = Signal(float, float)
    curveSeedClicked = Signal(float, float, bool)  # x, y, append_shift
    scatterSeedClicked = Signal(float, float)
    boxTraceRequested = Signal(int, int, int, int)
    manualPointAdded = Signal(float, float)
    manualPointMoved = Signal(str, int, float, float)
    pointDeleted = Signal(str, int)
    pointsErased = Signal(float, float, float)
    calibrationPinChanged = Signal(str, float, float)
    exclusionAdded = Signal(int, int, int, int)
    exclusionRemoved = Signal(int)
    subplotSelected = Signal(str)
    subplotFocusRequested = Signal(str)
    subplotAdded = Signal(int, int, int, int)
    subplotRemoved = Signal(str)
    measurementUpdated = Signal(str)
    fileDropped = Signal(str)
    zoomChanged = Signal(float)
    requestOpenFile = Signal()
    requestLoadDemo = Signal()
    requestLoadDemoMulti = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAcceptDrops(True)

        self._lang: LangCode = "en"
        self._rgb: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self._subplots: list[SubplotContext] = []
        self._active_subplot_id: str | None = None
        self._active_transform: CalibrationTransform | None = None

        self._tool: ToolMode = "trace"
        self._dot_style: DotStyle = "white"
        self._show_plot_box: bool = True
        self._show_exclusions: bool = True

        self._zoom: float = 1.0
        self._offset = QPointF(40.0, 40.0)

        # Interaction states
        self._space_down: bool = False
        self._panning: bool = False
        self._pan_last = QPointF()
        self._cursor_widget = QPointF(-100.0, -100.0)
        self._cursor_img: tuple[float, float] | None = None

        self._dragging_pin: str | None = None
        self._dragging_pt: tuple[str, int] | None = None
        self._drag_rect_start: tuple[float, float] | None = None
        self._drag_rect_cur: tuple[float, float] | None = None
        self._erasing: bool = False
        self._eraser_radius_screen: float = 16.0

        # Active caliper measurement segment in image coords
        self._measure_start: tuple[float, float] | None = None
        self._measure_end: tuple[float, float] | None = None
        self._measuring: bool = False

        # Hit rectangles for clickable canvas badges and empty-state buttons
        self._subplot_badge_rects: list[tuple[str, QRectF]] = []
        self._empty_open_rect = QRectF()
        self._empty_demo_rect = QRectF()
        self._empty_demo8_rect = QRectF()

    # --- Public state setters ---

    def set_language(self, lang: LangCode) -> None:
        self._lang = lang
        self.update()

    def set_image(self, rgb: np.ndarray | None) -> None:
        self._rgb = rgb
        self._measure_start = None
        self._measure_end = None
        self._measuring = False
        if rgb is None:
            self._pixmap = None
            self._subplots = []
            self._active_subplot_id = None
            self._active_transform = None
        else:
            h, w = rgb.shape[:2]
            contiguous = np.ascontiguousarray(rgb, dtype=np.uint8)
            qimg = QImage(contiguous.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(qimg)
            self.fit_to_view()
        self.update()

    def set_subplots(
        self,
        subplots: list[SubplotContext],
        active_subplot_id: str | None,
        active_transform: CalibrationTransform | None,
    ) -> None:
        self._subplots = subplots
        self._active_subplot_id = active_subplot_id
        self._active_transform = active_transform
        self.update()

    def _active_subplot(self) -> SubplotContext | None:
        for sp in self._subplots:
            if sp.id == self._active_subplot_id:
                return sp
        return self._subplots[0] if self._subplots else None

    def set_tool(self, tool: ToolMode) -> None:
        self._tool = tool
        self._drag_rect_start = None
        self._drag_rect_cur = None
        self._dragging_pin = None
        self._dragging_pt = None
        self._erasing = False
        self._measuring = False
        if tool != "measure":
            self._measure_start = None
            self._measure_end = None
        self._update_cursor_shape()
        self.update()

    def set_overlay_flags(self, show_box: bool, show_exclusions: bool) -> None:
        self._show_plot_box = show_box
        self._show_exclusions = show_exclusions
        self.update()

    def set_dot_style(self, style: DotStyle) -> None:
        self._dot_style = style
        self.update()

    def zoom_level(self) -> float:
        return self._zoom

    def fit_to_view(self) -> None:
        if self._pixmap is None:
            return
        iw, ih = self._pixmap.width(), self._pixmap.height()
        vw, vh = max(1, self.width() - 48), max(1, self.height() - 48)
        self._zoom = float(np.clip(min(vw / max(1, iw), vh / max(1, ih)), 0.1, 24.0))
        self._offset = QPointF(
            0.5 * (self.width() - iw * self._zoom),
            0.5 * (self.height() - ih * self._zoom),
        )
        self.zoomChanged.emit(self._zoom)
        self.update()

    def zoom_to_rect(self, x0: float, y0: float, x1: float, y1: float, pad_frac: float = 0.14) -> None:
        """Zoom viewport tightly onto an image-space bounding box (e.g., one subplot)."""
        if self._pixmap is None:
            return
        bw = max(16.0, abs(x1 - x0))
        bh = max(16.0, abs(y1 - y0))
        pad_x = bw * pad_frac
        pad_y = bh * pad_frac
        rx0 = min(x0, x1) - pad_x
        ry0 = min(y0, y1) - pad_y
        rw = bw + 2.0 * pad_x
        rh = bh + 2.0 * pad_y

        vw, vh = max(1, self.width() - 24), max(1, self.height() - 24)
        self._zoom = float(np.clip(min(vw / rw, vh / rh), 0.15, 28.0))
        cx = rx0 + 0.5 * rw
        cy = ry0 + 0.5 * rh
        self._offset = QPointF(self.width() * 0.5 - cx * self._zoom, self.height() * 0.5 - cy * self._zoom)
        self.zoomChanged.emit(self._zoom)
        self.update()

    def zoom_100(self) -> None:
        if self._pixmap is None:
            return
        iw, ih = self._pixmap.width(), self._pixmap.height()
        self._zoom = 1.0
        self._offset = QPointF(0.5 * (self.width() - iw), 0.5 * (self.height() - ih))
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

    def _hit_subplot_badge(self, pos: QPointF) -> str | None:
        for sp_id, rect in reversed(self._subplot_badge_rects):
            if rect.contains(pos):
                return sp_id
        return None

    def _hit_subplot_interior(self, ix: float, iy: float) -> str | None:
        hits = [sp for sp in self._subplots if sp.bounds.contains_spine_box(ix, iy, pad=5.0)]
        if not hits:
            return None
        hits.sort(key=lambda sp: sp.bounds.width * sp.bounds.height)
        return hits[0].id

    def _hit_calibration_pin(self, pos: QPointF, radius: float = 11.0) -> str | None:
        sp = self._active_subplot()
        if sp is None:
            return None
        cal = sp.calibration
        pins = [("x1", cal.x1_px), ("x2", cal.x2_px), ("y1", cal.y1_px), ("y2", cal.y2_px)]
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
        sp = self._active_subplot()
        if sp is None or not sp.active_series_id:
            return None
        for s in sp.series:
            if s.id != sp.active_series_id or not s.visible:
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
        sp = self._active_subplot()
        if sp is None:
            return None
        for idx in range(len(sp.exclusions) - 1, -1, -1):
            box = sp.exclusions[idx]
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
        self.zoom_by(1.18 if delta > 0 else (1.0 / 1.18), event.position())

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._pixmap is None:
            return
        pos = event.position()
        badge_sp = self._hit_subplot_badge(pos)
        if badge_sp is not None:
            self.subplotFocusRequested.emit(badge_sp)
            return
        if self._tool == "zoom_box":
            self.fit_to_view()
            return
        if self._tool == "subplot":
            ix, iy = self.widget_to_image(pos)
            sp_id = self._hit_subplot_interior(ix, iy)
            if sp_id is not None:
                self.subplotFocusRequested.emit(sp_id)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.setFocus()
        pos = event.position()

        if self._pixmap is None:
            if event.button() == Qt.MouseButton.LeftButton:
                if self._empty_open_rect.contains(pos):
                    self.requestOpenFile.emit()
                elif self._empty_demo_rect.contains(pos):
                    self.requestLoadDemo.emit()
                elif self._empty_demo8_rect.contains(pos):
                    self.requestLoadDemoMulti.emit()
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

        # Clicking any subplot P# badge switches directly to that subplot
        if event.button() == Qt.MouseButton.LeftButton:
            badge_sp = self._hit_subplot_badge(pos)
            if badge_sp is not None:
                self.subplotSelected.emit(badge_sp)
                return

        ix, iy = self.widget_to_image(pos)
        iw, ih = self._pixmap.width(), self._pixmap.height()
        in_image = 0.0 <= ix <= iw and 0.0 <= iy <= ih

        if event.button() == Qt.MouseButton.RightButton:
            if self._tool == "subplot":
                sp_id = self._hit_subplot_interior(ix, iy)
                if sp_id is not None and len(self._subplots) > 1:
                    self.subplotRemoved.emit(sp_id)
                return
            if self._tool == "exclude":
                box_i = self._hit_exclusion_box(ix, iy)
                if box_i is not None:
                    self.exclusionRemoved.emit(box_i)
                    return
            hit_pt = self._hit_active_point(pos, radius=10.0)
            if hit_pt is not None:
                self.pointDeleted.emit(hit_pt[0], hit_pt[1])
                return
            if self._show_exclusions:
                box_i = self._hit_exclusion_box(ix, iy)
                if box_i is not None:
                    self.exclusionRemoved.emit(box_i)
                    return
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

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

        if self._tool in ("exclude", "box_trace", "zoom_box", "subplot"):
            if in_image:
                self._drag_rect_start = (ix, iy)
                self._drag_rect_cur = (ix, iy)
                self.update()
            return

        if self._tool == "measure":
            if in_image:
                self._measure_start = (ix, iy)
                self._measure_end = (ix, iy)
                self._measuring = True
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

        if self._drag_rect_start is not None:
            self._drag_rect_cur = (ix, iy)
            self.update()
            return

        if self._measuring:
            self._measure_end = (ix, iy)
            self.measurementUpdated.emit(self._format_measurement())
            self.update()
            return

        if self._erasing:
            self.pointsErased.emit(ix, iy, self._eraser_radius_screen / self._zoom)
            self.update()
            return

        if self._tool == "erase":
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
        if self._measuring:
            self._measuring = False
            if self._measure_start and self._measure_end:
                self.measurementUpdated.emit(self._format_measurement())
            self.update()
            return
        if self._drag_rect_start is not None and self._drag_rect_cur is not None:
            x0, y0 = self._drag_rect_start
            x1, y1 = self._drag_rect_cur
            self._drag_rect_start = None
            self._drag_rect_cur = None

            dw, dh = abs(x1 - x0), abs(y1 - y0)
            if self._tool == "subplot":
                if dw < 12 and dh < 12:
                    # Simple click selects existing subplot
                    sp_id = self._hit_subplot_interior(x0, y0)
                    if sp_id is not None:
                        self.subplotSelected.emit(sp_id)
                elif dw >= 24 and dh >= 20:
                    self.subplotAdded.emit(int(min(x0, x1)), int(min(y0, y1)), int(max(x0, x1)), int(max(y0, y1)))
            elif self._tool == "exclude" and dw >= 6 and dh >= 6:
                self.exclusionAdded.emit(int(min(x0, x1)), int(min(y0, y1)), int(max(x0, x1)), int(max(y0, y1)))
            elif self._tool == "box_trace" and dw >= 8 and dh >= 8:
                self.boxTraceRequested.emit(int(min(x0, x1)), int(min(y0, y1)), int(max(x0, x1)), int(max(y0, y1)))
            elif self._tool == "zoom_box" and dw >= 10 and dh >= 10:
                self.zoom_to_rect(x0, y0, x1, y1, pad_frac=0.05)

            self.update()
            return
        if self._erasing:
            self._erasing = False
            self.update()

    def _maybe_snap(self, ix: float, iy: float, modifiers: Qt.KeyboardModifier) -> tuple[float, float]:
        if modifiers & Qt.KeyboardModifier.AltModifier:
            return (ix, iy)
        sp = self._active_subplot()
        bounds = sp.bounds if sp else None
        snap_img_radius = 8.0 / max(self._zoom, 0.25)
        return snap_point_to_spines(ix, iy, bounds, snap_radius_px=snap_img_radius)

    def _next_missing_pin(self) -> str:
        sp = self._active_subplot()
        if sp is None:
            return "x1"
        c = sp.calibration
        if c.x1_px is None:
            return "x1"
        if c.x2_px is None:
            return "x2"
        if c.y1_px is None:
            return "y1"
        if c.y2_px is None:
            return "y2"
        return "x1"

    def _format_measurement(self) -> str:
        if not (self._measure_start and self._measure_end):
            return ""
        x0, y0 = self._measure_start
        x1, y1 = self._measure_end
        if self._active_transform and self._active_transform.is_valid:
            d0 = self._active_transform.pixel_to_data(x0, y0)
            d1 = self._active_transform.pixel_to_data(x1, y1)
            if d0 and d1:
                dx = d1[0] - d0[0]
                dy = d1[1] - d0[1]
                dist = math.hypot(dx, dy)
                slope = f"{dy / dx:.4g}" if abs(dx) > 1e-12 else "∞"
                return f"ΔX={dx:+.5g}  ΔY={dy:+.5g}  SLOPE={slope}  L={dist:.5g}"
        dx_p = x1 - x0
        dy_p = y1 - y0
        return f"ΔPX=({dx_p:+.1f}, {dy_p:+.1f})  DIST={math.hypot(dx_p, dy_p):.1f}px"

    # --- Painting ---

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()

        p.fillRect(0, 0, w, h, QColor(Palette.BOARD))
        p.setPen(QPen(QColor(Palette.BOARD_GRID), 1))
        step = 28
        for gx in range(step, w, step):
            for gy in range(step, h, step):
                p.drawPoint(gx, gy)

        self._subplot_badge_rects.clear()

        if self._pixmap is None:
            self._paint_empty_state(p, w, h)
            p.end()
            return

        iw, ih = self._pixmap.width(), self._pixmap.height()
        dest = QRectF(self._offset.x(), self._offset.y(), iw * self._zoom, ih * self._zoom)

        p.setPen(QPen(QColor("#3E3E3A"), 1))
        p.drawRect(QRectF(dest.x() - 1, dest.y() - 1, dest.width() + 1, dest.height() + 1))

        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 2.8)
        p.drawPixmap(dest, self._pixmap, QRectF(0, 0, iw, ih))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)

        if self._zoom >= 8.0:
            self._paint_pixel_grid(p, iw, ih)

        # Render all subplots (inactive first, active on top!)
        active_sp = self._active_subplot()
        ordered = [sp for sp in self._subplots if sp is not active_sp]
        if active_sp is not None:
            ordered.append(active_sp)

        for sp in ordered:
            is_active = sp is active_sp
            sp_idx = self._subplots.index(sp) + 1
            if self._show_plot_box:
                self._paint_subplot_frame(p, sp, sp_idx, is_active)
            if self._show_exclusions:
                self._paint_exclusions(p, sp, is_active)

            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            self._paint_series(p, sp, is_active)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        if active_sp is not None:
            self._paint_calibration_pins(p, active_sp)

        # Live drag rectangle (Exclude / Box Trace / Zoom Box / Subplot)
        if self._drag_rect_start and self._drag_rect_cur:
            p0 = self.image_to_widget(*self._drag_rect_start)
            p1 = self.image_to_widget(*self._drag_rect_cur)
            rx = QRectF(min(p0.x(), p1.x()), min(p0.y(), p1.y()), abs(p1.x() - p0.x()), abs(p1.y() - p0.y()))
            accent = QColor(Palette.VERDIGRIS if self._tool == "subplot" else Palette.VERMILION)
            pen_style = Qt.PenStyle.DashLine if self._tool in ("box_trace", "zoom_box") else Qt.PenStyle.SolidLine
            p.setPen(QPen(accent, 1.5, pen_style))
            p.fillRect(rx, QColor(accent.red(), accent.green(), accent.blue(), 30))
            p.drawRect(rx)

        # Precision caliper measurement overlay
        if self._measure_start and self._measure_end:
            self._paint_measurement(p)

        # Square eraser cursor preview
        if self._tool == "erase" and self._cursor_img is not None:
            r = self._eraser_radius_screen
            p.setPen(QPen(QColor(Palette.VERMILION), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(QColor(209, 56, 21, 28))
            p.drawRect(QRectF(self._cursor_widget.x() - r, self._cursor_widget.y() - r, 2 * r, 2 * r))

        p.end()

    def _paint_empty_state(self, p: QPainter, w: int, h: int) -> None:
        box_w, box_h = min(540, w - 48), 220
        bx = 0.5 * (w - box_w)
        by = 0.5 * (h - box_h)
        rect = QRectF(bx, by, box_w, box_h)

        p.fillRect(rect, QColor("#22221F"))
        p.setPen(QPen(QColor("#43423C"), 1))
        p.drawRect(rect)

        p.setPen(QPen(QColor(Palette.VERMILION), 2))
        t = 10
        for cx, cy, sx, sy in (
            (bx, by, 1, 1),
            (bx + box_w, by, -1, 1),
            (bx, by + box_h, 1, -1),
            (bx + box_w, by + box_h, -1, -1),
        ):
            p.drawLine(QPointF(cx, cy), QPointF(cx + sx * t, cy))
            p.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * t))

        p.setPen(QColor(Palette.ALABASTER))
        p.setFont(mono_font(12, bold=True))
        p.drawText(QRectF(bx, by + 30, box_w, 24), Qt.AlignmentFlag.AlignCenter, tr(self._lang, "empty_title"))

        p.setPen(QColor("#9C988D"))
        p.setFont(mono_font(8))
        p.drawText(
            QRectF(bx + 20, by + 62, box_w - 40, 42),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            tr(self._lang, "empty_sub"),
        )

        btn_w, btn_h, gap = 148, 34, 10
        total_w = 3 * btn_w + 2 * gap
        start_x = bx + 0.5 * (box_w - total_w)
        btn_y = by + 140

        self._empty_open_rect = QRectF(start_x, btn_y, btn_w, btn_h)
        self._empty_demo_rect = QRectF(start_x + btn_w + gap, btn_y, btn_w, btn_h)
        self._empty_demo8_rect = QRectF(start_x + 2 * (btn_w + gap), btn_y, btn_w, btn_h)

        p.fillRect(self._empty_open_rect, QColor(Palette.VERMILION))
        p.setPen(QColor(Palette.ALABASTER))
        p.setFont(mono_font(8, bold=True))
        p.drawText(self._empty_open_rect, Qt.AlignmentFlag.AlignCenter, tr(self._lang, "empty_open"))

        for r, key in ((self._empty_demo_rect, "empty_demo"), (self._empty_demo8_rect, "empty_demo8")):
            p.fillRect(r, QColor("#2D2D29"))
            p.setPen(QPen(QColor("#66645C"), 1))
            p.drawRect(r)
            p.setPen(QColor(Palette.ALABASTER))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, tr(self._lang, key))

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

    def _paint_subplot_frame(self, p: QPainter, sp: SubplotContext, index_1: int, is_active: bool) -> None:
        b = sp.bounds
        tl = self.image_to_widget(b.spine_left, b.spine_top)
        br = self.image_to_widget(b.spine_right, b.spine_bottom)
        rect = QRectF(tl, br)

        if is_active:
            p.setPen(QPen(QColor(Palette.VERDIGRIS), 1.4, Qt.PenStyle.DashLine))
        else:
            p.setPen(QPen(QColor("#78746B"), 1.0, Qt.PenStyle.DotLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(rect)

        # Clickable top-right subplot badge (double-click focuses!)
        n_ser = len(sp.series)
        if len(self._subplots) > 1:
            tag_txt = f"P{index_1}" + (f" · {n_ser}" if n_ser else "")
        else:
            tag_txt = "PLOT FRAME" if b.is_auto else "PLOT AREA"

        tw = max(36, len(tag_txt) * 6 + 12)
        tag_rect = QRectF(br.x() - tw, max(0.0, tl.y() - 16), tw, 15)
        self._subplot_badge_rects.append((sp.id, tag_rect))

        p.fillRect(tag_rect, QColor(Palette.VERDIGRIS if is_active else "#4B4942"))
        p.setPen(QColor(Palette.ALABASTER))
        p.setFont(mono_font(7, bold=True))
        p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag_txt)

    def _paint_exclusions(self, p: QPainter, sp: SubplotContext, is_active: bool) -> None:
        alpha_h = 95 if is_active else 42
        alpha_f = 18 if is_active else 8
        for box in sp.exclusions:
            if not box.enabled:
                continue
            tl = self.image_to_widget(box.x_min, box.y_min)
            br = self.image_to_widget(box.x_max, box.y_max)
            rect = QRectF(tl, br)

            p.fillRect(rect, QColor(209, 56, 21, alpha_f))
            p.fillRect(rect, QBrush(QColor(209, 56, 21, alpha_h), Qt.BrushStyle.BDiagPattern))
            p.setPen(QPen(QColor(209, 56, 21, 220 if is_active else 110), 1.0))
            p.drawRect(rect)

            if is_active:
                tag = f"EXCL · {box.label}"
                tw = max(68, len(tag) * 6 + 10)
                tag_rect = QRectF(tl.x(), max(0.0, tl.y() - 15), tw, 14)
                p.fillRect(tag_rect, QColor(Palette.VERMILION))
                p.setPen(QColor(Palette.ALABASTER))
                p.setFont(mono_font(7, bold=True))
                p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag)

    def _paint_series(self, p: QPainter, sp: SubplotContext, subplot_active: bool) -> None:
        for s in sp.series:
            if not s.visible or not s.points:
                continue
            is_active = subplot_active and (s.id == sp.active_series_id)
            col = QColor(*s.color_rgb)
            if not subplot_active:
                col.setAlpha(175)
            lum = 0.299 * s.color_rgb[0] + 0.587 * s.color_rgb[1] + 0.114 * s.color_rgb[2]
            stroke_col = QColor(Palette.VERMILION) if (lum < 45 and is_active) else col

            wpts = [self.image_to_widget(pt.px_x, pt.px_y) for pt in s.points]

            if s.kind != "scatter" and len(wpts) >= 2:
                segs = []
                for i in range(len(wpts) - 1):
                    if abs(s.points[i + 1].px_x - s.points[i].px_x) <= 55.0:
                        segs.append((wpts[i], wpts[i + 1]))
                line_col = QColor(stroke_col)
                line_col.setAlpha(155 if is_active else 95)
                p.setPen(QPen(line_col, 1.3 if is_active else 1.0))
                for a, b in segs:
                    p.drawLine(a, b)

            # High-visibility sharp square dots: White or Transparent fill + crisp thin black border
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            half = 3.2 if is_active else (2.5 if subplot_active else 2.0)
            border_pen = QPen(QColor("#000000"), 1.2 if is_active else 1.0)
            fill_brush = QColor("#FFFFFF") if self._dot_style == "white" else Qt.BrushStyle.NoBrush
            p.setPen(border_pen)
            p.setBrush(fill_brush)

            step = 1 if subplot_active else max(1, len(wpts) // 35)
            for wp in wpts[::step]:
                r = QRectF(wp.x() - half, wp.y() - half, 2 * half, 2 * half)
                p.drawRect(r)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    def _paint_calibration_pins(self, p: QPainter, sp: SubplotContext) -> None:
        cal = sp.calibration
        pins = [
            ("X1", cal.x1_px, Palette.VERMILION),
            ("X2", cal.x2_px, Palette.VERMILION),
            ("Y1", cal.y1_px, Palette.VERDIGRIS),
            ("Y2", cal.y2_px, Palette.VERDIGRIS),
        ]

        if cal.x1_px and cal.x2_px:
            p.setPen(QPen(QColor(209, 56, 21, 120), 1.0, Qt.PenStyle.DotLine))
            p.drawLine(self.image_to_widget(*cal.x1_px), self.image_to_widget(*cal.x2_px))
        if cal.y1_px and cal.y2_px:
            p.setPen(QPen(QColor(14, 110, 88, 120), 1.0, Qt.PenStyle.DotLine))
            p.drawLine(self.image_to_widget(*cal.y1_px), self.image_to_widget(*cal.y2_px))

        for label, coord, hex_col in pins:
            if coord is None:
                continue
            wp = self.image_to_widget(coord[0], coord[1])
            col = QColor(hex_col)

            p.setPen(QPen(QColor("#FFFFFF"), 3.0))
            p.drawLine(QPointF(wp.x() - 9, wp.y()), QPointF(wp.x() + 9, wp.y()))
            p.drawLine(QPointF(wp.x(), wp.y() - 9), QPointF(wp.x(), wp.y() + 9))

            p.setPen(QPen(col, 1.5))
            p.drawLine(QPointF(wp.x() - 9, wp.y()), QPointF(wp.x() + 9, wp.y()))
            p.drawLine(QPointF(wp.x(), wp.y() - 9), QPointF(wp.x(), wp.y() + 9))
            p.setBrush(col)
            p.drawRect(QRectF(wp.x() - 2.5, wp.y() - 2.5, 5.0, 5.0))

            if label.startswith("Y"):
                dx_off, dy_off = -30.0, -7.5
            else:
                dx_off = 6.0 if label == "X1" else -28.0
                dy_off = 7.0
            tag_rect = QRectF(wp.x() + dx_off, wp.y() + dy_off, 22, 15)
            p.fillRect(tag_rect, col)
            p.setPen(QColor(Palette.ALABASTER))
            p.setFont(mono_font(7, bold=True))
            p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, label)

    def _paint_measurement(self, p: QPainter) -> None:
        w0 = self.image_to_widget(*self._measure_start)
        w1 = self.image_to_widget(*self._measure_end)

        # Orthogonal ΔX / ΔY reference legs
        corner = QPointF(w1.x(), w0.y())
        p.setPen(QPen(QColor(Palette.SLATE), 1.0, Qt.PenStyle.DashLine))
        p.drawLine(w0, corner)
        p.drawLine(corner, w1)

        # Crisp vermilion hypotenuse
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(QColor("#FFFFFF"), 3.0))
        p.drawLine(w0, w1)
        p.setPen(QPen(QColor(Palette.VERMILION), 1.6))
        p.drawLine(w0, w1)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # Square endpoints
        p.setBrush(QColor(Palette.VERMILION))
        p.setPen(QPen(QColor("#FFFFFF"), 1.0))
        for pt in (w0, w1):
            p.drawRect(QRectF(pt.x() - 3.0, pt.y() - 3.0, 6.0, 6.0))

        # Crisp readout tag at midpoint
        txt = self._format_measurement()
        if txt:
            mid = QPointF(0.5 * (w0.x() + w1.x()), 0.5 * (w0.y() + w1.y()))
            bw = max(140, len(txt) * 6.4 + 16)
            box = QRectF(mid.x() - 0.5 * bw, mid.y() - 26, bw, 20)
            p.fillRect(box, QColor(Palette.INK))
            p.setPen(QPen(QColor(Palette.VERMILION), 1.0))
            p.drawRect(box)
            p.setPen(QColor(Palette.ALABASTER))
            p.setFont(mono_font(8, bold=True))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, txt)
