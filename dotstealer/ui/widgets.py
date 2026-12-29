"""Precision sharp-cornered instrument widgets: Loupe, MiniPlotPreview, SectionHeader."""

from __future__ import annotations

import math
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ..core.calibration import CalibrationTransform
from ..core.exporter import series_calibrated_xy
from ..core.models import CurveSeries
from .i18n import LangCode, tr
from .theme import Palette, mono_font


class SectionHeader(QWidget):
    """Minimal Swiss-style uppercase mono section divider with a crisp 1px rule."""

    def __init__(self, title: str, right_text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 7, 0, 3)
        layout.setSpacing(3)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.lbl_title = QLabel(title.upper())
        self.lbl_title.setFont(mono_font(8, bold=True))
        self.lbl_title.setStyleSheet(f"color: {Palette.SLATE}; letter-spacing: 1px;")
        row.addWidget(self.lbl_title)
        row.addStretch(1)

        self.lbl_right = QLabel(right_text)
        self.lbl_right.setFont(mono_font(8, bold=False))
        self.lbl_right.setStyleSheet(f"color: {Palette.VERDIGRIS};")
        row.addWidget(self.lbl_right)

        rule = QFrame()
        rule.setObjectName("HDivider")
        rule.setFrameShape(QFrame.Shape.HLine)

        layout.addLayout(row)
        layout.addWidget(rule)

    def set_title(self, title: str) -> None:
        self.lbl_title.setText(title.upper())

    def set_right_text(self, text: str, color: str | None = None) -> None:
        self.lbl_right.setText(text)
        if color:
            self.lbl_right.setStyleSheet(f"color: {color};")


class LoupeCanvas(QWidget):
    """Sharp 124x124 1:1 pixel magnifier centered on the current image cursor."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(124, 124)
        self._rgb: np.ndarray | None = None
        self._cx: float = 0.0
        self._cy: float = 0.0
        self._has_pos: bool = False
        self._patch_radius: int = 8
        self._idle_text: str = "10x LOUPE"

    def set_idle_text(self, text: str) -> None:
        self._idle_text = text
        self.update()

    def set_image(self, rgb: np.ndarray | None) -> None:
        self._rgb = rgb
        self._has_pos = False
        self.update()

    def set_cursor(self, px_x: float, px_y: float) -> None:
        self._cx = px_x
        self._cy = px_y
        self._has_pos = True
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()

        p.fillRect(0, 0, w, h, QColor(Palette.BOARD))

        if self._rgb is not None and self._has_pos:
            ih, iw = self._rgb.shape[:2]
            r = self._patch_radius
            grid_n = 2 * r + 1
            cx = int(math.floor(self._cx))
            cy = int(math.floor(self._cy))

            patch = np.full((grid_n, grid_n, 3), 27, dtype=np.uint8)
            src_x0 = max(0, cx - r)
            src_x1 = min(iw, cx + r + 1)
            src_y0 = max(0, cy - r)
            src_y1 = min(ih, cy + r + 1)

            if src_x1 > src_x0 and src_y1 > src_y0:
                dst_x0 = src_x0 - (cx - r)
                dst_y0 = src_y0 - (cy - r)
                patch[
                    dst_y0 : dst_y0 + (src_y1 - src_y0),
                    dst_x0 : dst_x0 + (src_x1 - src_x0),
                ] = self._rgb[src_y0:src_y1, src_x0:src_x1]

            qimg = QImage(patch.data, grid_n, grid_n, grid_n * 3, QImage.Format.Format_RGB888)
            p.drawImage(QRectF(1, 1, w - 2, h - 2), qimg)

            cell = (w - 2) / grid_n
            p.setPen(QPen(QColor(0, 0, 0, 38), 1))
            for i in range(1, grid_n):
                pos = 1 + int(round(i * cell))
                p.drawLine(pos, 1, pos, h - 2)
                p.drawLine(1, pos, w - 2, pos)

            mid_x = 1 + r * cell
            mid_y = 1 + r * cell
            p.setPen(QPen(QColor(Palette.VERMILION), 1))
            p.drawRect(QRectF(mid_x, mid_y, cell, cell))
            cx_px = mid_x + cell * 0.5
            cy_px = mid_y + cell * 0.5
            p.drawLine(QPointF(cx_px, 1), QPointF(cx_px, mid_y - 1))
            p.drawLine(QPointF(cx_px, mid_y + cell + 1), QPointF(cx_px, h - 2))
            p.drawLine(QPointF(1, cy_px), QPointF(mid_x - 1, cy_px))
            p.drawLine(QPointF(mid_x + cell + 1, cy_px), QPointF(w - 2, cy_px))
        else:
            p.setPen(QPen(QColor("#3A3A36"), 1))
            p.drawLine(w // 2, 10, w // 2, h - 10)
            p.drawLine(10, h // 2, w - 10, h // 2)
            p.setPen(QColor(Palette.MUTED))
            p.setFont(mono_font(8))
            p.drawText(QRectF(0, h - 22, w, 16), Qt.AlignmentFlag.AlignCenter, self._idle_text)

        p.setPen(QPen(QColor(Palette.RULE_STRONG), 1))
        p.drawRect(0, 0, w - 1, h - 1)
        p.end()


class PrecisionLoupePanel(QFrame):
    """Top-right fixed precision telemetry block: 10x Loupe + live pixel/data/color readout."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LoupePanel")
        self._lang: LangCode = "en"

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        self.loupe = LoupeCanvas()
        layout.addWidget(self.loupe, 0, Qt.AlignmentFlag.AlignTop)

        info = QVBoxLayout()
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(4)

        self.lbl_head = QLabel("LIVE RETICLE")
        self.lbl_head.setFont(mono_font(8, bold=True))
        self.lbl_head.setStyleSheet(f"color: {Palette.SLATE}; letter-spacing: 1px;")
        info.addWidget(self.lbl_head)

        self.lbl_px = QLabel("PX   — , —")
        self.lbl_px.setFont(mono_font(9))
        info.addWidget(self.lbl_px)

        self.lbl_dx = QLabel("X    —")
        self.lbl_dx.setFont(mono_font(9, bold=True))
        self.lbl_dx.setStyleSheet(f"color: {Palette.VERMILION};")
        info.addWidget(self.lbl_dx)

        self.lbl_dy = QLabel("Y    —")
        self.lbl_dy.setFont(mono_font(9, bold=True))
        self.lbl_dy.setStyleSheet(f"color: {Palette.VERDIGRIS};")
        info.addWidget(self.lbl_dy)

        swatch_row = QHBoxLayout()
        swatch_row.setContentsMargins(0, 4, 0, 0)
        swatch_row.setSpacing(6)
        self.color_chip = QFrame()
        self.color_chip.setFixedSize(16, 16)
        self.color_chip.setStyleSheet(f"background-color: {Palette.ALABASTER}; border: 1px solid {Palette.INK};")
        self.lbl_hex = QLabel("#——")
        self.lbl_hex.setFont(mono_font(9))
        self.lbl_hex.setStyleSheet(f"color: {Palette.SLATE};")
        swatch_row.addWidget(self.color_chip)
        swatch_row.addWidget(self.lbl_hex)
        swatch_row.addStretch(1)
        info.addLayout(swatch_row)

        self.lbl_hint = QLabel("MODE: TRACE")
        self.lbl_hint.setFont(mono_font(8))
        self.lbl_hint.setStyleSheet(f"color: {Palette.SLATE}; padding-top: 2px;")
        info.addWidget(self.lbl_hint)

        info.addStretch(1)
        layout.addLayout(info, 1)

    def set_language(self, lang: LangCode) -> None:
        self._lang = lang
        self.lbl_head.setText(tr(lang, "loupe_head"))
        self.loupe.set_idle_text(tr(lang, "loupe_idle"))

    def set_image(self, rgb: np.ndarray | None) -> None:
        self.loupe.set_image(rgb)
        if rgb is None:
            self.lbl_px.setText("PX   — , —")
            self.lbl_dx.setText("X    —")
            self.lbl_dy.setText("Y    —")
            self.lbl_hex.setText("#——")

    def set_mode_hint(self, text: str) -> None:
        self.lbl_hint.setText(text.upper())

    def update_cursor(
        self,
        px_x: float,
        px_y: float,
        data_xy: tuple[float, float] | None,
        rgb_pixel: tuple[int, int, int] | None,
    ) -> None:
        self.loupe.set_cursor(px_x, px_y)
        self.lbl_px.setText(f"PX {px_x:6.1f}, {px_y:6.1f}")
        if data_xy is not None:
            self.lbl_dx.setText(f"X  {data_xy[0]: .6g}")
            self.lbl_dy.setText(f"Y  {data_xy[1]: .6g}")
        else:
            uncal = tr(self._lang, "loupe_uncal")
            self.lbl_dx.setText(f"X   {uncal}")
            self.lbl_dy.setText(f"Y   {uncal}")
        if rgb_pixel is not None:
            r, g, b = rgb_pixel
            hx = f"#{r:02X}{g:02X}{b:02X}"
            self.color_chip.setStyleSheet(f"background-color: {hx}; border: 1px solid {Palette.INK};")
            self.lbl_hex.setText(f"{hx} ({r},{g},{b})")


class MiniPlotPreview(QWidget):
    """Crisp scientific verification chart rendering extracted calibrated series."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(144)
        self.setMaximumHeight(164)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._series: list[CurveSeries] = []
        self._transform: CalibrationTransform | None = None
        self._active_id: str | None = None
        self._empty_text: str = "NO EXTRACTED DATA"

    def set_empty_text(self, text: str) -> None:
        self._empty_text = text
        self.update()

    def set_data(
        self,
        series_list: list[CurveSeries],
        transform: CalibrationTransform | None,
        active_id: str | None,
    ) -> None:
        self._series = series_list
        self._transform = transform
        self._active_id = active_id
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        p.fillRect(0, 0, w, h, QColor(Palette.ALABASTER))
        p.setPen(QPen(QColor(Palette.RULE), 1))
        p.drawRect(0, 0, w - 1, h - 1)

        pad_l, pad_r, pad_t, pad_b = 46, 12, 12, 24
        pw = max(10, w - pad_l - pad_r)
        ph = max(10, h - pad_t - pad_b)

        x_log = bool(self._transform and self._transform.is_valid and self._transform.cal.x_log)
        y_log = bool(self._transform and self._transform.is_valid and self._transform.cal.y_log)
        calibrated = bool(self._transform and self._transform.is_valid)

        plottable: list[tuple[CurveSeries, np.ndarray]] = []
        all_sx: list[float] = []
        all_sy: list[float] = []

        for s in self._series:
            if not s.visible or not s.points:
                continue
            if self._transform is not None:
                xy = series_calibrated_xy(s, self._transform)
            else:
                xy = [(pt.px_x, -pt.px_y) for pt in s.points]
            pts_mapped = []
            for x, y in xy:
                if x_log and x <= 0:
                    continue
                if y_log and y <= 0:
                    continue
                sx = math.log10(x) if x_log else x
                sy = math.log10(y) if y_log else y
                if math.isfinite(sx) and math.isfinite(sy):
                    pts_mapped.append((sx, sy))
                    all_sx.append(sx)
                    all_sy.append(sy)
            if pts_mapped:
                plottable.append((s, np.asarray(pts_mapped, dtype=np.float64)))

        p.setPen(QPen(QColor(Palette.INK), 1))
        p.drawRect(pad_l, pad_t, pw, ph)

        if not plottable:
            p.setPen(QColor(Palette.MUTED))
            p.setFont(mono_font(8))
            p.drawText(QRectF(pad_l, pad_t, pw, ph), Qt.AlignmentFlag.AlignCenter, self._empty_text)
            p.end()
            return

        xmin, xmax = min(all_sx), max(all_sx)
        ymin, ymax = min(all_sy), max(all_sy)
        if abs(xmax - xmin) < 1e-9:
            xmin -= 0.5
            xmax += 0.5
        if abs(ymax - ymin) < 1e-9:
            ymin -= 0.5
            ymax += 0.5

        dx = (xmax - xmin) * 0.05
        dy = (ymax - ymin) * 0.08
        xmin -= dx
        xmax += dx
        ymin -= dy
        ymax += dy

        p.setPen(QPen(QColor(Palette.INK), 1))
        for t in (0.0, 0.5, 1.0):
            tx = pad_l + t * pw
            ty = pad_t + (1.0 - t) * ph
            p.drawLine(QPointF(tx, pad_t + ph), QPointF(tx, pad_t + ph - 4))
            p.drawLine(QPointF(pad_l, ty), QPointF(pad_l + 4, ty))

        p.setPen(QPen(QColor(Palette.LINEN), 1))
        p.drawLine(QPointF(pad_l + 0.5 * pw, pad_t + 1), QPointF(pad_l + 0.5 * pw, pad_t + ph - 1))
        p.drawLine(QPointF(pad_l + 1, pad_t + 0.5 * ph), QPointF(pad_l + pw - 1, pad_t + 0.5 * ph))

        p.setPen(QColor(Palette.SLATE))
        p.setFont(mono_font(7))
        disp_xmin = 10 ** xmin if x_log else xmin
        disp_xmax = 10 ** xmax if x_log else xmax
        disp_ymin = 10 ** ymin if y_log else ymin
        disp_ymax = 10 ** ymax if y_log else ymax
        p.drawText(QRectF(pad_l - 2, pad_t + ph + 3, 60, 14), Qt.AlignmentFlag.AlignLeft, f"{disp_xmin:.3g}")
        p.drawText(QRectF(pad_l + pw - 60, pad_t + ph + 3, 62, 14), Qt.AlignmentFlag.AlignRight, f"{disp_xmax:.3g}")
        p.drawText(QRectF(2, pad_t - 4, pad_l - 6, 14), Qt.AlignmentFlag.AlignRight, f"{disp_ymax:.3g}")
        p.drawText(QRectF(2, pad_t + ph - 10, pad_l - 6, 14), Qt.AlignmentFlag.AlignRight, f"{disp_ymin:.3g}")

        if not calibrated:
            p.setPen(QColor(Palette.AMBER))
            p.drawText(QRectF(pad_l, pad_t + 2, pw - 4, 12), Qt.AlignmentFlag.AlignRight, "PX SPACE")

        for s, arr in plottable:
            col = QColor(*s.color_rgb)
            is_active = s.id == self._active_id
            width = 1.8 if is_active else 1.2
            p.setPen(QPen(col, width))

            pts_q = [
                QPointF(
                    pad_l + ((sx - xmin) / (xmax - xmin)) * pw,
                    pad_t + (1.0 - (sy - ymin) / (ymax - ymin)) * ph,
                )
                for sx, sy in arr
            ]
            if s.kind != "scatter" and len(pts_q) >= 2:
                for i in range(len(pts_q) - 1):
                    p.drawLine(pts_q[i], pts_q[i + 1])

            p.setBrush(col if is_active else Qt.BrushStyle.NoBrush)
            step = max(1, len(pts_q) // 40) if s.kind != "scatter" else 1
            for pt in pts_q[::step]:
                p.drawRect(QRectF(pt.x() - 1.6, pt.y() - 1.6, 3.2, 3.2))

        p.end()
