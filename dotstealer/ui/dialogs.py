"""Crisp architectural Info / About dialog for dotstealer."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from .i18n import LangCode, tr
from .theme import Palette, mono_font

CONTACT_EMAIL = "saidcatalbas@gmail.com"
REPO_URL = "https://github.com/saidcatalbas/dotstealer"


class InfoDialog(QDialog):
    """Zero-radius Swiss-instrument About dialog with contact, repository, and no-copyright note."""

    def __init__(self, lang: LangCode = "en", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lang = lang
        self.setWindowTitle(tr(lang, "info_title"))
        self.setModal(True)
        self.setFixedWidth(490)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top stark carbon header strip
        hdr = QFrame()
        hdr.setObjectName("InfoHeader")
        hdr.setStyleSheet(
            f"QFrame#InfoHeader {{ background-color: {Palette.INK}; border-bottom: 2px solid {Palette.VERMILION}; }}"
        )
        hdr_lay = QHBoxLayout(hdr)
        hdr_lay.setContentsMargins(18, 16, 18, 16)

        lbl_brand = QLabel("DOTSTEALER")
        lbl_brand.setFont(mono_font(14, bold=True))
        lbl_brand.setStyleSheet(f"color: {Palette.ALABASTER}; letter-spacing: 2.5px;")
        lbl_ver = QLabel(f"v{__version__}")
        lbl_ver.setFont(mono_font(9, bold=True))
        lbl_ver.setStyleSheet(
            f"background-color: {Palette.VERMILION}; color: {Palette.ALABASTER}; padding: 2px 7px;"
        )
        hdr_lay.addWidget(lbl_brand)
        hdr_lay.addStretch(1)
        hdr_lay.addWidget(lbl_ver)
        root.addWidget(hdr)

        # Body
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        lbl_tag = QLabel(tr(lang, "info_tagline"))
        lbl_tag.setWordWrap(True)
        lbl_tag.setStyleSheet(f"color: {Palette.INK}; font-size: 12px;")
        lay.addWidget(lbl_tag)

        lay.addWidget(self._field_label(tr(lang, "info_ai_hdr")))
        lbl_ai = QLabel(tr(lang, "info_ai_body"))
        lbl_ai.setWordWrap(True)
        lbl_ai.setFont(mono_font(8))
        lbl_ai.setStyleSheet(
            f"background-color: {Palette.ALABASTER}; border: 1px solid {Palette.RULE}; "
            f"padding: 7px 9px; color: {Palette.INK};"
        )
        lay.addWidget(lbl_ai)

        lay.addWidget(self._rule())

        # Contact row
        lay.addWidget(self._field_label(tr(lang, "info_contact")))
        lay.addLayout(self._copyable_row(CONTACT_EMAIL, f"mailto:{CONTACT_EMAIL}"))

        # Repository row
        lay.addWidget(self._field_label(tr(lang, "info_repo")))
        lay.addLayout(self._copyable_row(REPO_URL, REPO_URL))

        lay.addWidget(self._rule())

        # Usage & No-Copyright notice
        lay.addWidget(self._field_label(tr(lang, "info_license_hdr")))
        lbl_lic = QLabel(tr(lang, "info_license_body"))
        lbl_lic.setWordWrap(True)
        lbl_lic.setStyleSheet(
            f"background-color: {Palette.ALABASTER}; border: 1px solid {Palette.RULE}; "
            f"padding: 8px 10px; color: {Palette.INK}; font-size: 11px;"
        )
        lay.addWidget(lbl_lic)

        # Key shortcuts summary
        lay.addWidget(self._field_label(tr(lang, "info_shortcuts_hdr")))
        lbl_sc = QLabel(tr(lang, "info_shortcuts_body"))
        lbl_sc.setWordWrap(True)
        lbl_sc.setFont(mono_font(8))
        lbl_sc.setStyleSheet(f"color: {Palette.SLATE};")
        lay.addWidget(lbl_sc)

        # Bottom close row
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 6, 0, 0)
        btn_row.addStretch(1)
        btn_close = QPushButton(tr(lang, "btn_close"))
        btn_close.setProperty("primary", True)
        btn_close.setFixedWidth(100)
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)

        root.addWidget(body)

    def _rule(self) -> QFrame:
        f = QFrame()
        f.setObjectName("HDivider")
        f.setFrameShape(QFrame.Shape.HLine)
        return f

    def _field_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setFont(mono_font(8, bold=True))
        lbl.setStyleSheet(f"color: {Palette.SLATE}; letter-spacing: 1px;")
        return lbl

    def _copyable_row(self, text: str, open_url: str) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)

        btn_link = QPushButton(text)
        btn_link.setFont(mono_font(9))
        btn_link.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_link.setStyleSheet(
            f"text-align: left; padding: 5px 8px; background-color: {Palette.ALABASTER}; "
            f"border: 1px solid {Palette.RULE}; color: {Palette.INK};"
        )
        btn_link.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(open_url)))
        row.addWidget(btn_link, 1)

        btn_copy = QPushButton(tr(self._lang, "btn_copy"))
        btn_copy.setProperty("mono", True)
        btn_copy.setFixedWidth(84)

        def _do_copy() -> None:
            QApplication.clipboard().setText(text)
            btn_copy.setText(tr(self._lang, "btn_copied"))

        btn_copy.clicked.connect(_do_copy)
        row.addWidget(btn_copy)
        return row
