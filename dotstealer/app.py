"""Application entrypoint for dotstealer."""

from __future__ import annotations

import sys
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from . import __app_name__, __version__
from .resources import asset_path
from .ui.main_window import MainWindow
from .ui.theme import build_stylesheet, load_bundled_fonts


def main(argv: list[str] | None = None) -> int:
    args = sys.argv if argv is None else argv
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(args)
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")

    sans, mono = load_bundled_fonts(app)
    app.setStyleSheet(build_stylesheet(sans=sans, mono=mono))

    if sys.platform == "darwin":
        png_file = asset_path("icon.png")
        if png_file.exists():
            app.setWindowIcon(QIcon(str(png_file)))
    else:
        icon_file = asset_path("icon.ico")
        if icon_file.exists():
            app.setWindowIcon(QIcon(str(icon_file)))
        else:
            png_file = asset_path("icon.png")
            if png_file.exists():
                app.setWindowIcon(QIcon(str(png_file)))

    # Ignore macOS LaunchServices -psn_* flags and CLI switches when checking for initial file
    initial_file = next((a for a in args[1:] if not a.startswith("-")), None)
    window = MainWindow(initial_file=initial_file)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
