"""PyInstaller-safe resource path resolution."""

from __future__ import annotations

import sys
from pathlib import Path


def project_root() -> Path:
    """Return bundle root when frozen with PyInstaller, otherwise repo root."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def asset_path(*parts: str) -> Path:
    """Resolve a path inside the bundled assets directory."""
    return project_root() / "assets" / Path(*parts)
