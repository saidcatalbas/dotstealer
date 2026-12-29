"""Data models for dotstealer projects, multi-subplot contexts, calibration, masks, and series."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
import uuid
import numpy as np


@dataclass
class PlotBounds:
    """Pixel bounding box of a detected or user-adjusted plot interior.

    `spine_*` store the exact pixel coordinates of the axis spines (for magnetic
    calibration snapping), whereas `x_min..y_max` are inset slightly inside the
    spines so black axis borders are excluded during curve tracing.
    """

    x_min: int
    y_min: int
    x_max: int
    y_max: int
    spine_left: float
    spine_right: float
    spine_top: float
    spine_bottom: float
    confidence: float = 0.0
    is_auto: bool = True

    @property
    def width(self) -> int:
        return max(1, self.x_max - self.x_min)

    @property
    def height(self) -> int:
        return max(1, self.y_max - self.y_min)

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def contains_spine_box(self, x: float, y: float, pad: float = 4.0) -> bool:
        return (
            (self.spine_left - pad) <= x <= (self.spine_right + pad)
            and (self.spine_top - pad) <= y <= (self.spine_bottom + pad)
        )

    def to_dict(self) -> dict:
        return {
            "x_min": int(self.x_min),
            "y_min": int(self.y_min),
            "x_max": int(self.x_max),
            "y_max": int(self.y_max),
            "spine_left": float(self.spine_left),
            "spine_right": float(self.spine_right),
            "spine_top": float(self.spine_top),
            "spine_bottom": float(self.spine_bottom),
            "confidence": float(self.confidence),
            "is_auto": bool(self.is_auto),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PlotBounds":
        return cls(**d)


@dataclass
class ExclusionBox:
    """Axis-aligned rectangle excluded from automatic tracing (legend, text, inset)."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int
    kind: Literal["legend_box", "legend_frameless", "text", "manual"] = "legend_box"
    label: str = "LEGEND"
    enabled: bool = True

    @property
    def width(self) -> int:
        return max(0, self.x_max - self.x_min)

    @property
    def height(self) -> int:
        return max(0, self.y_max - self.y_min)

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def to_dict(self) -> dict:
        return {
            "x_min": int(self.x_min),
            "y_min": int(self.y_min),
            "x_max": int(self.x_max),
            "y_max": int(self.y_max),
            "kind": self.kind,
            "label": self.label,
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExclusionBox":
        return cls(**d)


@dataclass
class PlotAnalysis:
    """Structural analysis of a single plot / subplot on the image."""

    image_width: int
    image_height: int
    bg_rgb: tuple[int, int, int]
    bg_lab: tuple[float, float, float]
    bounds: PlotBounds
    exclusions: list[ExclusionBox] = field(default_factory=list)
    axis_mask: np.ndarray | None = None
    grid_mask: np.ndarray | None = None
    text_mask: np.ndarray | None = None

    def build_exclusion_mask(self, include_auto: bool = True) -> np.ndarray:
        """Build boolean (H, W) mask of all active exclusion regions."""
        mask = np.zeros((self.image_height, self.image_width), dtype=bool)
        for box in self.exclusions:
            if not box.enabled:
                continue
            if not include_auto and box.kind != "manual":
                continue
            x0 = max(0, min(self.image_width, box.x_min))
            x1 = max(0, min(self.image_width, box.x_max))
            y0 = max(0, min(self.image_height, box.y_min))
            y1 = max(0, min(self.image_height, box.y_max))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = True
        return mask


@dataclass
class AxisCalibration:
    """4-point axis calibration supporting linear/log10 scales and skewed scans."""

    x1_px: tuple[float, float] | None = None
    x2_px: tuple[float, float] | None = None
    y1_px: tuple[float, float] | None = None
    y2_px: tuple[float, float] | None = None
    x1_val: float = 0.0
    x2_val: float = 100.0
    y1_val: float = 0.0
    y2_val: float = 1.0
    x_log: bool = False
    y_log: bool = False

    def is_complete(self) -> bool:
        if None in (self.x1_px, self.x2_px, self.y1_px, self.y2_px):
            return False
        if self.x1_val == self.x2_val or self.y1_val == self.y2_val:
            return False
        if self.x_log and (self.x1_val <= 0 or self.x2_val <= 0):
            return False
        if self.y_log and (self.y1_val <= 0 or self.y2_val <= 0):
            return False
        vx = np.hypot(self.x2_px[0] - self.x1_px[0], self.x2_px[1] - self.x1_px[1])
        vy = np.hypot(self.y2_px[0] - self.y1_px[0], self.y2_px[1] - self.y1_px[1])
        return vx >= 2.0 and vy >= 2.0

    def to_dict(self) -> dict:
        return {
            "x1_px": list(self.x1_px) if self.x1_px else None,
            "x2_px": list(self.x2_px) if self.x2_px else None,
            "y1_px": list(self.y1_px) if self.y1_px else None,
            "y2_px": list(self.y2_px) if self.y2_px else None,
            "x1_val": float(self.x1_val),
            "x2_val": float(self.x2_val),
            "y1_val": float(self.y1_val),
            "y2_val": float(self.y2_val),
            "x_log": bool(self.x_log),
            "y_log": bool(self.y_log),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AxisCalibration":
        return cls(
            x1_px=tuple(d["x1_px"]) if d.get("x1_px") else None,
            x2_px=tuple(d["x2_px"]) if d.get("x2_px") else None,
            y1_px=tuple(d["y1_px"]) if d.get("y1_px") else None,
            y2_px=tuple(d["y2_px"]) if d.get("y2_px") else None,
            x1_val=float(d.get("x1_val", 0.0)),
            x2_val=float(d.get("x2_val", 100.0)),
            y1_val=float(d.get("y1_val", 0.0)),
            y2_val=float(d.get("y2_val", 1.0)),
            x_log=bool(d.get("x_log", False)),
            y_log=bool(d.get("y_log", False)),
        )


@dataclass
class DataPoint:
    """Single digitized point stored in sub-pixel image coordinates."""

    px_x: float
    px_y: float
    source: Literal["traced", "marker", "manual"] = "traced"

    def to_dict(self) -> dict:
        return {
            "px_x": float(self.px_x),
            "px_y": float(self.px_y),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DataPoint":
        return cls(
            px_x=float(d["px_x"]),
            px_y=float(d["px_y"]),
            source=d.get("source", "traced"),
        )


@dataclass
class TraceParams:
    """Controls for direct curve tracing and point resampling."""

    mode: Literal["single_valued", "parametric"] = "single_valued"
    color_tolerance: float = 26.0
    max_gap_px: int = 38
    sampling_mode: Literal["adaptive", "uniform_x", "raw"] = "adaptive"
    target_points: int = 80
    use_auto_exclusions: bool = True
    suppress_gridlines: bool = True
    smooth_centerline: bool = True


@dataclass
class CurveSeries:
    """A named digitized curve or scatter series."""

    id: str
    name: str
    color_rgb: tuple[int, int, int]
    points: list[DataPoint] = field(default_factory=list)
    raw_points: list[tuple[float, float]] = field(default_factory=list)
    visible: bool = True
    kind: Literal["curve", "scatter", "manual"] = "curve"
    seed_px: tuple[float, float] | None = None

    @property
    def color_hex(self) -> str:
        r, g, b = self.color_rgb
        return f"#{r:02X}{g:02X}{b:02X}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "color_rgb": [int(c) for c in self.color_rgb],
            "points": [p.to_dict() for p in self.points],
            "raw_points": [[float(x), float(y)] for x, y in self.raw_points],
            "visible": bool(self.visible),
            "kind": self.kind,
            "seed_px": list(self.seed_px) if self.seed_px else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CurveSeries":
        return cls(
            id=str(d["id"]),
            name=str(d["name"]),
            color_rgb=tuple(int(c) for c in d["color_rgb"]),
            points=[DataPoint.from_dict(p) for p in d.get("points", [])],
            raw_points=[(float(x), float(y)) for x, y in d.get("raw_points", [])],
            visible=bool(d.get("visible", True)),
            kind=d.get("kind", "curve"),
            seed_px=tuple(d["seed_px"]) if d.get("seed_px") else None,
        )


@dataclass
class SubplotContext:
    """Independent subplot panel on a single- or multi-panel figure page.

    Each subplot owns its own detected frame, calibration axes, auto-detected
    legend/text exclusions, gridline mask, and digitized curve series.
    """

    id: str
    name: str
    bounds: PlotBounds
    calibration: AxisCalibration = field(default_factory=AxisCalibration)
    exclusions: list[ExclusionBox] = field(default_factory=list)
    series: list[CurveSeries] = field(default_factory=list)
    active_series_id: str | None = None
    series_counter: int = 0
    bg_rgb: tuple[int, int, int] | None = None
    bg_lab: tuple[float, float, float] | None = None
    axis_mask: np.ndarray | None = None
    grid_mask: np.ndarray | None = None
    text_mask: np.ndarray | None = None

    def to_plot_analysis(
        self,
        image_width: int,
        image_height: int,
        bg_rgb: tuple[int, int, int],
        bg_lab: tuple[float, float, float],
    ) -> PlotAnalysis:
        return PlotAnalysis(
            image_width=image_width,
            image_height=image_height,
            bg_rgb=self.bg_rgb if self.bg_rgb is not None else bg_rgb,
            bg_lab=self.bg_lab if self.bg_lab is not None else bg_lab,
            bounds=self.bounds,
            exclusions=self.exclusions,
            axis_mask=self.axis_mask,
            grid_mask=self.grid_mask,
            text_mask=self.text_mask,
        )

    def get_active_series(self) -> CurveSeries | None:
        for s in self.series:
            if s.id == self.active_series_id:
                return s
        return None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "bounds": self.bounds.to_dict(),
            "calibration": self.calibration.to_dict(),
            "exclusions": [e.to_dict() for e in self.exclusions],
            "series": [s.to_dict() for s in self.series],
            "active_series_id": self.active_series_id,
            "series_counter": int(self.series_counter),
            "bg_rgb": list(self.bg_rgb) if self.bg_rgb is not None else None,
            "bg_lab": list(self.bg_lab) if self.bg_lab is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SubplotContext":
        series = [CurveSeries.from_dict(s) for s in d.get("series", [])]
        return cls(
            id=str(d.get("id") or uuid.uuid4().hex[:8]),
            name=str(d.get("name", "Plot 1")),
            bounds=PlotBounds.from_dict(d["bounds"]),
            calibration=AxisCalibration.from_dict(d.get("calibration", {})),
            exclusions=[ExclusionBox.from_dict(e) for e in d.get("exclusions", [])],
            series=series,
            active_series_id=d.get("active_series_id") or (series[0].id if series else None),
            series_counter=int(d.get("series_counter", len(series))),
            bg_rgb=tuple(int(c) for c in d["bg_rgb"]) if d.get("bg_rgb") else None,
            bg_lab=tuple(float(v) for v in d["bg_lab"]) if d.get("bg_lab") else None,
        )


@dataclass
class PageAnalysis:
    """Full multi-subplot analysis of an entire figure page."""

    image_width: int
    image_height: int
    bg_rgb: tuple[int, int, int]
    bg_lab: tuple[float, float, float]
    subplots: list[SubplotContext] = field(default_factory=list)

    def find_subplot_at(self, px_x: float, px_y: float, pad: float = 4.0) -> SubplotContext | None:
        # Prefer tightest containing subplot if any overlap exists
        hits = [sp for sp in self.subplots if sp.bounds.contains_spine_box(px_x, px_y, pad=pad)]
        if not hits:
            return None
        hits.sort(key=lambda sp: sp.bounds.width * sp.bounds.height)
        return hits[0]
