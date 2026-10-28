"""Quality checks against configurable thresholds."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import TrenchMetrics
from .utilities import Pipe


@dataclass
class QAConfig:
    min_depth: float = 1.0
    max_depth: float = 3.0
    min_width: float = 0.6
    max_floor_slope_pct: float = 2.0
    min_pipe_cover: float = 0.5
    min_points: int = 1000
    min_pipe_clearance: float = 0.3  # between pipe crown and ground/floor


@dataclass
class QAResult:
    passed: bool
    checks: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "checks": self.checks}


def run_qa(points: np.ndarray, m: TrenchMetrics, pipes: list[Pipe], cfg: QAConfig | None = None) -> QAResult:
    cfg = cfg or QAConfig()
    checks = []

    def add(name: str, ok: bool, value, limit: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "value": round(float(value), 4), "limit": limit})

    add("point_count", len(points) >= cfg.min_points, len(points), f">= {cfg.min_points}")
    add("depth", cfg.min_depth <= m.depth <= cfg.max_depth, m.depth, f"{cfg.min_depth}..{cfg.max_depth} m")
    add("width", m.width >= cfg.min_width, m.width, f">= {cfg.min_width} m")
    add("floor_slope", abs(m.floor_slope_pct) <= cfg.max_floor_slope_pct, m.floor_slope_pct,
        f"|slope| <= {cfg.max_floor_slope_pct} %")
    for i, p in enumerate(pipes):
        add(f"pipe_{i}_cover", p.cover >= cfg.min_pipe_cover, p.cover, f">= {cfg.min_pipe_cover} m")
    return QAResult(all(c["ok"] for c in checks), checks)
