"""End-to-end processing of a point cloud into a report."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import exports
from .geometry import compute_metrics
from .qa import QAConfig, run_qa
from .utilities import detect_pipes


def load_points(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".ply":
        lines = p.read_text().splitlines()
        start = lines.index("end_header") + 1
        return np.array([[float(v) for v in l.split()[:3]] for l in lines[start:] if l.strip()])
    return np.loadtxt(p, usecols=(0, 1, 2))


def process(points: np.ndarray, cfg: QAConfig | None = None) -> dict:
    m = compute_metrics(points)
    pipes = detect_pipes(points)
    qa = run_qa(points, m, pipes, cfg)
    return {"points": int(len(points)), "metrics": m.to_dict(),
            "utilities": [p.to_dict() for p in pipes], "qa": qa.to_dict()}


def run_and_export(points: np.ndarray, out_dir: str | Path, cfg: QAConfig | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = process(points, cfg)
    pipes = detect_pipes(points)
    exports.write_report(report, out / "report.json")
    exports.write_ply(points, out / "cloud.ply")
    y = (float(points[:, 1].min()), float(points[:, 1].max()))
    (out / "utilities.geojson").write_text(__import__("json").dumps(exports.pipes_geojson(pipes, y), indent=2))
    return report
