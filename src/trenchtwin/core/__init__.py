"""Analysis algorithms. Public entry point: :func:`analyze`."""

from __future__ import annotations

from trenchtwin.config import AnalysisConfig
from trenchtwin.model import Analysis, PointCloud


def analyze(cloud: PointCloud, config: AnalysisConfig | None = None) -> Analysis:
    """Run the full pipeline: preprocess, frame, segmentation, geometry, utilities, QA."""
    raise NotImplementedError  # implemented by the core work package


__all__ = ["analyze"]
