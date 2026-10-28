"""Analysis algorithms. Public entry point: :func:`analyze`."""

from __future__ import annotations

from trenchtwin.config import AnalysisConfig
from trenchtwin.core._pipeline import AnalysisError, run_pipeline
from trenchtwin.model import Analysis, PointCloud


def analyze(cloud: PointCloud, config: AnalysisConfig | None = None) -> Analysis:
    """Run the full pipeline: preprocess, frame, segmentation, geometry, utilities, QA.

    Args:
        cloud: Local-coordinate point cloud (any yaw, any UTM-like offset via cloud.offset).
        config: Analysis and QA parameters. ``None`` uses the defaults.

    Returns:
        An :class:`~trenchtwin.model.Analysis` with geometry, utilities, QA checks,
        per-point labels and timing information.

    Raises:
        AnalysisError: The cloud is too small, no trench was found, or the scene is
            degenerate. The message is safe to show to end-users.
    """
    return run_pipeline(cloud, config or AnalysisConfig())


__all__ = ["AnalysisError", "analyze"]
