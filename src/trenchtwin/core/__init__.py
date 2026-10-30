"""Analysis algorithms. Public entry point: :func:`analyze`."""

from __future__ import annotations

from trenchtwin.config import AnalysisConfig
from trenchtwin.core._pipeline import AnalysisError, run_pipeline
from trenchtwin.core._plausibility import (
    ImplausibleScanError,
    PlausibilityLimits,
    check_geometry,
    check_scan,
)
from trenchtwin.model import Analysis, PointCloud

#: Limits used by :func:`analyze` unless told otherwise.
DEFAULT_LIMITS = PlausibilityLimits()


def analyze(
    cloud: PointCloud,
    config: AnalysisConfig | None = None,
    *,
    limits: PlausibilityLimits | None = DEFAULT_LIMITS,
) -> Analysis:
    """Run the full pipeline: preprocess, frame, segmentation, geometry, utilities, QA.

    Args:
        cloud: Local-coordinate point cloud, z-up, in metres (any yaw, any
            UTM-like offset via cloud.offset).
        config: Analysis and QA parameters. ``None`` uses the defaults.
        limits: Plausibility limits for the scan size (checked first) and the
            measured trench (checked last); ``None`` disables both checks.

    Returns:
        An :class:`~trenchtwin.model.Analysis` with geometry, utilities, QA checks,
        per-point labels and timing information.

    Raises:
        ImplausibleScanError: The scan or the measured trench is outside
            ``limits`` (wrong units, a scan on its side, no trench found).
        AnalysisError: The cloud is too small, no trench was found, or the scene is
            degenerate. The message is safe to show to end-users.
    """
    config = config or AnalysisConfig()
    if limits is not None and len(cloud) >= config.qa.min_points:
        check_scan(cloud, limits)
    result = run_pipeline(cloud, config)
    if limits is not None:
        check_geometry(result.geometry, limits)
    return result


__all__ = [
    "DEFAULT_LIMITS",
    "AnalysisError",
    "ImplausibleScanError",
    "PlausibilityLimits",
    "analyze",
]
