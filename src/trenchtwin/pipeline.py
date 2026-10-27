"""End-to-end pipeline: point cloud -> trench digital twin (:class:`~trenchtwin.models.TwinResult`).

The stages run in this order: (optional) cleaning, trench detection, pipe detection, measurement
and QA. Every stage after cleaning works on the *cleaned* cloud, which is the cloud stored in the
result, so ``result.trench.mask`` always has one entry per point of ``result.cloud``.
"""
from __future__ import annotations

import time

import numpy as np

from trenchtwin import __version__
from trenchtwin.io import clean_cloud
from trenchtwin.measure import compute_measurements
from trenchtwin.models import PointCloud, TwinResult
from trenchtwin.pipes import detect_pipes
from trenchtwin.qa import QARules, run_qa
from trenchtwin.trench import detect_trench

__all__ = ["process"]


def _validate(cloud: PointCloud) -> None:
    """Raise ``ValueError`` if ``cloud`` is not a usable ``(N, 3)`` point cloud."""
    points = getattr(cloud, "points", None)
    if points is None:
        raise ValueError("cloud must be a PointCloud with a 'points' array")
    arr = np.asarray(points)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"cloud.points must have shape (N, 3), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("point cloud is empty")


def process(
    cloud: PointCloud,
    qa_rules: QARules | None = None,
    clean: bool = True,
    seed: int = 0,
) -> TwinResult:
    """Turn a point cloud of an open trench into a measured, QA-checked digital twin.

    Pipeline: ``clean_cloud`` (if ``clean``) -> ``detect_trench`` -> ``detect_pipes`` ->
    ``compute_measurements`` -> ``run_qa``.

    Args:
        cloud: input points in metres (any trench yaw, tilted or offset ground is fine).
        qa_rules: QA thresholds; the defaults of :class:`~trenchtwin.qa.QARules` when None.
        clean: voxel-downsample (1 cm) and remove statistical outliers before detection. Pass
            False for clouds that are already clean and decimated.
        seed: seed for the randomised stages (trench and pipe RANSAC); the result is
            deterministic for a given input and seed.

    Returns:
        A :class:`~trenchtwin.models.TwinResult`. ``result.cloud`` is the cloud the detections
        refer to (the cleaned one when ``clean`` is True). ``result.meta`` holds scalar entries:
        ``n_points_input``, ``n_points_used``, ``cleaned``, ``seed``, ``elapsed_s`` and
        ``trenchtwin_version``.

    Raises:
        ValueError: if the cloud is empty or malformed, or no trench can be found in it.
    """
    _validate(cloud)
    started = time.perf_counter()
    n_input = len(cloud)

    work = clean_cloud(cloud) if clean else cloud
    trench = detect_trench(work, seed=seed)
    pipes = detect_pipes(work, trench, seed=seed)
    measurements = compute_measurements(work, trench, pipes)
    qa = run_qa(trench, pipes, qa_rules, cloud=work)

    meta: dict = {
        "n_points_input": int(n_input),
        "n_points_used": len(work),
        "cleaned": bool(clean),
        "seed": int(seed),
        "elapsed_s": round(time.perf_counter() - started, 3),
        "trenchtwin_version": __version__,
    }
    return TwinResult(
        cloud=work,
        trench=trench,
        pipes=pipes,
        measurements=measurements,
        qa=qa,
        meta=meta,
    )
