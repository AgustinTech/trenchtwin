"""Rule-based quality assurance for a detected trench and its pipes.

``run_qa`` checks the geometry against a set of configurable rules (``QARules``) and returns a
``QAReport``. All lengths are metres. The checks never assume the trench runs along +x: the
lateral direction is derived from the trench centre line, so any yaw gives the same result.

Issue codes and severities:

==============  ========  ==========================================================
code            severity  meaning
==============  ========  ==========================================================
MIN_COVER       error     cover (ground to top of pipe) below ``min_cover_m``
PIPE_SEPARATION error     gap between two pipe surfaces below ``min_pipe_separation_m``
MIN_DEPTH       error     trench shallower than ``min_depth_m``
FLOOR_SLOPE     warning   absolute floor slope above ``max_floor_slope_pct``
LOW_DENSITY     warning   point density inside the trench below the minimum
NO_PIPES        warning   no pipe detected, so the pipe checks could not run
CLEARANCE       warning   clear width beside the outermost pipe below the minimum
==============  ========  ==========================================================

``QAReport.passed`` is True when there is no issue with severity ``"error"``. Issues are sorted
errors first, then warnings, then infos, keeping the order of the checks within a severity.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from trenchtwin.models import Pipe, PointCloud, QAIssue, QAReport, Trench

# Tolerance so that a value exactly at its limit (up to float noise) is not flagged.
_EPS = 1e-9
# Two pipes whose axial ranges overlap by less than this are treated as end-to-end
# continuations of one run (a joint), not as neighbouring pipes, and are not compared.
_MIN_AXIAL_OVERLAP_M = 0.01
_SEVERITY_RANK = {"error": 0, "warning": 1, "info": 2}


class QARules(BaseModel):
    """Thresholds used by ``run_qa``. All lengths in metres."""

    model_config = ConfigDict(extra="forbid")

    min_cover_m: float = Field(default=0.6, ge=0.0)
    """Minimum cover: ground level to the top of the pipe."""
    min_pipe_separation_m: float = Field(default=0.1, ge=0.0)
    """Minimum gap between the surfaces of two neighbouring pipes."""
    min_depth_m: float = Field(default=0.3, ge=0.0)
    """Minimum trench depth (ground to floor)."""
    max_floor_slope_pct: float = Field(default=2.0, ge=0.0)
    """Maximum absolute floor slope along the trench, in percent."""
    min_point_density_pts_m2: float = Field(default=200.0, ge=0.0)
    """Minimum point density inside the trench, points per m2 of plan-view area."""
    min_width_over_pipe_m: float = Field(default=0.1, ge=0.0)
    """Minimum clear width between the outermost pipe and the trench wall, per side."""


def run_qa(
    trench: Trench,
    pipes: list[Pipe],
    rules: QARules | None = None,
    cloud: PointCloud | None = None,
) -> QAReport:
    """Check a trench and its pipes against ``rules`` and return a ``QAReport``.

    Args:
        trench: detected trench. ``trench.depth`` is used when positive, otherwise
            ``ground_z - floor_z``.
        pipes: detected pipes (may be empty, which raises ``NO_PIPES``).
        rules: thresholds; ``QARules()`` defaults when None.
        cloud: the point cloud ``trench.mask`` refers to. Only needed for the ``LOW_DENSITY``
            check, which is skipped when it is None. ``trench.mask`` must have one entry per
            point (ValueError otherwise).

    Returns:
        A report whose ``passed`` is True when no issue has severity ``"error"``. Each issue
        carries the measured ``value`` and the ``limit`` and states both in its message.

    Notes:
        Pipe numbers in messages are 1-based positions in ``pipes``. Pipes are compared by the
        distance between their axis segments minus both radii; pairs that overlap axially by
        less than 1 cm are treated as consecutive pieces of one run and skipped. ``CLEARANCE``
        names the side relative to the direction of the trench centre line (first to last
        point): "left" is counter-clockwise from that direction when seen from above.
    """
    rules = rules if rules is not None else QARules()
    issues: list[QAIssue] = []

    issues.extend(_check_depth(trench, rules))
    issues.extend(_check_floor_slope(trench, rules))
    if cloud is not None:
        issues.extend(_check_density(trench, cloud, rules))

    if len(pipes) == 0:
        issues.append(
            QAIssue(
                code="NO_PIPES",
                severity="warning",
                message=(
                    "No pipes detected: 0 found, at least 1 expected; "
                    "cover, separation and clearance checks were skipped"
                ),
                value=0.0,
                limit=1.0,
            )
        )
    else:
        issues.extend(_check_cover(trench, pipes, rules))
        issues.extend(_check_separation(pipes, rules))
        issues.extend(_check_clearance(trench, pipes, rules))

    issues.sort(key=lambda i: _SEVERITY_RANK.get(i.severity, len(_SEVERITY_RANK)))
    return QAReport(passed=not any(i.severity == "error" for i in issues), issues=issues)


# --------------------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------------------

def _check_depth(trench: Trench, rules: QARules) -> list[QAIssue]:
    depth = trench.depth if trench.depth > 0 else trench.ground_z - trench.floor_z
    if not _below(depth, rules.min_depth_m):
        return []
    return [
        QAIssue(
            code="MIN_DEPTH",
            severity="error",
            message=(
                f"Trench: depth {_m(depth)} is below the minimum {_m(rules.min_depth_m)}"
            ),
            value=float(depth),
            limit=rules.min_depth_m,
        )
    ]


def _check_floor_slope(trench: Trench, rules: QARules) -> list[QAIssue]:
    slope_pct = _floor_slope_pct(trench.centre_line)
    if slope_pct is None or not _above(slope_pct, rules.max_floor_slope_pct):
        return []
    return [
        QAIssue(
            code="FLOOR_SLOPE",
            severity="warning",
            message=(
                f"Trench: floor slope {slope_pct:.3f} % exceeds the maximum "
                f"{rules.max_floor_slope_pct:.3f} %"
            ),
            value=float(slope_pct),
            limit=rules.max_floor_slope_pct,
        )
    ]


def _check_density(trench: Trench, cloud: PointCloud, rules: QARules) -> list[QAIssue]:
    mask = np.asarray(trench.mask)
    if mask.ndim != 1 or mask.shape[0] != len(cloud):
        raise ValueError(
            f"trench.mask has shape {mask.shape} but the cloud has {len(cloud)} points; "
            "pass the same cloud that was used for trench detection"
        )
    area = trench.length * trench.width
    n_inside = int(np.count_nonzero(mask))
    density = n_inside / area if area > 0 else 0.0
    if not _below(density, rules.min_point_density_pts_m2):
        return []
    return [
        QAIssue(
            code="LOW_DENSITY",
            severity="warning",
            message=(
                f"Trench: point density {density:.1f} pts/m2 is below the minimum "
                f"{rules.min_point_density_pts_m2:.1f} pts/m2"
            ),
            value=float(density),
            limit=rules.min_point_density_pts_m2,
        )
    ]


def _check_cover(trench: Trench, pipes: list[Pipe], rules: QARules) -> list[QAIssue]:
    issues: list[QAIssue] = []
    for idx, pipe in enumerate(pipes, start=1):
        top_z = max(float(pipe.start[2]), float(pipe.end[2])) + pipe.radius
        cover = trench.ground_z - top_z
        if _below(cover, rules.min_cover_m):
            issues.append(
                QAIssue(
                    code="MIN_COVER",
                    severity="error",
                    message=(
                        f"{_pipe_label(idx, pipe)}: cover {_m(cover)} is below the minimum "
                        f"{_m(rules.min_cover_m)}"
                    ),
                    value=float(cover),
                    limit=rules.min_cover_m,
                )
            )
    return issues


def _check_separation(pipes: list[Pipe], rules: QARules) -> list[QAIssue]:
    issues: list[QAIssue] = []
    for (i, a), (j, b) in combinations(enumerate(pipes, start=1), 2):
        gap = _surface_gap(a, b)
        if gap is None or not _below(gap, rules.min_pipe_separation_m):
            continue
        issues.append(
            QAIssue(
                code="PIPE_SEPARATION",
                severity="error",
                message=(
                    f"Pipes {_pipe_label(i, a, bare=True)} and {_pipe_label(j, b, bare=True)}: "
                    f"surface gap {_m(gap)} is below the minimum "
                    f"{_m(rules.min_pipe_separation_m)}"
                ),
                value=float(gap),
                limit=rules.min_pipe_separation_m,
            )
        )
    return issues


def _check_clearance(trench: Trench, pipes: list[Pipe], rules: QARules) -> list[QAIssue]:
    frame = _trench_frame(trench, pipes)
    if frame is None:
        return []
    centre, lateral = frame
    half_width = trench.width / 2.0

    # Lateral extent of every pipe (left-most / right-most surface over both axis endpoints).
    left_extent: list[float] = []
    right_extent: list[float] = []
    for pipe in pipes:
        offsets = [
            float((np.asarray(p, dtype=float)[:2] - centre) @ lateral)
            for p in (pipe.start, pipe.end)
        ]
        left_extent.append(max(offsets) + pipe.radius)
        right_extent.append(min(offsets) - pipe.radius)

    issues: list[QAIssue] = []
    i_left = int(np.argmax(left_extent))
    clear_left = half_width - left_extent[i_left]
    i_right = int(np.argmin(right_extent))
    clear_right = half_width + right_extent[i_right]
    for side, clear, idx in (("Left", clear_left, i_left), ("Right", clear_right, i_right)):
        if _below(clear, rules.min_width_over_pipe_m):
            issues.append(
                QAIssue(
                    code="CLEARANCE",
                    severity="warning",
                    message=(
                        f"{side} side: clear width {_m(clear)} beside the outermost pipe "
                        f"(pipe {idx + 1}) is below the minimum "
                        f"{_m(rules.min_width_over_pipe_m)}"
                    ),
                    value=float(clear),
                    limit=rules.min_width_over_pipe_m,
                )
            )
    return issues


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------

def _below(value: float, limit: float) -> bool:
    """True when value is under limit; NaN counts as failing."""
    return not (value >= limit - _EPS)


def _above(value: float, limit: float) -> bool:
    """True when value is over limit; NaN counts as failing."""
    return not (value <= limit + _EPS)


def _m(value: float) -> str:
    return f"{value:.3f} m"


def _pipe_label(idx: int, pipe: Pipe, bare: bool = False) -> str:
    diameter_mm = 2000.0 * pipe.radius
    return f"{idx} ({diameter_mm:.0f} mm)" if bare else f"Pipe {idx} ({diameter_mm:.0f} mm)"


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else fallback


def _pipe_axis(pipe: Pipe) -> np.ndarray:
    """Unit axis direction of a pipe, from its endpoints when they differ."""
    start = np.asarray(pipe.start, dtype=float)
    end = np.asarray(pipe.end, dtype=float)
    fallback = _unit(np.asarray(pipe.direction, dtype=float), np.array([1.0, 0.0, 0.0]))
    return _unit(end - start, fallback)


def _floor_slope_pct(centre_line: np.ndarray) -> float | None:
    """Absolute slope in percent of a least-squares line z(s) along the centre line.

    s is the horizontal coordinate along the principal direction of the centre line. Returns
    None when the centre line has fewer than 2 points or no horizontal extent.
    """
    cl = np.asarray(centre_line, dtype=float)
    if cl.ndim != 2 or cl.shape[0] < 2:
        return None
    axis = _principal_direction(cl[:, :2])
    if axis is None:
        return None
    s = (cl[:, :2] - cl[:, :2].mean(axis=0)) @ axis
    if float(s.max() - s.min()) < 1e-6:
        return None
    slope = np.polyfit(s, cl[:, 2], 1)[0]
    return abs(float(slope)) * 100.0


def _principal_direction(xy: np.ndarray) -> np.ndarray | None:
    """Unit XY direction of largest spread, signed to point from the first to the last point."""
    if xy.shape[0] < 2:
        return None
    centred = xy - xy.mean(axis=0)
    _, sv, vt = np.linalg.svd(centred, full_matrices=False)
    if sv[0] < 1e-9:
        return None
    axis = vt[0]
    if float((xy[-1] - xy[0]) @ axis) < 0.0:
        axis = -axis
    return axis


def _trench_frame(trench: Trench, pipes: list[Pipe]) -> tuple[np.ndarray, np.ndarray] | None:
    """(centre_xy, lateral_unit_xy) of the trench; lateral points to the left of the axis."""
    cl = np.asarray(trench.centre_line, dtype=float)
    if cl.ndim != 2 or cl.shape[0] == 0:
        return None
    centre = cl[:, :2].mean(axis=0)
    axis = _principal_direction(cl[:, :2])
    if axis is None:
        # Degenerate centre line: fall back to the horizontal direction of the first pipe.
        horizontal = _pipe_axis(pipes[0])[:2]
        if float(np.linalg.norm(horizontal)) < 1e-9:
            return None
        axis = horizontal / np.linalg.norm(horizontal)
    return centre, np.array([-axis[1], axis[0]])


def _surface_gap(a: Pipe, b: Pipe) -> float | None:
    """Gap between the surfaces of two pipes, or None when they do not run side by side."""
    pa, qa = np.asarray(a.start, dtype=float), np.asarray(a.end, dtype=float)
    pb, qb = np.asarray(b.start, dtype=float), np.asarray(b.end, dtype=float)

    da, db = _pipe_axis(a), _pipe_axis(b)
    if float(da @ db) < 0.0:
        db = -db
    mean_dir = _unit(da + db, da)
    lo_a, hi_a = sorted((float(pa @ mean_dir), float(qa @ mean_dir)))
    lo_b, hi_b = sorted((float(pb @ mean_dir), float(qb @ mean_dir)))
    if min(hi_a, hi_b) - max(lo_a, lo_b) < _MIN_AXIAL_OVERLAP_M:
        return None
    return _segment_distance(pa, qa, pb, qb) - a.radius - b.radius


def _segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Minimum distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    tiny = 1e-12
    if a <= tiny and e <= tiny:
        return float(np.linalg.norm(r))
    if a <= tiny:
        s, t = 0.0, float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(d1 @ r)
        if e <= tiny:
            s, t = float(np.clip(-c / a, 0.0, 1.0)), 0.0
        else:
            b = float(d1 @ d2)
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > 1e-12 * a * e else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t, s = 1.0, float(np.clip((b - c) / a, 0.0, 1.0))
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))
