"""Plausibility of a scan and its measurements: absurd numbers become errors, not results.

A 10 km trench or a 1 mm deep one is not a measurement but a symptom: the
file was in millimetres and read as metres (or the reverse), the scan lies on
its side, or the pipeline found no trench. Reporting such numbers with a QA
badge would be worse than reporting nothing, so :func:`check_scan` (before the
analysis) and :func:`check_geometry` (after it) raise
:class:`ImplausibleScanError`, whose message names the likely cause and the
option that fixes it.

The limits are deliberately loose (a phone trench scan is decimetres to a few
hundred metres long); they catch unit and orientation mistakes, they do not
judge the work. Acceptance thresholds belong to :class:`~trenchtwin.config.QAConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trenchtwin.core._pipeline import AnalysisError
from trenchtwin.model import PointCloud, TrenchGeometry

_UNITS_HINT = "Set the units explicitly (CLI --units, API field 'units': m, cm or mm)."
_UP_HINT = (
    "If the scan lies on its side or upside down, set the up axis "
    "(CLI --up-axis, API field 'up_axis')."
)


class ImplausibleScanError(AnalysisError):
    """The scan or its measurements are outside any plausible trench; the message says why."""


@dataclass(frozen=True, slots=True)
class PlausibilityLimits:
    """Outer bounds of a plausible phone scan of a trench, in metres."""

    #: Largest robust extent (1st–99th percentile span along any axis) of the scan.
    max_scan_extent: float = 2000.0
    #: Smallest robust extent of the scan.
    min_scan_extent: float = 0.3
    max_length: float = 500.0
    max_width: float = 20.0
    min_depth: float = 0.05
    max_depth: float = 15.0


def _extent(cloud: PointCloud) -> float:
    lo, hi = np.percentile(cloud.xyz, [1.0, 99.0], axis=0)
    return float(np.max(hi - lo))


def _metres(value: float) -> str:
    """``12.3 km``, ``850 m``, ``4.2 mm``: readable at every scale."""
    if value >= 1000.0:
        return f"{value / 1000.0:.1f} km"
    if value >= 1.0:
        return f"{value:.1f} m"
    if value >= 0.01:
        return f"{value * 100.0:.1f} cm"
    return f"{value * 1000.0:.1f} mm"


def check_scan(cloud: PointCloud, limits: PlausibilityLimits) -> None:
    """Reject clouds whose size cannot be a trench scan in metres.

    Raises:
        ImplausibleScanError: the robust extent is above ``max_scan_extent`` or
            below ``min_scan_extent``.
    """
    extent = _extent(cloud)
    if extent > limits.max_scan_extent:
        raise ImplausibleScanError(
            f"The scan spans {_metres(extent)}, far more than a trench scan "
            f"(at most {_metres(limits.max_scan_extent)}): the file is probably in "
            f"millimetres or centimetres, not metres. {_UNITS_HINT}"
        )
    if extent < limits.min_scan_extent:
        raise ImplausibleScanError(
            f"The scan spans only {_metres(extent)}, less than any trench scan "
            f"(at least {_metres(limits.min_scan_extent)}): the file is probably in "
            f"metres but was read in smaller units. {_UNITS_HINT}"
        )


def check_geometry(geometry: TrenchGeometry, limits: PlausibilityLimits) -> None:
    """Reject trench measurements no real trench can have.

    Raises:
        ImplausibleScanError: length, width or mean depth outside the limits.
    """
    g = geometry
    if g.length > limits.max_length:
        raise ImplausibleScanError(
            f"The trench measures {_metres(g.length)} long, more than any trench scan "
            f"(at most {_metres(limits.max_length)}). {_UNITS_HINT}"
        )
    width = max(g.width_top, g.width_bottom)
    if width > limits.max_width:
        raise ImplausibleScanError(
            f"The trench measures {_metres(width)} wide, more than any trench "
            f"(at most {_metres(limits.max_width)}). {_UNITS_HINT}"
        )
    if g.depth_mean > limits.max_depth:
        raise ImplausibleScanError(
            f"The trench measures {_metres(g.depth_mean)} deep, more than any trench "
            f"(at most {_metres(limits.max_depth)}). {_UNITS_HINT} {_UP_HINT}"
        )
    if not g.depth_mean >= limits.min_depth:  # also catches NaN
        found = (
            f"measures only {_metres(g.depth_mean)} deep"
            if g.depth_mean > 0
            else "has no measurable depth"
        )
        raise ImplausibleScanError(
            f"The trench {found} (a trench is at least {_metres(limits.min_depth)} deep), "
            "so no trench was measured. Check that the scan shows the trench floor and the "
            f"ground on both sides. {_UNITS_HINT} {_UP_HINT}"
        )


__all__ = ["ImplausibleScanError", "PlausibilityLimits", "check_geometry", "check_scan"]
