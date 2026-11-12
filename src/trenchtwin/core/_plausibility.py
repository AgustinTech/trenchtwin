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

A caller that knows how the cloud was read passes the *settled* settings
(``"units"``, ``"up_axis"``: given explicitly or detected with high confidence,
see :attr:`trenchtwin.io.Scan.settled`). Messages then do not send users to
settings that are already right: a trench without a measurable depth in a
scan whose units and up axis are settled is reported as what it is, a depth
the analysis could not measure.
"""

from __future__ import annotations

from collections.abc import Collection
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
    #: Unless the units are settled, a trench deeper than ``pit_depth`` *and* wider than
    #: ``pit_width`` is a building pit, not a utility trench: most likely a pit or trench
    #: ten times too large because its units were detected wrongly (mm read as cm).
    pit_depth: float = 6.0
    pit_width: float = 6.0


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


#: The input settings a caller can declare settled.
SETTINGS = frozenset({"units", "up_axis"})


def settled_settings(settled: Collection[str]) -> frozenset[str]:
    """``settled`` as a set, checked to hold only :data:`SETTINGS`.

    Raises:
        ValueError: an unknown setting (a plain string is refused too: it is a
            collection of characters, not of settings).
    """
    if isinstance(settled, str):
        raise ValueError("'settled' must be a collection of settings, not a string.")
    unknown = sorted(set(settled) - SETTINGS)
    if unknown:
        raise ValueError(f"Unknown settings {unknown}; use 'units' and 'up_axis'.")
    return frozenset(settled)


def _hints(settled: Collection[str], *, up: bool = True) -> str:
    """The setting hints for the settings not in ``settled`` (and the up axis only if ``up``)."""
    hints = [] if "units" in settled else [_UNITS_HINT]
    if up and "up_axis" not in settled:
        hints.append(_UP_HINT)
    return " ".join(hints)


def _sentence(*parts: str) -> str:
    return " ".join(p for p in parts if p)


def check_geometry(
    geometry: TrenchGeometry, limits: PlausibilityLimits, *, settled: Collection[str] = ()
) -> None:
    """Reject trench measurements no real trench can have.

    Args:
        geometry: The measured trench.
        limits: The bounds.
        settled: Input settings known to be right (``"units"``, ``"up_axis"``);
            messages do not suggest changing them.

    Raises:
        ImplausibleScanError: length, width or mean depth outside the limits.
        ValueError: ``settled`` names an unknown setting.
    """
    settled = settled_settings(settled)
    g = geometry
    if g.length > limits.max_length:
        raise ImplausibleScanError(
            _sentence(
                f"The trench measures {_metres(g.length)} long, more than any trench scan "
                f"(at most {_metres(limits.max_length)}).",
                _hints(settled, up=False),
            )
        )
    width = max(g.width_top, g.width_bottom)
    if width > limits.max_width:
        raise ImplausibleScanError(
            _sentence(
                f"The trench measures {_metres(width)} wide, more than any trench "
                f"(at most {_metres(limits.max_width)}).",
                _hints(settled, up=False),
            )
        )
    if g.depth_mean > limits.max_depth:
        raise ImplausibleScanError(
            _sentence(
                f"The trench measures {_metres(g.depth_mean)} deep, more than any trench "
                f"(at most {_metres(limits.max_depth)}).",
                _hints(settled),
            )
        )
    if "units" not in settled and g.depth_mean > limits.pit_depth and width > limits.pit_width:
        raise ImplausibleScanError(
            f"The trench measures {_metres(g.depth_mean)} deep and {_metres(width)} wide: a "
            "building pit, not a utility trench. The units were probably detected wrongly "
            f"(a scan in millimetres read as centimetres is ten times too large). {_UNITS_HINT}"
        )
    if not g.depth_mean >= limits.min_depth:  # also catches NaN
        if g.depth_mean > 0:
            problem = (
                f"The trench measures only {_metres(g.depth_mean)} deep (a trench is at least "
                f"{_metres(limits.min_depth)} deep), so no trench depth was measured"
            )
        else:
            problem = "The trench depth could not be measured"
        if settled == SETTINGS:
            # Not a units or orientation mistake: the floor or the ground was not found.
            raise ImplausibleScanError(
                f"{problem}: no cross-section showed the trench floor together with the ground "
                "on both sides. Either the scan misses them (it should cover the floor along "
                "the whole trench and at least 1 m of ground on both sides), or the analysis "
                "could not tell them from the walls and pipes."
            )
        raise ImplausibleScanError(
            _sentence(
                f"{problem}. Check that the scan shows the trench floor and the ground on both "
                "sides.",
                _hints(settled),
            )
        )


__all__ = [
    "SETTINGS",
    "ImplausibleScanError",
    "PlausibilityLimits",
    "check_geometry",
    "check_scan",
    "settled_settings",
]
