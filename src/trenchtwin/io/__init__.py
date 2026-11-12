"""Point cloud file I/O.

Public API: :func:`read_cloud`, :func:`load_scan`, :func:`write_cloud`,
:func:`read_labels`, :class:`CloudFormatError` and :class:`AmbiguousScanError`.

======================  ======  =====  =========================================
Format                  Read    Write  Notes
======================  ======  =====  =========================================
``.xyz .txt .csv``      yes     .xyz   delimiter, header and decimal comma detected
``.pts`` (Leica)        yes     no     point count lines, 12-bit intensity
``.ply``                yes     yes    ascii and binary; meshes read as vertices
``.las .laz``           yes     yes    needs ``trenchtwin[las]``; LAS 1.4 written
``.obj``                yes     no     vertices of phone LiDAR meshes, y-up
======================  ======  =====  =========================================

:func:`read_cloud` converts exactly as told. :func:`load_scan` is the entry
point for scans of unknown provenance (the CLI and the API use it): it detects
the up axis and the length unit from the geometry (see ``_orient``), reports
what it found and how sure it is, and refuses to guess (:class:`AmbiguousScanError`)
when the geometry does not decide.

Conventions
-----------
* Files hold *world* coordinates. :func:`read_cloud` builds clouds with
  :meth:`PointCloud.from_world`, so projected (UTM-size) coordinates get an
  offset; :func:`write_cloud` writes ``cloud.world`` in double precision
  (LAS: 0.001 m resolution).
* Clouds are z-up and in metres. ``up_axis`` names the file's vertical axis
  (``"x"``, ``"y"``, ``"z"``, ``"-x"``, ``"-y"``, ``"-z"``; ``"+y"`` is
  accepted for ``"y"``, as :meth:`Scan.describe` prints it) and a proper
  rotation turns it into +z (:func:`rotation_to_z`; ``"y"``, the ARKit
  convention of phone apps, is :data:`Y_UP_TO_Z_UP`). In :func:`read_cloud`
  ``"auto"`` is the format's convention: y for OBJ files, z otherwise.
  ``units`` (``"m"``, ``"cm"``, ``"mm"``) scales coordinates to metres.
* Colours are 8-bit RGB; 16-bit and 0–1 colours are converted on reading.
* Intensities keep the values stored in the file, except Leica PTS
  (−2048…2047), which is mapped to the 16-bit LAS scale.
* Labels (:class:`trenchtwin.model.Label` values) are written as a ``label``
  column/property, or as ASPRS classes in LAS (:data:`LABEL_TO_ASPRS`), and
  read back with :func:`read_labels`.
* CRS strings are normalised to ``EPSG:<code>`` whenever possible. PLY and
  XYZ files keep it in a ``crs`` comment, LAS in an OGC WKT record.
* Every problem with a file raises :class:`CloudFormatError` (a
  :class:`ValueError`) whose message can be shown to users as is.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from trenchtwin.io._common import (
    CloudData,
    CloudFormatError,
    check_labels,
    finite_world,
    labels_to_uint8,
)
from trenchtwin.io._crs import normalize_crs
from trenchtwin.io._las import ASPRS_TO_LABEL, LABEL_TO_ASPRS, read_las, write_las
from trenchtwin.io._obj import read_obj
from trenchtwin.io._orient import (
    _EXTENT_RANGE,
    MIN_POINTS,
    UNIT_SCALE,
    UNITS,
    UP_AXES,
    Units,
    UnitsEstimate,
    UpAxis,
    UpEstimate,
    axis_vector,
    estimate_units,
    estimate_up,
    rotation_to_z,
    unit_scores,
)
from trenchtwin.io._ply import read_ply, write_ply
from trenchtwin.io._text import read_text, write_xyz
from trenchtwin.model import FloatArray, PointCloud

#: Lower-case suffixes accepted by :func:`read_cloud`.
READ_SUFFIXES: tuple[str, ...] = (".xyz", ".txt", ".csv", ".pts", ".ply", ".las", ".laz", ".obj")
#: Lower-case suffixes accepted by :func:`write_cloud`.
WRITE_SUFFIXES: tuple[str, ...] = (".xyz", ".ply", ".las", ".laz")

#: Rotation from y-up to z-up coordinates: +90° about x, ``(x, y, z) -> (x, -z, y)``.
#: Proper (determinant +1), so handedness is kept: an ARKit scan's forward
#: direction (−z) becomes +y and its up direction (+y) becomes +z.
Y_UP_TO_Z_UP: Final[FloatArray] = rotation_to_z(axis_vector("y"))
Y_UP_TO_Z_UP.setflags(write=False)

#: Confidence below which an automatic up-axis choice is reported as a warning.
LOW_CONFIDENCE: Final = 0.5
#: Confidence below which an automatic unit choice is reported as a warning.
LOW_UNIT_CONFIDENCE: Final = 0.9
#: Confidence below which :func:`load_scan` refuses an automatic unit choice: another unit
#: fits the scan almost as well (a margin under 0.3 on the log scale of ``unit_scores``).
MIN_UNIT_CONFIDENCE: Final = 0.3
#: Confidence from which a detected up axis or unit counts as settled (:attr:`Scan.settled`):
#: an implausible result is then not blamed on it.
SETTLED_CONFIDENCE: Final = 0.8
#: Accepted spellings of the positive axes (``Scan.describe`` prints ``"+y"``).
UP_AXIS_ALIASES: Final[dict[str, str]] = {"+x": "x", "+y": "y", "+z": "z"}

_UNIT_NAMES: Final = {"m": "metres", "cm": "centimetres", "mm": "millimetres"}
_UP_OPTION: Final = "CLI --up-axis, API field 'up_axis'"
_UNITS_OPTION: Final = "CLI --units, API field 'units'"


class AmbiguousScanError(CloudFormatError):
    """The file was read, but its geometry does not decide its up axis or its units.

    :func:`load_scan` raises it instead of guessing: a wrong guess would
    produce plausible-looking but wrong measurements. It is also raised when
    the units (given, or the only ones the file could be in) make the scan a
    size no trench scan has, since the up axis cannot be detected then.
    ``setting`` names what must be given explicitly (``"up_axis"`` or
    ``"units"``); the message, written for end users, says why and how.
    """

    def __init__(self, message: str, *, setting: str) -> None:
        super().__init__(message)
        self.setting = setting


def canonical_up_axis(value: object) -> str:
    """``value`` as one of :data:`UP_AXES` (``"+y"`` → ``"y"``, case and blanks ignored).

    Raises:
        CloudFormatError: not an up axis.
    """
    text = str(value).strip().lower()
    text = UP_AXIS_ALIASES.get(text, text)
    _check_choice("up axis", value, text, UP_AXES, extra=tuple(UP_AXIS_ALIASES))
    return text


def canonical_units(value: object) -> str:
    """``value`` as one of :data:`UNITS` (case and blanks ignored).

    Raises:
        CloudFormatError: not a unit.
    """
    text = str(value).strip().lower()
    _check_choice("units", value, text, UNITS)
    return text


_Reader = Callable[[Path], CloudData]


def read_cloud(
    path: str | Path,
    *,
    crs: str | None = None,
    up_axis: UpAxis = "auto",
    units: Units = "m",
) -> PointCloud:
    """Read a point cloud; the format follows from the suffix (or the PLY/LAS signature).

    Args:
        path: The file to read; see :data:`READ_SUFFIXES`.
        crs: Coordinate reference system of the data, overriding any CRS stored
            in the file (blank strings are ignored). ``"EPSG:25830"``, ``"25830"``
            and, with pyproj, names or WKT are accepted; codes are normalised to
            ``"EPSG:<code>"``.
        up_axis: Vertical axis of the file's coordinates, rotated to +z
            (:func:`rotation_to_z`). ``"auto"`` means ``"y"`` for ``.obj`` files
            (the convention of mobile scanning apps) and ``"z"`` for every other
            format; :func:`load_scan` detects it from the geometry instead.
        units: Length unit of the file's coordinates, ``"m"``, ``"cm"`` or
            ``"mm"``, converted to metres; :func:`load_scan` detects it.

    Returns:
        The cloud, z-up and in metres, with an offset when its coordinates are
        georeferenced.

    Raises:
        CloudFormatError: unsupported suffix, unknown ``crs``, ``up_axis`` or
            ``units``, or a file that is empty, damaged or lacks x/y/z coordinates.
        OSError: the file cannot be opened.
    """
    axis = canonical_up_axis(up_axis)
    unit = str(units).strip().lower()
    _check_choice("units", units, unit, tuple(UNIT_SCALE))
    override = normalize_crs(crs, strict=True)
    path = Path(path)
    reader = _reader_for(path)
    data = reader(path)
    world = finite_world(data.world)
    axis = _convention(reader) if axis == "auto" else axis
    world = _to_metres_z_up(world, UNIT_SCALE[unit], axis_vector(axis))
    return PointCloud.from_world(
        world, crs=override or data.crs, intensity=data.intensity, rgb=data.rgb
    )


@dataclass(frozen=True, slots=True)
class Scan:
    """A cloud read by :func:`load_scan`, with how its orientation and units were found."""

    #: The cloud: z-up, metres.
    cloud: PointCloud
    #: The file's up direction (``up.label`` is ``"+y"``, ``"-z"`` …) and how it was found.
    up: UpEstimate
    #: The file's length unit and how it was found.
    units: UnitsEstimate

    def describe(self) -> str:
        """One line for people, e.g. ``up +y (detected, confidence 0.99); units mm (…)``."""
        return (
            f"up {self.up.label} ({_how(self.up.method, self.up.confidence)}); "
            f"units {self.units.unit} ({_how(self.units.method, self.units.confidence)})"
        )

    def to_dict(self) -> dict[str, object]:
        """JSON-ready summary of the estimates (for API metadata and logs)."""
        return {
            "up_axis": self.up.label,
            "up_vector": [round(float(c), 6) for c in self.up.up],
            "up_method": self.up.method,
            "up_confidence": round(self.up.confidence, 3),
            "units": self.units.unit,
            "units_method": self.units.method,
            "units_confidence": round(self.units.confidence, 3),
            "settled": list(self.settled),
            "warnings": self.warnings,
        }

    @property
    def settled(self) -> tuple[str, ...]:
        """The settings not in doubt, of ``("up_axis", "units")``.

        A setting is settled when it was given, follows from a CRS, or was
        detected with a confidence of at least :data:`SETTLED_CONFIDENCE` (an
        up axis whose sign was only assumed never is). The analysis does not
        blame an implausible result on a settled setting
        (:func:`trenchtwin.core.analyze`, ``settled``).
        """

        def sure(method: str, confidence: float) -> bool:
            return method in ("explicit", "crs") or (
                method == "geometry" and confidence >= SETTLED_CONFIDENCE
            )

        out: list[str] = []
        if sure(self.up.method, self.up.confidence):
            out.append("up_axis")
        if sure(self.units.method, self.units.confidence):
            out.append("units")
        return tuple(out)

    @property
    def warnings(self) -> list[str]:
        """Automatic choices the result depends on that may be wrong, worded for end users."""
        out: list[str] = []
        up, units = self.up, self.units
        if up.method == "convention":
            out.append(
                "The shape of the scan did not show which way is up, so the file format's "
                f"convention ({up.label}) was used. If depths or the trench look wrong, set "
                "the up axis explicitly."
            )
        elif up.method == "axis":
            axis = up.label[1:] if np.count_nonzero(up.up) == 1 else None
            out.append(
                (
                    f"The scan showed that {axis} is the vertical axis but not which way is "
                    f"up, so {up.label} was taken, as scanning apps write it. If depths or the "
                    f"trench look upside down, set the up axis to -{axis}."
                )
                if axis
                else (
                    "The scan showed its vertical direction but not which way is up. If "
                    "depths or the trench look upside down, set the up axis explicitly."
                )
            )
        elif up.method == "geometry" and up.confidence < LOW_CONFIDENCE:
            out.append(
                f"The up axis was detected as {up.label} with low confidence "
                f"({up.confidence:.2f}). If depths or the trench look wrong, set the up "
                "axis explicitly."
            )
        if up.method in ("geometry", "axis") and np.count_nonzero(up.up) != 1:
            out.append(
                f"The scan is not aligned with a coordinate axis, so up was taken as the "
                f"{up.label}. Depths are measured perpendicular to the surrounding ground."
            )
        if units.method == "convention":
            out.append(
                "The point spacing and size of the scan fit none of m, cm or mm, so metres "
                "were assumed. Set the units explicitly if sizes look wrong."
            )
        elif units.method == "geometry" and units.confidence < LOW_UNIT_CONFIDENCE:
            out.append(
                f"The coordinates were read as {_UNIT_NAMES[units.unit]} (detected with "
                f"confidence {units.confidence:.2f}). Set the units explicitly if sizes "
                "look wrong."
            )
        return out


def load_scan(
    path: str | Path,
    *,
    crs: str | None = None,
    up_axis: UpAxis = "auto",
    units: Units = "auto",
) -> Scan:
    """Read a scan of unknown provenance, detecting its length unit and up axis.

    ``"auto"`` estimates the unit from point spacing, extent and relief
    (:func:`estimate_units`), then the up axis from the shape of the trench
    (:func:`estimate_up`). When the geometry does not decide (another unit
    fits almost as well, or no direction shows ground or a trench floor), it
    raises :class:`AmbiguousScanError` rather than guess. Explicit values
    are applied as given, but the up axis is only detected in a scan whose
    size, in the units given or detected, a trench scan can have (0.3 m to
    2 km); otherwise the units are what is wrong. Georeferenced data (a CRS in
    the file or in ``crs``) are z-up metres by definition and are not
    re-estimated.

    Args:
        path: The file to read; see :data:`READ_SUFFIXES`.
        crs: As for :func:`read_cloud`.
        up_axis: ``"auto"`` or the file's vertical axis (``"y"``, ``"-z"`` …).
        units: ``"auto"``, ``"m"``, ``"cm"`` or ``"mm"``.

    Returns:
        The z-up metre cloud and the estimates that produced it.

    Raises:
        AmbiguousScanError: ``"auto"`` could not tell the up axis or the units,
            or the up axis is ``"auto"`` and the units make the scan too large or
            too small for a trench scan.
        CloudFormatError: as :func:`read_cloud`, or an unknown ``up_axis`` or ``units``.
        OSError: the file cannot be opened.
    """
    axis = canonical_up_axis(up_axis)
    unit = canonical_units(units)
    override = normalize_crs(crs, strict=True)
    path = Path(path)
    reader = _reader_for(path)
    data = reader(path)
    world = finite_world(data.world)
    georeferenced = bool(override or data.crs)
    if unit != "auto":
        unit_estimate = UnitsEstimate(unit, "explicit", 1.0)
    elif georeferenced:
        unit_estimate = UnitsEstimate("m", "crs", 1.0)
    else:
        unit_estimate = estimate_units(world)
        if unit_estimate.method == "geometry" and unit_estimate.confidence < MIN_UNIT_CONFIDENCE:
            raise AmbiguousScanError(_ambiguous_units(unit_estimate), setting="units")
    world = _to_metres_z_up(world, unit_estimate.scale, axis_vector("z"))
    if axis != "auto":
        up_estimate = UpEstimate(axis_vector(axis), "explicit", 1.0)
    elif georeferenced:
        up_estimate = UpEstimate(axis_vector("z"), "crs", 1.0)
    else:
        _check_size(world, unit_estimate)  # the up axis can only be found in a metre-sized scan
        up_estimate = estimate_up(world, convention=_convention(reader))
        if up_estimate.method == "convention" and len(world) >= MIN_POINTS:
            raise AmbiguousScanError(
                "The shape of the scan does not show which way is up: no direction shows "
                "the ground or a trench floor clearly. Set the up axis explicitly "
                f"({_UP_OPTION}): y for phone apps (ARKit exports), z for survey data.",
                setting="up_axis",
            )
    world = _to_metres_z_up(world, 1.0, up_estimate.up)
    cloud = PointCloud.from_world(
        world, crs=override or data.crs, intensity=data.intensity, rgb=data.rgb
    )
    return Scan(cloud, up_estimate, unit_estimate)


def _ambiguous_units(estimate: UnitsEstimate) -> str:
    """Why the units are in doubt: the scan as it reads in the two closest units."""
    scores = unit_scores(estimate.spacing, estimate.extent, estimate.relief)
    best, runner_up = sorted(scores, key=lambda u: (scores[u], u != "m"))[:2]

    def reading(unit: str) -> str:
        scale = UNIT_SCALE[unit]
        return (
            f"in {_UNIT_NAMES[unit]} it spans {_length(estimate.extent * scale)} with a "
            f"relief of {_length(estimate.relief * scale)} and a point every "
            f"{_length(estimate.spacing * scale)}"
        )

    return (
        f"The size of the scan fits both {_UNIT_NAMES[best]} and {_UNIT_NAMES[runner_up]}: "
        f"{reading(best)}; {reading(runner_up)}. Set the units explicitly "
        f"({_UNITS_OPTION}: m, cm or mm)."
    )


def _check_size(world: FloatArray, units: UnitsEstimate) -> None:
    """Refuse a scan (in metres) whose robust extent no trench scan has.

    Detected units always give a plausible extent, so this catches units that
    were given wrongly and files that fit none of the units. Raises
    :class:`AmbiguousScanError` (``setting="units"``).
    """
    if len(world) < MIN_POINTS:
        return
    if units.extent > 0.0:  # measured by estimate_units, in file units
        extent = units.extent * units.scale
    else:
        lo, hi = np.percentile(world, [1.0, 99.0], axis=0)
        extent = float(np.max(hi - lo))
    smallest, largest = _EXTENT_RANGE
    if smallest <= extent <= largest:
        return
    read = f"Read as {_UNIT_NAMES[units.unit]}, the scan spans {_length(extent)}"
    if extent > largest:
        problem = f"{read}, more than any trench scan (at most {_length(largest)})"
    else:
        problem = f"{read}, less than any trench scan (at least {_length(smallest)})"
    if units.method == "explicit":
        cause = f"the file is probably not in {_UNIT_NAMES[units.unit]}"
    else:
        cause = "its point spacing and size fit none of m, cm or mm"
    raise AmbiguousScanError(
        f"{problem}: {cause}. Set the units explicitly ({_UNITS_OPTION}: m, cm or mm).",
        setting="units",
    )


def _length(metres: float) -> str:
    """``12.3 km``, ``8.5 m``, ``42 cm``, ``4.5 mm``: readable at every scale."""
    if metres >= 1000.0:
        return f"{metres / 1000.0:.1f} km"
    if metres >= 1.0:
        return f"{metres:.1f} m"
    if metres >= 0.01:
        return f"{metres * 100.0:.0f} cm"
    return f"{metres * 1000.0:.1f} mm"


def _how(method: str, confidence: float) -> str:
    """How an estimate came about, for :meth:`Scan.describe`."""
    if method == "geometry":
        return f"detected, confidence {confidence:.2f}"
    if method == "axis":
        return "axis detected, sign by convention"
    return {"explicit": "as given", "crs": "georeferenced"}.get(method, "format convention")


def _check_choice(
    what: str,
    given: object,
    value: str,
    allowed: tuple[str, ...],
    *,
    extra: tuple[str, ...] = (),
) -> None:
    """Raise unless ``value`` (``given``, normalised) is one of ``allowed``; name ``given``."""
    if value not in allowed:
        also = f" (or {', '.join(extra)})" if extra else ""
        raise CloudFormatError(f"Unknown {what} {given!r}; use one of: {', '.join(allowed)}{also}.")


def _convention(reader: _Reader) -> str:
    """The up axis of a format by convention: y for (phone) OBJ exports, z otherwise."""
    return "y" if reader is read_obj else "z"


def _to_metres_z_up(world: FloatArray, scale: float, up: FloatArray) -> FloatArray:
    """Scale to metres and rotate ``up`` to +z; no arithmetic at all when nothing changes."""
    if scale != 1.0:
        world = world * scale
    rotation = rotation_to_z(up)
    if np.array_equal(rotation, np.eye(3)):
        return world
    return world @ rotation.T


def read_labels(path: str | Path) -> NDArray[np.uint8] | None:
    """Per-point labels stored in a file, aligned with the points of :func:`read_cloud`.

    Reads the ``label``/``classification`` column of text and PLY files and the PLY ``class``
    field. LAS classification is mapped to labels with :data:`ASPRS_TO_LABEL`.

    Returns:
        ``(N,)`` uint8 labels, or ``None`` when the file stores none (LAS files
        none of whose points were ever classified count as storing none).

    Raises:
        CloudFormatError: as :func:`read_cloud`, or labels that are not whole
            numbers within 0–255.
    """
    path = Path(path)
    data = _reader_for(path)(path)
    finite_world(data.world)
    return None if data.labels is None else labels_to_uint8(data.labels)


def write_cloud(
    cloud: PointCloud, path: str | Path, *, labels: NDArray[np.uint8] | None = None
) -> None:
    """Write a cloud's world coordinates, intensity, colours and optional labels.

    The format follows from the suffix (see :data:`WRITE_SUFFIXES`); the CRS is
    stored too. World coordinates are written without precision loss: doubles
    in PLY, 0.1 mm decimals in XYZ and a 0.001 m grid in LAS/LAZ.

    Args:
        cloud: The cloud to write.
        path: Destination file; it is overwritten.
        labels: One label per point (whole numbers within 0–255; LAS also requires
            them to be :class:`~trenchtwin.model.Label` values).

    Raises:
        CloudFormatError: unsupported suffix, labels that do not match the
            points, or data the format cannot store.
        OSError: the file cannot be written.
    """
    path = Path(path)
    suffix = _checked_suffix(path, WRITE_SUFFIXES, writing=True)
    point_labels = check_labels(labels, len(cloud))
    crs = " ".join((cloud.crs or "").split()) or None  # one line, as the file headers need
    world, intensity, rgb = cloud.world, cloud.intensity, cloud.rgb
    if suffix == ".xyz":
        write_xyz(path, world, intensity=intensity, rgb=rgb, labels=point_labels, crs=crs)
    elif suffix == ".ply":
        write_ply(path, world, intensity=intensity, rgb=rgb, labels=point_labels, crs=crs)
    else:
        write_las(
            path,
            world,
            intensity=intensity,
            rgb=rgb,
            labels=point_labels,
            crs=crs,
            compress=suffix == ".laz",
        )


def _checked_suffix(path: Path, supported: tuple[str, ...], *, writing: bool) -> str:
    suffix = path.suffix.lower()
    if suffix in supported:
        return suffix
    action = "write" if writing else "read"
    found = f"files of type {suffix!r}" if suffix else "files without an extension"
    raise CloudFormatError(f"Cannot {action} {found}. Supported types: {', '.join(supported)}.")


def _reader_for(path: Path) -> _Reader:
    """The reader for ``path``: by PLY/LAS signature first, then by suffix."""
    suffix = _checked_suffix(path, READ_SUFFIXES, writing=False)
    with path.open("rb") as handle:
        magic = handle.read(5)
    if not magic:
        raise CloudFormatError("The file is empty.")
    if magic.startswith(b"LASF"):
        return read_las
    if magic.startswith(b"ply") and magic[3:4] in (b"\n", b"\r"):
        return read_ply
    if suffix in (".las", ".laz"):
        return read_las
    if suffix == ".ply":
        return read_ply
    if suffix == ".obj":
        return read_obj
    if suffix == ".pts":
        return _read_pts
    return read_text


def _read_pts(path: Path) -> CloudData:
    return read_text(path, leica=True)


__all__ = [
    "ASPRS_TO_LABEL",
    "LABEL_TO_ASPRS",
    "READ_SUFFIXES",
    "SETTLED_CONFIDENCE",
    "UNITS",
    "UP_AXES",
    "UP_AXIS_ALIASES",
    "WRITE_SUFFIXES",
    "Y_UP_TO_Z_UP",
    "AmbiguousScanError",
    "CloudFormatError",
    "Scan",
    "Units",
    "UnitsEstimate",
    "UpAxis",
    "UpEstimate",
    "canonical_units",
    "canonical_up_axis",
    "estimate_units",
    "estimate_up",
    "load_scan",
    "read_cloud",
    "read_labels",
    "rotation_to_z",
    "write_cloud",
]
