"""LAS and LAZ point clouds through laspy (optional extra: ``pip install 'trenchtwin[las]'``).

Reading
-------
Scaled coordinates, intensity, RGB (16 → 8 bit), the classification (mapped
to labels with :data:`ASPRS_TO_LABEL`) and the CRS from the OGC WKT record or,
for legacy files, the GeoTIFF keys (normalised to ``EPSG:<code>``). Fields a
LAS file always has but that carry no data are dropped: intensities or
colours that are zero for every point, and the classification when no point
was ever classified (code 0).

Writing
-------
LAS 1.4 with point format 7 when the cloud has colours and 6 otherwise, a
0.001 m scale and offsets at the floored data minimum, so coordinates are
kept to ±0.5 mm. Every point is a single return. Labels become ASPRS classes
by :data:`LABEL_TO_ASPRS`, and the CRS an OGC WKT record (requires pyproj).
Intensities are stored as 16-bit values: they are rounded and clipped to
0–65535, after scaling by 65535 when they are fractions within 0–1
(normalised intensities). ``.laz`` files are compressed with lazrs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trenchtwin.io._common import CloudData, CloudFormatError, colors_to_uint8, software_id
from trenchtwin.io._crs import crs_to_wkt1, normalize_crs
from trenchtwin.model import FloatArray, Label, UInt8Array

#: ASPRS class written for each label. Labels without a standard class use the
#: user-definable range (64–255) of LAS 1.4 point formats 6–10.
LABEL_TO_ASPRS: Mapping[Label, int] = MappingProxyType(
    {
        Label.UNCLASSIFIED: 1,  # Unclassified
        Label.GROUND: 2,  # Ground
        Label.WALL: 64,  # user definable: trench wall
        Label.FLOOR: 65,  # user definable: trench floor
        Label.UTILITY: 66,  # user definable: buried utility
        Label.NOISE: 7,  # Low Point (noise)
    }
)
#: Label read for each ASPRS class; classes without an entry read as UNCLASSIFIED.
ASPRS_TO_LABEL: Mapping[int, Label] = MappingProxyType(
    {
        0: Label.UNCLASSIFIED,  # Created, never classified
        **{code: label for label, code in LABEL_TO_ASPRS.items()},
        18: Label.NOISE,  # High Noise
    }
)

#: Coordinate resolution of written files (metres).
LAS_SCALE = 0.001


def _lookup_table(pairs: Iterable[tuple[int, int]], default: int) -> UInt8Array:
    """A 256-entry uint8 table mapping each byte value through ``pairs``."""
    table = np.full(256, default, dtype=np.uint8)
    for key, value in pairs:
        table[key] = value
    return table


_CLASS_TO_LABEL = _lookup_table(ASPRS_TO_LABEL.items(), Label.UNCLASSIFIED)
_LABEL_TO_CLASS = _lookup_table(LABEL_TO_ASPRS.items(), 0)
_LABEL_KNOWN = np.isin(np.arange(256), list(LABEL_TO_ASPRS))
_INT32_MAX = np.iinfo(np.int32).max

#: GeoTIFF keys holding EPSG codes, and the range of codes that are EPSG codes.
_PROJECTED_CRS_KEY, _GEOGRAPHIC_CRS_KEY, _VERTICAL_CRS_KEY = 3072, 2048, 4096
_EPSG_KEY_RANGE = range(1024, 32767)
_NO_LAZ_BACKEND = (
    "LAZ files need the lazrs package, which is not installed. "
    "Install it with: pip install 'trenchtwin[las]'"
)


def read_las(path: Path) -> CloudData:
    """Read a LAS or LAZ file (compression is detected from the file itself)."""
    laspy = _require_laspy()
    with path.open("rb") as handle:
        try:
            with laspy.open(handle, closefd=False) as reader:
                header = reader.header
                if header.are_points_compressed and not laspy.LazBackend.detect_available():
                    raise CloudFormatError(_NO_LAZ_BACKEND)
                las = reader.read()
        except CloudFormatError:
            raise
        except Exception as exc:  # laspy and its LAZ backends raise many exception types
            raise CloudFormatError(f"The file is damaged or not a LAS/LAZ file ({exc}).") from exc
    if len(las.points) != header.point_count:
        raise CloudFormatError(
            f"The LAS file is truncated: its header announces {header.point_count} points "
            f"but it holds {len(las.points)}."
        )
    world = np.column_stack([np.asarray(las[axis], dtype=np.float64) for axis in ("x", "y", "z")])
    intensity = np.asarray(las.intensity)
    rgb = None
    if {"red", "green", "blue"} <= set(las.point_format.dimension_names):
        channels = np.column_stack([np.asarray(las[c]) for c in ("red", "green", "blue")])
        rgb = colors_to_uint8(channels) if channels.any() else None
    classification = np.asarray(las.classification, dtype=np.uint8)
    return CloudData(
        world=world,
        intensity=intensity.astype(np.float32) if intensity.any() else None,
        rgb=rgb,
        labels=_CLASS_TO_LABEL[classification] if classification.any() else None,
        crs=_crs_from_records(header),
    )


def write_las(
    path: Path,
    world: FloatArray,
    *,
    intensity: NDArray[np.float32] | None = None,
    rgb: UInt8Array | None = None,
    labels: UInt8Array | None = None,
    crs: str | None = None,
    compress: bool = False,
) -> None:
    """Write LAS 1.4 (point format 6, or 7 with colours); ``compress`` writes LAZ."""
    laspy = _require_laspy()
    if compress and not laspy.LazBackend.detect_available():
        raise CloudFormatError(_NO_LAZ_BACKEND)
    classes = None if labels is None else _labels_to_classes(labels)
    wkt = None if crs is None else crs_to_wkt1(crs)
    n = len(world)
    offsets = np.floor(world.min(axis=0)) if n else np.zeros(3)
    integers = np.rint((world - offsets) / LAS_SCALE)
    if n and np.max(integers) > _INT32_MAX:
        raise CloudFormatError(
            "The cloud is too large for a LAS file at millimetre resolution: it spans more "
            f"than {_INT32_MAX * LAS_SCALE / 1000:,.0f} km."
        )

    from laspy.vlrs.known import WktCoordinateSystemVlr

    header = laspy.LasHeader(point_format=7 if rgb is not None else 6, version="1.4")
    header.scales = np.full(3, LAS_SCALE)
    header.offsets = offsets
    header.generating_software = software_id()[:32]
    if wkt is not None:
        header.vlrs.append(WktCoordinateSystemVlr(wkt))
        header.global_encoding.wkt = True
    las = laspy.LasData(header=header, points=laspy.ScaleAwarePointRecord.zeros(n, header=header))
    for axis, name in enumerate(("X", "Y", "Z")):
        las[name] = integers[:, axis].astype(np.int32)
    las.return_number = np.ones(n, dtype=np.uint8)
    las.number_of_returns = np.ones(n, dtype=np.uint8)
    if intensity is not None:
        las.intensity = _intensity_to_uint16(intensity)
    if rgb is not None:
        for channel, name in enumerate(("red", "green", "blue")):
            las[name] = rgb[:, channel].astype(np.uint16) * 257  # 255 -> 65535
    if classes is not None:
        las.classification = classes
    with path.open("wb") as handle:
        las.write(handle, do_compress=compress)


def _require_laspy() -> Any:
    try:
        import laspy
    except ImportError as exc:
        raise CloudFormatError(
            "LAS and LAZ files need the optional laspy package. "
            "Install it with: pip install 'trenchtwin[las]'"
        ) from exc
    return laspy


def _labels_to_classes(labels: UInt8Array) -> UInt8Array:
    unknown = ~_LABEL_KNOWN[labels]
    if unknown.any():
        values = ", ".join(str(v) for v in np.unique(labels[unknown])[:5])
        known = ", ".join(f"{int(label)} ({label.name.lower()})" for label in LABEL_TO_ASPRS)
        raise CloudFormatError(
            f"Label value(s) {values} have no ASPRS class and cannot be written to LAS. "
            f"Known labels: {known}."
        )
    classes: UInt8Array = _LABEL_TO_CLASS[labels]
    return classes


def _intensity_to_uint16(intensity: NDArray[np.float32]) -> NDArray[np.uint16]:
    values = np.nan_to_num(intensity.astype(np.float64), nan=0.0, posinf=65535.0, neginf=0.0)
    if np.all((values >= 0.0) & (values <= 1.0)) and np.any(np.rint(values) != values):
        values = values * 65535.0  # normalised intensities
    return np.clip(np.rint(values), 0, 65535).astype(np.uint16)


def _crs_from_records(header: Any) -> str | None:
    """CRS from the WKT record (preferred, as LAS 1.4 requires) or the GeoTIFF keys."""
    from laspy.vlrs.known import GeoKeyDirectoryVlr, WktCoordinateSystemVlr

    records = [*header.vlrs, *(header.evlrs or [])]
    for record in records:
        if isinstance(record, WktCoordinateSystemVlr) and record.string.strip("\0 \t\r\n"):
            return normalize_crs(record.string.strip("\0"))
    for record in records:
        if isinstance(record, GeoKeyDirectoryVlr):
            return _crs_from_geokeys(record)
    return None


def _crs_from_geokeys(record: Any) -> str | None:
    values = {key.id: key.value_offset for key in record.geo_keys if key.tiff_tag_location == 0}
    horizontal = next(
        (
            values[key]
            for key in (_PROJECTED_CRS_KEY, _GEOGRAPHIC_CRS_KEY)
            if values.get(key) in _EPSG_KEY_RANGE
        ),
        None,
    )
    if horizontal is None:
        return None
    vertical = values.get(_VERTICAL_CRS_KEY)
    return f"EPSG:{horizontal}+{vertical}" if vertical in _EPSG_KEY_RANGE else f"EPSG:{horizontal}"
