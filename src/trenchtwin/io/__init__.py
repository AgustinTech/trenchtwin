"""Point cloud file I/O.

Public API: :func:`read_cloud`, :func:`write_cloud`, :func:`read_labels` and
:class:`CloudFormatError`.

======================  ======  =====  =========================================
Format                  Read    Write  Notes
======================  ======  =====  =========================================
``.xyz .txt .csv``      yes     .xyz   delimiter, header and decimal comma detected
``.pts`` (Leica)        yes     no     point count lines, 12-bit intensity
``.ply``                yes     yes    ascii and binary; meshes read as vertices
``.las .laz``           yes     yes    needs ``trenchtwin[las]``; LAS 1.4 written
``.obj``                yes     no     vertices of phone LiDAR meshes, y-up
======================  ======  =====  =========================================

Conventions
-----------
* Files hold *world* coordinates. :func:`read_cloud` builds clouds with
  :meth:`PointCloud.from_world`, so projected (UTM-size) coordinates get an
  offset; :func:`write_cloud` writes ``cloud.world`` in double precision
  (LAS: 0.001 m resolution).
* Clouds are z-up. ``up_axis="y"`` converts y-up scans (ARKit and most phone
  apps) with the rotation :data:`Y_UP_TO_Z_UP`; ``"auto"`` does so for OBJ
  files only, the usual export of mobile scanning apps.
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
from pathlib import Path
from typing import Final, Literal, TypeAlias, get_args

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
from trenchtwin.io._ply import read_ply, write_ply
from trenchtwin.io._text import read_text, write_xyz
from trenchtwin.model import FloatArray, PointCloud

#: Lower-case suffixes accepted by :func:`read_cloud`.
READ_SUFFIXES: tuple[str, ...] = (".xyz", ".txt", ".csv", ".pts", ".ply", ".las", ".laz", ".obj")
#: Lower-case suffixes accepted by :func:`write_cloud`.
WRITE_SUFFIXES: tuple[str, ...] = (".xyz", ".ply", ".las", ".laz")

#: Vertical axis of the coordinates in a file: ``"auto"`` (``"y"`` for OBJ, else ``"z"``).
UpAxis: TypeAlias = Literal["auto", "z", "y"]

#: Rotation from y-up to z-up coordinates: +90° about x, ``(x, y, z) -> (x, -z, y)``.
#: Proper (determinant +1), so handedness is kept: an ARKit scan's forward
#: direction (−z) becomes +y and its up direction (+y) becomes +z.
Y_UP_TO_Z_UP: Final[FloatArray] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
Y_UP_TO_Z_UP.setflags(write=False)

_Reader = Callable[[Path], CloudData]


def read_cloud(path: str | Path, *, crs: str | None = None, up_axis: UpAxis = "auto") -> PointCloud:
    """Read a point cloud; the format follows from the suffix (or the PLY/LAS signature).

    Args:
        path: The file to read; see :data:`READ_SUFFIXES`.
        crs: Coordinate reference system of the data, overriding any CRS stored
            in the file (blank strings are ignored). ``"EPSG:25830"``, ``"25830"``
            and, with pyproj, names or WKT are accepted; codes are normalised to
            ``"EPSG:<code>"``.
        up_axis: Vertical axis of the file's coordinates. ``"y"`` rotates y-up
            data to z-up (:data:`Y_UP_TO_Z_UP`); ``"auto"`` means ``"y"`` for
            ``.obj`` files (the convention of mobile scanning apps) and ``"z"``
            for every other format.

    Returns:
        The cloud, with an offset when its coordinates are georeferenced.

    Raises:
        CloudFormatError: unsupported suffix, unknown ``crs`` or ``up_axis``, or a
            file that is empty, damaged or lacks x/y/z coordinates.
        OSError: the file cannot be opened.
    """
    if up_axis not in get_args(UpAxis):
        raise CloudFormatError(f"Unknown up axis {up_axis!r}; use 'auto', 'z' or 'y'.")
    override = normalize_crs(crs, strict=True)
    path = Path(path)
    reader = _reader_for(path)
    data = reader(path)
    world = finite_world(data.world)
    if up_axis == "y" or (up_axis == "auto" and reader is read_obj):
        world = world @ Y_UP_TO_Z_UP.T
    return PointCloud.from_world(
        world, crs=override or data.crs, intensity=data.intensity, rgb=data.rgb
    )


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
    "WRITE_SUFFIXES",
    "Y_UP_TO_Z_UP",
    "CloudFormatError",
    "UpAxis",
    "read_cloud",
    "read_labels",
    "write_cloud",
]
