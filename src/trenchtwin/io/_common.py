"""Building blocks shared by the point cloud readers and writers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trenchtwin.model import FloatArray, UInt8Array

#: A decimal number as NumPy's text parser accepts it (no hex, no underscores).
NUMBER = re.compile(r"[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?|inf(?:inity)?|nan)", re.I)


class CloudFormatError(ValueError):
    """A point cloud file cannot be read or written.

    Messages are written for end users (the web UI shows them verbatim): they
    say what is wrong and, where possible, how to fix it. They never contain
    file system paths.
    """


@dataclass(slots=True)
class CloudData:
    """Arrays decoded from a file, in world coordinates, before validation."""

    #: (N, 3) float64 world coordinates.
    world: FloatArray
    intensity: NDArray[np.float32] | None = None
    rgb: UInt8Array | None = None
    #: (N,) label values as stored in the file; validated only when requested.
    labels: NDArray[Any] | None = None
    crs: str | None = None


def colors_to_uint8(values: NDArray[Any]) -> UInt8Array:
    """Convert colour channels stored as 8-bit, 16-bit or normalised values to 8 bit.

    One rule is chosen for all channels and points:

    * whole numbers within 0–255 are kept;
    * whole numbers up to 65535 are 16-bit colours and keep their high byte
      (``v >> 8``), which inverts both the ``v * 256`` and the ``v * 257``
      up-scaling conventions;
    * values within 0–1 with a fractional part are normalised colours and are
      scaled by 255. Other fractional values are rounded first.

    Raises:
        CloudFormatError: a value is negative, above 65535 or not finite.
    """
    channels = np.asarray(values)
    if channels.size == 0:
        return np.zeros(channels.shape, dtype=np.uint8)
    if channels.dtype.kind == "f":
        if not np.all(np.isfinite(channels)):
            raise CloudFormatError("Colour values must be finite numbers.")
        rounded = np.rint(channels)
        if np.min(channels) >= 0.0 and np.max(channels) <= 1.0 and np.any(rounded != channels):
            return np.rint(channels * 255.0).astype(np.uint8)
        channels = rounded
    low, high = np.min(channels), np.max(channels)
    if low < 0 or high > 65535:
        raise CloudFormatError(
            "Colour values must lie within 0–255 (8 bit) or 0–65535 (16 bit); "
            f"found values from {low:g} to {high:g}."
        )
    as_uint16 = channels.astype(np.uint16)
    if high > 255:
        as_uint16 >>= 8
    return as_uint16.astype(np.uint8)


def labels_to_uint8(values: NDArray[Any]) -> UInt8Array:
    """Validate label values (whole numbers within 0–255) and return them as uint8.

    Raises:
        CloudFormatError: a value is fractional, negative, above 255 or not a number.
    """
    labels = np.asarray(values)
    if labels.dtype.kind == "b":
        return labels.astype(np.uint8)
    if labels.dtype.kind not in "iuf":
        raise CloudFormatError("Labels must be whole numbers within 0–255.")
    if labels.size:
        if labels.dtype.kind == "f" and not np.all(np.rint(labels) == labels):
            raise CloudFormatError("Labels must be whole numbers within 0–255.")
        low, high = np.min(labels), np.max(labels)
        if low < 0 or high > 255:
            raise CloudFormatError(
                f"Labels must be whole numbers within 0–255; found values from {low:g} to {high:g}."
            )
    return labels.astype(np.uint8)


def check_labels(labels: NDArray[Any] | None, n_points: int) -> UInt8Array | None:
    """Validate labels passed to a writer: one whole number within 0–255 per point."""
    if labels is None:
        return None
    array = np.asarray(labels)
    if array.ndim != 1:
        raise CloudFormatError(
            f"Labels must be a one-dimensional array; got an array of shape {array.shape}."
        )
    if len(array) != n_points:
        raise CloudFormatError(
            f"Got {len(array)} labels for {n_points} points. Pass exactly one label per point."
        )
    return labels_to_uint8(array)


def field_problem(
    fields: Sequence[str], columns: Sequence[int], *, decimal_comma: bool = False
) -> str | None:
    """Describe why a split text line cannot provide numbers for ``columns``.

    ``decimal_comma`` accepts ``1,5`` for ``1.5``; messages quote the fields as
    written. Returns ``None`` when every requested field is a number.
    """
    needed = max(columns) + 1
    if len(fields) < needed:
        what = "point needs at least 3 (x, y and z)" if needed == 3 else f"line needs {needed}"
        return f"found {len(fields)} value(s), but each {what}."
    for column in columns:
        token = fields[column].strip().strip('"')
        if not NUMBER.fullmatch(token.replace(",", ".") if decimal_comma else token):
            return f"{fields[column].strip()!r} in column {column + 1} is not a number."
    return None


def finite_world(world: FloatArray) -> FloatArray:
    """Return ``world`` if it holds at least one point and only finite coordinates.

    Raises:
        CloudFormatError: there are no points or some coordinates are NaN or infinite.
    """
    if len(world) == 0:
        raise CloudFormatError("The file contains no points.")
    finite = np.isfinite(world).all(axis=1)
    if not finite.all():
        bad = np.flatnonzero(~finite)
        raise CloudFormatError(
            f"{len(bad)} point(s) have NaN or infinite coordinates (the first is point "
            f"{bad[0] + 1}). Remove them from the file and try again."
        )
    return world


def software_id() -> str:
    """Name and version of this package, recorded in the files it writes."""
    from trenchtwin import __version__

    return f"TrenchTwin {__version__}"
