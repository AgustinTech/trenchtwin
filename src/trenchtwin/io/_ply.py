"""Stanford PLY point clouds: ``ascii``, ``binary_little_endian`` and ``binary_big_endian``.

Reading
-------
The header is parsed completely: ``comment`` and ``obj_info`` lines, every
element with its scalar and list properties, and all PLY scalar types with
their sized aliases (``float32``, ``uint8``, ...). Only the ``vertex``
element is decoded — binary data with a single ``np.frombuffer`` call.
Elements before it are skipped exactly (variable-length lists included);
elements after it, such as ``face``, are not read at all.

Vertex properties, matched case-insensitively:

* ``x``, ``y``, ``z`` — required, any numeric type;
* intensity — ``intensity`` or ``scalar_intensity``;
* colour — ``red``/``green``/``blue``, ``r``/``g``/``b`` or ``diffuse_red``/...;
  8-bit, 16-bit or normalised floats, converted to 8 bit;
* label — ``label``, ``classification``, ``scalar_label``, ``scalar_classification`` or ``class``.

A ``comment crs EPSG:25830`` header line gives the CRS.

Writing
-------
``binary_little_endian`` with ``double x, y, z`` followed, when present, by
``float intensity``, ``uchar red, green, blue`` and ``uchar label``, and a
``comment crs ...`` line. Reading the file back is exact.
"""

from __future__ import annotations

import io
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

from trenchtwin.io._common import (
    CloudData,
    CloudFormatError,
    colors_to_uint8,
    field_problem,
    software_id,
)
from trenchtwin.io._crs import crs_from_comment
from trenchtwin.model import FloatArray, UInt8Array

#: PLY scalar type names (and their sized aliases) -> NumPy type codes.
_TYPES: dict[str, str] = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}
#: Byte order of each PLY format; ``None`` marks text data.
_BYTE_ORDERS: dict[str, str | None] = {
    "ascii": None,
    "binary_little_endian": "<",
    "binary_big_endian": ">",
}
#: Vertex property names (lower case) of each role, in order of preference.
_ROLE_NAMES: dict[str, tuple[str, ...]] = {
    "x": ("x",),
    "y": ("y",),
    "z": ("z",),
    "intensity": ("intensity", "scalar_intensity"),
    "red": ("red", "r", "diffuse_red"),
    "green": ("green", "g", "diffuse_green"),
    "blue": ("blue", "b", "diffuse_blue"),
    "label": ("label", "classification", "scalar_label", "scalar_classification", "class"),
}
_COLOR_ROLES = ("red", "green", "blue")
#: PLY type names used by the writer, by NumPy type code.
_WRITE_TYPES = {"<f8": "double", "<f4": "float", "u1": "uchar"}
_MAX_HEADER_BYTES = 1 << 20
_NON_BLANK = re.compile(rb"\S")


@dataclass(slots=True)
class _Property:
    name: str
    #: NumPy type code of the value, or of the items of a list property.
    type: str
    #: NumPy type code of the length prefix of a list property; ``None`` for scalars.
    count_type: str | None = None


@dataclass(slots=True)
class _Element:
    name: str
    count: int
    properties: list[_Property] = field(default_factory=list)

    @property
    def has_lists(self) -> bool:
        return any(prop.count_type is not None for prop in self.properties)


@dataclass(slots=True)
class _Header:
    #: ``"<"`` or ``">"`` for binary data, ``None`` for ASCII.
    byte_order: str | None
    elements: list[_Element]
    comments: list[str]
    #: Number of header lines, ``ply`` and ``end_header`` included.
    n_lines: int


def read_ply(path: Path) -> CloudData:
    """Read the vertices of a PLY file."""
    with path.open("rb") as handle:
        header = _read_header(handle)
        vertex = _vertex_element(header)
        roles = _resolve_roles(vertex)
        if header.byte_order is None:
            values = _read_ascii(handle, header, vertex, roles)
        else:
            values = _read_binary(handle, header, vertex, roles, header.byte_order)
    crs = None
    for comment in header.comments:
        crs = crs_from_comment(comment) or crs
    rgb = None
    if "red" in values:
        rgb = colors_to_uint8(np.column_stack([values[role] for role in _COLOR_ROLES]))
    return CloudData(
        world=np.column_stack([values[axis].astype(np.float64) for axis in ("x", "y", "z")]),
        intensity=values["intensity"].astype(np.float32) if "intensity" in values else None,
        rgb=rgb,
        labels=values.get("label"),
        crs=crs,
    )


def write_ply(
    path: Path,
    world: FloatArray,
    *,
    intensity: NDArray[np.float32] | None = None,
    rgb: UInt8Array | None = None,
    labels: UInt8Array | None = None,
    crs: str | None = None,
) -> None:
    """Write a binary little-endian PLY with double precision coordinates."""
    fields: list[tuple[str, str]] = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    if intensity is not None:
        fields.append(("intensity", "<f4"))
    if rgb is not None:
        fields += [(name, "u1") for name in _COLOR_ROLES]
    if labels is not None:
        fields.append(("label", "u1"))
    records = np.empty(len(world), dtype=fields)
    for axis, name in enumerate(("x", "y", "z")):
        records[name] = world[:, axis]
    if intensity is not None:
        records["intensity"] = intensity
    if rgb is not None:
        for channel, name in enumerate(_COLOR_ROLES):
            records[name] = rgb[:, channel]
    if labels is not None:
        records["label"] = labels
    lines = ["ply", "format binary_little_endian 1.0", f"comment generated by {software_id()}"]
    if crs:
        lines.append(f"comment crs {crs}")
    lines.append(f"element vertex {len(records)}")
    lines += [f"property {_WRITE_TYPES[code]} {name}" for name, code in fields]
    lines.append("end_header")
    with path.open("wb") as handle:
        handle.write(("\n".join(lines) + "\n").encode("utf-8"))
        records.tofile(handle)


def _read_header(handle: BinaryIO) -> _Header:
    if handle.readline(8).strip() != b"ply":
        raise CloudFormatError("Not a PLY file: the first line must be 'ply'.")
    byte_order: str | None = None
    has_format = False
    elements: list[_Element] = []
    comments: list[str] = []
    n_lines, n_bytes = 1, 4
    while True:
        raw = handle.readline(_MAX_HEADER_BYTES)
        n_lines += 1
        n_bytes += len(raw)
        if not raw:
            raise CloudFormatError("The PLY header is incomplete: 'end_header' is missing.")
        if n_bytes > _MAX_HEADER_BYTES:
            raise CloudFormatError("The PLY header is longer than 1 MiB; the file is damaged.")
        line = raw.decode("utf-8", errors="replace").strip()
        words = line.split()
        if not words or words[0] == "obj_info":
            continue
        keyword = words[0]
        if keyword == "end_header":
            break
        if keyword == "comment":
            comments.append(line[len(keyword) :].strip())
        elif keyword == "format":
            if len(words) != 3 or words[1] not in _BYTE_ORDERS:
                raise CloudFormatError(
                    f"Unsupported PLY format {' '.join(words[1:])!r}. Expected ascii, "
                    "binary_little_endian or binary_big_endian."
                )
            byte_order, has_format = _BYTE_ORDERS[words[1]], True
        elif keyword == "element":
            if len(words) != 3 or not (words[2].isascii() and words[2].isdigit()):
                raise CloudFormatError(f"Invalid PLY header line {n_lines}: {line[:80]!r}.")
            elements.append(_Element(words[1], int(words[2])))
        elif keyword == "property":
            if not elements:
                raise CloudFormatError(
                    f"Invalid PLY header line {n_lines}: a property must follow an element."
                )
            elements[-1].properties.append(_parse_property(words, n_lines))
        else:
            raise CloudFormatError(f"Invalid PLY header line {n_lines}: {line[:80]!r}.")
    if not has_format:
        raise CloudFormatError("The PLY header has no 'format' line.")
    return _Header(byte_order, elements, comments, n_lines)


def _parse_property(words: list[str], lineno: int) -> _Property:
    def type_code(name: str) -> str:
        code = _TYPES.get(name.lower())
        if code is None:
            raise CloudFormatError(f"Unknown PLY property type {name!r} on header line {lineno}.")
        return code

    if len(words) == 3 and words[1] != "list":
        return _Property(words[2], type_code(words[1]))
    if len(words) == 5 and words[1] == "list":
        count_type = type_code(words[2])
        if count_type.startswith("f"):
            raise CloudFormatError(
                f"Invalid PLY header line {lineno}: list lengths must have an integer type."
            )
        return _Property(words[4], type_code(words[3]), count_type)
    raise CloudFormatError(f"Invalid PLY header line {lineno}: {' '.join(words)[:80]!r}.")


def _vertex_element(header: _Header) -> _Element:
    vertex = next((e for e in header.elements if e.name.lower() == "vertex"), None)
    if vertex is None:
        raise CloudFormatError("The PLY file has no 'vertex' element, so it holds no points.")
    if vertex.has_lists:
        raise CloudFormatError("PLY vertex elements with list properties are not supported.")
    names = [prop.name for prop in vertex.properties]
    duplicate = next((name for name in names if names.count(name) > 1), None)
    if duplicate is not None:
        raise CloudFormatError(f"The PLY vertex element defines the property {duplicate!r} twice.")
    return vertex


def _resolve_roles(vertex: _Element) -> dict[str, str]:
    """Role -> vertex property name; colours only as a complete triple."""
    by_lower: dict[str, str] = {}
    for prop in vertex.properties:
        by_lower.setdefault(prop.name.lower(), prop.name)
    roles: dict[str, str] = {}
    for role, candidates in _ROLE_NAMES.items():
        name = next((by_lower[c] for c in candidates if c in by_lower), None)
        if name is not None:
            roles[role] = name
    missing = [axis for axis in ("x", "y", "z") if axis not in roles]
    if missing:
        raise CloudFormatError(
            f"The PLY vertex element has no {' or '.join(map(repr, missing))} property."
        )
    if not all(role in roles for role in _COLOR_ROLES):
        for role in _COLOR_ROLES:
            roles.pop(role, None)
    return roles


def _truncated(vertex: _Element) -> CloudFormatError:
    return CloudFormatError(
        f"The PLY file is truncated: its header announces {vertex.count} vertices but the "
        "data ends early."
    )


def _read_binary(
    handle: BinaryIO, header: _Header, vertex: _Element, roles: dict[str, str], order: str
) -> dict[str, NDArray[Any]]:
    remaining = os.fstat(handle.fileno()).st_size - handle.tell()
    for element in header.elements:
        if element is vertex:
            break
        skipped = _skip_binary_element(handle, element, order, remaining)
        if skipped is None:
            raise _truncated(vertex)
        remaining -= skipped
    dtype = np.dtype([(prop.name, order + prop.type) for prop in vertex.properties])
    n_bytes = vertex.count * dtype.itemsize
    if n_bytes > remaining:
        raise _truncated(vertex)
    records = np.frombuffer(handle.read(n_bytes), dtype=dtype, count=vertex.count)
    return {role: records[name] for role, name in roles.items()}


def _skip_binary_element(
    handle: BinaryIO, element: _Element, order: str, remaining: int
) -> int | None:
    """Skip the data of ``element``; return the bytes skipped, or ``None`` if truncated."""
    if not element.has_lists:
        size = element.count * sum(np.dtype(prop.type).itemsize for prop in element.properties)
        if size > remaining:
            return None
        handle.seek(size, io.SEEK_CUR)
        return size
    # Variable-length records: follow the length prefix of every list.
    layout = [
        (
            np.dtype(prop.type).itemsize,
            None
            if prop.count_type is None
            else struct.Struct(order + np.dtype(prop.count_type).char),
        )
        for prop in element.properties
    ]
    data = handle.read(remaining)
    offset = 0
    for _ in range(element.count):
        for item_size, prefix in layout:
            if prefix is None:
                offset += item_size
                continue
            if offset + prefix.size > len(data):
                return None
            (length,) = prefix.unpack_from(data, offset)
            if length < 0:
                raise CloudFormatError(
                    f"The PLY element {element.name!r} has a negative list length."
                )
            offset += prefix.size + length * item_size
        if offset > len(data):
            return None
    handle.seek(offset - len(data), io.SEEK_CUR)
    return offset


def _read_ascii(
    handle: BinaryIO, header: _Header, vertex: _Element, roles: dict[str, str]
) -> dict[str, NDArray[Any]]:
    names = [prop.name for prop in vertex.properties]
    usecols = [names.index(name) for name in roles.values()]
    if vertex.count == 0:
        return {role: np.zeros(0) for role in roles}
    data = handle.read()
    start, first_lineno = 0, header.n_lines + 1
    for element in header.elements:  # one line per instance of the elements before the vertex
        if element is vertex:
            break
        for _ in range(element.count):
            start = data.find(b"\n", start) + 1
            if start == 0:
                raise _truncated(vertex)
            first_lineno += 1
    body = data[start:]
    if _NON_BLANK.search(body) is None:
        raise _truncated(vertex)
    try:
        table = np.loadtxt(
            io.BytesIO(body),
            dtype=np.float64,
            comments=None,
            max_rows=vertex.count,
            usecols=usecols,
            ndmin=2,
            encoding="latin-1",
        )
    except ValueError as exc:
        raise _ascii_problem(body, first_lineno, vertex.count, usecols) from exc
    if len(table) < vertex.count:
        raise _truncated(vertex)
    return {role: table[:, index] for index, role in enumerate(roles)}


def _ascii_problem(
    body: bytes, first_lineno: int, count: int, usecols: list[int]
) -> CloudFormatError:
    """Describe the first malformed line among the ``count`` vertex lines of ``body``."""
    rows = 0
    for lineno, raw in enumerate(body.split(b"\n"), start=first_lineno):
        fields = raw.decode("latin-1").split()
        if not fields:
            continue
        problem = field_problem(fields, usecols)
        if problem is not None:
            return CloudFormatError(f"Line {lineno}: {problem}")
        rows += 1
        if rows == count:
            break
    return CloudFormatError("The PLY vertex data could not be read as numbers.")
