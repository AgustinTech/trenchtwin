"""Wavefront OBJ meshes read as point clouds (phone LiDAR exports).

Only vertex lines are read: ``v x y z``, optionally followed by a homogeneous
``w`` (ignored) or by the ``r g b`` vertex colours that Polycam, 3D Scanner
App, Scaniverse and MeshLab write. Colours are 0–1 floats by OBJ convention;
files whose colours exceed 1 are read as 0–255 (or 16-bit) values. Colours
are kept only when every vertex has them. Every other statement (``vn``,
``vt``, ``f``, ``o``, ``g``, ``s``, ``usemtl``, ``mtllib``, comments, ...) is
ignored.

Speed: line starts are classified with NumPy over the raw bytes, the runs of
consecutive vertex lines are sliced out of the buffer in one join and NumPy's
C parser reads them, so no Python code runs per line (about 1 s per million
vertices for a complete mesh file). Line-by-line parsing only runs to pinpoint
the offending line of a malformed file.

OBJ files from mobile apps are y-up (ARKit convention): ``read_cloud`` turns
them to z-up unless told otherwise.
"""

from __future__ import annotations

import codecs
import io
import re
from pathlib import Path

import numpy as np

from trenchtwin.io._common import CloudData, CloudFormatError, colors_to_uint8, field_problem
from trenchtwin.model import FloatArray, UInt8Array

_V, _SPACE, _TAB, _NEWLINE = ord("v"), ord(" "), ord("\t"), ord("\n")
_INDENT = re.compile(rb"^[ \t]+", re.MULTILINE)


def read_obj(path: Path) -> CloudData:
    """Read the vertices (and vertex colours) of an OBJ file."""
    data = path.read_bytes()
    if data.startswith(codecs.BOM_UTF8):
        data = data[len(codecs.BOM_UTF8) :]
    vertex_text, first_vertex = _vertex_lines(data)
    if first_vertex is None:
        raise CloudFormatError(
            "The OBJ file has no vertices ('v x y z' lines), so it holds no points."
        )
    n_values = len(first_vertex.split(b"#", 1)[0].split()) - 1
    table = None
    if n_values >= 6:
        table = _parse(vertex_text, (1, 2, 3, 4, 5, 6))
    if table is None:  # no colours, or not on every vertex line
        table = _parse(vertex_text, (1, 2, 3))
    if table is None:
        raise _locate_problem(path)
    rgb = _colors(table[:, 3:6]) if table.shape[1] == 6 else None
    return CloudData(world=np.ascontiguousarray(table[:, :3]), rgb=rgb)


def _vertex_lines(data: bytes) -> tuple[bytes, bytes | None]:
    """All ``v`` lines of ``data`` joined, and the first of them (``None`` without vertices)."""
    if not data:
        return b"", None
    if b"\r" in data and data.count(b"\r") != data.count(b"\r\n"):
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")  # classic Mac line ends
    buffer = np.frombuffer(data, dtype=np.uint8)
    starts = np.flatnonzero(buffer == _NEWLINE) + 1
    starts = np.concatenate(([0], starts[starts < len(buffer)]))
    first_char = buffer[starts]
    if np.any((first_char == _SPACE) | (first_char == _TAB)):  # rare: indented statements
        return _vertex_lines(_INDENT.sub(b"", data))
    ends = np.append(starts[1:], len(buffer))
    second = buffer[np.minimum(starts + 1, len(buffer) - 1)]
    is_vertex = (first_char == _V) & ((second == _SPACE) | (second == _TAB))
    if not is_vertex.any():
        return b"", None
    # Runs of consecutive vertex lines: OBJ files list vertices in a few large blocks.
    # Each run ends with a newline (only the last line of the file may lack one).
    edges = np.diff(is_vertex.astype(np.int8), prepend=np.int8(0), append=np.int8(0))
    run_starts = starts[np.flatnonzero(edges == 1)].tolist()
    run_ends = ends[np.flatnonzero(edges == -1) - 1].tolist()
    text = b"".join(data[begin:end] for begin, end in zip(run_starts, run_ends, strict=True))
    first = int(np.argmax(is_vertex))
    return text, data[starts[first] : ends[first]]


def _parse(text: bytes, usecols: tuple[int, ...]) -> FloatArray | None:
    """Parse the vertex lines (at least one); ``None`` if a line lacks a requested number."""
    try:
        table = np.loadtxt(
            io.BytesIO(text),
            dtype=np.float64,
            comments="#",
            usecols=usecols,
            ndmin=2,
            encoding="latin-1",
        )
    except ValueError:
        return None
    return np.asarray(table, dtype=np.float64)


def _colors(values: FloatArray) -> UInt8Array | None:
    """8-bit colours: 0–1 floats by OBJ convention, larger values as 8- or 16-bit."""
    if np.all((values >= 0.0) & (values <= 1.0)):
        return np.rint(values * 255.0).astype(np.uint8)
    try:
        return colors_to_uint8(values)
    except CloudFormatError:
        return None  # not colours after all (some writers append other per-vertex values)


def _locate_problem(path: Path) -> CloudFormatError:
    """Describe the first malformed vertex line (slow, only runs for broken files)."""
    with path.open(encoding="latin-1", newline=None) as handle:
        for lineno, line in enumerate(handle, start=1):
            fields = line.split("#", 1)[0].split()
            if not fields or fields[0] != "v":
                continue
            problem = field_problem(fields[1:], (0, 1, 2))
            if problem is not None:
                return CloudFormatError(f"Line {lineno}: {problem}")
    return CloudFormatError("The OBJ vertex lines could not be read as numbers.")
