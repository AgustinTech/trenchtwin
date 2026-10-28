"""Delimited text point clouds: ``.xyz``, ``.txt``, ``.csv`` and Leica ``.pts``.

Reading
-------
* The delimiter is detected from the first data lines: semicolon, comma or
  whitespace (spaces and tabs). Semicolon- and whitespace-separated files may
  use a decimal comma (``440012,25;4474003,10;101,75``) as European
  spreadsheet exports do; comma-separated files cannot.
* Lines starting with ``#`` or ``//`` are comments, ``#`` also ends a data
  line early, and blank lines are skipped.
* Columns are named by a header row or by the last comment line before the
  data (``# x y z intensity`` or CloudCompare's ``//X,Y,Z,R,G,B``). Names
  are matched case-insensitively and may carry units (``Easting (m)``).
  Without names the columns follow from their number: ``x y z``,
  ``x y z intensity``, ``x y z r g b`` or ``x y z intensity r g b``; any other
  number of columns reads the first three as ``x y z``. Inferred colour
  columns whose values cannot be colours (normals, for instance) are ignored.
* A leading line holding a single whole number is a point count. In Leica
  ``.pts`` files every such line opens a block of points and the counts must
  add up to the points read; PTS intensities (whole numbers within
  −2048…2047) are mapped to the 16-bit LAS scale ``(i + 2048) × 16``.
* RGB may be 8-bit, 16-bit or normalised to 0–1; it is converted to 8 bit.
* A leading comment such as ``# crs EPSG:25830`` gives the CRS.
* NumPy's C parser reads the data (about 0.5 s per million points). A
  line-by-line pass runs only when it fails: it pinpoints the offending line
  or, for valid files, skips PTS block counts and ``//`` comments in the body.

Writing
-------
``.xyz``: space separated ``x y z [intensity] [r g b] [label]`` with 0.1 mm
resolution, preceded by ``# crs <crs>`` (when known) and ``# x y z ...``
comment lines, so that the file reads back with its columns and CRS.
Intensities are written with 9 significant digits (exact for float32).
"""

from __future__ import annotations

import codecs
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trenchtwin.io._common import (
    NUMBER,
    CloudData,
    CloudFormatError,
    colors_to_uint8,
    field_problem,
)
from trenchtwin.io._crs import crs_from_comment
from trenchtwin.model import FloatArray, UInt8Array

#: Column roles, in the order parsed tables store them.
_ROLES = ("x", "y", "z", "intensity", "red", "green", "blue", "label")
_COLOR_ROLES = ("red", "green", "blue")
#: Header names (lower case, units removed) of each role.
_ALIASES: dict[str, tuple[str, ...]] = {
    "x": ("x", "easting", "east"),
    "y": ("y", "northing", "north"),
    "z": ("z", "elevation", "elev", "height", "altitude"),
    "intensity": ("intensity", "i", "scalar_intensity"),
    "red": ("r", "red", "rf"),
    "green": ("g", "green", "gf"),
    "blue": ("b", "blue", "bf"),
    "label": ("label", "classification", "class", "scalar_label", "scalar_classification"),
}
_ROLE_OF_NAME = {alias: role for role, aliases in _ALIASES.items() for alias in aliases}
#: Roles of unnamed columns, by number of columns.
_ROLES_BY_COUNT: dict[int, tuple[str, ...]] = {
    3: ("x", "y", "z"),
    4: ("x", "y", "z", "intensity"),
    6: ("x", "y", "z", "red", "green", "blue"),
    7: ("x", "y", "z", "intensity", "red", "green", "blue"),
}
#: (delimiter, decimal comma) candidates in order of preference; ``None`` is whitespace.
_DIALECTS: tuple[tuple[str | None, bool], ...] = (
    (";", False),
    (";", True),
    (",", False),
    (None, False),
    (None, True),
)
_SAMPLE_LINES = 20
_COUNT_LINE = re.compile(r"\+?\d+")
_NAME_SEPARATORS = re.compile(r"[\s,;]+")
_UNITS = re.compile(r"\s*[(\[][^)\]]*[)\]]$")
_PTS_INTENSITY_RANGE = (-2048.0, 2047.0)
#: Rows formatted per write call: bounds memory while keeping formatting in C.
_WRITE_CHUNK = 100_000


@dataclass(slots=True)
class _Layout:
    """How the data lines of a text file are laid out."""

    encoding: str
    #: Physical lines before the first data line (comments, count, header row).
    skiprows: int
    delimiter: str | None
    decimal_comma: bool
    quoted: bool
    #: Role -> column index, in :data:`_ROLES` order.
    columns: dict[str, int]
    #: Whether a header named the columns (otherwise they follow from their number).
    named: bool
    #: Point count announced by a leading count line.
    declared: int | None
    leica: bool
    crs: str | None


def read_text(path: Path, *, leica: bool = False) -> CloudData:
    """Read a delimited text cloud; ``leica`` applies the ``.pts`` conventions."""
    layout = _inspect(path, leica=leica)
    roles = list(layout.columns)
    table, block_counts = _parse(path, layout, [layout.columns[role] for role in roles])
    if leica and layout.declared is not None:
        declared = layout.declared + sum(block_counts)
        if declared != len(table):
            raise CloudFormatError(
                f"The PTS file announces {declared} points but contains {len(table)}. "
                "It may be truncated or damaged."
            )
    column = {role: table[:, index] for index, role in enumerate(roles)}
    intensity = None
    if "intensity" in column:
        values = column["intensity"]
        intensity = (_pts_intensity(values) if leica else values).astype(np.float32)
    rgb = None
    if "red" in column:
        rgb = _colors(table[:, [roles.index(role) for role in _COLOR_ROLES]], strict=layout.named)
    return CloudData(
        world=np.ascontiguousarray(table[:, :3]),
        intensity=intensity,
        rgb=rgb,
        labels=column.get("label"),
        crs=layout.crs,
    )


def write_xyz(
    path: Path,
    world: FloatArray,
    *,
    intensity: NDArray[np.float32] | None = None,
    rgb: UInt8Array | None = None,
    labels: UInt8Array | None = None,
    crs: str | None = None,
) -> None:
    """Write ``x y z [intensity] [r g b] [label]`` lines with a naming comment header."""
    n = len(world)
    names = ["x", "y", "z"]
    formats = ["%.4f"] * 3
    columns: list[NDArray[Any]] = [world]
    if intensity is not None:
        names.append("intensity")
        formats.append("%.9g")
        columns.append(intensity.reshape(n, 1))
    if rgb is not None:
        names += ["r", "g", "b"]
        formats += ["%d"] * 3
        columns.append(rgb)
    if labels is not None:
        names.append("label")
        formats.append("%d")
        columns.append(labels.reshape(n, 1))
    table = np.hstack([np.asarray(c, dtype=np.float64) for c in columns])
    row = " ".join(formats) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        if crs:
            handle.write(f"# crs {crs}\n")
        handle.write("# " + " ".join(names) + "\n")
        for start in range(0, n, _WRITE_CHUNK):
            block = table[start : start + _WRITE_CHUNK]
            handle.write((row * len(block)) % tuple(block.ravel().tolist()))


def _inspect(path: Path, *, leica: bool) -> _Layout:
    """Scan the leading lines: comments, CRS, count line, header row and data samples."""
    encoding = _encoding(path)
    comments: list[str] = []
    crs: str | None = None
    declared: int | None = None
    header: tuple[int, str] | None = None
    samples: list[tuple[int, str]] = []
    with path.open(encoding=encoding, errors="replace") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(("#", "//")):
                if not samples:
                    comment = line.lstrip("#/").strip()
                    comments.append(comment)
                    crs = crs_from_comment(comment) or crs
                continue
            content = line.split("#", 1)[0].strip()
            if (
                not samples
                and header is None
                and declared is None
                and _COUNT_LINE.fullmatch(content)
            ):
                declared = int(content)
            elif leica and samples and _COUNT_LINE.fullmatch(content):
                continue  # count line of a further PTS block
            elif not samples and header is None and not _has_number(content):
                header = (lineno, content)
            else:
                samples.append((lineno, content))
                if len(samples) == _SAMPLE_LINES:
                    break
    if not samples:
        if header is None:
            raise CloudFormatError("The file contains no points.")
        if not {"x", "y", "z"} <= {_ROLE_OF_NAME.get(name) for name in _names(header[1])}:
            raise _not_data_or_header(*header)
        raise CloudFormatError("The file has a header row but no points.")

    delimiter, decimal_comma = _sniff(samples)
    first_line, first = samples[0]
    n_columns = len(_split(first, delimiter, decimal_comma))
    if n_columns < 3:
        raise CloudFormatError(
            f"Line {first_line}: found {n_columns} value(s), but each point needs at least 3 "
            "(x, y and z)."
        )
    columns: dict[str, int] | None
    if header is not None:
        columns = _columns_from_header(header, delimiter, n_columns, first_line)
    else:
        columns = _columns_from_comment(comments[-1], n_columns) if comments else None
    named = columns is not None
    if columns is None:
        roles = _ROLES_BY_COUNT.get(n_columns, ("x", "y", "z"))
        columns = {role: index for index, role in enumerate(roles)}
    return _Layout(
        encoding=encoding,
        skiprows=first_line - 1,
        delimiter=delimiter,
        decimal_comma=decimal_comma,
        quoted=any('"' in line for _, line in samples),
        columns=columns,
        named=named,
        declared=declared,
        leica=leica,
        crs=crs,
    )


def _encoding(path: Path) -> str:
    """Pick the text encoding from the byte order mark and reject binary files."""
    with path.open("rb") as handle:
        head = handle.read(8192)
    if head.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    if b"\0" in head:
        raise CloudFormatError(
            "This is a binary file, not a text point cloud. Text point clouds hold one point "
            "per line, such as '440012.25 4474003.10 101.75'."
        )
    try:
        codecs.getincrementaldecoder("utf-8")().decode(head, final=False)
    except UnicodeDecodeError:
        return "latin-1"
    return "utf-8"


def _has_number(content: str) -> bool:
    return any(NUMBER.fullmatch(token.strip("\"'")) for token in _NAME_SEPARATORS.split(content))


def _split(line: str, delimiter: str | None, decimal_comma: bool) -> list[str]:
    """Fields of a data line, unquoted, ignoring one trailing delimiter."""
    if delimiter is None:
        fields = line.split()
    else:
        fields = line.split(delimiter)
        if len(fields) > 1 and not fields[-1].strip():
            fields.pop()
    fields = [field.strip().strip('"') for field in fields]
    if decimal_comma:
        fields = [field.replace(",", ".") for field in fields]
    return fields


def _sniff(samples: list[tuple[int, str]]) -> tuple[str | None, bool]:
    """Detect the delimiter and decimal mark from sample data lines."""

    def is_number(line: str, dialect: tuple[str | None, bool]) -> list[bool]:
        return [bool(NUMBER.fullmatch(field)) for field in _split(line, *dialect)]

    def numeric(line: str, dialect: tuple[str | None, bool]) -> bool:
        flags = is_number(line, dialect)
        return bool(flags) and all(flags)

    for dialect in _DIALECTS:
        if all(numeric(line, dialect) for _, line in samples):
            return dialect
    # A sampled line is malformed: let the first line decide; parsing reports the culprit.
    lineno, first = samples[0]
    for dialect in _DIALECTS:
        if numeric(first, dialect):
            return dialect
    # The first line itself is malformed: report it in the dialect that explains most of it.
    delimiter, decimal_comma = max(_DIALECTS, key=lambda dialect: sum(is_number(first, dialect)))
    fields = _split(first, delimiter, decimal_comma=False)
    problem = field_problem(fields, range(len(fields)), decimal_comma=decimal_comma)
    raise CloudFormatError(f"Line {lineno}: {problem}")


def _canonical(name: str) -> str:
    """Lower-case column name without quotes, separators and a trailing unit."""
    return _UNITS.sub("", name.strip().strip("\"',;")).strip().lower()


def _names(text: str) -> list[str]:
    """Column names of a header comment: split on any separator, unit-only tokens dropped."""
    return [_canonical(token) for token in _NAME_SEPARATORS.split(text) if _canonical(token)]


def _match_names(names: list[str]) -> dict[str, int]:
    """Role -> column index for the recognised names; colours only as a complete triple."""
    found: dict[str, int] = {}
    for index, name in enumerate(names):
        role = _ROLE_OF_NAME.get(name)
        if role is None:
            continue
        if role in found:
            raise CloudFormatError(
                f"Columns {found[role] + 1} and {index + 1} are both named as {role}."
            )
        found[role] = index
    if not all(role in found for role in _COLOR_ROLES):
        for role in _COLOR_ROLES:
            found.pop(role, None)
    return {role: found[role] for role in _ROLES if role in found}


def _columns_from_header(
    header: tuple[int, str], delimiter: str | None, n_columns: int, first_line: int
) -> dict[str, int]:
    lineno, text = header
    names = [_canonical(name) for name in _split(text, delimiter, decimal_comma=False)]
    if len(names) != n_columns:
        names = _names(text)
    columns = _match_names(names)
    missing = [role for role in ("x", "y", "z") if role not in columns]
    if len(missing) == 3:
        raise _not_data_or_header(lineno, text)
    if missing:
        raise CloudFormatError(
            f"The header row (line {lineno}) has no {' or '.join(missing)} column. Name the "
            "coordinate columns x, y and z (or easting, northing and elevation)."
        )
    if max(columns.values()) >= n_columns:
        raise CloudFormatError(
            f"The header row (line {lineno}) names {len(names)} columns, but line {first_line} "
            f"has only {n_columns} values."
        )
    return columns


def _not_data_or_header(lineno: int, text: str) -> CloudFormatError:
    return CloudFormatError(
        f"Line {lineno} is neither numeric data nor a header row naming the x, y and z "
        f"columns: {text[:80]!r}."
    )


def _columns_from_comment(comment: str, n_columns: int) -> dict[str, int] | None:
    """Columns named by a comment line, if it names exactly the data columns incl. x, y, z."""
    names = _names(comment)
    if len(names) != n_columns:
        return None
    try:
        columns = _match_names(names)
    except CloudFormatError:
        return None
    return columns if all(role in columns for role in ("x", "y", "z")) else None


def _parse(path: Path, layout: _Layout, usecols: list[int]) -> tuple[FloatArray, list[int]]:
    """Parse the selected columns; also return the counts of further PTS blocks."""
    source: Path | io.StringIO = path
    if layout.decimal_comma:
        text = path.read_text(encoding=layout.encoding, errors="replace")
        source = io.StringIO(text.replace(",", "."))
    try:
        table = _loadtxt(
            source, layout, usecols, skiprows=layout.skiprows, comments="#", quoted=layout.quoted
        )
    except ValueError:
        return _parse_line_by_line(path, layout, usecols)
    return table, []


def _parse_line_by_line(
    path: Path, layout: _Layout, usecols: list[int]
) -> tuple[FloatArray, list[int]]:
    """Slow path: validate every line, skip PTS block counts and ``//`` comments."""
    rows: list[str] = []
    block_counts: list[int] = []
    quoted = layout.quoted
    with path.open(encoding=layout.encoding, errors="replace") as handle:
        for lineno, raw in enumerate(handle, start=1):
            if lineno <= layout.skiprows:
                continue
            line = raw.split("#", 1)[0].strip()
            if not line or line.startswith("//"):
                continue
            fields = _split(line, layout.delimiter, decimal_comma=False)
            if layout.leica and len(fields) == 1 and _COUNT_LINE.fullmatch(fields[0]):
                block_counts.append(int(fields[0]))
                continue
            problem = field_problem(fields, usecols, decimal_comma=layout.decimal_comma)
            if problem is not None:
                raise CloudFormatError(f"Line {lineno}: {problem}")
            rows.append(line.replace(",", ".") if layout.decimal_comma else line)
            quoted = quoted or '"' in line
    try:
        table = _loadtxt(rows, layout, usecols, skiprows=0, comments=None, quoted=quoted)
    except ValueError as exc:
        raise CloudFormatError(f"The file could not be read as numbers: {exc}") from exc
    return table, block_counts


def _loadtxt(
    source: Path | io.StringIO | list[str],
    layout: _Layout,
    usecols: list[int],
    *,
    skiprows: int,
    comments: str | None,
    quoted: bool,
) -> FloatArray:
    # ``source`` always holds a data line (see ``_inspect``), so NumPy never warns about
    # empty input; that keeps the process-wide warning filters untouched (thread safety).
    table = np.loadtxt(
        source,
        dtype=np.float64,
        comments=comments,
        delimiter=layout.delimiter,
        skiprows=skiprows,
        usecols=usecols,
        ndmin=2,
        encoding=layout.encoding,
        quotechar='"' if quoted else None,
    )
    return np.asarray(table, dtype=np.float64)


def _pts_intensity(values: FloatArray) -> FloatArray:
    """Map Leica PTS intensities (whole numbers within −2048…2047) to the 16-bit LAS scale.

    LAS normalises intensity to 16 bits by multiplying with 65536 / dynamic
    range; for the 12-bit PTS range that is ``(i + 2048) × 16``. Files with
    values outside that range or with fractions are kept unchanged (some
    exporters write 8- or 16-bit intensities into PTS files).
    """
    low, high = _PTS_INTENSITY_RANGE
    if np.all((values >= low) & (values <= high) & (np.rint(values) == values)):  # NaN fails
        return (values - low) * 16.0
    return values


def _colors(values: FloatArray, *, strict: bool) -> UInt8Array | None:
    """8-bit colours; inferred (unnamed) columns that are not colours give ``None``."""
    try:
        return colors_to_uint8(values)
    except CloudFormatError:
        if strict:
            raise
        return None
