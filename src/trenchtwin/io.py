"""Point-cloud input/output and cleaning.

Supported input formats (selected by file extension, case-insensitive):

* ``.ply``  - ASCII or binary PLY (via ``plyfile``); only the ``vertex`` element is used.
* ``.las`` / ``.laz`` - LAS 1.x (via ``laspy``); ``.laz`` additionally needs a LAZ backend
  (``pip install "laspy[lazrs]"``).
* ``.xyz`` / ``.txt`` / ``.csv`` - one point per line, whitespace-, comma- or semicolon-separated.
* ``.obj`` - Wavefront OBJ; only ``v`` (vertex) lines are read, faces and normals are ignored.

All loaders return ``float64`` points in the file's own units (assumed metres) and optional
``uint8`` colours. Non-finite points are dropped.
"""
from __future__ import annotations

import struct
from collections.abc import Iterable, Iterator
from itertools import chain
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from trenchtwin.models import PointCloud

__all__ = ["SUPPORTED_EXTENSIONS", "clean_cloud", "load_cloud", "save_ply"]

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".ply", ".las", ".laz", ".xyz", ".txt", ".csv", ".obj")

_TEXT_EXTENSIONS = (".xyz", ".txt", ".csv")
_COMMENT_PREFIXES = ("#", "//", "%")
_PLY_COLOR_NAMES = (
    ("red", "green", "blue"),
    ("r", "g", "b"),
    ("diffuse_red", "diffuse_green", "diffuse_blue"),
)
_CHUNK = 250_000  # points per KD-tree query batch (bounds memory)


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
def load_cloud(path: str | Path) -> PointCloud:
    """Load a point cloud from ``.ply``, ``.las``/``.laz``, ``.xyz``/``.txt``/``.csv`` or ``.obj``.

    Args:
        path: file to read; the extension (case-insensitive) selects the parser.

    Returns:
        A :class:`PointCloud` with ``(N, 3)`` float64 points and, when the file carries RGB
        information, ``(N, 3)`` uint8 colours (otherwise ``colors is None``).

    Raises:
        ValueError: unsupported extension, unreadable/corrupt file, missing x/y/z data, or no
            (finite) points at all.
        FileNotFoundError: the file does not exist.
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"unsupported point-cloud format {p.suffix!r} for {p.name!r}; "
            f"supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    if not p.exists():
        raise FileNotFoundError(f"point-cloud file not found: {p}")
    if not p.is_file():
        raise ValueError(f"not a regular file: {p}")

    if ext == ".ply":
        points, colors = _read_ply(p)
    elif ext in (".las", ".laz"):
        points, colors = _read_las(p)
    elif ext == ".obj":
        points, colors = _read_obj(p)
    else:
        points, colors = _read_text(p)

    points = np.ascontiguousarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{p.name}: expected an (N, 3) array of points, got {points.shape}")
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        points = points[finite]
        if colors is not None:
            colors = colors[finite]
    if points.shape[0] == 0:
        raise ValueError(f"{p.name}: file contains no points")
    if colors is not None:
        colors = np.ascontiguousarray(colors, dtype=np.uint8)
    return PointCloud(points=points, colors=colors)


def _to_uint8(values: np.ndarray) -> np.ndarray:
    """Convert colour channels of any numeric dtype to uint8.

    Floats in [0, 1] are scaled by 255, other floats are treated as 0..255. Integers above 255
    are treated as 16-bit colour (LAS convention) and scaled down by 257.
    """
    arr = np.asarray(values)
    if arr.dtype == np.uint8:
        return arr
    if arr.size == 0:
        return arr.astype(np.uint8)
    arr = arr.astype(np.float64)
    vmax = float(arr.max())
    if np.issubdtype(np.asarray(values).dtype, np.floating):
        if vmax <= 1.0:
            arr = arr * 255.0
    elif vmax > 255.0:
        arr = arr / 257.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _read_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    from plyfile import PlyData, PlyParseError

    try:
        with open(path, "rb") as fh:
            ply = PlyData.read(fh, mmap=False)
    except (PlyParseError, ValueError, struct.error, EOFError, OSError) as exc:
        raise ValueError(f"{path.name}: cannot parse PLY file ({exc})") from exc

    try:
        data = ply["vertex"].data
    except KeyError as exc:
        raise ValueError(f"{path.name}: PLY file has no 'vertex' element") from exc
    names = data.dtype.names or ()
    if not all(axis in names for axis in ("x", "y", "z")):
        raise ValueError(f"{path.name}: PLY vertex element lacks x/y/z properties")
    points = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)

    colors: np.ndarray | None = None
    for triple in _PLY_COLOR_NAMES:
        if all(name in names for name in triple):
            colors = _to_uint8(np.column_stack([data[name] for name in triple]))
            break
    return points, colors


def _read_las(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    import laspy

    try:
        las = laspy.read(str(path))
    except (laspy.errors.LaspyException, struct.error, EOFError, OSError) as exc:
        hint = ""
        if path.suffix.lower() == ".laz":
            hint = ' (reading .laz needs a LAZ backend: pip install "laspy[lazrs]")'
        raise ValueError(f"{path.name}: cannot read LAS/LAZ file ({exc}){hint}") from exc

    points = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])
    points = points.astype(np.float64)

    colors: np.ndarray | None = None
    dims = set(las.point_format.dimension_names)
    if {"red", "green", "blue"} <= dims:
        rgb = np.column_stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)])
        if rgb.size and rgb.any():  # all-zero RGB means "unset" in most LAS writers
            colors = _to_uint8(rgb)
    return points, colors


def _clean_lines(lines: Iterable[str]) -> Iterator[str]:
    """Yield data lines with comments removed and every delimiter turned into a space."""
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(_COMMENT_PREFIXES):
            continue
        yield line.replace(",", " ").replace(";", " ")


def _is_numeric_row(line: str) -> bool:
    try:
        for token in line.split():
            float(token)
    except ValueError:
        return False
    return True


def _looks_like_rgb(block: np.ndarray) -> bool:
    """True if ``block`` (N, 3) holds integer-valued 0..255 numbers that are not all <= 1."""
    if block.size == 0 or not np.isfinite(block).all():
        return False
    vmin, vmax = float(block.min()), float(block.max())
    return vmin >= 0.0 and 1.0 < vmax <= 255.0 and bool(np.all(block == np.rint(block)))


def _read_text(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    arr: np.ndarray | None = None
    try:
        with open(path, encoding="utf-8-sig") as fh:
            lines = _clean_lines(fh)
            first = next(lines, None)
            if first is not None and not _is_numeric_row(first):
                first = next(lines, None)  # skip a header row such as "x,y,z"
            if first is not None:
                arr = np.loadtxt(chain([first], lines), dtype=np.float64, ndmin=2)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path.name}: not a text point file ({exc})") from exc
    except OSError as exc:
        raise ValueError(f"{path.name}: cannot read file ({exc})") from exc
    except ValueError as exc:
        raise ValueError(f"{path.name}: malformed text point file ({exc})") from exc

    if arr is None or arr.size == 0:
        raise ValueError(f"{path.name}: file contains no points")
    if arr.shape[1] < 3:
        raise ValueError(f"{path.name}: need at least 3 columns (x y z), found {arr.shape[1]}")
    colors = None
    if arr.shape[1] >= 6 and _looks_like_rgb(arr[:, 3:6]):
        colors = _to_uint8(arr[:, 3:6])
    return arr[:, :3], colors


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    xyz: list[list[str]] = []
    rgb: list[list[str]] = []
    all_have_color = True
    try:
        with open(path, encoding="utf-8-sig") as fh:
            for lineno, line in enumerate(fh, start=1):
                parts = line.split()
                if not parts or parts[0] != "v":
                    continue
                vals = parts[1:]
                if len(vals) < 3:
                    raise ValueError(f"{path.name}:{lineno}: vertex line needs x y z")
                xyz.append(vals[:3])
                if len(vals) >= 6:  # MeshLab-style "v x y z r g b"
                    rgb.append(vals[3:6])
                else:
                    all_have_color = False
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path.name}: not a text OBJ file ({exc})") from exc
    except OSError as exc:
        raise ValueError(f"{path.name}: cannot read file ({exc})") from exc
    if not xyz:
        raise ValueError(f"{path.name}: OBJ file contains no vertices")
    try:
        points = np.array(xyz, dtype=np.float64)
        colors = _to_uint8(np.array(rgb, dtype=np.float64)) if all_have_color and rgb else None
    except ValueError as exc:
        raise ValueError(f"{path.name}: malformed OBJ vertex data ({exc})") from exc
    return points, colors


# ---------------------------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------------------------
def save_ply(cloud: PointCloud, path: str | Path) -> None:
    """Write ``cloud`` as a binary little-endian PLY.

    Coordinates are stored as float64 (so projected/UTM-sized coordinates keep millimetre
    precision and a save/load round trip is lossless); colours, when present, as uint8
    ``red``/``green``/``blue``. Missing parent directories are created.

    Raises:
        ValueError: if points are not (N, 3) or colours do not match the point count.
    """
    from plyfile import PlyData, PlyElement

    points = np.asarray(cloud.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    n = points.shape[0]

    fields: list[tuple[str, str]] = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    colors: np.ndarray | None = None
    if cloud.colors is not None:
        colors = _to_uint8(np.asarray(cloud.colors))
        if colors.shape != (n, 3):
            raise ValueError(f"colors must have shape ({n}, 3), got {colors.shape}")
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]

    vertex = np.empty(n, dtype=fields)
    vertex["x"], vertex["y"], vertex["z"] = points[:, 0], points[:, 1], points[:, 2]
    if colors is not None:
        vertex["red"], vertex["green"], vertex["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        PlyData([PlyElement.describe(vertex, "vertex")], text=False, byte_order="<").write(fh)


# ---------------------------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------------------------
def clean_cloud(
    cloud: PointCloud,
    voxel: float = 0.01,
    nb_neighbors: int = 16,
    std_ratio: float = 2.0,
) -> PointCloud:
    """Voxel-downsample, then remove statistical outliers.

    1. Voxel grid downsampling: all points falling in the same ``voxel``-sized cube are replaced
       by their centroid (colours are averaged). ``voxel <= 0`` skips this step.
    2. Statistical outlier removal (as in PCL/Open3D): for every point the mean distance to its
       ``nb_neighbors`` nearest neighbours is computed; points whose mean distance exceeds
       ``mean + std_ratio * std`` of that quantity over the whole cloud are dropped.

    Non-finite points are discarded. The input cloud is not modified; the output order is by
    voxel key (deterministic).

    Raises:
        ValueError: for negative ``voxel``/``std_ratio`` or ``nb_neighbors < 1``.
    """
    if voxel < 0:
        raise ValueError("voxel must be >= 0")
    if nb_neighbors < 1:
        raise ValueError("nb_neighbors must be >= 1")
    if std_ratio < 0:
        raise ValueError("std_ratio must be >= 0")

    points = np.asarray(cloud.points, dtype=np.float64)
    colors = None if cloud.colors is None else _to_uint8(np.asarray(cloud.colors))
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        points = points[finite]
        colors = None if colors is None else colors[finite]
    if points.shape[0] == 0:
        return PointCloud(points=points.copy(), colors=None if colors is None else colors.copy())

    if voxel > 0:
        points, colors = _voxel_downsample(points, colors, voxel)

    keep = _sor_mask(points, nb_neighbors, std_ratio)
    points = points[keep]
    if colors is not None:
        colors = colors[keep]
    return PointCloud(points=np.ascontiguousarray(points), colors=colors)


def _voxel_downsample(
    points: np.ndarray, colors: np.ndarray | None, voxel: float
) -> tuple[np.ndarray, np.ndarray | None]:
    """Replace the points of each occupied voxel by their centroid (colours averaged)."""
    origin = points.min(axis=0)
    idx = np.floor((points - origin) / voxel).astype(np.int64)
    dims = idx.max(axis=0) + 1
    if float(dims[0]) * float(dims[1]) * float(dims[2]) < 2.0**62:
        key = (idx[:, 0] * dims[1] + idx[:, 1]) * dims[2] + idx[:, 2]
        _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    else:  # extreme extents (far-away outliers with a tiny voxel): avoid int64 overflow
        _, inverse, counts = np.unique(idx, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    m = counts.shape[0]
    if m == points.shape[0]:  # every point alone in its voxel: nothing to merge
        order = np.argsort(inverse, kind="stable")
        return points[order], None if colors is None else colors[order]

    rel = points - origin
    centroids = np.column_stack(
        [np.bincount(inverse, weights=rel[:, k], minlength=m) for k in range(3)]
    )
    centroids = centroids / counts[:, None] + origin
    new_colors = None
    if colors is not None:
        mean_rgb = np.column_stack(
            [np.bincount(inverse, weights=colors[:, k].astype(np.float64), minlength=m)
             for k in range(3)]
        ) / counts[:, None]
        new_colors = np.clip(np.rint(mean_rgb), 0, 255).astype(np.uint8)
    return centroids, new_colors


def _sor_mask(points: np.ndarray, nb_neighbors: int, std_ratio: float) -> np.ndarray:
    """Boolean keep-mask of the statistical outlier filter (all True for tiny clouds)."""
    n = points.shape[0]
    k = min(nb_neighbors, n - 1)
    if k < 1:
        return np.ones(n, dtype=bool)
    tree = cKDTree(points)
    mean_dist = np.empty(n, dtype=np.float64)
    for start in range(0, n, _CHUNK):
        chunk = points[start:start + _CHUNK]
        dists, _ = tree.query(chunk, k=k + 1, workers=-1)
        mean_dist[start:start + _CHUNK] = dists[:, 1:].mean(axis=1)  # column 0 is the point itself
    threshold = mean_dist.mean() + std_ratio * mean_dist.std()
    return mean_dist <= threshold
