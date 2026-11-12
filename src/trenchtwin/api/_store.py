"""Scan store: atomic disk persistence under TRENCHTWIN_DATA_DIR."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, BinaryIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from trenchtwin.io import READ_SUFFIXES

_ID_RE = re.compile(r"^[0-9a-f]{10}$")
_DATA_DIR = Path(os.environ.get("TRENCHTWIN_DATA_DIR", "./data"))
_MAX_MB = int(os.environ.get("TRENCHTWIN_MAX_UPLOAD_MB", "2048"))
_MAX_SCANS = max(1, int(os.environ.get("TRENCHTWIN_MAX_SCANS", "128")))
_PUBLISH_LOCK = Lock()
#: Suffixes a stored source file may have: exactly those the readers accept.
_ALLOWED_SUFFIXES = frozenset(READ_SUFFIXES)


def set_data_dir(path: str | Path) -> None:
    """Keep scans under ``path`` from now on (``trenchtwin serve --data-dir``).

    ``TRENCHTWIN_DATA_DIR`` is read when this module is imported, which is before
    the CLI has parsed its arguments, so setting the variable then is too late.
    """
    global _DATA_DIR
    _DATA_DIR = Path(path)


def _scans_dir() -> Path:
    d = _DATA_DIR / "scans"
    d.mkdir(parents=True, exist_ok=True)
    return d


def new_id() -> str:
    return secrets.token_hex(5)  # 10 hex chars


def valid_id(scan_id: str) -> bool:
    return bool(_ID_RE.fullmatch(scan_id))


def scan_dir(scan_id: str) -> Path:
    return _scans_dir() / scan_id


class ScanCapacityError(Exception):
    """The scan store cannot admit another scan without deletion."""


def check_capacity() -> None:
    """Reject additions at capacity, including before reading a new upload."""
    count = sum(path.is_dir() and valid_id(path.name) for path in _scans_dir().iterdir())
    if count >= _MAX_SCANS:
        raise ScanCapacityError


@contextmanager
def staged_scan() -> Iterator[tuple[str, Path]]:
    """Publish a new scan atomically, or discard the staging directory."""
    scan_id = new_id()
    with TemporaryDirectory(prefix=".incoming-", dir=_scans_dir()) as temp:
        directory = Path(temp)
        yield scan_id, directory
        with _PUBLISH_LOCK:
            check_capacity()
            directory.rename(scan_dir(scan_id))


MAX_SURFACE_BYTES = 64 * 1024 * 1024


def available_surface(scan_id: str) -> Path | None:
    path = scan_dir(scan_id) / "surface.ply"
    try:
        if (
            path.is_file()
            and not path.is_symlink()
            and 0 < path.stat().st_size <= MAX_SURFACE_BYTES
        ):
            return path
    except FileNotFoundError:
        pass
    return None


def _atomic_write(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    payload = data if isinstance(data, bytes) else data.encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(payload)
    tmp.rename(path)


def save_meta(scan_id: str, meta: dict[str, Any], *, directory: Path | None = None) -> None:
    _atomic_write((directory or scan_dir(scan_id)) / "meta.json", json.dumps(meta, indent=2))


def load_meta(scan_id: str) -> dict[str, Any] | None:
    p = scan_dir(scan_id) / "meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def save_source(directory: Path, source: BinaryIO, suffix: str) -> Path:
    """Copy the spool to the staging directory with bounded memory.

    Raises:
        ValueError: ``suffix`` is not one of :data:`trenchtwin.io.READ_SUFFIXES`
            (the upload handler checks first; this keeps the store safe on its own).
    """
    if suffix not in _ALLOWED_SUFFIXES:
        raise ValueError(f"Unsupported source suffix {suffix!r}.")
    p = directory / f"source{suffix}"
    with p.open("wb") as out:
        shutil.copyfileobj(source, out, length=1024 * 1024)
    return p


def save_cloud_npz(scan_id: str, cloud: Any, *, directory: Path | None = None) -> None:
    directory = directory or scan_dir(scan_id)
    p = directory / "cloud.npz"
    tmp = directory / "cloud.npz.tmp"
    kw: dict[str, Any] = {"xyz": cloud.xyz, "offset": cloud.offset}
    if cloud.intensity is not None:
        kw["intensity"] = cloud.intensity
    if cloud.rgb is not None:
        kw["rgb"] = cloud.rgb
    if cloud.crs:
        kw["crs"] = np.array([cloud.crs])
    # Standard NPZ layout with fast, lossless ZIP compression.
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name, array in kw.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                np.save(member, array, allow_pickle=False)
    tmp.rename(p)


def load_cloud_npz(scan_id: str) -> Any | None:
    from trenchtwin.model import PointCloud

    p = scan_dir(scan_id) / "cloud.npz"
    if not p.exists():
        return None
    try:
        d = np.load(str(p), allow_pickle=False)
    except Exception:
        return None
    crs = str(d["crs"][0]) if "crs" in d else None
    return PointCloud(
        xyz=d["xyz"],
        offset=d["offset"],
        crs=crs,
        intensity=d.get("intensity"),
        rgb=d.get("rgb"),
    )


def save_labels(scan_id: str, labels: np.ndarray) -> None:
    p = scan_dir(scan_id) / "labels.npy"
    tmp = p.parent / "labels.npy.tmp"
    with open(tmp, "wb") as f:
        np.save(f, labels)
    tmp.rename(p)


def load_labels(scan_id: str) -> np.ndarray | None:
    p = scan_dir(scan_id) / "labels.npy"
    if not p.exists():
        return None
    return np.load(str(p))


def save_analysis_json(scan_id: str, data: dict[str, Any]) -> None:
    _atomic_write(scan_dir(scan_id) / "analysis.json", json.dumps(data))


def load_analysis_json(scan_id: str) -> dict[str, Any] | None:
    p = scan_dir(scan_id) / "analysis.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def list_scans() -> list[dict[str, Any]]:
    sd = _scans_dir()
    metas = []
    for d in sorted(sd.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not valid_id(d.name) or not d.is_dir():
            continue
        meta = load_meta(d.name)
        if meta:
            metas.append(meta)
    return metas


def delete_scan(scan_id: str) -> bool:
    d = scan_dir(scan_id)
    if not d.exists():
        return False
    shutil.rmtree(d)
    return True


def max_upload_bytes() -> int:
    return _MAX_MB * 1024 * 1024
