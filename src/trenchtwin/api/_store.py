"""Scan store: atomic disk persistence under TRENCHTWIN_DATA_DIR."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
from pathlib import Path
from typing import Any

import numpy as np

_ID_RE = re.compile(r"^[0-9a-f]{10}$")
_DATA_DIR = Path(os.environ.get("TRENCHTWIN_DATA_DIR", "./data"))
_MAX_MB = int(os.environ.get("TRENCHTWIN_MAX_UPLOAD_MB", "2048"))
_ALLOWED_SUFFIXES = {".xyz", ".txt", ".csv", ".pts", ".ply", ".las", ".laz"}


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
    mode = "wb" if isinstance(data, bytes) else "w"
    with open(tmp, mode) as f:
        f.write(data)
    tmp.rename(path)


def save_meta(scan_id: str, meta: dict[str, Any]) -> None:
    _atomic_write(scan_dir(scan_id) / "meta.json", json.dumps(meta, indent=2))


def load_meta(scan_id: str) -> dict[str, Any] | None:
    p = scan_dir(scan_id) / "meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def save_source(scan_id: str, data: bytes, suffix: str) -> Path:
    p = scan_dir(scan_id) / f"source{suffix}"
    _atomic_write(p, data)
    return p


def save_cloud_npz(scan_id: str, cloud: Any) -> None:
    p = scan_dir(scan_id) / "cloud.npz"
    tmp = scan_dir(scan_id) / "cloud.npz.tmp"
    kw: dict[str, Any] = {"xyz": cloud.xyz, "offset": cloud.offset}
    if cloud.intensity is not None:
        kw["intensity"] = cloud.intensity
    if cloud.rgb is not None:
        kw["rgb"] = cloud.rgb
    if cloud.crs:
        kw["crs"] = np.array([cloud.crs])
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **kw)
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
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def list_scans() -> list[dict[str, Any]]:
    sd = _scans_dir()
    metas = []
    for d in sorted(sd.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not d.is_dir():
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
