"""REST API: upload a cloud, get report/exports, view in browser."""
from __future__ import annotations

import io
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse

from . import exports
from .geometry import cross_section
from .pipeline import process
from .qa import QAConfig
from .synthetic import make_trench
from .utilities import detect_pipes

app = FastAPI(title="TrenchTwin", version="0.1.0")
SCANS: dict[str, dict] = {}


def _store(points: np.ndarray) -> dict:
    sid = uuid.uuid4().hex[:8]
    SCANS[sid] = {"points": points, "report": process(points, QAConfig())}
    return {"id": sid, **SCANS[sid]["report"]}


def _get(sid: str) -> dict:
    if sid not in SCANS:
        raise HTTPException(404, "scan not found")
    return SCANS[sid]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/scans/demo")
def create_demo(seed: int = 0) -> dict:
    return _store(make_trench(seed=seed))


@app.post("/scans")
async def upload(file: UploadFile = File(...)) -> dict:
    try:
        pts = np.loadtxt(io.BytesIO(await file.read()), usecols=(0, 1, 2))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"cannot parse XYZ file: {e}") from e
    if pts.ndim != 2 or len(pts) < 100:
        raise HTTPException(400, "need at least 100 points")
    return _store(pts)


@app.get("/scans/{sid}/report")
def report(sid: str) -> dict:
    return _get(sid)["report"]


@app.get("/scans/{sid}/section")
def section(sid: str, x: float, tol: float = 0.05) -> dict:
    s = cross_section(_get(sid)["points"], x, tol)
    return {"x": x, "points": np.round(s, 4).tolist()}


@app.get("/scans/{sid}/utilities.geojson")
def utilities_geojson(sid: str) -> dict:
    pts = _get(sid)["points"]
    return exports.pipes_geojson(detect_pipes(pts), (float(pts[:, 1].min()), float(pts[:, 1].max())))


@app.get("/scans/{sid}/cloud.xyz", response_class=PlainTextResponse)
def cloud_xyz(sid: str) -> str:
    buf = io.StringIO()
    np.savetxt(buf, _get(sid)["points"], fmt="%.4f")
    return buf.getvalue()


@app.get("/scans/{sid}/points")
def points(sid: str, max_points: int = 20000) -> dict:
    pts = _get(sid)["points"]
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
    return {"points": np.round(pts, 3).tolist()}


@app.get("/", response_class=HTMLResponse)
def viewer() -> str:
    return (Path(__file__).parent / "viewer" / "index.html").read_text()
