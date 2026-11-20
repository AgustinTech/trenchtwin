"""FastAPI application — all route handlers."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import struct
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import BoundedSemaphore, RLock
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.types import Scope

from trenchtwin import __version__
from trenchtwin.api import _store as store
from trenchtwin.api._upload import UploadProblem, scan_form
from trenchtwin.config import AnalysisConfig
from trenchtwin.io import READ_SUFFIXES
from trenchtwin.model import Status

if TYPE_CHECKING:
    from trenchtwin.georef import GeorefFit
    from trenchtwin.model import PointCloud

_EXECUTOR = ThreadPoolExecutor(max_workers=4)
#: The server's trained utility segmentation model (``trenchtwin serve --segmentation-weights``)
SEGMENTATION_WEIGHTS_ENV = "TRENCHTWIN_SEGMENTATION_WEIGHTS"
_JOB_SLOTS = BoundedSemaphore(max(1, int(os.environ.get("TRENCHTWIN_MAX_PENDING_JOBS", "4"))))
_JOB_LOCK = RLock()
_RUNNING_IDS: set[str] = set()
_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")


class _ViewerFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        # Revalidate so a reload cannot keep styles or modules from an older release.
        response.headers["Cache-Control"] = "no-cache"
        return response


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------


def _err(code: str, msg: str, status: int = 400, **extra: str) -> HTTPException:
    return HTTPException(
        status_code=status, detail={"error": {"code": code, "message": msg, **extra}}
    )


def _render(export_name: str, render: Callable[[], _T]) -> _T:
    """Run an export renderer; a failure becomes a structured 500 (details only in the log)."""
    try:
        return render()
    except Exception:
        _LOG.exception("Rendering export %s failed", export_name)
        raise _err("export_failed", f"Could not generate {export_name}.", 500) from None


def _title(meta: dict[str, Any], scan_id: str) -> str:
    """The scan's name for document titles, without a point-cloud file suffix.

    "Graben A.ply" is titled "Graben A", as ``trenchtwin process`` titles it by the file
    stem; a name given by the user ("Musterstr. 12") is kept as it is.
    """
    from trenchtwin.io import READ_SUFFIXES

    name = str(meta.get("name") or scan_id)
    for suffix in READ_SUFFIXES:
        if name.lower().endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return name


# ---------------------------------------------------------------------------
# Background analysis
# ---------------------------------------------------------------------------


def _run_analysis(scan_id: str, config: AnalysisConfig) -> None:
    from trenchtwin.core import AnalysisError, analyze
    from trenchtwin.core._plausibility import SETTINGS
    from trenchtwin.export import analysis_to_dict

    meta = store.load_meta(scan_id)
    if not meta:
        return
    weights = os.environ.get(SEGMENTATION_WEIGHTS_ENV)
    if weights:  # the server's own model, never one a request names (_client_config)
        config = replace(config, segmentation_weights=weights)
    result = None
    analysis_dict = None
    try:
        cloud = store.load_cloud_npz(scan_id)
        if cloud is None:
            raise AnalysisError("The stored point cloud is missing; upload the scan again.")
        # Settings that are certainly right (given, or detected with high confidence) are
        # not blamed for an implausible result.
        settled = [str(k) for k in (meta.get("input") or {}).get("settled", [])]
        result = analyze(cloud, config, settled=[k for k in settled if k in SETTINGS])
        if meta.get("georef"):  # the stored cloud is already in map coordinates
            from trenchtwin.georef import GeorefFit, attach_georef

            result = attach_georef(result, GeorefFit.from_dict(meta["georef"]))
        # The result depends on how the upload was read (up axis, units): say so.
        result.warnings.extend(str(w) for w in (meta.get("input") or {}).get("warnings", []))
        analysis_dict = analysis_to_dict(result, include_labels=False)
        g = result.geometry
        qa_counts = {status.value: 0 for status in Status}
        for check in result.qa:
            qa_counts[check.status.value] += 1
        meta.update(
            {
                "status": "done",
                "error": None,
                "n_points": result.cloud.n_points,
                "crs": result.cloud.crs,
                "qa_status": str(result.status.value),
                "metrics": {
                    "length_m": float(g.length),
                    "depth_mean_m": float(g.depth_mean),
                    "depth_max_m": float(g.depth_max),
                    "width_top_m": float(g.width_top),
                    "width_bottom_m": float(g.width_bottom),
                    "volume_m3": float(g.volume),
                    "utilities": len(result.utilities),
                    "pipe_fitting_skipped": result.pipe_fitting_skipped,
                    "qa_counts": qa_counts,
                },
            }
        )
    except AnalysisError as exc:  # messages written for end users
        meta.update({"status": "failed", "error": str(exc), "metrics": None, "qa_status": None})
    except Exception:  # anything else may carry paths or internals: log it, show a summary
        _LOG.exception("Analysis of scan %s failed", scan_id)
        meta.update(
            {
                "status": "failed",
                "error": "The analysis failed because of an internal error.",
                "metrics": None,
                "qa_status": None,
            }
        )

    with _JOB_LOCK:
        if not store.scan_dir(scan_id).is_dir():
            return  # a delete during the fit must not recreate the scan
        if result is not None and analysis_dict is not None and meta["status"] == "done":
            try:
                store.save_labels(scan_id, result.labels)
                store.save_analysis_json(scan_id, analysis_dict)
            except OSError:
                meta.update(
                    {
                        "status": "failed",
                        "error": "Could not store analysis.",
                        "metrics": None,
                        "qa_status": None,
                    }
                )
        store.save_meta(scan_id, meta)


@contextlib.contextmanager
def _analysis_slot() -> Iterator[BoundedSemaphore]:
    slots = _JOB_SLOTS
    if not slots.acquire(blocking=False):
        raise _err("analysis_busy", "The analysis queue is full. Retry shortly.", 429)
    try:
        yield slots
    except BaseException:
        slots.release()
        raise


def _submit_analysis(scan_id: str, config: AnalysisConfig, slots: BoundedSemaphore) -> None:
    """Hand the reserved slot to a worker, even if the HTTP client disconnects."""

    def release(_: Future[None]) -> None:
        with _JOB_LOCK:
            _RUNNING_IDS.discard(scan_id)
            slots.release()

    with _JOB_LOCK:
        _RUNNING_IDS.add(scan_id)
        try:
            task = _EXECUTOR.submit(_run_analysis, scan_id, config)
        except BaseException:
            _RUNNING_IDS.discard(scan_id)
            raise
        task.add_done_callback(release)


def _new_scan_meta(scan_id: str, name: str, filename: str | None, cloud: PointCloud) -> dict:
    return {
        "id": scan_id,
        "name": name,
        "filename": filename,
        "created_at": datetime.now(UTC).isoformat(),
        "status": "processing",
        "error": None,
        "n_points": len(cloud),
        "crs": cloud.crs,
        "qa_status": None,
        "metrics": None,
    }


#: Form fields of ``POST /api/scans`` that set the control-point tolerances (metres).
_TOLERANCE_FIELDS = ("georef_tolerance", "georef_vertical_tolerance")


def _tolerance(field: str, value: object) -> float:
    """A tolerance form field as a positive, finite number of metres (else ``422``)."""
    try:
        number = float(str(value))
    except ValueError:
        number = math.nan
    if not (math.isfinite(number) and number > 0):
        raise _err("invalid_control_points", f"'{field}' must be a positive number of metres.", 422)
    return number


async def _control_points_fit(
    field: object, crs: str | None, tolerances: Mapping[str, object]
) -> GeorefFit | None:
    """Georeferencing fit of the optional ``control_points`` form field (an uploaded
    CSV file or a plain text field), or ``None`` when it is absent or empty.

    The fit needs only the control points, so a bad file is rejected (``413`` /
    ``422 invalid_control_points``) before anything is stored. ``crs`` labels the
    map coordinates; it is normalised like :func:`~trenchtwin.io.read_cloud` does.
    ``tolerances`` holds the non-empty :data:`_TOLERANCE_FIELDS` of the form; they
    are only accepted together with control points.
    """
    from trenchtwin.georef import (
        DEFAULT_TOLERANCE_M,
        DEFAULT_VERTICAL_TOLERANCE_M,
        MAX_CONTROL_POINTS_BYTES,
    )

    parsed = {name: _tolerance(name, value) for name, value in tolerances.items()}
    if isinstance(field, StarletteUploadFile):
        raw = await field.read(MAX_CONTROL_POINTS_BYTES + 1)
    else:
        raw = b"" if field is None else str(field).encode("utf-8")
    if len(raw) > MAX_CONTROL_POINTS_BYTES:
        raise _err(
            "invalid_control_points",
            f"Control points exceed {MAX_CONTROL_POINTS_BYTES // 1024} KB.",
            413,
        )
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise _err("invalid_control_points", "Control points must be UTF-8 text.", 422) from None
    if not text.strip():
        if parsed:
            raise _err(
                "invalid_control_points",
                f"'{next(iter(parsed))}' needs the 'control_points' field.",
                422,
            )
        return None

    from trenchtwin.georef import fit_control_points, parse_control_points
    from trenchtwin.io._crs import normalize_crs

    try:
        return fit_control_points(
            parse_control_points(text),
            crs=normalize_crs(crs),
            tolerance_m=parsed.get("georef_tolerance", DEFAULT_TOLERANCE_M),
            vertical_tolerance_m=parsed.get(
                "georef_vertical_tolerance", DEFAULT_VERTICAL_TOLERANCE_M
            ),
        )
    except ValueError as exc:  # messages name rows and columns, never paths
        raise _err("invalid_control_points", str(exc), 422) from None


# ---------------------------------------------------------------------------
# Point buffer
# ---------------------------------------------------------------------------


def _build_point_buffer(
    cloud: Any,
    labels: np.ndarray,
    max_points: int,
) -> bytes:
    xyz = cloud.xyz
    n_total = len(xyz)
    if n_total > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(n_total, max_points, replace=False)
        idx.sort()
        xyz = xyz[idx]
        labels = labels[idx]
        rgb = cloud.rgb[idx] if cloud.rgb is not None else None
        intensity = cloud.intensity[idx] if cloud.intensity is not None else None
    else:
        rgb = cloud.rgb
        intensity = cloud.intensity

    n = len(xyz)
    flags = 0
    if rgb is not None:
        flags |= 1
    if intensity is not None:
        flags |= 2

    magic = 0x54545031
    header = struct.pack("<IIII", magic, n, flags, 0)
    pos = xyz.astype(np.float32).tobytes()
    lbl = labels.astype(np.uint8).tobytes()
    rgb_bytes = rgb.astype(np.uint8).tobytes() if rgb is not None else b""
    if intensity is not None:
        i_arr = intensity
        if i_arr.max() > 1.0:
            i_arr = (i_arr / i_arr.max() * 255).clip(0, 255)
        else:
            i_arr = (i_arr * 255).clip(0, 255)
        int_bytes = i_arr.astype(np.uint8).tobytes()
    else:
        int_bytes = b""

    return header + pos + lbl + rgb_bytes + int_bytes


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def _client_config(data: Any) -> AnalysisConfig:
    """Analysis settings from a request. A model file on the server is not the client's to pick."""
    if isinstance(data, dict) and data.get("segmentation_weights") is not None:
        raise ValueError("segmentation_weights is a server setting, not a request option")
    return AnalysisConfig.from_dict(data)


def create_app() -> FastAPI:
    app = FastAPI(
        title="TrenchTwin API",
        version=__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    # ── health ──────────────────────────────────────────────────────────────

    @app.get("/api/health")
    async def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/api/limits")
    async def limits() -> dict:
        """Upload constraints, so clients can validate a file before sending it."""
        return {"formats": list(READ_SUFFIXES), "max_upload_mb": store.max_upload_bytes() >> 20}

    @app.get("/api/config/defaults")
    async def config_defaults() -> dict:
        return AnalysisConfig().to_dict()

    @app.get("/api/scenarios")
    async def scenarios() -> list:
        return [
            {
                "id": "basic",
                "title": "Basic trench",
                "description": "10 m trench, two pipes (DN110 + DN160), 17° yaw, 2° ground tilt.",
            },
            {"id": "empty", "title": "Empty trench", "description": "8 m trench, no utilities."},
        ]

    # ── scans ────────────────────────────────────────────────────────────────

    @app.post("/api/scans", status_code=202)
    async def upload_scan(request: Request) -> dict:
        from trenchtwin.io import (
            AmbiguousScanError,
            CloudFormatError,
            Units,
            UpAxis,
            canonical_units,
            canonical_up_axis,
            load_scan,
        )
        from trenchtwin.io._crs import normalize_crs

        try:
            with _analysis_slot() as slots:
                store.check_capacity()
                async with scan_form(request, store.max_upload_bytes()) as form:
                    file = form.get("file")
                    if not isinstance(file, StarletteUploadFile):
                        raise _err("bad_request", "Field 'file' is required.", 400)
                    config_str = str(form.get("config") or "")
                    try:
                        config = _client_config(json.loads(config_str) if config_str else None)
                    except (ValueError, TypeError) as exc:
                        raise _err("invalid_config", str(exc), 400) from exc
                    # Case and blanks are ignored; +x, +y and +z are accepted for x, y and z.
                    try:
                        up_axis = canonical_up_axis(str(form.get("up_axis") or "auto"))
                    except CloudFormatError as exc:
                        raise _err("bad_request", f"Field 'up_axis': {exc}") from None
                    try:
                        units = canonical_units(str(form.get("units") or "auto"))
                    except CloudFormatError as exc:
                        raise _err("bad_request", f"Field 'units': {exc}") from None
                    crs = str(form.get("crs") or "").strip() or None
                    try:
                        normalize_crs(crs, strict=True)
                    except CloudFormatError as exc:
                        raise _err("invalid_crs", str(exc), 400) from None
                    name = str(form.get("name") or file.filename or "")
                    tolerances = {
                        k: form[k] for k in _TOLERANCE_FIELDS if str(form.get(k) or "").strip()
                    }
                    georef_fit = await _control_points_fit(
                        form.get("control_points"), crs, tolerances
                    )
                    suffix = Path(file.filename or "").suffix.lower()

                    def stage_upload() -> dict:
                        with store.staged_scan() as (scan_id, directory):
                            source_path = store.save_source(directory, file.file, suffix)
                            try:
                                scan = load_scan(
                                    source_path,
                                    # With control points, 'crs' names the map coordinates:
                                    # the scan itself is local.
                                    crs=None if georef_fit is not None else crs,
                                    up_axis=cast("UpAxis", up_axis),
                                    units=cast("Units", units),
                                )
                            except AmbiguousScanError as exc:  # read; up axis or units unclear
                                raise _err(
                                    "ambiguous_scan", str(exc), 422, field=exc.setting
                                ) from None
                            except CloudFormatError as exc:  # for end users, never holds paths
                                raise _err(
                                    "unreadable_cloud",
                                    f"The uploaded file could not be read: {exc}",
                                    422,
                                ) from None
                            except Exception:
                                raise _err(
                                    "unreadable_cloud",
                                    f"The uploaded file could not be read as a '{suffix}' "
                                    "point cloud; it may be damaged or truncated.",
                                    422,
                                ) from None
                            cloud = scan.cloud
                            if georef_fit is not None:
                                from trenchtwin.georef import georeference_cloud

                                cloud = georeference_cloud(cloud, georef_fit)
                            meta = _new_scan_meta(scan_id, name or scan_id, file.filename, cloud)
                            meta["input"] = scan.to_dict()
                            if georef_fit is not None:
                                meta["georef"] = georef_fit.to_dict()
                            store.save_cloud_npz(scan_id, cloud, directory=directory)
                            store.save_meta(scan_id, meta, directory=directory)
                        return meta

                    meta = await run_in_threadpool(stage_upload)
                _submit_analysis(meta["id"], config, slots)
                return meta
        except UploadProblem as exc:
            raise _err(exc.code, exc.message, exc.status) from None
        except store.ScanCapacityError:
            raise _err(
                "scan_capacity", "The scan store is full. Delete a scan first.", 429
            ) from None

    @app.post("/api/scans/demo", status_code=202)
    async def demo_scan(body: dict) -> dict:
        from trenchtwin.synthetic import default_scene, generate_trench

        scenario = str(body.get("scenario", "basic"))
        name = str(body.get("name") or f"Demo ({scenario})")
        if scenario not in ("basic", "empty"):
            raise _err("bad_request", f"Unknown scenario '{scenario}'.", 400)

        def stage_demo() -> dict:
            with store.staged_scan() as (scan_id, directory):
                if scenario == "basic":
                    cloud, _ = default_scene()
                else:
                    cloud, _ = generate_trench(length=8.0, pipes=[], seed=5)
                meta = _new_scan_meta(scan_id, name, f"{scenario}.synthetic", cloud)
                store.save_cloud_npz(scan_id, cloud, directory=directory)
                store.save_meta(scan_id, meta, directory=directory)
            return meta

        try:
            with _analysis_slot() as slots:
                store.check_capacity()
                meta = await run_in_threadpool(stage_demo)
                _submit_analysis(meta["id"], AnalysisConfig(), slots)
                return meta
        except store.ScanCapacityError:
            raise _err(
                "scan_capacity", "The scan store is full. Delete a scan first.", 429
            ) from None

    @app.get("/api/scans")
    async def list_scans() -> list:
        return store.list_scans()

    @app.get("/api/scans/{scan_id}")
    async def get_scan(scan_id: str) -> dict:
        if not store.valid_id(scan_id):
            raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
        meta = store.load_meta(scan_id)
        if not meta:
            raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
        if meta.get("status") == "done":
            analysis_data = store.load_analysis_json(scan_id)
            if analysis_data:
                meta["analysis"] = analysis_data
            meta["has_surface"] = store.available_surface(scan_id) is not None
        return meta

    @app.get("/api/scans/{scan_id}/surface.ply")
    async def get_surface(scan_id: str) -> FileResponse:
        meta = store.load_meta(scan_id) if store.valid_id(scan_id) else None
        if meta and meta.get("status") == "done":
            path = store.available_surface(scan_id)
            if path:
                return FileResponse(path, media_type="application/octet-stream")
        raise _err("surface_not_found", "No surface is available for this scan.", 404)

    @app.delete("/api/scans/{scan_id}", status_code=204)
    def delete_scan(scan_id: str) -> None:
        if not store.valid_id(scan_id):
            raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
        with _JOB_LOCK:
            if not store.delete_scan(scan_id):
                raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)

    @app.post("/api/scans/{scan_id}/analyze", status_code=202)
    def reanalyze(scan_id: str, body: dict) -> dict:
        if not store.valid_id(scan_id):
            raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
        with _JOB_LOCK:
            meta = store.load_meta(scan_id)
            if not meta:
                raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
            if scan_id in _RUNNING_IDS:
                raise _err("scan_busy", "This scan is already being analyzed.", 409)
            try:
                config = _client_config(body or None)
            except (ValueError, TypeError) as exc:
                raise _err("invalid_config", str(exc), 400) from exc
            with _analysis_slot() as slots:
                meta.update(
                    {"status": "processing", "error": None, "qa_status": None, "metrics": None}
                )
                store.save_meta(scan_id, meta)
                _submit_analysis(scan_id, config, slots)
            return meta

    @app.get("/api/scans/{scan_id}/points")
    async def get_points(
        scan_id: str,
        max_points: int = Query(default=1_000_000, le=5_000_000),
    ) -> Response:
        if not store.valid_id(scan_id):
            raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
        meta = store.load_meta(scan_id)
        if not meta:
            raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
        if meta.get("status") != "done":
            raise _err("scan_not_ready", "Analysis not finished yet.", 409)
        cloud = store.load_cloud_npz(scan_id)
        labels = store.load_labels(scan_id)
        if cloud is None or labels is None:
            raise _err("scan_not_ready", "Data not available.", 409)
        buf = _build_point_buffer(cloud, labels, max_points)
        headers = {
            "X-Point-Count": str(min(len(cloud), max_points)),
            "X-Total-Points": str(len(cloud)),
        }
        return Response(content=buf, media_type="application/octet-stream", headers=headers)

    @app.get("/api/scans/{scan_id}/section")
    async def get_section(
        scan_id: str,
        station: float = Query(...),
        half_width: float = Query(default=0.05),
    ) -> dict:
        if not store.valid_id(scan_id):
            raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
        meta = store.load_meta(scan_id)
        if not meta:
            raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
        if meta.get("status") != "done":
            raise _err("scan_not_ready", "Analysis not finished yet.", 409)
        analysis_data = store.load_analysis_json(scan_id)
        if not analysis_data:
            raise _err("scan_not_ready", "Analysis data missing.", 409)
        # Find closest section
        sections = analysis_data.get("geometry", {}).get("sections", [])
        if not sections:
            raise _err("export_not_found", "No sections available.", 404)
        closest = min(sections, key=lambda s: abs(s["station"] - station))
        frame = analysis_data.get("frame", {})
        origin = frame.get("origin_local", [0.0, 0.0, 0.0])
        v = frame.get("v", [0.0, 1.0, 0.0])
        utilities_in_section = []
        for u in analysis_data.get("utilities", []):
            if abs(u["station"] - station) < 2.0:
                ap = u.get("axis_point_local", u["axis_point"])
                rel = [ap[i] - origin[i] for i in range(min(len(ap), 3))]
                offset = sum(rel[i] * v[i] for i in range(min(len(rel), len(v))))
                utilities_in_section.append(
                    {
                        "id": u["id"],
                        "offset": offset,
                        "z": ap[2] if len(ap) > 2 else 0.0,
                        "radius": u["radius"],
                    }
                )
        closest["utilities"] = utilities_in_section
        return closest

    # ── exports ──────────────────────────────────────────────────────────────

    # A plain ``def``: FastAPI runs it in its thread pool, so rendering a PDF or DXF (50 to
    # 300 ms) does not hold up the event loop and the viewer's other requests.
    @app.get("/api/scans/{scan_id}/exports/{export_name}")
    def get_export(scan_id: str, export_name: str) -> Response:
        if not store.valid_id(scan_id):
            raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
        meta = store.load_meta(scan_id)
        if not meta:
            raise _err("scan_not_found", f"Scan '{scan_id}' does not exist.", 404)
        if meta.get("status") != "done":
            raise _err("scan_not_ready", "Analysis not finished yet.", 409)

        from trenchtwin.export import (
            analysis_from_dict,
            profile_csv,
            sections_csv,
            to_dxf,
            to_geojson,
            utilities_csv,
        )
        from trenchtwin.report import render_html

        raw_name = meta.get("name", scan_id)
        title = _title(meta, scan_id)
        # Sanitize: quotes/backslashes/separators would break the header.
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)[:40]

        if export_name == "report.html":
            analysis_data = store.load_analysis_json(scan_id)
            if not analysis_data:
                raise _err("export_not_found", "Analysis data missing.", 404)
            html_data: dict[str, Any] = analysis_data
            html_title = f"TrenchTwin — {title}"
            html_str = _render(
                export_name, lambda: render_html(analysis_from_dict(html_data), title=html_title)
            )
            return Response(
                content=html_str,
                media_type="text/html",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}_report.html"'},
            )

        if export_name == "report.pdf":
            from trenchtwin.report import render_pdf

            analysis_data = store.load_analysis_json(scan_id)
            if not analysis_data:
                raise _err("export_not_found", "Analysis data missing.", 404)
            pdf_data: dict[str, Any] = analysis_data
            pdf_bytes = _render(
                export_name, lambda: render_pdf(analysis_from_dict(pdf_data), title=title)
            )
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}_report.pdf"'},
            )

        if export_name == "analysis.json":
            analysis_data = store.load_analysis_json(scan_id)
            return Response(
                content=json.dumps(analysis_data, indent=2),
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="{safe_name}_analysis.json"'
                },
            )

        analysis_data = store.load_analysis_json(scan_id)
        if not analysis_data:
            raise _err("export_not_found", "Analysis data missing.", 404)
        data: dict[str, Any] = analysis_data
        analysis = _render(export_name, lambda: analysis_from_dict(data))

        if export_name == "trench.geojson":
            gj = _render(export_name, lambda: to_geojson(analysis))
            return Response(
                content=json.dumps(gj, indent=2),
                media_type="application/geo+json",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}.geojson"'},
            )
        if export_name == "drawing.dxf":
            dxf_str = _render(export_name, lambda: to_dxf(analysis, title=title))
            return Response(
                content=dxf_str,
                media_type="application/dxf",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}.dxf"'},
            )
        if export_name == "sections.csv":
            return Response(
                content=_render(export_name, lambda: sections_csv(analysis)),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}_sections.csv"'},
            )
        if export_name == "profile.csv":
            return Response(
                content=_render(export_name, lambda: profile_csv(analysis)),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}_profile.csv"'},
            )
        if export_name == "utilities.csv":
            return Response(
                content=_render(export_name, lambda: utilities_csv(analysis)),
                media_type="text/csv",
                headers={
                    "Content-Disposition": f'attachment; filename="{safe_name}_utilities.csv"'
                },
            )
        if export_name in ("classified.las", "classified.laz", "classified.ply"):
            from trenchtwin.io import write_cloud

            cloud = store.load_cloud_npz(scan_id)
            labels = store.load_labels(scan_id)
            if cloud is None or labels is None:
                raise _err("export_not_found", "Cloud data missing.", 404)
            import os
            import tempfile

            suffix = Path(export_name).suffix
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                write_cloud(cloud, tmp_path, labels=labels)
                file_bytes = tmp_path.read_bytes()
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
            ct = "application/octet-stream"
            return Response(
                content=file_bytes,
                media_type=ct,
                headers={
                    "Content-Disposition": f'attachment; filename="{safe_name}_{export_name}"'
                },
            )

        raise _err("export_not_found", f"Export '{export_name}' is not available.", 404)

    # ── viewer (static files) ────────────────────────────────────────────────
    viewer_dir = Path(__file__).parent.parent / "viewer"
    if viewer_dir.exists():
        app.mount("/", _ViewerFiles(directory=str(viewer_dir), html=True), name="viewer")

    return app
