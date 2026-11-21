"""Analysis exports: JSON, GeoJSON, as-built DXF (R2018 via ezdxf), CSV."""

from __future__ import annotations

import csv
import io
from typing import Any

import numpy as np

from trenchtwin.model import (
    Analysis,
    CloudSummary,
    CrossSection,
    LongProfile,
    Plane,
    QACheck,
    Status,
    TrenchFrame,
    TrenchGeometry,
    Utility,
    UtilityPart,
)

__all__ = [
    "analysis_from_dict",
    "analysis_to_dict",
    "profile_csv",
    "sections_csv",
    "to_dxf",
    "to_geojson",
    "utilities_csv",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _v(a: np.ndarray) -> list[float]:
    """numpy array -> JSON-safe float list."""
    return [float(x) for x in np.asarray(a).ravel()]


def _v2(a: np.ndarray) -> list[list[float]]:
    """2-D numpy array -> list of float lists."""
    return [[float(x) for x in row] for row in np.asarray(a)]


def _status_str(s: Status) -> str:
    return str(s.value)


# ---------------------------------------------------------------------------
# JSON round-trip
# ---------------------------------------------------------------------------


def analysis_to_dict(analysis: Analysis, *, include_labels: bool = False) -> dict[str, Any]:
    """JSON-safe dict of the full analysis (world + local coordinates)."""
    g = analysis.geometry
    c = analysis.cloud
    offset = np.asarray(c.offset)

    def world(local: np.ndarray) -> list:
        return _v2(np.asarray(local) + offset)

    def world1(local: np.ndarray) -> list[float]:
        return _v(np.asarray(local) + offset)

    sections_out = []
    for sec in g.sections:
        sections_out.append(
            {
                "station": float(sec.station),
                "ground_z": float(sec.ground_z),
                "floor_z": float(sec.floor_z),
                "top_width": float(sec.top_width),
                "bottom_width": float(sec.bottom_width),
                "depth": float(sec.depth),
                "points": _v2(sec.points),
            }
        )

    prof = g.profile
    profile_out = {
        "stations": _v(prof.stations),
        "ground_z": _v(prof.ground_z),
        "floor_z": _v(prof.floor_z),
        "depth": _v(prof.depth),
        "width_top": _v(prof.width_top),
        "width_bottom": _v(prof.width_bottom),
    }
    if prof.floor_observed is not None:
        profile_out["floor_observed"] = prof.floor_observed.tolist()
    utilities_out = []
    for u in analysis.utilities:
        utilities_out.append(
            {
                "id": u.id,
                "kind": u.kind,
                "axis_point": world1(u.axis_point),
                "axis_point_local": _v(u.axis_point),
                "direction": _v(u.direction),
                "radius": float(u.radius),
                "diameter_mm": float(u.diameter_mm),
                "cover": float(u.cover),
                "station": float(u.station),
                "crossing_angle_deg": float(u.crossing_angle_deg),
                "visible_length": float(u.visible_length),
                "inliers": int(u.inliers),
                "rmse": float(u.rmse),
                "confidence": float(u.confidence),
            }
        )

    parts_out = [
        {
            "id": q.id,
            "center": world1(q.center),
            "center_local": _v(q.center),
            "direction": _v(q.direction),
            "size": _v(q.size),
            "cover": float(q.cover),
            "station": float(q.station),
            "points": int(q.points),
        }
        for q in analysis.utility_parts
    ]

    qa_out = []
    for q in analysis.qa:
        qa_out.append(
            {
                "id": q.id,
                "title": q.title,
                "status": _status_str(q.status),
                "value": float(q.value) if q.value is not None else None,
                "limit": q.limit,
                "unit": q.unit,
                "message": q.message,
            }
        )

    out: dict[str, Any] = {
        "version": analysis.version,
        "cloud": {
            "n_points": c.n_points,
            "n_used": c.n_used,
            "bounds_min": world1(c.bounds_min - offset),
            "bounds_max": world1(c.bounds_max - offset),
            "offset": _v(c.offset),
            "crs": c.crs,
            "density_pts_m2": float(c.density_pts_m2),
            "spacing_m": float(c.spacing_m),
        },
        "frame": {
            "origin": world1(analysis.frame.origin),
            "origin_local": _v(analysis.frame.origin),
            "u": _v(analysis.frame.u),
            "v": _v(analysis.frame.v),
            "w": _v(analysis.frame.w),
        },
        "geometry": {
            "length": float(g.length),
            "width_top": float(g.width_top),
            "width_bottom": float(g.width_bottom),
            "depth_mean": float(g.depth_mean),
            "depth_min": float(g.depth_min),
            "depth_max": float(g.depth_max),
            "volume": float(g.volume),
            "floor_slope_pct": float(g.floor_slope_pct),
            "floor_roughness": float(g.floor_roughness),
            "wall_angle_left_deg": float(g.wall_angle_left_deg),
            "wall_angle_right_deg": float(g.wall_angle_right_deg),
            "floor_coverage": float(g.floor_coverage),
            "ground_plane": {
                "normal": _v(g.ground_plane.normal),
                "d": float(g.ground_plane.d),
            },
            "centerline": world(g.centerline),
            "centerline_local": _v2(g.centerline),
            "outline": world(g.outline),
            "outline_local": _v2(g.outline),
            "profile": profile_out,
            "sections": sections_out,
        },
        "utilities": utilities_out,
        "utility_parts": parts_out,
        "qa": qa_out,
        "status": _status_str(analysis.status),
        "warnings": list(analysis.warnings),
        "timings_ms": dict(analysis.timings_ms),
    }
    # Control-point georeferencing (None when the scan was not georeferenced).
    out["georef"] = None if analysis.georef is None else analysis.georef.to_dict()
    if include_labels:
        out["labels"] = analysis.labels.tolist()
    return out


def analysis_from_dict(data: dict[str, Any]) -> Analysis:
    """Reconstruct an :class:`Analysis` from a dict produced by :func:`analysis_to_dict`."""
    from trenchtwin.georef import GeorefFit
    from trenchtwin.model import (
        Analysis,
        Status,
    )

    c = data["cloud"]
    offset = np.array(c["offset"], dtype=np.float64)
    cloud_summary = CloudSummary(
        n_points=int(c["n_points"]),
        n_used=int(c["n_used"]),
        bounds_min=np.array(c["bounds_min"], dtype=np.float64),
        bounds_max=np.array(c["bounds_max"], dtype=np.float64),
        offset=offset,
        crs=c.get("crs"),
        density_pts_m2=float(c["density_pts_m2"]),
        spacing_m=float(c["spacing_m"]),
    )

    fr = data["frame"]
    frame = TrenchFrame(
        origin=np.array(fr.get("origin_local", fr["origin"]), dtype=np.float64)
        - (offset if "origin_local" not in fr else 0),
        u=np.array(fr["u"], dtype=np.float64),
        v=np.array(fr["v"], dtype=np.float64),
        w=np.array(fr["w"], dtype=np.float64),
    )
    if "origin_local" in fr:
        frame = TrenchFrame(
            origin=np.array(fr["origin_local"], dtype=np.float64),
            u=frame.u,
            v=frame.v,
            w=frame.w,
        )

    gd = data["geometry"]
    gp_d = gd["ground_plane"]
    prof_d = gd["profile"]
    floor_observed = prof_d.get("floor_observed")
    profile = LongProfile(
        stations=np.array(prof_d["stations"]),
        ground_z=np.array(prof_d["ground_z"]),
        floor_z=np.array(prof_d["floor_z"]),
        depth=np.array(prof_d["depth"]),
        width_top=np.array(prof_d["width_top"]),
        width_bottom=np.array(prof_d["width_bottom"]),
        floor_observed=None if floor_observed is None else np.asarray(floor_observed, dtype=bool),
    )
    sections = []
    for s in gd.get("sections", []):
        sections.append(
            CrossSection(
                station=float(s["station"]),
                points=np.array(s["points"]),
                ground_z=float(s["ground_z"]),
                floor_z=float(s["floor_z"]),
                top_width=float(s["top_width"]),
                bottom_width=float(s["bottom_width"]),
                depth=float(s["depth"]),
            )
        )
    geometry = TrenchGeometry(
        length=float(gd["length"]),
        width_top=float(gd["width_top"]),
        width_bottom=float(gd["width_bottom"]),
        depth_mean=float(gd["depth_mean"]),
        depth_min=float(gd["depth_min"]),
        depth_max=float(gd["depth_max"]),
        volume=float(gd["volume"]),
        floor_slope_pct=float(gd["floor_slope_pct"]),
        floor_roughness=float(gd["floor_roughness"]),
        wall_angle_left_deg=float(gd["wall_angle_left_deg"]),
        wall_angle_right_deg=float(gd["wall_angle_right_deg"]),
        floor_coverage=float(gd["floor_coverage"]),
        ground_plane=Plane(np.array(gp_d["normal"]), float(gp_d["d"])),
        centerline=np.array(gd.get("centerline_local", gd["centerline"])),
        outline=np.array(gd.get("outline_local", gd["outline"])),
        profile=profile,
        sections=sections,
    )

    utilities = []
    for u in data.get("utilities", []):
        utilities.append(
            Utility(
                id=u["id"],
                kind=u["kind"],
                axis_point=np.array(u.get("axis_point_local", u["axis_point"])),
                direction=np.array(u["direction"]),
                radius=float(u["radius"]),
                cover=float(u["cover"]),
                station=float(u["station"]),
                crossing_angle_deg=float(u["crossing_angle_deg"]),
                visible_length=float(u["visible_length"]),
                inliers=int(u["inliers"]),
                rmse=float(u["rmse"]),
                confidence=float(u["confidence"]),
            )
        )

    parts = [
        UtilityPart(
            id=q["id"],
            center=np.array(q.get("center_local", q["center"]), dtype=np.float64),
            direction=np.array(q["direction"], dtype=np.float64),
            size=np.array(q["size"], dtype=np.float64),
            cover=float(q["cover"]),
            station=float(q["station"]),
            points=int(q["points"]),
        )
        for q in data.get("utility_parts", [])
    ]

    qa = []
    for q in data.get("qa", []):
        qa.append(
            QACheck(
                id=q["id"],
                title=q["title"],
                status=Status(q["status"]),
                value=q.get("value"),
                limit=q["limit"],
                unit=q["unit"],
                message=q["message"],
            )
        )

    labels_data = data.get("labels")
    labels = (
        np.array(labels_data, dtype=np.uint8)
        if labels_data is not None
        else np.zeros(c["n_points"], dtype=np.uint8)
    )

    return Analysis(
        version=data["version"],
        cloud=cloud_summary,
        frame=frame,
        geometry=geometry,
        utilities=utilities,
        qa=qa,
        labels=labels,
        warnings=list(data.get("warnings", [])),
        timings_ms=dict(data.get("timings_ms", {})),
        georef=GeorefFit.from_dict(data["georef"]) if data.get("georef") else None,
        utility_parts=parts,
    )


# ---------------------------------------------------------------------------
# GeoJSON
# ---------------------------------------------------------------------------


def to_dxf(analysis: Analysis, *, title: str | None = None) -> str:
    """Return the as-built drawing as DXF R2018 text (metres, world coordinates).

    See :func:`trenchtwin.export._dxf.to_dxf` for the content. ezdxf is imported on the
    first call, so importing this package stays cheap.
    """
    from trenchtwin.export._dxf import to_dxf as _to_dxf

    return _to_dxf(analysis, title=title)


def to_geojson(analysis: Analysis) -> dict[str, Any]:
    """RFC 7946 FeatureCollection. Transforms to WGS84 when pyproj is available.

    Without a CRS (or without pyproj) the coordinates are written as they are, which
    RFC 7946 does not allow; ``properties.wgs84`` says which of the two a file holds.
    """
    offset = np.asarray(analysis.cloud.offset)
    crs = analysis.cloud.crs
    transformer = None
    if crs:
        try:
            from pyproj import Transformer

            transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        except Exception:
            transformer = None

    def to_wgs84(xyz_local: np.ndarray) -> list:
        world = np.asarray(xyz_local) + offset
        if transformer is not None:
            out = []
            for pt in world:
                lon, lat = transformer.transform(pt[0], pt[1])
                coord = [round(float(lon), 8), round(float(lat), 8)]
                if len(pt) > 2:
                    coord.append(round(float(pt[2]), 4))
                out.append(coord)
            return out
        return [
            [round(float(p[0]), 4), round(float(p[1]), 4)]
            + ([round(float(p[2]), 4)] if len(p) > 2 else [])
            for p in world
        ]

    g = analysis.geometry
    features: list[dict[str, Any]] = []
    pipe_fitting = "complete"
    if analysis.pipe_fitting_skipped:
        pipe_fitting = "skipped"
    elif any(check.id == "utilities.partial" for check in analysis.qa):
        pipe_fitting = "partial"

    # Trench outline polygon
    outline_coords = to_wgs84(g.outline)
    features.append(
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [outline_coords]},
            "properties": {
                "type": "trench_outline",
                "length_m": float(g.length),
                "width_top_m": float(g.width_top),
                "width_bottom_m": float(g.width_bottom),
                "depth_mean_m": float(g.depth_mean),
                "volume_m3": float(g.volume),
            },
        }
    )

    # Centerline
    cl_coords = to_wgs84(g.centerline)
    features.append(
        {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": cl_coords},
            "properties": {"type": "trench_centerline"},
        }
    )

    # Utilities
    for u in analysis.utilities:
        pt = to_wgs84(u.axis_point.reshape(1, 3))[0]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": pt},
                "properties": {
                    "type": "utility",
                    "id": u.id,
                    "kind": u.kind,
                    "diameter_mm": round(u.diameter_mm, 1),
                    "cover_m": round(u.cover, 3),
                    "station_m": round(u.station, 2),
                    "crossing_angle_deg": round(u.crossing_angle_deg, 1),
                    "visible_length_m": round(u.visible_length, 2),
                    "confidence": round(u.confidence, 3),
                    "fit_inliers": u.inliers,
                    "fit_rmse_m": u.rmse,
                },
            }
        )
        # Utility axis as a line
        d = np.asarray(u.direction)
        half = u.visible_length / 2
        start = u.axis_point - d * half
        end = u.axis_point + d * half
        line_coords = to_wgs84(np.array([start, end]))
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": line_coords},
                "properties": {"type": "utility_axis", "id": u.id, "radius_m": round(u.radius, 4)},
            }
        )

    # Utility parts: the box footprint (its bottom corners), true elevations in properties
    for q in analysis.utility_parts:
        corners = q.corners
        ring = to_wgs84(np.vstack([corners[:4], corners[:1]]))
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "type": "utility_part",
                    "id": q.id,
                    "length_m": round(float(q.size[0]), 3),
                    "width_m": round(float(q.size[1]), 3),
                    "height_m": round(float(q.size[2]), 3),
                    "cover_m": round(q.cover, 3),
                    "station_m": round(q.station, 2),
                    "points": q.points,
                },
            }
        )

    # Control points of a georeferenced scan, with their fit residuals.
    if analysis.georef is not None:
        for cp in analysis.georef.control_points:
            e, n, h = cp.world
            coords = to_wgs84(np.array([[e, n, 0.0 if h is None else h]]) - offset)[0]
            if h is None:  # no height known: a 2D position
                coords = coords[:2]
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": coords},
                    "properties": {
                        "type": "control_point",
                        "name": cp.name,
                        "residual_horizontal_m": round(cp.horizontal_m, 4),
                        "residual_vertical_m": None if cp.d_up is None else round(cp.d_up, 4),
                        "used": cp.used,
                        "outlier": cp.outlier,
                    },
                }
            )

    return {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "version": analysis.version,
            "length_m": float(g.length),
            "depth_mean_m": float(g.depth_mean),
            "width_bottom_m": float(g.width_bottom),
            "volume_m3": float(g.volume),
            "qa_status": _status_str(analysis.status),
            "n_utilities": len(analysis.utilities),
            "n_utility_parts": len(analysis.utility_parts),
            "pipe_fitting": pipe_fitting,
            "crs": crs,
            # True: coordinates are WGS84 longitude/latitude (RFC 7946). False: they
            # are the cloud's own coordinates (no CRS, or no pyproj to convert them).
            "wgs84": transformer is not None,
            "georef": None if analysis.georef is None else analysis.georef.describe(),
        },
    }


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------


def _csv(rows: list[list[Any]], header: list[str]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def sections_csv(analysis: Analysis) -> str:
    """CSV of cross-sections: station, ground_z, floor_z, depth, top_width, bottom_width."""
    rows = [
        [
            f"{s.station:.4f}",
            f"{s.ground_z:.4f}",
            f"{s.floor_z:.4f}",
            f"{s.depth:.4f}",
            f"{s.top_width:.4f}",
            f"{s.bottom_width:.4f}",
        ]
        for s in analysis.geometry.sections
    ]
    return _csv(
        rows, ["station_m", "ground_z_m", "floor_z_m", "depth_m", "top_width_m", "bottom_width_m"]
    )


def profile_csv(analysis: Analysis) -> str:
    """CSV of the longitudinal profile."""
    p = analysis.geometry.profile
    rows = [
        [
            f"{p.stations[i]:.4f}",
            f"{p.ground_z[i]:.4f}",
            f"{p.floor_z[i]:.4f}",
            f"{p.depth[i]:.4f}",
            f"{p.width_top[i]:.4f}",
            f"{p.width_bottom[i]:.4f}",
        ]
        for i in range(len(p.stations))
    ]
    return _csv(
        rows, ["station_m", "ground_z_m", "floor_z_m", "depth_m", "width_top_m", "width_bottom_m"]
    )


def utilities_csv(analysis: Analysis) -> str:
    """CSV of detected utilities."""
    rows = [
        [
            u.id,
            u.kind,
            f"{u.station:.4f}",
            f"{u.cover:.4f}",
            f"{u.diameter_mm:.1f}",
            f"{u.crossing_angle_deg:.2f}",
            f"{u.visible_length:.4f}",
            f"{u.confidence:.4f}",
            f"{u.rmse:.6f}",
        ]
        for u in analysis.utilities
    ]
    return _csv(
        rows,
        [
            "id",
            "kind",
            "station_m",
            "cover_m",
            "diameter_mm",
            "crossing_angle_deg",
            "visible_length_m",
            "confidence",
            "rmse_m",
        ],
    )
