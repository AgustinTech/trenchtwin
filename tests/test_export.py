"""Tests for trenchtwin.export (hand-built TwinResult, no other trenchtwin modules)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import ezdxf
import numpy as np
import pytest

from trenchtwin.export import (
    VIEWER_DATA_FILENAME,
    export_dxf,
    export_geojson,
    export_viewer_bundle,
)
from trenchtwin.models import (
    Measurements,
    Pipe,
    PointCloud,
    QAIssue,
    QAReport,
    Trench,
    TwinResult,
)

YAW_DEG = 33.0
CENTRE = np.array([12.3, -4.5])
LENGTH = 10.0
WIDTH = 1.2
GROUND_Z = 0.2
FLOOR_Z = -1.4
PIPE_SPECS = [  # (lateral offset along n, axis z, radius)
    (-0.25, -1.30, 0.055),
    (0.28, -1.20, 0.08),
]
N_POINTS = 3000

LAYERS = ["TRENCH_OUTLINE", "PIPE_AXIS", "PIPE_OUTLINE", "DIMENSIONS", "TEXT"]


def _axes() -> tuple[np.ndarray, np.ndarray]:
    a = math.radians(YAW_DEG)
    u = np.array([math.cos(a), math.sin(a)])
    n = np.array([-u[1], u[0]])
    return u, n


def expected_corners() -> np.ndarray:
    """Independent expectation of the trench rectangle, CCW (-L,-W), (+L,-W), (+L,+W), (-L,+W)."""
    u, n = _axes()
    hl, hw = LENGTH / 2, WIDTH / 2
    return np.array(
        [
            CENTRE - hl * u - hw * n,
            CENTRE + hl * u - hw * n,
            CENTRE + hl * u + hw * n,
            CENTRE - hl * u + hw * n,
        ]
    )


def make_result(n_pipes: int = 2, passed: bool = True, with_colors: bool = False) -> TwinResult:
    u, n = _axes()
    rng = np.random.default_rng(7)
    pts = np.column_stack(
        [
            CENTRE[0] + rng.uniform(-6, 6, N_POINTS) * u[0] + rng.uniform(-1, 1, N_POINTS) * n[0],
            CENTRE[1] + rng.uniform(-6, 6, N_POINTS) * u[1] + rng.uniform(-1, 1, N_POINTS) * n[1],
            rng.uniform(FLOOR_Z, GROUND_Z, N_POINTS),
        ]
    )
    colors = rng.integers(0, 256, size=(N_POINTS, 3), dtype=np.uint8) if with_colors else None
    cloud = PointCloud(points=pts, colors=colors)

    ts = np.linspace(-LENGTH / 2, LENGTH / 2, 21)
    centre_line = np.column_stack(
        [CENTRE[0] + ts * u[0], CENTRE[1] + ts * u[1], np.full_like(ts, FLOOR_Z)]
    )
    trench = Trench(
        ground_z=GROUND_Z,
        floor_z=FLOOR_Z,
        width=WIDTH,
        length=LENGTH,
        centre_line=centre_line,
        mask=np.ones(N_POINTS, dtype=bool),
        depth=GROUND_Z - FLOOR_Z,
    )
    pipes = []
    for lateral, z, radius in PIPE_SPECS[:n_pipes]:
        mid = CENTRE + lateral * n
        start = np.array([*(mid - 4.8 * u), z])
        end = np.array([*(mid + 4.8 * u), z])
        pipes.append(
            Pipe(
                axis_point=np.array([*mid, z]),
                direction=np.array([u[0], u[1], 0.0]),
                radius=radius,
                start=start,
                end=end,
                n_inliers=420,
                rms_error=0.0021,
            )
        )
    meas = Measurements(
        length_m=LENGTH,
        mean_width_m=WIDTH,
        max_depth_m=GROUND_Z - FLOOR_Z,
        mean_depth_m=1.58,
        volume_m3=18.9,
        n_pipes=len(pipes),
        pipe_diameters_mm=[round(2000 * p.radius, 1) for p in pipes],
        point_count=N_POINTS,
    )
    issues = [QAIssue(code="NO_PIPES", severity="info", message="demo info")]
    if not passed:
        issues.append(
            QAIssue(
                code="MIN_COVER",
                severity="error",
                message="Cover 0.45 m is below the minimum of 0.60 m\nsecond line",
                value=0.45,
                limit=0.6,
            )
        )
        issues.append(QAIssue(code="LOW_DENSITY", severity="warning", message="sparse", value=90.0))
    return TwinResult(
        cloud=cloud,
        trench=trench,
        pipes=pipes,
        measurements=meas,
        qa=QAReport(passed=passed, issues=issues),
        meta={"seed": 3, "source": "unit-test", "big": np.zeros(5)},
    )


@pytest.fixture(scope="module")
def result() -> TwinResult:
    return make_result()


# ------------------------------------------------------------------------------------- DXF
def _read_dxf(path: Path):
    doc = ezdxf.readfile(str(path))
    auditor = doc.audit()
    return doc, auditor


def test_dxf_reopens_and_passes_audit(result, tmp_path):
    path = tmp_path / "sub" / "out.dxf"  # parent directory is created
    export_dxf(result, path)
    assert path.stat().st_size > 0
    doc, auditor = _read_dxf(path)
    assert doc.dxfversion == "AC1032"  # R2018
    assert not auditor.has_errors, [e.message for e in auditor.errors]
    assert doc.units == ezdxf.units.M


def test_dxf_has_required_layers(result, tmp_path):
    export_dxf(result, tmp_path / "out.dxf")
    doc, _ = _read_dxf(tmp_path / "out.dxf")
    names = {layer.dxf.name for layer in doc.layers}
    for layer in LAYERS:
        assert layer in names


def test_dxf_entity_counts_per_layer(result, tmp_path):
    export_dxf(result, tmp_path / "out.dxf")
    doc, _ = _read_dxf(tmp_path / "out.dxf")
    msp = doc.modelspace()
    n = len(result.pipes)
    assert len(msp.query('LINE[layer=="PIPE_AXIS"]')) == n
    assert len(msp.query('LWPOLYLINE[layer=="PIPE_OUTLINE"]')) == n
    assert len(msp.query('*[layer=="PIPE_OUTLINE"]')) == n
    assert len(msp.query('*[layer=="TRENCH_OUTLINE"]')) == 1
    assert len(msp.query('DIMENSION[layer=="DIMENSIONS"]')) >= 2
    texts = msp.query('TEXT[layer=="TEXT"]')
    assert len(texts) >= n + 1
    assert any("PASSED" in t.dxf.text for t in texts)
    # plan view is flat; the cross-section is a block reference
    assert len(msp.query("INSERT")) == 1
    assert msp.query("INSERT").first.dxf.name == "CROSS_SECTION"


def test_dxf_plan_geometry_matches_trench_and_pipes(result, tmp_path):
    export_dxf(result, tmp_path / "out.dxf")
    doc, _ = _read_dxf(tmp_path / "out.dxf")
    msp = doc.modelspace()

    poly = msp.query('LWPOLYLINE[layer=="TRENCH_OUTLINE"]').first
    assert poly.closed
    verts = np.array([(p[0], p[1]) for p in poly.get_points("xy")])
    np.testing.assert_allclose(verts, expected_corners(), atol=1e-6)

    lines = list(msp.query('LINE[layer=="PIPE_AXIS"]'))
    assert len(lines) == len(result.pipes)
    for line, pipe in zip(lines, result.pipes):
        np.testing.assert_allclose(np.array(line.dxf.start)[:2], pipe.start[:2], atol=1e-6)
        np.testing.assert_allclose(np.array(line.dxf.end)[:2], pipe.end[:2], atol=1e-6)

    for rect, pipe in zip(msp.query('LWPOLYLINE[layer=="PIPE_OUTLINE"]'), result.pipes):
        pts = np.array([(p[0], p[1]) for p in rect.get_points("xy")])
        assert rect.closed and len(pts) == 4
        side = np.linalg.norm(pts[1] - pts[0])
        thickness = np.linalg.norm(pts[3] - pts[0])
        assert side == pytest.approx(np.linalg.norm(pipe.end - pipe.start), abs=1e-6)
        assert thickness == pytest.approx(2 * pipe.radius, abs=1e-6)


def test_dxf_manual_map_transform_matches_control_coordinates(result, tmp_path):
    """Known local points must land at the independently calculated map positions."""
    origin = np.array([500_000.0, 5_400_000.0])
    angle = math.radians(27.0)
    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    export_dxf(result, tmp_path / "map.dxf", origin=tuple(origin), rotation_deg=27.0,
               crs="EPSG:25832")
    doc, auditor = _read_dxf(tmp_path / "map.dxf")
    assert not auditor.has_errors, [e.message for e in auditor.errors]
    msp = doc.modelspace()
    poly = msp.query('LWPOLYLINE[layer=="TRENCH_OUTLINE"]').first
    vertices = np.array([(p[0], p[1]) for p in poly.get_points("xy")])
    np.testing.assert_allclose(vertices, expected_corners() @ rotation.T + origin, atol=1e-6)
    for line, pipe in zip(msp.query('LINE[layer=="PIPE_AXIS"]'), result.pipes):
        np.testing.assert_allclose(np.array(line.dxf.start)[:2],
                                   pipe.start[:2] @ rotation.T + origin, atol=1e-6)
        np.testing.assert_allclose(np.array(line.dxf.end)[:2],
                                   pipe.end[:2] @ rotation.T + origin, atol=1e-6)
    assert sorted(round(d.get_measurement(), 6) for d in msp.query("DIMENSION")) == [1.2, 10.0]


def test_dxf_dimensions_measure_trench_and_lie_outside(result, tmp_path):
    export_dxf(result, tmp_path / "out.dxf")
    doc, _ = _read_dxf(tmp_path / "out.dxf")
    dims = list(doc.modelspace().query("DIMENSION"))
    measured = sorted(round(d.get_measurement(), 3) for d in dims)
    assert measured == [pytest.approx(WIDTH), pytest.approx(LENGTH)]
    # dimension lines sit outside the trench rectangle (no overlap with the outline)
    corners = expected_corners()
    u, n = _axes()
    for d in dims:
        base = np.array(d.dxf.defpoint)[:2]
        lateral = float(np.dot(base - CENTRE, n))
        along = float(np.dot(base - CENTRE, u))
        assert abs(lateral) > WIDTH / 2 + 1e-6 or abs(along) > LENGTH / 2 + 1e-6
    assert corners.shape == (4, 2)


def test_dxf_cross_section_block(result, tmp_path):
    export_dxf(result, tmp_path / "out.dxf")
    doc, auditor = _read_dxf(tmp_path / "out.dxf")
    assert not auditor.has_errors
    blk = doc.blocks.get("CROSS_SECTION")
    circles = list(blk.query('CIRCLE[layer=="PIPE_OUTLINE"]'))
    assert len(circles) == len(result.pipes)
    assert sorted(round(c.dxf.radius, 4) for c in circles) == sorted(
        round(p.radius, 4) for p in result.pipes
    )
    # section is drawn relative to ground (y = z - ground_z, ground at 0, floor at -depth)
    ys = sorted(round(c.dxf.center[1], 3) for c in circles)
    assert ys == sorted(round(z - GROUND_Z, 3) for _, z, _ in PIPE_SPECS)
    outline = blk.query('LWPOLYLINE[layer=="TRENCH_OUTLINE"]').first
    assert min(p[1] for p in outline.get_points("xy")) == pytest.approx(FLOOR_Z - GROUND_Z)
    # the block is placed beside the plan view, not on top of it
    insert = doc.modelspace().query("INSERT").first
    assert insert.dxf.insert.x > expected_corners()[:, 0].max()


@pytest.mark.parametrize("passed", [True, False])
def test_dxf_qa_summary_text(tmp_path, passed):
    res = make_result(passed=passed)
    export_dxf(res, tmp_path / "out.dxf")
    doc, auditor = _read_dxf(tmp_path / "out.dxf")
    assert not auditor.has_errors
    texts = [t.dxf.text for t in doc.modelspace().query("TEXT")]
    assert any(("FAILED" if not passed else "PASSED") in t for t in texts)
    if not passed:
        assert any("MIN_COVER" in t for t in texts)
        assert all("\n" not in t for t in texts)


def test_dxf_without_pipes(tmp_path):
    res = make_result(n_pipes=0)
    export_dxf(res, tmp_path / "out.dxf")
    doc, auditor = _read_dxf(tmp_path / "out.dxf")
    assert not auditor.has_errors
    msp = doc.modelspace()
    assert len(msp.query('*[layer=="PIPE_AXIS"]')) == 0
    assert len(msp.query('*[layer=="PIPE_OUTLINE"]')) == 0
    assert len(msp.query('*[layer=="TRENCH_OUTLINE"]')) == 1


def test_dxf_axis_aligned_and_axis_free_inputs(tmp_path):
    """Falls back to pipes / mask / +x when the centre line is unusable."""
    res = make_result()
    res.trench.centre_line = np.empty((0, 3))
    export_dxf(res, tmp_path / "a.dxf")
    doc, auditor = _read_dxf(tmp_path / "a.dxf")
    assert not auditor.has_errors
    poly = doc.modelspace().query('LWPOLYLINE[layer=="TRENCH_OUTLINE"]').first
    verts = np.array([(p[0], p[1]) for p in poly.get_points("xy")])
    sides = sorted(
        np.linalg.norm(verts[(i + 1) % 4] - verts[i]) for i in range(4)
    )
    assert sides == pytest.approx([WIDTH, WIDTH, LENGTH, LENGTH], abs=1e-6)
    # the long side follows the pipe direction (the yaw), not +x
    u, _ = _axes()
    long_edge = verts[1] - verts[0]
    assert abs(np.dot(long_edge / np.linalg.norm(long_edge), u)) == pytest.approx(1.0, abs=1e-6)


def test_dxf_degenerate_trench_raises(tmp_path):
    res = make_result()
    res.trench.width = 0.0
    with pytest.raises(ValueError):
        export_dxf(res, tmp_path / "bad.dxf")


# --------------------------------------------------------------------------------- GeoJSON
def _load_strict_json(path: Path) -> dict:
    def reject(const):  # NaN / Infinity are not valid JSON
        raise AssertionError(f"non-finite constant in JSON: {const}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def test_geojson_structure(result, tmp_path):
    path = tmp_path / "geo" / "trench.geojson"
    export_geojson(result, path)
    gj = _load_strict_json(path)
    assert gj["type"] == "FeatureCollection"
    assert gj["crs"]["properties"]["name"] == "urn:ogc:def:crs:EPSG::25832"
    feats = gj["features"]
    assert len(feats) == 1 + len(result.pipes)
    assert all(f["type"] == "Feature" and f["properties"] and f["geometry"] for f in feats)
    kinds = [f["properties"]["kind"] for f in feats]
    assert kinds == ["trench", "pipe", "pipe"]


def test_geojson_polygon_closed_ccw_and_offset_by_origin(result, tmp_path):
    export_geojson(result, tmp_path / "a.geojson")  # default origin (0, 0)
    origin = (690_000.5, 5_340_000.25)
    export_geojson(result, tmp_path / "b.geojson", origin=origin, crs="EPSG:32632")

    a = _load_strict_json(tmp_path / "a.geojson")
    b = _load_strict_json(tmp_path / "b.geojson")
    ring_a = np.array(a["features"][0]["geometry"]["coordinates"][0])
    ring_b = np.array(b["features"][0]["geometry"]["coordinates"][0])

    assert a["features"][0]["geometry"]["type"] == "Polygon"
    assert len(ring_a) == 5
    np.testing.assert_allclose(ring_a[0], ring_a[-1])  # closed
    assert _signed_area(ring_a) > 0  # counter-clockwise exterior ring (RFC 7946)
    assert abs(_signed_area(ring_a)) == pytest.approx(LENGTH * WIDTH, rel=1e-4)
    np.testing.assert_allclose(ring_a[:4], expected_corners(), atol=1e-3)
    np.testing.assert_allclose(ring_b - ring_a, np.tile(origin, (5, 1)), atol=2e-4)
    assert b["crs"]["properties"]["name"] == "urn:ogc:def:crs:EPSG::32632"
    assert b["metadata"]["origin"] == list(origin)
    assert len(b["bbox"]) == 4 and b["bbox"][0] < b["bbox"][2] and b["bbox"][1] < b["bbox"][3]

    # pipes are offset the same way
    for fa, fb, pipe in zip(a["features"][1:], b["features"][1:], result.pipes):
        ca, cb = np.array(fa["geometry"]["coordinates"]), np.array(fb["geometry"]["coordinates"])
        assert fa["geometry"]["type"] == "LineString" and ca.shape == (2, 2)
        np.testing.assert_allclose(ca[0], pipe.start[:2], atol=1e-3)
        np.testing.assert_allclose(ca[1], pipe.end[:2], atol=1e-3)
        np.testing.assert_allclose(cb - ca, np.tile(origin, (2, 1)), atol=2e-4)


def test_geojson_properties(result, tmp_path):
    export_geojson(result, tmp_path / "a.geojson")
    gj = _load_strict_json(tmp_path / "a.geojson")
    trench_props = gj["features"][0]["properties"]
    for key in (
        "length_m", "mean_width_m", "max_depth_m", "mean_depth_m", "volume_m3", "n_pipes",
        "ground_z_m", "floor_z_m", "qa_passed",
    ):
        assert key in trench_props
    assert trench_props["length_m"] == pytest.approx(LENGTH)
    assert trench_props["qa_passed"] is True

    for feat, (_, z, radius) in zip(gj["features"][1:], PIPE_SPECS):
        props = feat["properties"]
        assert props["diameter_mm"] == pytest.approx(2000 * radius, abs=0.1)
        assert props["depth_m"] == pytest.approx(GROUND_Z - z, abs=1e-3)  # axis below ground
        assert props["cover_m"] == pytest.approx(GROUND_Z - z - radius, abs=1e-3)
        assert props["length_m"] == pytest.approx(9.6, abs=1e-3)


def test_geojson_failed_qa_and_no_pipes(tmp_path):
    res = make_result(n_pipes=0, passed=False)
    export_geojson(res, tmp_path / "a.geojson")
    gj = _load_strict_json(tmp_path / "a.geojson")
    assert len(gj["features"]) == 1
    assert gj["features"][0]["properties"]["qa_passed"] is False
    assert "MIN_COVER" in gj["features"][0]["properties"]["qa_issue_codes"]


def test_geojson_non_finite_values_stay_valid_json(tmp_path):
    res = make_result()
    res.pipes[0].rms_error = float("nan")
    export_geojson(res, tmp_path / "a.geojson")
    gj = _load_strict_json(tmp_path / "a.geojson")  # raises on NaN
    assert gj["features"][1]["properties"]["rms_error_m"] is None


@pytest.mark.parametrize("origin", [(1.0,), (float("nan"), 0.0), ("a", "b"), None])
def test_geojson_bad_origin_raises(result, tmp_path, origin):
    with pytest.raises(ValueError):
        export_geojson(result, tmp_path / "a.geojson", origin=origin)


def test_geojson_bad_crs_raises(result, tmp_path):
    with pytest.raises(ValueError):
        export_geojson(result, tmp_path / "a.geojson", crs="  ")


def test_geojson_manual_map_transform_matches_control_coordinates(result, tmp_path):
    origin = np.array([500_000.0, 5_400_000.0])
    angle = math.radians(27.0)
    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    export_geojson(result, tmp_path / "map.geojson", origin=tuple(origin),
                   rotation_deg=27.0, crs="EPSG:25832")
    gj = _load_strict_json(tmp_path / "map.geojson")
    ring = np.array(gj["features"][0]["geometry"]["coordinates"][0])
    expected = expected_corners() @ rotation.T + origin
    np.testing.assert_allclose(ring[:4], expected, atol=5e-5)
    np.testing.assert_allclose(ring[0], ring[-1], atol=1e-12)
    for feature, pipe in zip(gj["features"][1:], result.pipes):
        coords = np.array(feature["geometry"]["coordinates"])
        expected_axis = np.vstack([pipe.start[:2], pipe.end[:2]]) @ rotation.T + origin
        np.testing.assert_allclose(coords, expected_axis, atol=5e-5)
    assert gj["metadata"]["rotation_deg"] == 27.0
    assert gj["metadata"]["origin"] == [500_000.0, 5_400_000.0]
    assert gj["bbox"] == pytest.approx([
        min(p[0] for f in gj["features"] for p in
            (f["geometry"]["coordinates"][0] if f["geometry"]["type"] == "Polygon"
             else f["geometry"]["coordinates"])),
        min(p[1] for f in gj["features"] for p in
            (f["geometry"]["coordinates"][0] if f["geometry"]["type"] == "Polygon"
             else f["geometry"]["coordinates"])),
        max(p[0] for f in gj["features"] for p in
            (f["geometry"]["coordinates"][0] if f["geometry"]["type"] == "Polygon"
             else f["geometry"]["coordinates"])),
        max(p[1] for f in gj["features"] for p in
            (f["geometry"]["coordinates"][0] if f["geometry"]["type"] == "Polygon"
             else f["geometry"]["coordinates"])),
    ], abs=1e-9)


@pytest.mark.parametrize("rotation", [float("nan"), float("inf"), "bad"])
def test_exporters_reject_invalid_map_rotation(result, tmp_path, rotation):
    with pytest.raises(ValueError, match="rotation"):
        export_geojson(result, tmp_path / "bad.geojson", rotation_deg=rotation)
    with pytest.raises(ValueError, match="rotation"):
        export_dxf(result, tmp_path / "bad.dxf", rotation_deg=rotation)
    assert not (tmp_path / "bad.geojson").exists()
    assert not (tmp_path / "bad.dxf").exists()


# ---------------------------------------------------------------------------- viewer bundle
def _load_bundle(out_dir: Path) -> dict:
    return _load_strict_json(out_dir / VIEWER_DATA_FILENAME)


def test_viewer_bundle_structure(result, tmp_path):
    out_dir = tmp_path / "viewer" / "nested"
    export_viewer_bundle(result, out_dir)
    assert (out_dir / "viewer_data.json").is_file()
    data = _load_bundle(out_dir)
    for key in ("points", "pipes", "trench", "measurements", "qa"):
        assert key in data
    assert data["version"] == 1
    assert data["n_points"] == N_POINTS and data["n_points_total"] == N_POINTS
    pts = data["points"]
    assert len(pts) == 3 * N_POINTS
    assert all(isinstance(v, float) for v in pts[:30])  # flattened floats, not nested lists
    np.testing.assert_allclose(
        np.array(pts).reshape(-1, 3), result.cloud.points, atol=1e-3 + 1e-9
    )
    assert data["colors"] is None


def test_viewer_bundle_subsamples_to_max_points(result, tmp_path):
    export_viewer_bundle(result, tmp_path, max_points=500)
    data = _load_bundle(tmp_path)
    assert data["n_points"] == 500
    assert len(data["points"]) == 1500
    assert data["n_points_total"] == N_POINTS
    sampled = np.array(data["points"]).reshape(-1, 3)
    original = {tuple(np.round(p, 3)) for p in result.cloud.points}
    assert all(tuple(p) in original for p in sampled)  # a true subset, no invented points
    assert len({tuple(p) for p in sampled}) == 500  # no duplicates

    export_viewer_bundle(result, tmp_path / "again", max_points=500)
    assert (tmp_path / "again" / "viewer_data.json").read_bytes() == (
        tmp_path / "viewer_data.json"
    ).read_bytes()  # deterministic

    export_viewer_bundle(result, tmp_path / "all", max_points=10 * N_POINTS)
    assert _load_bundle(tmp_path / "all")["n_points"] == N_POINTS


def test_viewer_bundle_pipes_trench_measurements_qa(tmp_path):
    res = make_result(passed=False)
    export_viewer_bundle(res, tmp_path)
    data = _load_bundle(tmp_path)

    assert len(data["pipes"]) == 2
    for p, pipe in zip(data["pipes"], res.pipes):
        assert p["radius"] == pytest.approx(pipe.radius)
        assert p["diameter_mm"] == pytest.approx(2000 * pipe.radius, abs=0.1)
        np.testing.assert_allclose(p["start"], pipe.start, atol=1e-3)
        np.testing.assert_allclose(p["end"], pipe.end, atol=1e-3)
        assert len(p["direction"]) == 3 and len(p["axis_point"]) == 3
        assert p["depth_m"] == pytest.approx(GROUND_Z - pipe.start[2], abs=1e-3)

    t = data["trench"]
    assert t["ground_z"] == pytest.approx(GROUND_Z) and t["floor_z"] == pytest.approx(FLOOR_Z)
    assert t["depth"] == pytest.approx(GROUND_Z - FLOOR_Z)
    assert t["width"] == pytest.approx(WIDTH) and t["length"] == pytest.approx(LENGTH)
    assert len(t["centre_line"]) == 21 and len(t["centre_line"][0]) == 3
    assert len(t["outline"]) == 5 and t["outline"][0] == t["outline"][-1]
    np.testing.assert_allclose(np.array(t["outline"])[:4, :2], expected_corners(), atol=1e-3)
    np.testing.assert_allclose([p[2] for p in t["outline"]], GROUND_Z)
    np.testing.assert_allclose([p[2] for p in t["floor_outline"]], FLOOR_Z)

    assert data["measurements"] == res.measurements.model_dump()
    assert data["qa"]["passed"] is False
    assert [i["code"] for i in data["qa"]["issues"]] == ["NO_PIPES", "MIN_COVER", "LOW_DENSITY"]
    assert data["qa"]["issues"][1]["value"] == pytest.approx(0.45)

    b = data["bounds"]
    assert len(b["min"]) == len(b["max"]) == len(b["centre"]) == 3
    assert all(lo <= c <= hi for lo, c, hi in zip(b["min"], b["centre"], b["max"]))
    assert data["meta"] == {"seed": 3, "source": "unit-test"}  # scalars only


def test_viewer_bundle_colors_and_non_finite_points(tmp_path):
    res = make_result(with_colors=True)
    res.cloud.points[5] = [np.nan, 0.0, 0.0]
    res.cloud.points[9] = [0.0, np.inf, 0.0]
    export_viewer_bundle(res, tmp_path, max_points=10_000)
    data = _load_bundle(tmp_path)  # strict parse: no NaN/Infinity
    assert data["n_points"] == N_POINTS - 2
    assert len(data["points"]) == 3 * (N_POINTS - 2)
    assert len(data["colors"]) == len(data["points"])
    assert all(0 <= c <= 255 for c in data["colors"])
    # colours stay attached to the right points after dropping rows
    keep = np.isfinite(res.cloud.points).all(axis=1)
    np.testing.assert_array_equal(
        np.array(data["colors"]).reshape(-1, 3), res.cloud.colors[keep]
    )


def test_viewer_bundle_no_pipes_zero_points_and_bad_max(tmp_path):
    res = make_result(n_pipes=0)
    export_viewer_bundle(res, tmp_path / "a", max_points=0)
    data = _load_bundle(tmp_path / "a")
    assert data["pipes"] == [] and data["points"] == [] and data["n_points"] == 0
    assert data["n_points_total"] == N_POINTS
    with pytest.raises(ValueError):
        export_viewer_bundle(res, tmp_path / "b", max_points=-1)
