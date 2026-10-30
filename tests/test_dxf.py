"""Drafting-quality tests for the as-built DXF (R2018 via ezdxf)."""

from __future__ import annotations

import dataclasses
import io

import ezdxf
import numpy as np
import pytest
from ezdxf.document import Drawing

from trenchtwin.core import analyze
from trenchtwin.export import to_dxf
from trenchtwin.export._dxf import DXF_LAYERS, SECTION_BLOCK, station_step
from trenchtwin.model import Analysis, QACheck, Status
from trenchtwin.synthetic import default_scene


def _read(text: str) -> Drawing:
    return ezdxf.read(io.StringIO(text))


def _audit_clean(doc: Drawing) -> None:
    auditor = doc.audit()
    assert not auditor.has_errors, [str(e) for e in auditor.errors]
    assert not auditor.has_fixes, [str(f) for f in auditor.fixes]


def _texts(entities) -> list[str]:
    return [e.dxf.text for e in entities if e.dxftype() == "TEXT"]


@pytest.fixture(scope="module")
def demo() -> Analysis:
    cloud, _ = default_scene()
    return analyze(cloud)


@pytest.fixture
def sample_doc(sample_analysis) -> Drawing:
    return _read(to_dxf(sample_analysis, title="Musterstraße 12"))


def test_is_r2018_in_metres_and_audits_clean(sample_doc: Drawing) -> None:
    assert sample_doc.dxfversion == "AC1032"
    assert sample_doc.header["$INSUNITS"] == 6  # metres
    assert sample_doc.header["$MEASUREMENT"] == 1
    _audit_clean(sample_doc)


def test_layers_are_declared_with_linetypes_and_3d_layers_off(sample_doc: Drawing) -> None:
    for name, (color, linetype, lineweight, _) in DXF_LAYERS.items():
        layer = sample_doc.layers.get(name)
        assert layer.color == color
        assert layer.dxf.linetype == linetype
        assert layer.dxf.lineweight == lineweight
        assert layer.is_on() is not name.startswith("TT_3D_")
    used = {e.dxf.layer for e in sample_doc.modelspace()}
    assert used <= set(DXF_LAYERS) | {"0"}


def test_plan_outline_is_in_world_coordinates(sample_analysis, sample_doc: Drawing) -> None:
    (top,) = sample_doc.modelspace().query('LWPOLYLINE[layer=="TT_TRENCH_TOP"]')
    assert top.closed
    xy = np.array([p[:2] for p in top.get_points("xy")])
    expected = sample_analysis.geometry.outline[:4, :2] + sample_analysis.cloud.offset[:2]
    np.testing.assert_allclose(xy, expected, atol=1e-6)


def test_dimensions_measure_length_and_width(sample_doc: Drawing) -> None:
    plan = sorted(round(d.get_measurement(), 4) for d in sample_doc.modelspace().query("DIMENSION"))
    assert plan == [1.2, 20.0]
    style = sample_doc.dimstyles.get("TT")
    assert style.dxf.dimlfac == 1.0  # labels are metres, not the EZDXF default centimetres
    assert style.dxf.dimdec == 2
    assert style.dxf.dimzin == 0


def test_section_block_is_inserted_with_dimensions_and_cut_pipe(sample_doc: Drawing) -> None:
    inserts = sample_doc.modelspace().query("INSERT")
    assert [i.dxf.name for i in inserts] == [SECTION_BLOCK]
    block = sample_doc.blocks.get(SECTION_BLOCK)
    dims = sorted(round(d.get_measurement(), 3) for d in block.query("DIMENSION"))
    # top width 1.20, depth 1.50, cover of the cut pipe U1: crown at -0.95 below ground.
    assert dims == [0.95, 1.2, 1.5]
    assert len(block.query("HATCH")) == 1  # only U1 is cut by A-A at station 6
    assert len(block.query("POINT")) > 50  # the scanned section points
    texts = " ".join(_texts(block))
    assert "SECTION A-A" in texts
    assert "0+006.00" in texts
    assert "U2" in texts
    assert "not cut by A-A" in texts


def test_labels_title_block_and_qa(sample_doc: Drawing) -> None:
    texts = _texts(sample_doc.modelspace())
    joined = "\n".join(texts)
    assert "TRENCHTWIN AS-BUILT - Musterstraße 12" in joined
    assert "U1 %%c300 mm cover 0.95 m" in joined  # %%c renders as the diameter sign
    assert "QA WARN: 4 pass, 1 warn, 0 fail" in joined
    assert "[WARN] safety.shoring" in joined
    assert "EPSG:25830" in joined
    assert "N" in texts  # north arrow: georeferenced
    stations = [t for t in texts if t.startswith("0+0")]
    assert stations[0] == "0+000"
    assert stations[-1] == "0+020"


def test_three_d_layers_carry_true_elevations(sample_analysis, sample_doc: Drawing) -> None:
    zoff = sample_analysis.cloud.offset[2]
    msp = sample_doc.modelspace()
    top, invert = msp.query('POLYLINE[layer=="TT_3D_TRENCH"]')
    assert {round(v.dxf.location.z, 6) for v in top.vertices} == {zoff}
    assert {round(v.dxf.location.z, 6) for v in invert.vertices} == {zoff - 1.5}
    pipe_z = sorted(round(e.dxf.start.z, 6) for e in msp.query('LINE[layer=="TT_3D_PIPES"]'))
    assert pipe_z == [round(zoff - 1.1, 6), round(zoff - 0.9, 6)]


def test_demo_scene_any_heading(demo: Analysis) -> None:
    doc = _read(to_dxf(demo))
    _audit_clean(doc)
    msp = doc.modelspace()
    (top,) = msp.query('LWPOLYLINE[layer=="TT_TRENCH_TOP"]')
    xy = np.array([p[:2] for p in top.get_points("xy")])
    # The very polygon of the analysis outline (and of the GeoJSON), in world XY.
    np.testing.assert_allclose(xy, demo.geometry.outline[:4, :2] + demo.cloud.offset[:2])
    # Both longitudinal pipes are cut by the section and dimensioned for cover.
    block = doc.blocks.get(SECTION_BLOCK)
    assert len(block.query("HATCH")) == 2
    covers = {round(u.cover, 2) for u in demo.utilities}
    texts = " ".join(d.dxf.text for d in block.query("DIMENSION"))
    assert all(f"{c:.2f} m" in texts for c in covers)
    assert "+Y" in _texts(msp)  # local coordinates: no claim of grid north


def test_degenerate_analysis_still_drafts(sample_analysis) -> None:
    geometry = dataclasses.replace(
        sample_analysis.geometry,
        depth_mean=0.0,
        depth_min=0.0,
        depth_max=0.0,
        volume=0.0,
        sections=[],
        profile=dataclasses.replace(
            sample_analysis.geometry.profile,
            floor_z=np.full_like(sample_analysis.geometry.profile.floor_z, np.nan),
        ),
    )
    analysis = dataclasses.replace(
        sample_analysis, geometry=geometry, utilities=[], qa=[], warnings=[]
    )
    doc = _read(to_dxf(analysis, title="bad\x00\nname"))
    _audit_clean(doc)
    measurements = [d.get_measurement() for d in doc.query("DIMENSION")]
    assert all(m > 1e-3 for m in measurements)
    joined = " ".join(_texts(doc.modelspace()))
    assert "Utilities: none detected" in joined
    assert "bad name" in joined


def test_many_qa_issues_are_capped(sample_analysis) -> None:
    qa = [
        QACheck(f"check.{i}", "Check", Status.FAIL, 1.0, "< 0", "m", f"Problem {i}")
        for i in range(30)
    ]
    texts = _texts(_read(to_dxf(dataclasses.replace(sample_analysis, qa=qa))).modelspace())
    assert sum(t.startswith("[FAIL]") for t in texts) == 12
    assert "... 18 more" in texts


@pytest.mark.parametrize(
    ("length", "height", "expected"),
    [(10.0, 0.1, (1.0, 0)), (20.0, 0.2, (2.0, 0)), (2.0, 0.02, (0.2, 1)), (500.0, 0.4, (50.0, 0))],
)
def test_station_step(length: float, height: float, expected: tuple[float, int]) -> None:
    assert station_step(length, height) == expected


def test_renders_with_ezdxf_drawing_addon(sample_doc: Drawing) -> None:
    """The drawing add-on (no matplotlib needed for SVG) renders every entity type we use."""
    from ezdxf.addons.drawing import Frontend, RenderContext, layout, svg

    backend = svg.SVGBackend()
    Frontend(RenderContext(sample_doc), backend).draw_layout(sample_doc.modelspace())
    page = layout.Page(420, 297, layout.Units.mm)
    out = backend.get_string(page)
    assert out.startswith("<?xml")
    assert out.count("<path") > 50
