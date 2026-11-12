"""Drafting-quality tests for the as-built DXF (R2018 via ezdxf)."""

from __future__ import annotations

import dataclasses
import io
import itertools
import os
import re
import subprocess
import sys
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from ezdxf.document import Drawing
from ezdxf.tools.text import plain_text

from crowded import CROWDED, with_pipes
from trenchtwin.asbuilt import build_view
from trenchtwin.core import analyze
from trenchtwin.export import to_dxf
from trenchtwin.export._dxf import DXF_LAYERS, SECTION_BLOCK, section_text_height, station_step
from trenchtwin.model import Analysis, QACheck, Status, TrenchFrame, Utility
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
    # Both longitudinal pipes are cut by the section and dimensioned for cover at the cut.
    block = doc.blocks.get(SECTION_BLOCK)
    assert len(block.query("HATCH")) == 2
    view = build_view(demo)
    measured = sorted(d.get_measurement() for d in block.query("DIMENSION"))
    for p in view.pipes:
        cover = view.section.cover_of(p)
        assert min(abs(m - cover) for m in measured) < 1e-6, p.id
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


# ---------------------------------------------------------------------------
# Legibility: upright text, nothing drawn through labels, sized to the view
# ---------------------------------------------------------------------------


def _rotated(analysis: Analysis, deg: float) -> Analysis:
    """The same trench turned by ``deg`` about the local origin (z up)."""
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    rot = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    g = analysis.geometry
    f = analysis.frame
    return dataclasses.replace(
        analysis,
        frame=TrenchFrame(origin=rot @ f.origin, u=rot @ f.u, v=rot @ f.v, w=f.w),
        geometry=dataclasses.replace(g, outline=g.outline @ rot.T, centerline=g.centerline @ rot.T),
        utilities=[
            dataclasses.replace(u, axis_point=rot @ u.axis_point, direction=rot @ u.direction)
            for u in analysis.utilities
        ],
    )


def _reads_upright(rotation_deg: float) -> bool:
    a = (rotation_deg + 180.0) % 360.0 - 180.0  # (-180, 180]
    return -90.0 - 1e-6 < a <= 90.0 + 1e-6


@pytest.mark.parametrize("heading", [0.0, 37.0, 90.0, 135.0, 180.0, 200.0, 270.0, 315.0])
def test_every_text_reads_upright_for_any_heading(sample_analysis, heading: float) -> None:
    doc = _read(to_dxf(_rotated(sample_analysis, heading)))
    _audit_clean(doc)
    texts = [e for e in doc.modelspace() if e.dxftype() == "TEXT"]
    assert texts
    assert all(_reads_upright(t.dxf.rotation) for t in texts), [
        (t.dxf.text, t.dxf.rotation) for t in texts if not _reads_upright(t.dxf.rotation)
    ]
    for dim in doc.modelspace().query("DIMENSION"):
        mtexts = [e for e in dim.get_geometry_block() if e.dxftype() == "MTEXT"]
        assert len(mtexts) == 1
        assert _reads_upright(mtexts[0].dxf.rotation), (heading, mtexts[0].dxf.rotation)


def test_no_station_label_under_the_section_cut(sample_analysis) -> None:
    """A-A is at station 6 (it cuts U1): the 0+006 label would be struck through."""
    texts = _texts(_read(to_dxf(sample_analysis)).modelspace())
    assert "0+006" not in texts
    assert {"0+004", "0+008"} <= set(texts)


def test_length_dimension_text_moves_off_the_section_cut(sample_analysis) -> None:
    """Without pipes the cut goes to mid-length, exactly where the length is written."""
    analysis = dataclasses.replace(sample_analysis, utilities=[])
    view = build_view(analysis)
    assert view.section.station == pytest.approx(10.0)
    doc = _read(to_dxf(analysis))
    (length_dim,) = [
        d for d in doc.modelspace().query("DIMENSION") if abs(d.get_measurement() - 20.0) < 1e-6
    ]
    (mtext,) = [e for e in length_dim.get_geometry_block() if e.dxftype() == "MTEXT"]
    station, offset = view.to_frame(np.array(mtext.dxf.insert)[:2] - view.offset[:2])
    th = float(np.clip(0.012 * 20.0, 0.05, 0.5))
    half_text = 0.5 * 0.68 * th * len("20.00 m")
    assert abs(float(station) - 10.0) >= half_text  # the cut line clears the text
    assert 0.0 < float(station) < 20.0  # still between the arrows
    assert float(offset) > 0.6  # still on the dimension line beside the trench


def test_width_text_outside_when_it_does_not_fit_between_arrows(sample_analysis) -> None:
    doc = _read(to_dxf(sample_analysis))
    view = build_view(sample_analysis)
    (width_dim,) = [
        d for d in doc.modelspace().query("DIMENSION") if abs(d.get_measurement() - 1.2) < 1e-6
    ]
    (mtext,) = [e for e in width_dim.get_geometry_block() if e.dxftype() == "MTEXT"]
    _, offset = view.to_frame(np.array(mtext.dxf.insert)[:2] - view.offset[:2])
    # Beyond the +v edge: the station labels are on the -v side.
    assert float(offset) > 0.6


@pytest.mark.parametrize("heading", [0.0, 110.0, 200.0, 290.0])
def test_width_text_outside_stays_on_the_free_side_for_any_heading(
    sample_analysis, heading: float
) -> None:
    analysis = _rotated(sample_analysis, heading)
    view = build_view(analysis)
    (width_dim,) = [
        d
        for d in _read(to_dxf(analysis)).modelspace().query("DIMENSION")
        if abs(d.get_measurement() - 1.2) < 1e-6
    ]
    (mtext,) = [e for e in width_dim.get_geometry_block() if e.dxftype() == "MTEXT"]
    _, offset = view.to_frame(np.array(mtext.dxf.insert)[:2] - view.offset[:2])
    assert float(offset) > 0.6, heading


def test_zero_slope_is_not_signed_in_the_title_block(sample_analysis) -> None:
    geometry = dataclasses.replace(sample_analysis.geometry, floor_slope_pct=-0.001)
    texts = " ".join(
        _texts(_read(to_dxf(dataclasses.replace(sample_analysis, geometry=geometry))).modelspace())
    )
    assert "floor slope 0.00 %" in texts


def _with_longitudinal_pipe(analysis: Analysis, offset: float) -> Analysis:
    pipe = Utility(
        id="U9",
        kind="pipe",
        axis_point=np.array([10.0, offset, -1.4]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.055,
        cover=1.29,
        station=10.0,
        crossing_angle_deg=0.0,
        visible_length=18.0,
        inliers=900,
        rmse=0.003,
        confidence=0.9,
    )
    return dataclasses.replace(analysis, utilities=[pipe])


@pytest.mark.parametrize(("offset", "inside"), [(0.1, True), (0.35, False), (-0.35, False)])
def test_pipe_label_goes_outside_when_it_does_not_fit_in_the_trench(
    sample_analysis, offset: float, inside: bool
) -> None:
    analysis = _with_longitudinal_pipe(sample_analysis, offset)
    view = build_view(analysis)
    doc = _read(to_dxf(analysis))
    (label,) = [e for e in doc.modelspace().query("TEXT") if e.dxf.text.startswith("U9 ")]
    _, o = view.to_frame(np.array(label.dxf.align_point)[:2] - view.offset[:2])
    if inside:
        assert abs(float(o)) < 0.6
    else:
        assert abs(float(o)) > 0.6
        assert np.sign(float(o)) == np.sign(offset)  # on the pipe's own side


def test_section_block_text_is_sized_to_the_section(sample_analysis) -> None:
    """A 20 m plan needs ~0.24 m text; a 3 m section block would drown in it."""
    doc = _read(to_dxf(sample_analysis))
    plan_heights = {round(t.dxf.height, 4) for t in doc.modelspace().query("TEXT")}
    block_heights = {round(t.dxf.height, 4) for t in doc.blocks.get(SECTION_BLOCK).query("TEXT")}
    view = build_view(sample_analysis)
    th_sec = section_text_height(view, 0.244)
    assert 0.1 < th_sec < 0.15
    assert max(block_heights) <= 1.3 * th_sec + 1e-3  # section title: 1.3x
    assert max(block_heights) < 0.55 * max(plan_heights)  # about half the plan's text
    # Never larger than the plan's own text height on a small drawing.
    assert section_text_height(view, 0.05) == 0.05


def test_zero_offset_is_not_signed(sample_analysis) -> None:
    texts = " ".join(_texts(_read(to_dxf(sample_analysis)).blocks.get(SECTION_BLOCK)))
    assert "offset 0.00 m" in texts
    assert "-0.00" not in texts
    assert "+0.00" not in texts


def _dimension_labels(layout) -> list[tuple[str, float]]:
    """(rendered label, measured length) of every dimension in ``layout``."""
    out = []
    for dim in layout.query("DIMENSION"):
        (mtext,) = dim.get_geometry_block().query("MTEXT")
        out.append((mtext.text, dim.get_measurement()))
    return out


def test_every_dimension_label_is_its_drawn_length(sample_analysis, demo: Analysis) -> None:
    """Regression: the section cover label was the analysis cover, measured elsewhere."""
    u1 = dataclasses.replace(sample_analysis.utilities[0], cover=1.10)  # another datum
    other = dataclasses.replace(sample_analysis, utilities=[u1, *sample_analysis.utilities[1:]])
    for analysis in (other, demo):
        doc = _read(to_dxf(analysis))
        dims = _dimension_labels(doc.modelspace()) + _dimension_labels(
            doc.blocks.get(SECTION_BLOCK)
        )
        assert len(dims) >= 5
        for label, length in dims:
            assert label == f"{length:.2f} m"
    texts = _texts(_read(to_dxf(other)).blocks.get(SECTION_BLOCK))
    assert any(t.startswith("U1 %%c300 mm cover 0.95 m") for t in texts)
    assert "Cover at A-A: ground on the axis to pipe crown" in texts


def test_title_block_defines_the_analysis_cover(sample_doc: Drawing) -> None:
    texts = _texts(sample_doc.modelspace())
    assert any(
        t.startswith("Cover = fitted ground above the pipe axis point minus pipe crown")
        for t in texts
    )
    assert not any("trench centre" in t for t in texts)


def test_end_station_is_labelled(sample_analysis) -> None:
    geometry = dataclasses.replace(sample_analysis.geometry, length=19.37)
    doc = _read(to_dxf(dataclasses.replace(sample_analysis, geometry=geometry)))
    labels = _texts(doc.modelspace().query('TEXT[layer=="TT_STATIONS"]'))
    assert "0+019.37" in labels


# ---------------------------------------------------------------------------
# Text is measured without font files: no warnings, same drawing on every host
# ---------------------------------------------------------------------------


def _drawn(dxf: str) -> tuple[str, str, object, object]:
    """What a DXF draws: its BLOCKS and ENTITIES sections and its header extents.

    (The CLASSES section lists the entity classes the ezdxf process has registered, and
    the GUIDs change with every run; neither is drawn.)
    """

    def section(name: str) -> str:
        start = dxf.index(f"  2\n{name}\n")
        return dxf[start : dxf.index("ENDSEC", start)]

    doc = _read(dxf)
    return section("BLOCKS"), section("ENTITIES"), doc.header["$EXTMIN"], doc.header["$EXTMAX"]


def test_drafting_looks_up_no_fonts(sample_analysis, monkeypatch) -> None:
    """ezdxf's bbox measures TEXT with the host's font files; to_dxf must not need them."""
    from ezdxf.fonts import fonts

    def no_fonts(*args: object, **kwargs: object) -> None:
        raise AssertionError("to_dxf looked up a font")

    monkeypatch.setattr(fonts, "make_font", no_fonts)
    doc = _read(to_dxf(sample_analysis, title="x"))
    assert doc.blocks.get(SECTION_BLOCK) is not None


def test_drawing_is_the_same_on_a_host_without_fonts(sample_analysis, tmp_path) -> None:
    """Regression: in the font-less python:3.12-slim image every DXF printed ~50 'no default
    font found' warnings and its layout (section block, extents) moved by ~2 m."""
    cache = tmp_path / "ezdxf"
    cache.mkdir()
    (cache / "font_manager_cache.json").write_text('{"version": 2, "font-faces": []}')
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from conftest import build_sample_analysis; from trenchtwin.export import to_dxf; "
        "sys.stdout.write(to_dxf(build_sample_analysis(), title='x'))"
    )
    import trenchtwin

    src = str(Path(trenchtwin.__file__).parents[1])  # the same trenchtwin as this process
    path = os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])
    run = subprocess.run(
        [sys.executable, "-c", code, str(Path(__file__).parent)],
        env={**os.environ, "XDG_CACHE_HOME": str(tmp_path), "PYTHONPATH": path},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert run.stderr == ""  # not one font warning
    assert _drawn(run.stdout) == _drawn(to_dxf(sample_analysis, title="x"))


def test_header_extents_cover_the_drawing(sample_doc: Drawing) -> None:
    """$EXTMIN/$EXTMAX enclose all geometry, and text estimated at one height per character."""
    from ezdxf import bbox, disassemble

    lo = np.asarray(sample_doc.header["$EXTMIN"])[:2]
    hi = np.asarray(sample_doc.header["$EXTMAX"])[:2]
    flat = list(disassemble.recursive_decompose(sample_doc.modelspace()))
    shapes = bbox.extents(e for e in flat if e.dxftype() not in ("TEXT", "MTEXT"))
    assert np.all(lo <= np.asarray(shapes.extmin)[:2] + 1e-6)
    assert np.all(hi >= np.asarray(shapes.extmax)[:2] - 1e-6)
    for e in flat:
        if e.dxftype() == "TEXT" and abs(e.dxf.rotation) < 1e-9 and e.dxf.halign == 0:
            x, y = e.dxf.insert.x, e.dxf.insert.y  # left aligned: the text runs to the right
            h, n = e.dxf.height, len(plain_text(e.dxf.text))
            assert lo[0] - 1e-6 <= x, e.dxf.text
            assert x + n * h <= hi[0] + 1e-6, e.dxf.text
            assert lo[1] - 1e-6 <= y - 0.3 * h, e.dxf.text
            assert y + h <= hi[1] + 1e-6, e.dxf.text


# ---------------------------------------------------------------------------
# Names from outside the drawing are written literally; long lists are wrapped
# ---------------------------------------------------------------------------


def test_title_and_messages_are_written_literally(sample_analysis) -> None:
    """'%%u' would switch on underlining in CAD and '^J' is a line feed in caret notation."""
    qa = [
        dataclasses.replace(sample_analysis.qa[2], message="slope 5%% over ^J limit"),
        *sample_analysis.qa[3:],
    ]
    doc = _read(to_dxf(dataclasses.replace(sample_analysis, qa=qa), title="Graben %%u A^B 50%"))
    shown = [plain_text(t) for t in _texts(doc.modelspace())]
    assert "TRENCHTWIN AS-BUILT - Graben %%u A^B 50%" in shown
    assert any(t.endswith("slope 5%% over ^J limit") for t in shown)
    _audit_clean(doc)


def test_long_utility_lists_are_wrapped_in_the_title_block(sample_analysis) -> None:
    pipes = [(-0.5 + 0.2 * i, 110, 0.0) for i in range(6)]
    doc = _read(to_dxf(with_pipes(sample_analysis, 1.6, pipes)))

    def rows(doc: Drawing) -> list[str]:
        """Title block rows of the utilities list (the section block is not in modelspace)."""
        return [
            t
            for t in _texts(doc.modelspace())
            if re.match(r"(Utilities: )?U\d+ %%c\d+ mm at ", t) or " more: see section" in t
        ]

    listed = rows(doc)
    assert len(listed) >= 2
    assert all(len(r) <= 110 for r in listed)
    assert set(re.findall(r"U\d+", " ".join(listed))) == {f"U{i}" for i in range(1, 7)}
    many = [(-0.5 + 1.0 * i / 59, 110, 0.0) for i in range(60)]
    listed = rows(_read(to_dxf(with_pipes(sample_analysis, 1.6, many))))
    assert len(listed) == 6
    n_listed = len(re.findall(r"U\d+ %%c", " ".join(listed)))
    (more,) = [int(m.group(1)) for r in listed if (m := re.fullmatch(r"\.\.\. (\d+) more: .*", r))]
    assert n_listed + more == 60


# ---------------------------------------------------------------------------
# Section block with many pipes: ids clear of each other, the pipes, walls and dimensions
# ---------------------------------------------------------------------------

_Box = tuple[float, float, float, float]


def _overlap(p: _Box, q: _Box) -> bool:
    return p[0] < q[2] and q[0] < p[2] and p[1] < q[3] and q[1] < p[3]


def _meets(seg: tuple[float, float, float, float], box: _Box) -> bool:
    t = np.linspace(0.0, 1.0, 401)
    x, y = seg[0] + t * (seg[2] - seg[0]), seg[1] + t * (seg[3] - seg[1])
    return bool(np.any((x > box[0]) & (x < box[2]) & (y > box[1]) & (y < box[3])))


@pytest.mark.parametrize("case", sorted(CROWDED))
def test_section_block_labels_stay_clear_with_many_pipes(sample_analysis, case: str) -> None:
    """Text measured at one cap height per character (any CAD font is narrower)."""
    width, pipes = CROWDED[case]
    blk = _read(to_dxf(with_pipes(sample_analysis, width, pipes))).blocks.get(SECTION_BLOCK)
    ids = {f"U{i + 1}" for i in range(len(pipes))}
    labels = [e for e in blk.query("TEXT") if e.dxf.text in ids]
    assert sorted(e.dxf.text for e in labels) == sorted(ids)

    def text_box(e) -> _Box:  # left aligned on the baseline
        x, y, h = e.dxf.insert.x, e.dxf.insert.y, e.dxf.height
        return x, y - 0.3 * h, x + h * len(e.dxf.text), y + h

    boxes = [text_box(e) for e in labels]
    circles = [(c.dxf.center.x, c.dxf.center.y, c.dxf.radius) for c in blk.query("CIRCLE")]
    assert len(circles) == len(pipes)
    (profile,) = blk.query('LWPOLYLINE[layer=="TT_SECTION"]')
    xy = [(float(x), float(y)) for x, y in profile.get_points("xy")]
    segments = [(*a, *b) for a, b in itertools.pairwise(xy)]
    wall_l, wall_r = xy[1][0], xy[4][0]
    dim_texts: list[_Box] = []
    dim_lines: list[tuple[float, float, float, float]] = []
    for dim in blk.query("DIMENSION"):
        for v in dim.virtual_entities():
            if v.dxftype() == "MTEXT":
                h, n = v.dxf.char_height, len(v.plain_text())
                along, across = 0.5 * n * h, 0.65 * h
                x, y = v.dxf.insert.x, v.dxf.insert.y
                vertical = abs(abs(v.get_rotation()) - 90.0) < 1.0
                dx, dy = (across, along) if vertical else (along, across)
                dim_texts.append((x - dx, y - dy, x + dx, y + dy))
            elif v.dxftype() == "LINE":
                dim_lines.append((v.dxf.start.x, v.dxf.start.y, v.dxf.end.x, v.dxf.end.y))
    for i, box in enumerate(dim_texts):  # cover values clear of the pipes and of each other
        assert not any(np.hypot(min(max(cx, box[0]), box[2]) - cx,
                                min(max(cy, box[1]), box[3]) - cy) < r
                       for cx, cy, r in circles), (case, box)  # fmt: skip
        assert not any(_overlap(box, other) for other in dim_texts[i + 1 :]), (case, box)

    for e, box in zip(labels, boxes, strict=True):
        where = f"{case}: {e.dxf.text} at {tuple(round(v, 3) for v in box)}"
        # Within the walls (inside the trench, or below its floor when the pipes leave no
        # room), never across the profile.
        assert wall_l <= box[0], where
        assert box[2] <= wall_r, where
        assert box[3] <= 0.0, where
        assert not any(_overlap(box, b) for b in boxes if b is not box), where
        for cx, cy, r in circles:
            nx, ny = min(max(cx, box[0]), box[2]), min(max(cy, box[1]), box[3])
            assert np.hypot(nx - cx, ny - cy) >= r, where
        assert not any(_overlap(box, t) for t in dim_texts), where
        assert not any(_meets(seg, box) for seg in segments + dim_lines), where


def test_values_that_are_not_finite_are_drawn_as_a_dash(sample_analysis) -> None:
    """A degenerate measurement is an em dash in the title block and the section block,
    never ``nan`` or ``inf`` (what the drawing tells a site engineer must be readable)."""
    nan = float("nan")
    geometry = dataclasses.replace(
        sample_analysis.geometry,
        depth_mean=nan,
        depth_max=nan,
        volume=nan,
        floor_slope_pct=nan,
    )
    utilities = [dataclasses.replace(u, cover=float("inf")) for u in sample_analysis.utilities]
    analysis = dataclasses.replace(sample_analysis, geometry=geometry, utilities=utilities)
    doc = _read(to_dxf(analysis))
    _audit_clean(doc)
    texts = _texts(doc.modelspace()) + _texts(doc.blocks.get(SECTION_BLOCK))
    joined = " | ".join(texts)
    assert not re.search(r"\b(nan|inf)\b", joined, re.IGNORECASE), joined
    assert "excavated volume —" in joined
    assert "floor slope — %" in joined
    assert "cover —" in joined


# ---------------------------------------------------------------------------
# Plan pipe labels: clear of each other, the pipes and everything else in the plan
# ---------------------------------------------------------------------------


def _quad(at, rotation_deg: float, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Corners (counter-clockwise) of the box x0..x1, y0..y1 of a text at ``at``, rotated."""
    c, s = np.cos(np.radians(rotation_deg)), np.sin(np.radians(rotation_deg))
    local = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    return np.c_[
        at[0] + c * local[:, 0] - s * local[:, 1], at[1] + s * local[:, 0] + c * local[:, 1]
    ]


def _text_quad(e) -> np.ndarray:
    """A TEXT measured at one cap height per character (any CAD font is narrower), from 0.3
    cap heights below the baseline to the cap height."""
    h = e.dxf.height
    w = h * len(plain_text(e.dxf.text))
    halign, valign = e.dxf.get("halign", 0), e.dxf.get("valign", 0)
    at = e.dxf.align_point if (halign or valign) else e.dxf.insert
    x0 = {1: -w / 2, 2: -w, 4: -w / 2}.get(halign, 0.0)
    base = {1: 0.3 * h, 2: -0.5 * h, 3: -h}.get(2 if halign == 4 else valign, 0.0)
    return _quad(at, e.dxf.rotation, x0, base - 0.3 * h, x0 + w, base + h)


def _mtext_quad(v) -> np.ndarray:
    """A dimension value (MTEXT, centred), generously."""
    h, n = v.dxf.char_height, len(v.plain_text())
    return _quad(v.dxf.insert, v.get_rotation(), -n * h / 2, -0.65 * h, n * h / 2, 0.65 * h)


def _quads_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test for two convex quadrilaterals (touching is not overlapping)."""
    for poly in (a, b):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() <= pb.min() + 1e-9 or pb.max() <= pa.min() + 1e-9:
                return False
    return True


def _inside(quad: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Which ``pts`` lie strictly inside the counter-clockwise ``quad``."""
    inside = np.ones(len(pts), bool)
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        inside &= (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0]) > 0
    return inside


def _shrunk(quad: np.ndarray, by: float) -> np.ndarray:
    centre = quad.mean(axis=0)
    return centre + (quad - centre) * (1.0 - by)


def _along(a, b, n: int = 801) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    return np.asarray(a)[None, :2] + t * (np.asarray(b)[None, :2] - np.asarray(a)[None, :2])


def _distance_to_quad(quad: np.ndarray, pts: np.ndarray) -> float:
    """Smallest distance from ``pts`` to the filled ``quad`` (0 when one is inside)."""
    if _inside(quad, pts).any():
        return 0.0
    best = np.inf
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        t = np.clip(((pts - a) @ d) / (d @ d), 0.0, 1.0)[:, None]
        best = min(best, float(np.hypot(*(a + t * d - pts).T).min()))
    return best


def _pipe_label_layouts() -> dict[str, tuple[float, list[tuple[float, float, float]]]]:
    cases = dict(CROWDED)
    # Long narrow trenches with two pipes whose labels do not fit inside (verifier repro).
    cases["two_in_1.2m"] = (1.2, [(-0.28, 110, 0), (0.25, 160, 0)])
    cases["two_in_0.8m"] = (0.8, [(-0.18, 110, 0), (0.2, 160, 0)])
    cases["three_close"] = (1.0, [(-0.25, 160, 0), (0.0, 110, 0), (0.25, 160, 0)])
    return cases


def _check_plan_labels(analysis: Analysis, where: str) -> None:
    """Every pipe has one plan label; no label overlaps any other text (labels, stations,
    section letters, dimension values, title block), any line of the plan, a leader or a
    pipe, or sits in the row of station labels; every leader runs from a pipe outline to
    the edge of a label."""
    doc = _read(to_dxf(analysis))
    _audit_clean(doc)
    msp = doc.modelspace()
    view = build_view(analysis)
    labels = list(msp.query('TEXT[layer=="TT_TEXT"]'))
    assert sorted(e.dxf.text.split(" ")[0] for e in labels) == sorted(p.id for p in view.pipes)
    others = [_text_quad(e) for e in msp.query("TEXT") if e not in labels]
    for dim in msp.query("DIMENSION"):
        others += [_mtext_quad(v) for v in dim.virtual_entities() if v.dxftype() == "MTEXT"]
    leaders = [(e.dxf.start, e.dxf.end) for e in msp.query('LINE[layer=="TT_TEXT"]')]
    lines = [
        (e.dxf.start, e.dxf.end)
        for e in msp.query("LINE")
        if e.dxf.layer not in ("TT_TEXT", "TT_3D_PIPES")
    ]
    for poly in msp.query("LWPOLYLINE"):
        pts = [(x, y, 0.0) for x, y in poly.get_points("xy")]
        lines += list(itertools.pairwise([*pts, pts[0]] if poly.closed else pts))
    for dim in msp.query("DIMENSION"):
        lines += [(v.dxf.start, v.dxf.end) for v in dim.virtual_entities() if v.dxftype() == "LINE"]
    quads = [_text_quad(e) for e in labels]

    def offsets(q: np.ndarray) -> tuple[float, float]:  # across the trench, in the frame
        _, o = view.to_frame(q - view.offset[:2])
        return float(o.min()), float(o.max())

    rows = [offsets(_text_quad(e)) for e in msp.query('TEXT[layer=="TT_STATIONS"]')]
    row = (min(r[0] for r in rows), max(r[1] for r in rows))
    for e, q in zip(labels, quads, strict=True):
        tag = f"{where}: {e.dxf.text}"
        lo, hi = offsets(q)
        assert hi <= row[0] or lo >= row[1], f"{tag} is in the row of stations"
        assert not any(_quads_overlap(q, o) for o in others), tag
        assert not any(_quads_overlap(q, o) for o in quads if o is not q), tag
        inner = _shrunk(q, 0.02)  # a leader ends on the label's edge
        for a, b in lines + leaders:
            assert not _inside(inner, _along(a, b)).any(), (tag, a, b)
        for p in view.pipes:
            axis = _along(view.world_xy(p.s0, p.o0), view.world_xy(p.s1, p.o1))
            assert _distance_to_quad(q, axis) >= p.radius, (tag, p.id)
    for a, b in leaders:
        gaps = []
        for p in view.pipes:
            axis = _along(view.world_xy(p.s0, p.o0), view.world_xy(p.s1, p.o1), 4001)
            gaps.append(abs(float(np.hypot(*(axis - np.asarray(a)[:2]).T).min()) - p.radius))
        assert min(gaps) < 0.01, (where, gaps)
        assert min(_distance_to_quad(q, np.asarray(b)[None, :2]) for q in quads) < 1e-6, where


@pytest.mark.parametrize("case", sorted(_pipe_label_layouts()))
@pytest.mark.parametrize("heading", [0.0, 123.0, 250.0])
def test_plan_pipe_labels_stay_clear(sample_analysis, case: str, heading: float) -> None:
    width, pipes = _pipe_label_layouts()[case]
    analysis = _rotated(with_pipes(sample_analysis, width, pipes), heading)
    _check_plan_labels(analysis, f"{case} @ {heading}")


def test_plan_labels_of_close_crossing_pipes_stay_clear(sample_analysis) -> None:
    """Transverse pipes 0.4 m apart, one oblique and one along the trench."""
    template = sample_analysis.utilities[0]
    crossing = [
        dataclasses.replace(
            template, id=f"X{i}", axis_point=np.array([s, 0.0, -1.1]), station=s, radius=r
        )
        for i, (s, r) in enumerate([(6.0, 0.08), (6.4, 0.055), (6.8, 0.1), (7.3, 0.08)])
    ]
    along = dataclasses.replace(
        template,
        id="L1",
        axis_point=np.array([10.0, 0.3, -1.4]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.08,
        crossing_angle_deg=0.0,
        station=10.0,
        visible_length=18.0,
    )
    oblique = dataclasses.replace(
        template,
        id="O1",
        axis_point=np.array([12.0, 0.0, -1.2]),
        direction=np.array([np.cos(np.radians(60)), np.sin(np.radians(60)), 0.0]),
        radius=0.08,
        crossing_angle_deg=60.0,
        station=12.0,
    )
    analysis = dataclasses.replace(sample_analysis, utilities=[*crossing, along, oblique])
    for heading in (0.0, 200.0):
        _check_plan_labels(_rotated(analysis, heading), f"crossing @ {heading}")


def test_title_block_states_the_control_point_fit(sample_analysis) -> None:
    from trenchtwin.georef import ControlPoints, Georeference, attach_georef, fit_control_points

    site = Georeference(rotation_deg=40.0, translation=(456_912.4, 5_428_377.85, 114.6))
    local = np.array([[1.0, -1.0, 0.0], [19.0, -1.0, 0.1], [19.0, 1.0, -0.1], [1.0, 1.0, 0.0]])
    world = site.apply(local) + np.random.default_rng(1).normal(0.0, 0.004, (4, 3))
    fit = fit_control_points(ControlPoints.from_arrays(local, world), crs="EPSG:25832")
    texts = _texts(_read(to_dxf(attach_georef(sample_analysis, fit))).modelspace())
    (line,) = [t for t in texts if t.startswith("Georeferenced from")]
    assert line.startswith("Georeferenced from 4 of 4 control points, RMS ")
    assert f"{1000 * fit.rms_horizontal_m:.1f} mm horizontal" in line
    assert f"{1000 * fit.rms_vertical_m:.1f} mm vertical" in line
    assert not [
        t for t in _texts(_read(to_dxf(sample_analysis)).modelspace()) if "control points" in t
    ]
