"""Learned utility segmentation: voxels, hierarchy, network plumbing and the pipeline hook."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trenchtwin.config import AnalysisConfig  # noqa: E402
from trenchtwin.core import _segnet as sn  # noqa: E402
from trenchtwin.core import analyze  # noqa: E402
from trenchtwin.export import analysis_from_dict, analysis_to_dict  # noqa: E402
from trenchtwin.model import Label  # noqa: E402
from trenchtwin.synthetic import (  # noqa: E402
    LABEL_FLOOR,
    LABEL_PIPE_BASE,
    generate_trench,
    generate_trench_labeled,
)


def _weights(tmp_path: Path, utility_bias: float) -> str:
    """A random network whose head is biased towards (or away from) the utility classes."""
    torch.manual_seed(0)
    net = sn.SegNet()
    with torch.no_grad():
        bias = net.head[-1].bias
        bias.zero_()
        bias[list(sn.UTILITY_CLASSES)] = utility_bias
    path = tmp_path / f"seg{utility_bias:+.0f}.pt"
    torch.save(net.state_dict(), path)
    return str(path)


def test_voxelize_averages_each_two_centimetre_cell() -> None:
    xyz = np.array([[0.001, 0.001, 0.001], [0.019, 0.001, 0.001], [0.031, 0.0, 0.0]])
    rgb = np.array([[10, 20, 30], [30, 40, 50], [200, 200, 200]], dtype=np.uint8)
    pos, col, inverse = sn.voxelize(xyz, rgb)
    assert len(pos) == 2
    assert inverse[0] == inverse[1] != inverse[2]
    np.testing.assert_allclose(pos[inverse[0]], [0.01, 0.001, 0.001], atol=1e-6)
    np.testing.assert_array_equal(col[inverse[0]], [20, 30, 40])


def test_hierarchy_has_fixed_stage_sizes_and_valid_indices() -> None:
    rng = np.random.default_rng(1)
    n = 4096
    # a flat patch and a thin line give very different cell counts at every grid
    for p in (
        rng.uniform(0, 2, (n, 3)) * [1, 1, 0.01],
        rng.uniform(0, 1, (n, 3)) * [3, 0.01, 0.01],
    ):
        h = sn.hierarchy(p.astype(np.float32), np.random.default_rng(0))
        sizes = [len(x) for x in h["pos"]]
        assert sizes == [n // 4**s for s in range(5)]
        for s, size in enumerate(sizes):
            assert h["local"][s].shape == (size, min(sn.NEIGHBOURS, size))
            assert h["local"][s].max() < size
            if s:
                assert h["down"][s - 1].max() < sizes[s - 1]
            if s < 4:
                assert h["up"][s].max() < sizes[s + 1]
                np.testing.assert_allclose(h["upw"][s].sum(axis=1), 1.0, rtol=1e-5)


def test_voxel_probability_is_deterministic_and_covers_every_voxel(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    n = sn.TILE + 5000  # two overlapping tiles
    xyz = (rng.uniform(0, 1, (n, 3)) * [6, 3, 1]).astype(np.float32)
    rgb = rng.integers(0, 255, (n, 3)).astype(np.uint8)
    net = sn.load(_weights(tmp_path, 0.0))
    first = sn.voxel_utility_probability(net, xyz, rgb)
    second = sn.voxel_utility_probability(net, xyz, rgb)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (n,)
    assert np.all((first > 0) & (first < 1))


def test_pipeline_takes_utility_labels_from_the_network_not_the_geometry(tmp_path: Path) -> None:
    cloud = generate_trench(length=4.0, density=600.0, seed=3)[0]  # one DN110 pipe
    assert cloud.rgb is not None
    base = analyze(cloud, AnalysisConfig())
    assert base.utilities
    assert np.any(base.labels == Label.UTILITY)
    config = replace(AnalysisConfig(), segmentation_weights=_weights(tmp_path, 20.0))
    everything = analyze(cloud, config)
    assert np.all(everything.labels == Label.UTILITY)
    nothing = analyze(cloud, replace(config, segmentation_weights=_weights(tmp_path, -20.0)))
    assert not np.any(nothing.labels == Label.UTILITY)
    kept = base.labels != Label.UTILITY
    np.testing.assert_array_equal(nothing.labels[kept], base.labels[kept])
    # the pipe's points get the trench surface labels they would have without the pipe
    assert set(np.unique(nothing.labels[~kept])) <= {Label.FLOOR, Label.WALL, Label.UNCLASSIFIED}
    for result in (everything, nothing):
        for key in ("frame", "geometry", "utilities", "qa"):
            assert analysis_to_dict(result)[key] == analysis_to_dict(base)[key]


def test_pipeline_drops_a_found_pipe_whose_surface_the_network_does_not_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud, lab = generate_trench_labeled(length=4.0, density=600.0, seed=3)[:2]  # one DN110 pipe
    assert analyze(cloud, AnalysisConfig()).utilities
    config = replace(AnalysisConfig(), segmentation_weights=_weights(tmp_path, 0.0))
    for marked, kept in ((lab >= LABEL_PIPE_BASE, True), (lab == LABEL_FLOOR, False)):
        prob = marked.astype(np.float32)
        monkeypatch.setattr(sn, "utility_probability", lambda *a, p=prob, **k: p)
        assert bool(analyze(cloud, config).utilities) == kept


def test_pipeline_reports_sure_utility_points_no_pipe_explains_as_a_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud, lab = generate_trench_labeled(length=4.0, density=600.0, seed=3)[:2]  # one DN110 pipe
    pipe = analyze(cloud, AnalysisConfig()).utilities[0]
    along = pipe.direction / np.linalg.norm(pipe.direction)
    across = np.array([-along[1], along[0], 0.0]) / np.linalg.norm(along[:2])
    size = np.array([0.22, 0.11, 0.1])  # shorter than a pipe run (0.25 m)
    floor_z = pipe.axis_point[2] - pipe.radius
    centre = pipe.axis_point + 0.3 * across
    centre[2] = floor_z + size[2] / 2
    # a box resting on the floor beside the pipe: its top and four sides, every 1 cm
    g = [np.arange(-s / 2, s / 2 + 1e-9, 0.01) for s in size]
    faces = [[(a, c, size[2] / 2) for a in g[0] for c in g[1]]]
    faces += [[(a, sc * size[1] / 2, z) for a in g[0] for z in g[2]] for sc in (-1, 1)]
    faces += [[(sa * size[0] / 2, c, z) for c in g[1] for z in g[2]] for sa in (-1, 1)]
    box = centre + np.vstack(faces) @ np.array([along, across, [0.0, 0.0, 1.0]])
    assert cloud.rgb is not None
    rgb = np.vstack([cloud.rgb, np.full((len(box), 3), 90, dtype=np.uint8)])
    scan = replace(cloud, xyz=np.vstack([cloud.xyz, box]), rgb=rgb)
    prob = np.r_[(lab >= LABEL_PIPE_BASE).astype(np.float32), np.ones(len(box), np.float32)]
    monkeypatch.setattr(sn, "utility_probability", lambda *a, **k: prob)
    config = replace(AnalysisConfig(), segmentation_weights=_weights(tmp_path, 0.0))
    result = analyze(scan, config)
    assert len(result.utilities) >= 1
    parts = result.utility_parts
    assert [q.id for q in parts] == [f"P{i}" for i in range(1, len(parts) + 1)]
    assert [q.station for q in parts] == sorted(q.station for q in parts)
    # the box, and possibly pipe points past the fitted run's end (utility no cylinder explains)
    near = [q for q in parts if np.linalg.norm(q.center - centre) < 0.05]
    assert len(near) == 1
    part = near[0]
    np.testing.assert_allclose(part.center, centre, atol=0.03)
    assert abs(part.direction @ along) > 0.99
    # the box spans the 2 cm voxels, so it is up to one voxel larger than the part
    assert np.all(part.size >= size - 0.005)
    assert np.all(part.size <= size + 0.025)
    assert abs(part.cover - (pipe.cover + 2 * pipe.radius - size[2])) < 0.05
    assert part.points == len(box)
    assert abs(part.station - pipe.station) < 0.03  # beside the pipe's mid point
    again = analysis_from_dict(analysis_to_dict(result)).utility_parts
    assert [q.id for q in again] == [q.id for q in parts]
    for q, r in zip(again, parts, strict=True):
        np.testing.assert_allclose(q.center, r.center)
        np.testing.assert_allclose(q.direction, r.direction)
        np.testing.assert_allclose(q.size, r.size)
        assert (q.cover, q.station, q.points) == (r.cover, r.station, r.points)


def test_pipeline_warns_and_skips_the_network_without_colour(tmp_path: Path) -> None:
    cloud = replace(generate_trench(length=4.0, density=600.0, pipes=[], seed=3)[0], rgb=None)
    config = replace(AnalysisConfig(), segmentation_weights=_weights(tmp_path, 20.0))
    result = analyze(cloud, config)
    np.testing.assert_array_equal(result.labels, analyze(cloud, AnalysisConfig()).labels)
    assert any("no RGB" in w for w in result.warnings)
