import numpy as np
import pytest

from trenchtwin.config import AnalysisConfig
from trenchtwin.model import Plane, PointCloud, Status, TrenchFrame


def test_from_world_offsets_georeferenced():
    world = np.array([[440010.5, 4470020.25, 101.0], [440011.0, 4470021.0, 99.5]])
    pc = PointCloud.from_world(world, crs="EPSG:25830")
    np.testing.assert_array_equal(pc.offset, [440010.0, 4470020.0, 0.0])
    np.testing.assert_allclose(pc.world, world)


def test_from_world_local_has_no_offset():
    pc = PointCloud.from_world(np.array([[1.0, 2.0, 3.0]]))
    np.testing.assert_array_equal(pc.offset, 0.0)


def test_pointcloud_validation():
    with pytest.raises(ValueError, match="shape"):
        PointCloud(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="NaN"):
        PointCloud(np.array([[np.nan, 0, 0]]))
    with pytest.raises(ValueError, match="rgb"):
        PointCloud(np.zeros((2, 3)), rgb=np.zeros((3, 3)))


def test_subset_keeps_attributes():
    pc = PointCloud(np.arange(12.0).reshape(4, 3), intensity=np.arange(4), crs="EPSG:4326")
    sub = pc.subset(np.array([True, False, True, False]))
    assert len(sub) == 2
    assert sub.crs == "EPSG:4326"
    np.testing.assert_array_equal(sub.intensity, [0, 2])


def test_plane_normalises_and_points_up():
    p = Plane(np.array([0.0, 0.0, -2.0]), 4.0)
    np.testing.assert_allclose(p.normal, [0, 0, 1])
    assert p.d == pytest.approx(-2.0)
    assert float(p.z_at(5.0, 5.0)) == pytest.approx(2.0)
    np.testing.assert_allclose(p.signed_distance(np.array([[0, 0, 3.0]])), [1.0])


def test_frame_roundtrip():
    f = TrenchFrame.from_axis(np.array([10.0, 5.0, 0.0]), np.array([1.0, 1.0]))
    pts = np.random.default_rng(0).normal(size=(50, 3))
    np.testing.assert_allclose(f.from_frame(f.to_frame(pts)), pts, atol=1e-12)
    np.testing.assert_allclose(np.cross(f.u, f.v), f.w, atol=1e-12)


def test_frame_transform_equals_the_basis_product():
    """The column-wise transform is the matrix product with the basis (to rounding), for
    point arrays and single points."""
    f = TrenchFrame.from_axis(np.array([4.0e5, 5.6e6, 120.0]), np.array([-0.3, 0.9]))
    pts = np.random.default_rng(1).normal(size=(2000, 3)) * 50.0 + f.origin
    np.testing.assert_allclose(f.to_frame(pts), (pts - f.origin) @ f.basis.T, atol=1e-9)
    suv = f.to_frame(pts)
    np.testing.assert_allclose(f.from_frame(suv), suv @ f.basis + f.origin, atol=1e-9)
    np.testing.assert_allclose(f.to_frame(pts[0]), f.to_frame(pts[:1])[0], atol=1e-12)


def test_analysis_status(sample_analysis):
    assert sample_analysis.status is Status.WARN
    assert sample_analysis.passed


def test_config_from_dict():
    cfg = AnalysisConfig.from_dict({"voxel_size": 0.05, "qa": {"min_depth": 1.0}})
    assert cfg.voxel_size == 0.05
    assert cfg.qa.min_depth == 1.0
    with pytest.raises(ValueError, match="unknown"):
        AnalysisConfig.from_dict({"nope": 1})
    with pytest.raises(ValueError, match="unknown QA"):
        AnalysisConfig.from_dict({"qa": {"nope": 1}})
    assert AnalysisConfig.from_dict(AnalysisConfig().to_dict()) == AnalysisConfig()
