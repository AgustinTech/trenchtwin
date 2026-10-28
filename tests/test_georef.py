import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trenchtwin.georef import Georeference, estimate_georeference
from trenchtwin.model import PointCloud

FRANKFURT = (477_000.0, 5_552_000.0, 100.0)


def _control_points(geo: Georeference, n: int = 4, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    local = np.random.default_rng(seed).uniform(-15, 15, size=(n, 3))
    return local, geo.apply(local)


@given(
    rotation=st.floats(-179.9, 179.9),
    scale=st.floats(0.9, 1.1),
    n=st.integers(2, 8),
)
@settings(max_examples=60, deadline=None)
def test_recovers_exact_transform(rotation: float, scale: float, n: int) -> None:
    truth = Georeference(rotation_deg=rotation, translation=FRANKFURT, scale=scale)
    local, world = _control_points(truth, n)
    fit = estimate_georeference(local, world, estimate_scale=True, crs="EPSG:25832")
    assert fit.rotation_deg == pytest.approx(rotation, abs=1e-6)
    assert fit.scale == pytest.approx(scale, rel=1e-9)
    np.testing.assert_allclose(fit.translation, FRANKFURT, atol=1e-6)
    assert fit.rmse_m == pytest.approx(0.0, abs=1e-6)
    assert fit.crs == "EPSG:25832"


def test_noisy_control_points_have_small_residual() -> None:
    truth = Georeference(rotation_deg=17.0, translation=FRANKFURT)
    local, world = _control_points(truth, 6)
    world = world + np.random.default_rng(1).normal(0, 0.01, world.shape)
    fit = estimate_georeference(local, world)
    assert fit.scale == 1.0
    assert fit.rotation_deg == pytest.approx(17.0, abs=0.1)
    assert 0.0 < fit.rmse_m < 0.03


def test_apply_inverse_roundtrip_keeps_mm_precision() -> None:
    geo = Georeference(rotation_deg=-63.2, translation=FRANKFURT, scale=1.0003)
    pts = np.random.default_rng(2).uniform(-50, 50, size=(1000, 3))
    np.testing.assert_allclose(geo.inverse(geo.apply(pts)), pts, atol=1e-9)


def test_apply_to_cloud_moves_into_crs_with_offset() -> None:
    geo = Georeference(rotation_deg=90.0, translation=FRANKFURT, crs="EPSG:25832")
    cloud = PointCloud(
        np.array([[1.0, 0.0, -1.5], [0.0, 2.0, 0.0]]),
        intensity=np.array([0.2, 0.8]),
        rgb=np.array([[255, 0, 0], [0, 255, 0]]),
    )
    out = geo.apply_to_cloud(cloud)
    np.testing.assert_allclose(
        out.world, [[477000.0, 5552001.0, 98.5], [476998.0, 5552000.0, 100.0]]
    )
    assert out.crs == "EPSG:25832"
    assert out.offset[0] > 0  # georeferenced clouds get a precision offset
    np.testing.assert_array_equal(out.rgb, cloud.rgb)
    np.testing.assert_allclose(out.intensity, cloud.intensity)


def test_apply_to_cloud_keeps_existing_crs_when_unset() -> None:
    cloud = PointCloud(np.zeros((1, 3)), crs="EPSG:4978")
    assert Georeference().apply_to_cloud(cloud).crs == "EPSG:4978"


@pytest.mark.parametrize(
    ("local", "world", "match"),
    [
        (np.zeros((1, 3)), np.zeros((1, 3)), "at least two"),
        (np.zeros((3, 2)), np.zeros((3, 2)), "shape"),
        (np.zeros((3, 3)), np.zeros((2, 3)), "shape"),
        (np.ones((3, 3)), np.ones((3, 3)), "coincide"),
        (np.array([[0, 0, 0], [1, np.nan, 0]]), np.zeros((2, 3)), "NaN"),
    ],
)
def test_invalid_control_points(local: np.ndarray, world: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        estimate_georeference(local, world)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scale": 0.0}, "scale"),
        ({"scale": float("nan")}, "scale"),
        ({"rotation_deg": float("inf")}, "rotation"),
        ({"translation": (0, 0)}, "translation"),
    ],
)
def test_invalid_parameters(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Georeference(**kwargs)
