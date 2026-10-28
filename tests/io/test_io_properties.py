"""Property-based round trips: any cloud written as PLY or XYZ reads back unchanged."""

from __future__ import annotations

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from trenchtwin.io import read_cloud, read_labels, write_cloud
from trenchtwin.model import PointCloud, UInt8Array

#: Worst XYZ error: half of the 0.1 mm print resolution plus double rounding at 10^7 m.
XYZ_TOLERANCE = 5e-5 + 4e-9

ORIGINS = [
    np.zeros(3),
    np.array([440000.0, 4474000.0, 650.0]),  # UTM (ETRS89 / UTM 30N)
    np.array([-73000.0, 9_990_000.0, -400.0]),  # far south and below sea level
]
finite = {"allow_nan": False, "allow_infinity": False}


@st.composite
def clouds(draw: st.DrawFn) -> tuple[PointCloud, UInt8Array | None]:
    n = draw(st.integers(1, 40))
    origin = draw(st.sampled_from(ORIGINS))
    local = draw(arrays(np.float64, (n, 3), elements=st.floats(-1000, 1000, **finite)))
    intensity = draw(st.none() | arrays(np.float32, n, elements=st.floats(width=32, **finite)))
    rgb = draw(st.none() | arrays(np.uint8, (n, 3)))
    labels = draw(st.none() | arrays(np.uint8, n))
    crs = draw(st.sampled_from([None, "EPSG:25830", "EPSG:4326", "EPSG:25830+5782"]))
    cloud = PointCloud.from_world(origin + local, crs=crs, intensity=intensity, rgb=rgb)
    return cloud, labels


def check_attributes(back: PointCloud, cloud: PointCloud) -> None:
    assert back.crs == cloud.crs
    if cloud.intensity is None:
        assert back.intensity is None
    else:  # bit-exact float32, including signed zeros and subnormals
        np.testing.assert_array_equal(
            back.intensity.view(np.uint32), cloud.intensity.view(np.uint32)
        )
    if cloud.rgb is None:
        assert back.rgb is None
    else:
        np.testing.assert_array_equal(back.rgb, cloud.rgb)


ROUND_TRIP = settings(
    max_examples=75, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


@ROUND_TRIP
@given(sample=clouds())
def test_ply_round_trip_is_exact(tmp_path, sample) -> None:
    cloud, labels = sample
    write_cloud(cloud, tmp_path / "cloud.ply", labels=labels)
    back = read_cloud(tmp_path / "cloud.ply")
    np.testing.assert_array_equal(back.world, cloud.world)
    check_attributes(back, cloud)
    stored = read_labels(tmp_path / "cloud.ply")
    assert (stored is None) == (labels is None)
    if labels is not None:
        np.testing.assert_array_equal(stored, labels)


@ROUND_TRIP
@given(sample=clouds())
def test_xyz_round_trip_within_print_resolution(tmp_path, sample) -> None:
    cloud, labels = sample
    write_cloud(cloud, tmp_path / "cloud.xyz", labels=labels)
    back = read_cloud(tmp_path / "cloud.xyz")
    np.testing.assert_allclose(back.world, cloud.world, rtol=0, atol=XYZ_TOLERANCE)
    check_attributes(back, cloud)
    stored = read_labels(tmp_path / "cloud.xyz")
    assert (stored is None) == (labels is None)
    if labels is not None:
        np.testing.assert_array_equal(stored, labels)
