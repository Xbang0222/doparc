"""geo：经纬度 <-> 本地平面坐标、大圆距离、网格吸附。"""

import numpy as np
import pytest

from dopgeo.geo import EARTH_R, from_local, haversine_m, snap_to_grid, to_local

LAT0, LON0 = 40.80, -73.40


def test_to_local_roundtrip_arrays():
    rng = np.random.default_rng(0)
    lat = LAT0 + rng.uniform(-0.3, 0.3, 500)
    lon = LON0 + rng.uniform(-0.4, 0.4, 500)
    x, y = to_local(lat, lon, LAT0, LON0)
    la, lo = from_local(x, y, LAT0, LON0)
    np.testing.assert_allclose(la, lat, atol=1e-10)
    np.testing.assert_allclose(lo, lon, atol=1e-10)


def test_from_local_roundtrip():
    x = np.array([-25_000.0, 0.0, 1234.5, 30_000.0])
    y = np.array([10_000.0, 0.0, -987.6, -30_000.0])
    la, lo = from_local(x, y, LAT0, LON0)
    x2, y2 = to_local(la, lo, LAT0, LON0)
    np.testing.assert_allclose(x2, x, atol=1e-6)
    np.testing.assert_allclose(y2, y, atol=1e-6)


def test_origin_and_axes_orientation():
    """原点映射到 (0, 0)；x 向东、y 向北。"""
    x, y = to_local(LAT0, LON0, LAT0, LON0)
    assert float(x) == 0.0 and float(y) == 0.0
    x, y = to_local(LAT0, LON0 + 0.01, LAT0, LON0)  # 往东一点
    assert float(x) > 0 and abs(float(y)) < 1e-9
    x, y = to_local(LAT0 + 0.01, LON0, LAT0, LON0)  # 往北一点
    assert float(y) > 0 and abs(float(x)) < 1e-9


def test_one_degree_latitude_is_about_111_km():
    _, y = to_local(LAT0 + 1.0, LON0, LAT0, LON0)
    assert float(y) == pytest.approx(np.pi / 180 * EARTH_R)
    assert 111_000 < float(y) < 111_400


@pytest.mark.parametrize("dist_km", [0.5, 5.0, 15.0, 30.0])
@pytest.mark.parametrize("bearing_deg", [0.0, 37.0, 90.0, 200.0, 315.0])
def test_local_distance_matches_haversine(dist_km, bearing_deg):
    """30 公里以内，平面近似的距离误差 < 0.1%（geo.py 文档里的承诺）。

    注：误差随距离线性增长，北纬 40.8° 斜 45° 方向 45 km 约 0.11%、60 km 约 0.14%。
    """
    b = np.radians(bearing_deg)
    x, y = dist_km * 1000 * np.sin(b), dist_km * 1000 * np.cos(b)
    la, lo = from_local(x, y, LAT0, LON0)
    d = float(haversine_m(LAT0, LON0, la, lo))
    assert d == pytest.approx(dist_km * 1000, rel=1e-3)


def test_haversine_basic_properties():
    assert float(haversine_m(LAT0, LON0, LAT0, LON0)) == 0.0
    d1 = float(haversine_m(40.0, -74.0, 41.0, -73.0))
    d2 = float(haversine_m(41.0, -73.0, 40.0, -74.0))
    assert d1 == pytest.approx(d2)
    # 赤道上经度差 1 度 = 地球周长 / 360
    assert float(haversine_m(0.0, 0.0, 0.0, 1.0)) == pytest.approx(2 * np.pi * EARTH_R / 360)


def test_snap_to_grid_is_idempotent_and_merges_nearby_points():
    rng = np.random.default_rng(1)
    lat = LAT0 + rng.uniform(-0.05, 0.05, 2000)
    lon = LON0 + rng.uniform(-0.05, 0.05, 2000)
    row, col, la_c, lo_c = snap_to_grid(lat, lon, 100.0)
    row2, col2, la_c2, lo_c2 = snap_to_grid(la_c, lo_c, 100.0)  # 吸附过的点再吸附一次不动
    np.testing.assert_array_equal(row, row2)
    np.testing.assert_array_equal(col, col2)
    np.testing.assert_allclose(la_c, la_c2, atol=1e-12)
    np.testing.assert_allclose(lo_c, lo_c2, atol=1e-12)
    # 网格中心之间相距约 100 米；同一格内的点一定吸附到同一个中心
    assert haversine_m(lat, lon, la_c, lo_c).max() < 100 * np.sqrt(2) / 2 + 1
    assert len(np.unique(row * 10_000_000 + col)) < len(lat)
