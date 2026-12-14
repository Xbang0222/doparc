"""flights：build_legs / SampleTable。

注：目前搜索流程用的是 store.FlightStore（省内存版），build_legs 没有被调用。
这里检查两套实现对同一份数据给出一致的航段，防止以后改一边忘了另一边。
"""

import numpy as np
import pandas as pd
import pytest

import synth as sy
from dopgeo.flights import SampleTable, build_legs, load_legs
from dopgeo.geo import to_local
from dopgeo.store import FlightStore

T = sy.REC_START
PLANE = sy.Plane("a00002", T + 300, 3000.0, 2000.0, 180.0, 90.0, 1500.0, type="C208", engine="T")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    frame = sy.adsb_frame(PLANE, T, T + 600, step=3.0, drop=[(T + 200, T + 300)], new_leg_at=[T + 450])
    other = sy.adsb_frame(sy.PLANE1, T, T + 600, step=5.0)
    path = sy.write_parquet(tmp_path_factory.mktemp("flights") / "f.parquet", [frame, other])
    return path, pd.read_parquet(path)


def test_build_legs_splits_and_interpolates(data):
    _, pts = data
    legs = [L for L in build_legs(pts) if L.icao == "a00002"]
    assert [(L.t[0] - T, L.t[-1] - T) for L in legs] == [(0, 198), (300, 447), (450, 600)]
    assert [L.leg_id for L in build_legs(pts)] == list(range(4))
    for L in legs:
        assert L.type == "C208" and L.engine == "T"
        x, y = to_local(L.lat, L.lon, sy.OBS_LAT, sy.OBS_LON)
        truth = PLANE.xyz(L.t)
        np.testing.assert_allclose(np.c_[x, y], truth[:, :2], atol=1e-3)
        np.testing.assert_allclose(L.alt_m, PLANE.alt_m, atol=1e-3)
        np.testing.assert_allclose(np.c_[L.ve, L.vn, L.vu], np.tile(PLANE.vel, (len(L.t), 1)), atol=1e-3)


def test_build_legs_matches_flight_store_segments(data):
    path, pts = data
    store = FlightStore(path)
    for L in build_legs(pts):
        a = int(np.flatnonzero(store.icao == L.icao)[0])
        (S,) = [s for s in store.segments(a, L.t[0], L.t[-1]) if s.t[0] == L.t[0]]
        np.testing.assert_array_equal(S.t, L.t)
        for name in ("lat", "lon", "alt_m", "ve", "vn", "vu"):
            np.testing.assert_allclose(getattr(S, name), getattr(L, name), atol=1e-3, err_msg=name)


def test_load_legs_filters(data):
    path, _ = data
    legs = load_legs(path, t_min=T + 400, t_max=T + 500)
    assert legs and all(L.t[0] >= T + 400 and L.t[-1] <= T + 500 for L in legs)
    assert load_legs(path, bbox=(0.0, 1.0, 0.0, 1.0)) == []


def test_sample_table(data):
    _, pts = data
    legs = build_legs(pts)
    st = SampleTable.from_legs(legs, step_s=10)
    assert len(st) == len(st.leg) == len(st.lat) == len(st.gs)
    assert np.all(np.diff(st.t) >= 0)  # 按时间排序
    assert np.all(st.t.astype(np.int64) % 10 == 0)
    sub = st.subset(st.leg == 0)
    assert len(sub) > 0 and np.all(sub.leg == 0)
