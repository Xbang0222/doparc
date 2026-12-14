"""store.FlightStore：读 parquet、按固定步长抽样、切航段、取 1 秒航迹、空间查询。

数据全部是小的合成 parquet（几架飞机、几百个点），几十毫秒就能读完。
"""

import numpy as np
import pandas as pd
import pytest

import synth as sy
from dopgeo.geo import FT, KT, to_local
from dopgeo.store import FlightStore

T = sy.REC_START
SLOW = sy.Plane("a00001", T + 300, 0.0, 0.0, 45.0, 50.0, 800.0, type="C172", engine="P")
GAPPY = sy.Plane("a00002", T + 300, 3000.0, 2000.0, 180.0, 90.0, 1500.0, type="C208", engine="T")
JET = sy.Plane("a00003", T + 300, -4000.0, 0.0, 90.0, 200.0, 3000.0, type="B738", engine="J")
ACCEL = sy.Plane("a00004", T + 300, 0.0, -3000.0, 270.0, 100.0, 1200.0, type=None, engine="?")
GAP = (200.0, 300.0)  # GAPPY 在这段时间没有数据（> max_gap 60 s）
NEW_LEG_AT = 450.0  # GAPPY 在这个时刻的点带 new_leg 标志
ACCEL_NAN_ALT = slice(10, 20)  # ACCEL 这些行没有几何高度（只能用气压高度）
ACCEL_NAN_GS = slice(40, 45)  # ACCEL 这些行没有地速


def _frames():
    f_slow = sy.adsb_frame(SLOW, T, T + 600, step=2.0)
    f_gap = sy.adsb_frame(GAPPY, T, T + 600, step=3.0, drop=[(T + GAP[0], T + GAP[1])], new_leg_at=[T + NEW_LEG_AT])
    f_jet = sy.adsb_frame(JET, T, T + 600, step=5.0)
    f_acc = sy.adsb_frame(ACCEL, T, T + 600, step=4.0)
    # 地速从 60 m/s 线性加速到 140 m/s（位置仍按匀速算——这里只关心各列是否对得齐）
    f_acc["gs_kt"] = (np.linspace(60.0, 140.0, len(f_acc)) / KT).astype(np.float32)
    f_acc.loc[f_acc.index[ACCEL_NAN_ALT], "alt_geom_ft"] = np.nan
    f_acc.loc[f_acc.index[ACCEL_NAN_GS], "gs_kt"] = np.nan
    return [f_slow, f_gap, f_jet, f_acc]


@pytest.fixture(scope="module")
def parquet(tmp_path_factory):
    return sy.write_parquet(tmp_path_factory.mktemp("store") / "flights.parquet", _frames())


@pytest.fixture(scope="module")
def store(parquet):
    return FlightStore(parquet)


def _idx(store, icao):
    return int(np.flatnonzero(store.icao == icao)[0])


def _raw_interp(store, a, tq, col):
    """参考答案：直接拿飞机 a 的原始点，对 col 列做线性插值（跳过 NaN）。"""
    s, e = store.start[a], store.end[a]
    t, v = store.t[s:e], np.asarray(col[s:e], float)
    ok = np.isfinite(v)
    return np.interp(tq, t[ok], v[ok])


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------


def test_load_basic(store):
    assert len(store) == 4
    assert sorted(store.icao) == ["a00001", "a00002", "a00003", "a00004"]
    assert store.engine[_idx(store, "a00003")] == "J"
    assert store.type[_idx(store, "a00002")] == "C208"
    assert store.engine[_idx(store, "a00004")] == "?"
    n = len(store.t)
    for name in ("ac", "lat", "lon", "alt_m", "gs", "trk", "vr", "new_leg"):
        assert len(getattr(store, name)) == n, name
    # 每架飞机的点连续存放，并按时间排好
    for a in range(len(store)):
        s, e = store.start[a], store.end[a]
        assert np.all(store.ac[s:e] == a)
        assert np.all(np.diff(store.t[s:e]) > 0)
    assert store.end[-1] == n
    np.testing.assert_array_equal(store.t_sorted, np.sort(store.t))


def test_units_and_geometric_altitude_preferred(store):
    a = _idx(store, "a00001")
    s, e = store.start[a], store.end[a]
    np.testing.assert_allclose(store.alt_m[s:e], SLOW.alt_m, atol=1e-3)  # 几何高度（气压高度故意偏了 200 ft）
    np.testing.assert_allclose(store.gs[s:e], SLOW.gs, atol=1e-4)  # 节 → m/s
    np.testing.assert_allclose(store.trk[s:e], 45.0)
    # 没有几何高度的点退回气压高度
    b = _idx(store, "a00004")
    alt = store.alt_m[store.start[b] : store.end[b]]
    np.testing.assert_allclose(alt[ACCEL_NAN_ALT], ACCEL.alt_m + 200 * FT, atol=1e-3)
    np.testing.assert_allclose(alt[30:], ACCEL.alt_m, atol=1e-3)


def _per_aircraft(store):
    """{icao: 该飞机所有点的各列}，和飞机在 store 里的内部编号无关。"""
    out = {}
    for a in range(len(store)):
        sl = slice(store.start[a], store.end[a])
        out[str(store.icao[a])] = {
            name: getattr(store, name)[sl] for name in ("t", "lat", "lon", "alt_m", "gs", "trk", "vr", "new_leg")
        }
        out[str(store.icao[a])]["meta"] = (store.type[a], store.engine[a])
    return out


def _assert_same_content(s1, s2):
    d1, d2 = _per_aircraft(s1), _per_aircraft(s2)
    assert d1.keys() == d2.keys()
    for icao in d1:
        assert d1[icao]["meta"] == d2[icao]["meta"], icao
        for name in d1[icao]:
            if name != "meta":
                np.testing.assert_array_equal(d1[icao][name], d2[icao][name], err_msg=f"{icao}.{name}")


def _copy_meta(src, dst):
    pd.read_parquet(src.replace(".parquet", "_aircraft.parquet")).to_parquet(
        dst.replace(".parquet", "_aircraft.parquet"), index=False
    )


def test_unsorted_parquet_gives_same_content(parquet, store, tmp_path):
    """parquet 里的行乱序时，FlightStore 会自己按（飞机, 时间）排序，每架飞机的数据和有序文件完全一样。

    （飞机的内部编号顺序可以不同——它取决于 icao 字典的出现顺序，只在 store 内部使用。）
    """
    path = str(tmp_path / "shuffled.parquet")
    pd.read_parquet(parquet).sample(frac=1.0, random_state=0).to_parquet(path, index=False)
    _copy_meta(parquet, path)
    _assert_same_content(FlightStore(path), store)


def test_many_row_groups_with_separate_dictionaries(parquet, store, tmp_path):
    """真实的全美 parquet 有几十个 row group，每个 row group 有自己的 icao 字典；编码必须统一。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = str(tmp_path / "chunked.parquet")
    df = pd.read_parquet(parquet).sample(frac=1.0, random_state=1)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, row_group_size=97)
    assert pq.ParquetFile(path).num_row_groups > 5
    _copy_meta(parquet, path)
    _assert_same_content(FlightStore(path), store)


def test_time_and_bbox_filters(parquet):
    s = FlightStore(parquet, t_min=T + 450, t_max=T + 500)  # 前后各多留 300 秒
    assert s.t.min() >= T + 150 and s.t.max() <= T + 800
    s = FlightStore(parquet, bbox=(sy.OBS_LAT, 90.0, -180.0, 180.0))  # 只要听者以北
    assert np.all(s.lat >= sy.OBS_LAT)
    assert 0 < len(s.t)


# ---------------------------------------------------------------------------
# samples()：回归测试——各列必须一一对齐（以前出过列错位的 bug）
# ---------------------------------------------------------------------------


def _assert_aligned(store, S, step):
    n = len(S)
    for name in ("ac", "t", "lat", "lon", "alt_m", "gs"):
        assert len(getattr(S, name)) == n, name
    for a in np.unique(S.ac):
        m = S.ac == a
        tq = S.t[m]
        assert np.all(np.diff(tq) > 0)
        np.testing.assert_allclose(tq / step, np.round(tq / step), atol=1e-9)  # 落在 step 网格上
        np.testing.assert_allclose(S.lat[m], _raw_interp(store, a, tq, store.lat), atol=1e-9)
        np.testing.assert_allclose(S.lon[m], _raw_interp(store, a, tq, store.lon), atol=1e-9)
        np.testing.assert_allclose(S.alt_m[m], _raw_interp(store, a, tq, store.alt_m), atol=1e-2)
        np.testing.assert_allclose(S.gs[m], _raw_interp(store, a, tq, store.gs), atol=1e-3)


def test_samples_columns_aligned_without_filters(store):
    S = store.samples(4.0)
    assert set(np.unique(S.ac)) == set(range(len(store)))
    _assert_aligned(store, S, 4.0)


def test_samples_columns_aligned_with_mask_and_partial_gs_filter(store):
    keep = np.array([e != "J" for e in store.engine])
    full = store.samples(4.0, keep)
    S = store.samples(4.0, keep, gs_range=(55.0, 120.0))
    _assert_aligned(store, S, 4.0)
    present = {store.icao[a] for a in np.unique(S.ac)}
    assert present == {"a00002", "a00004"}  # 喷气机被 mask 剔除；50 m/s 的慢飞机被地速过滤剔除
    assert np.all((S.gs >= 55.0) & (S.gs <= 120.0))
    # 加速的那架只保留了一部分采样点，剩下的点各列仍然对齐（上面 _assert_aligned 已检查）
    b = _idx(store, "a00004")
    assert 0 < (S.ac == b).sum() < (full.ac == b).sum()


def test_samples_do_not_bridge_data_gaps(store):
    S = store.samples(2.0)
    a = _idx(store, "a00002")
    t = S.t[S.ac == a] - T
    assert not np.any((t > GAP[0] + 3) & (t < GAP[1]))


def test_samples_mask_roundtrip(store):
    S = store.samples(4.0)
    m = S.gs > 80
    sub = S.mask(m)
    assert len(sub) == int(m.sum())
    np.testing.assert_array_equal(sub.t, S.t[m])
    np.testing.assert_array_equal(sub.ac, S.ac[m])


# ---------------------------------------------------------------------------
# segments() / leg()
# ---------------------------------------------------------------------------


def test_segments_split_at_gaps_and_new_leg(store):
    a = _idx(store, "a00002")
    segs = store.segments(a, T, T + 600)
    assert [(L.t[0] - T, L.t[-1] - T) for L in segs] == [(0, 198), (300, 447), (450, 600)]
    for L in segs:
        assert L.icao == "a00002" and L.type == "C208" and L.engine == "T"
        np.testing.assert_array_equal(np.diff(L.t), 1.0)  # 1 秒采样
        x, y = to_local(L.lat, L.lon, sy.OBS_LAT, sy.OBS_LON)
        truth = GAPPY.xyz(L.t)
        np.testing.assert_allclose(x, truth[:, 0], atol=1e-3)
        np.testing.assert_allclose(y, truth[:, 1], atol=1e-3)
        np.testing.assert_allclose(L.alt_m, GAPPY.alt_m, atol=1e-3)
        np.testing.assert_allclose(np.c_[L.ve, L.vn, L.vu], np.tile(GAPPY.vel, (len(L.t), 1)), atol=1e-3)
        np.testing.assert_allclose(L.gs, GAPPY.gs, atol=1e-3)


def test_segments_clip_to_window_and_drop_short_parts(store):
    a = _idx(store, "a00002")
    segs = store.segments(a, T + 100.5, T + 400)
    assert [(L.t[0] - T, L.t[-1] - T) for L in segs] == [(101, 198), (300, 400)]
    assert store.segments(a, T + 190, T + 305) == []  # 两段都短于 min_len_s=10
    assert len(store.segments(a, T + 190, T + 305, min_len_s=3)) == 2


def test_leg_returns_segment_covering_core(store):
    a = _idx(store, "a00002")
    L = store.leg(a, T + 100, T + 440, core=(T + 320, T + 330))
    assert L is not None and L.t[0] == T + 300 and L.t[-1] == T + 440
    assert store.leg(a, T + 100, T + 440, core=(T + 240, T + 250)) is None  # core 落在数据空洞里
    assert store.leg(a, T + 100, T + 400) is None  # 默认 core = 窗口中点 = T+250，也在空洞里
    L = store.leg(_idx(store, "a00001"), T + 100, T + 400)
    assert L is not None and (L.t[0], L.t[-1]) == (T + 100, T + 400)


def test_leg_window(store):
    L = store.leg(_idx(store, "a00001"), T + 100, T + 400)
    W = L.window(T + 150, T + 160)
    assert len(W.t) == 11 and W.icao == L.icao
    np.testing.assert_array_equal(W.lat, L.lat[50:61])


# ---------------------------------------------------------------------------
# aircraft_near()
# ---------------------------------------------------------------------------


def test_aircraft_near(store):
    a = _idx(store, "a00001")
    s = store.start[a] + 100  # SLOW 在某个时刻的位置
    lat_c, lon_c, t_c = store.lat[s], store.lon[s], store.t[s]
    near = store.aircraft_near(t_c - 30, t_c + 30, lat_c, lon_c, 500.0)
    assert a in near
    assert len(store.aircraft_near(t_c - 30, t_c + 30, lat_c + 1.0, lon_c, 500.0)) == 0
    assert len(store.aircraft_near(T + 5000, T + 6000, lat_c, lon_c, 1e5)) == 0  # 时间窗口外


def test_disjoint_windows_across_files_and_no_duplicate_paths(tmp_path):
    a=sy.write_parquet(tmp_path/"early.parquet",[sy.adsb_frame(SLOW,T,T+60,step=2.)])
    b=sy.write_parquet(tmp_path/"late.parquet",[sy.adsb_frame(SLOW,T+300,T+360,step=2.)])
    store=FlightStore([a,b],windows=[(T,T+10),(T+5,T+20),(T+310,T+312)])
    np.testing.assert_array_equal(store.t,T+np.r_[np.arange(0,22,2),310,312])
    assert len(store)==1
    for files,windows in (([a,a],[(T,T+30)]),([a],[]),([a],[(T+1,T)])):
        with pytest.raises(ValueError):
            FlightStore(files,windows=windows)
