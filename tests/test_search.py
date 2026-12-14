"""search 漏斗的各个环节：①②③ 航班配对、配对分组、④⑤⑥⑦ 逐组处理、⑥ 静音过滤。"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import synth as sy
from dopgeo import pipeline
from dopgeo.dem import FlatDEM
from dopgeo.geo import haversine_m, to_local
from dopgeo.score import ScoreGrid
from dopgeo.search import SearchConfig, _silence_mask, find_pairs, group_pairs, run_groups
from dopgeo.store import FlightStore


def _scfg(**kw):
    base = SearchConfig(
        c=sy.C_TRUE,
        obs_height_m=sy.OBS_H,
        workers=1,
        grid_m=200.0,
        score_grid=ScoreGrid(dt_max=3.0, dt_step=0.25, fs_max=0.03, fs_step=0.01),
        coarse_grid=ScoreGrid(dt_max=3.0, dt_step=1.0, fs_max=0.03, fs_step=0.01),
    )
    return replace(base, **kw)


@pytest.fixture(scope="module")
def parquet(tmp_path_factory):
    return sy.write_parquet(tmp_path_factory.mktemp("search") / "flights.parquet", sy.scene_frames())


@pytest.fixture
def scene(monkeypatch, search_globals, parquet):
    """装好 search._G（真实的 pipeline._setup 路径，频谱图用合成的）。"""
    traces = sy.scene_traces(hop=0.25)
    events = sy.scene_events(traces)
    monkeypatch.setattr(pipeline, "_spectrogram_for", lambda cfg, evs: sy.scene_spectrogram(traces))
    scfg = _scfg()
    cfg = {"adsb": {"parquet": parquet}, "dem": {"flat_m": sy.GROUND_M}, "audio": {}}
    store, _ = pipeline._setup(cfg, events, scfg, log=lambda *a: None)
    return store, events, scfg


# ---------------------------------------------------------------------------
# ③ 配对 + 分组
# ---------------------------------------------------------------------------


def test_group_pairs_merges_contiguous_rows():
    df = pd.DataFrame(
        {
            "ac1": [0, 0, 0, 0, 1],
            "ac2": [5, 5, 5, 6, 5],
            "t1": [100.0, 104.0, 300.0, 104.0, 100.0],  # 第 3 行离前一行 196 s > 60 s → 新组
            "t2": [1020.0, 1024.0, 1220.0, 1024.0, 1020.0],
        }
    )
    g = group_pairs(df)
    assert len(g) == 4
    first = g[(g.ac1 == 0) & (g.ac2 == 5)].sort_values("t1min").iloc[0]
    assert (first.t1min, first.t1max, first.t2min, first.t2max) == (100.0, 104.0, 1020.0, 1024.0)


def test_group_pairs_empty():
    g = group_pairs(pd.DataFrame(columns=["ac1", "ac2", "t1", "t2"]))
    assert g.empty and list(g.columns) == ["ac1", "ac2", "t1min", "t1max", "t2min", "t2max"]


def test_find_pairs_finds_the_true_pair_and_skips_jets(scene):
    store, (ev1, ev2), scfg = scene
    pairs = find_pairs(store, ev1, ev2, scfg, log=lambda *a: None)
    assert len(pairs) > 0
    got = {(store.icao[a], store.icao[b]) for a, b in pairs[["ac1", "ac2"]].drop_duplicates().to_numpy()}
    assert got == {(sy.PLANE1.icao, sy.PLANE2.icao)}
    dt = pairs.t2 - pairs.t1
    assert dt.min() > 800 and dt.max() < 1050  # 时间差 ≈ 两条曲线的 CPA 差（含斜距带来的余量）


def test_find_pairs_respects_speed_ranges(scene):
    store, (ev1, ev2), scfg = scene
    slow = replace(ev2, v_range=(10.0, 40.0))  # 没有飞机这么慢
    assert find_pairs(store, ev1, slow, scfg, log=lambda *a: None).empty


# ---------------------------------------------------------------------------
# ④⑤⑥⑦ 逐组处理
# ---------------------------------------------------------------------------


def test_run_groups_places_filters_and_scores_candidates(scene):
    store, (ev1, ev2), scfg = scene
    groups = group_pairs(find_pairs(store, ev1, ev2, scfg, log=lambda *a: None))
    cands, tot = run_groups(groups, log=lambda *a: None, workers=1)
    assert tot["placed"] >= tot["offset_ok"] >= tot["silence_ok"] == len(cands) > 0
    for col in ("lat", "lon", "T1", "T2", "d1", "d2", "v1", "v2", "score", "rms", "delta_rms", "score_coarse"):
        assert col in cands.columns, col
    # 过滤条件确实生效
    assert cands.d1.between(*ev1.d_range).all() and cands.d2.between(*ev2.d_range).all()
    assert cands.v1.between(*ev1.v_range).all() and cands.v2.between(*ev2.v_range).all()
    assert (((cands.T2 - cands.T1) - (ev2.t_cpa - ev1.t_cpa)).abs() <= scfg.offset_tol_s).all()
    # 精细打分后描线误差最小的候选点就在真值附近（200 m 网格，最多差半个对角线 + 打分噪声）
    scored = cands.dropna(subset=["rms"])
    assert len(scored) <= scfg.fine_top_n
    best = scored.loc[scored.rms.idxmin()]
    assert haversine_m(best.lat, best.lon, sy.OBS_LAT, sy.OBS_LON) < 200


# ---------------------------------------------------------------------------
# ⑥ 静音过滤
# ---------------------------------------------------------------------------


def test_silence_filter(tmp_path):
    """两次事件之间，有一架飞机从真值头顶 300 m 飞过 → 真值应被排除；5 km 外的点不受影响。"""
    loud = sy.Plane("f00f00", sy.REC_START + 560, 0.0, 0.0, 0.0, 60.0, sy.GROUND_M + 300)
    path = sy.write_parquet(tmp_path / "loud.parquet", sy.scene_frames() + [sy.adsb_frame(loud, *sy.SCENE_SPAN)])
    store = FlightStore(path)
    obs_lat = np.array([sy.OBS_LAT, sy.OBS_LAT])
    obs_lon = np.array([sy.OBS_LON, sy.OBS_LON + 0.06])  # 第二个点在东边约 5 km
    x, y = to_local(obs_lat, obs_lon, sy.OBS_LAT, sy.OBS_LON)
    z = FlatDEM(sy.GROUND_M).elevation(obs_lat, obs_lon) + sy.OBS_H
    T1 = np.full(2, sy.REC_START + 106.0)
    T2 = np.full(2, sy.REC_START + 1024.0)
    ok = _silence_mask(store, obs_lat, obs_lon, z, sy.OBS_LAT, sy.OBS_LON, x, y, T1, T2, _scfg())
    assert ok.tolist() == [False, True]
    assert _silence_mask(
        store, obs_lat, obs_lon, z, sy.OBS_LAT, sy.OBS_LON, x, y, T1, T2, _scfg(silence=False)
    ).tolist() == [True, True]
    # 原场景（没有这架飞机）里真值能通过
    clean = FlightStore(sy.write_parquet(tmp_path / "clean.parquet", sy.scene_frames()))
    assert _silence_mask(clean, obs_lat, obs_lon, z, sy.OBS_LAT, sy.OBS_LON, x, y, T1, T2, _scfg()).all()
