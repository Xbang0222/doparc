"""合成真值端到端测试：高精度收尾（polish_pair + confidence_region）能不能把真值找回来。

场景（见 tests/synth.py）：
  - 听者在 (40.80, -73.40)，地面海拔 50 m（用常数海拔的 FlatDEM），麦克风离地 2 m
  - 两架直线飞行的螺旋桨飞机相隔约 920 秒先后飞过（两个多普勒事件），另有一架喷气机
  - 真值声速 345 m/s；描线由 doppler.modeled_curve 按推迟时间精确生成，再按需加高斯噪声
  - 故意制造"测量误差"：事件的 CPA 时刻偏 +0.5 s、f0 偏 +1%，起点离真值 (60, −45) m、声速初值 341 m/s

检查：恢复的位置离真值 < 30 m、声速接近 345、录音时钟偏移被找回、95% 置信区域包含真值。

注意：噪声逐点独立，而 confidence_region 按"每个 FFT 窗口（1 s）一个独立样本"计 n_eff，
描线点却是每 0.25 s 一个，所以这里的置信区域偏保守（偏大）。真实描线来自 1 s 窗口的 STFT，
相邻点高度相关，n_eff 的假设更贴近实际。
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import synth as sy
from dopgeo import pipeline
from dopgeo.doppler import delayed_cpa
from dopgeo.geo import from_local, haversine_m, to_local
from dopgeo.score import ScoreGrid
from dopgeo.search import SearchConfig, _pair_legs, _rms_at, confidence_region, polish_pair, refine_pair

DT_ERR = 0.5  # 给事件 CPA 时刻加的测量误差（秒）→ 正确的时钟偏移 δ = −0.5
F0_ERR = 1.01  # 给 f0 乘的测量误差
START = (60.0, -45.0)  # 优化起点相对真值的偏移（米，东/北）
C_START = 341.0


@pytest.fixture(scope="module")
def parquet(tmp_path_factory):
    return sy.write_parquet(tmp_path_factory.mktemp("e2e") / "flights.parquet", sy.scene_frames())


def _scfg():
    # 扫描网格比默认的小，保证测试快；精度相关的逻辑和默认配置完全一样
    return SearchConfig(
        c=C_START,
        obs_height_m=sy.OBS_H,
        workers=1,
        score_grid=ScoreGrid(dt_max=3.0, dt_step=0.25, fs_max=0.03, fs_step=0.01),
        coarse_grid=ScoreGrid(dt_max=3.0, dt_step=1.0, fs_max=0.03, fs_step=0.01),
    )


def _install(monkeypatch, parquet, traces, scfg):
    """走 pipeline._setup 的真实代码路径（读 FlightStore、选 FlatDEM、建打分器、填 search._G），
    只把"读录音算频谱图"换成合成频谱图（避免依赖 ffmpeg）。"""
    events = sy.scene_events(traces, dt_err=DT_ERR, f0_err=F0_ERR)
    spec = sy.scene_spectrogram(traces)
    monkeypatch.setattr(pipeline, "_spectrogram_for", lambda cfg, evs: spec)
    cfg = {"adsb": {"parquet": parquet}, "dem": {"flat_m": sy.GROUND_M}, "audio": {}}
    store, _ = pipeline._setup(cfg, events, scfg, log=lambda *a: None)
    return store, events


def _start_row(store, scfg, offset=START):
    """模拟"网格搜索的最佳点"：离真值 offset 米，T1/T2 是该点处两架飞机的延迟 CPA（绝对时间）。"""
    obs = np.array([[offset[0], offset[1], sy.GROUND_M + scfg.obs_height_m]])
    T = []
    for plane in (sy.PLANE1, sy.PLANE2):
        t, xyz, _ = plane.traj(plane.t_ref - 600, plane.t_ref + 600)
        T.append(float(delayed_cpa(t, xyz, obs, scfg.c)[2][0]))
    lat, lon = from_local(offset[0], offset[1], sy.OBS_LAT, sy.OBS_LON)
    ac = {str(icao): i for i, icao in enumerate(store.icao)}
    return SimpleNamespace(
        lat=float(lat),
        lon=float(lon),
        T1=T[0],
        T2=T[1],
        ac1=ac[sy.PLANE1.icao],
        ac2=ac[sy.PLANE2.icao],
        icao1=sy.PLANE1.icao,
        icao2=sy.PLANE2.icao,
    )


def _err_m(r):
    return float(haversine_m(r["lat"], r["lon"], sy.OBS_LAT, sy.OBS_LON))


def _recording_start(r, ev1):
    """推算的录音开始时间（Unix 秒），和 pipeline 的算法一致。"""
    return r["T1"] - ev1.t_cpa - r["delta_rms"]


def test_scene_sanity():
    """场景本身合理：两次 CPA 相隔约 920 s，斜距在 1–3 km。"""
    tr = sy.scene_traces()
    assert 900 < tr[1].t_cpa - tr[0].t_cpa < 940
    for plane in (sy.PLANE1, sy.PLANE2):
        t, xyz, _ = plane.traj(plane.t_ref - 600, plane.t_ref + 600)
        d = delayed_cpa(t, xyz, sy.true_obs_xyz(sy.OBS_H), sy.C_TRUE)[1][0]
        assert 1000 < d < 3000


def test_polish_recovers_truth_exactly_without_noise(monkeypatch, search_globals, parquet):
    """无噪声、描线点正好落在 0.25 s 网格上：整条链路应几乎精确地恢复真值。"""
    scfg = _scfg()
    store, (ev1, ev2) = _install(monkeypatch, parquet, sy.scene_traces(hop=0.25, sigma=0.0), scfg)
    r = polish_pair(_start_row(store, scfg), ev1, ev2, scfg)
    assert r is not None
    assert _err_m(r) < 2.0
    assert r["c"] == pytest.approx(sy.C_TRUE, abs=0.05)
    assert r["rms"] < 0.01  # 模型和"测量"完全一致
    assert r["delta_rms"] == pytest.approx(-DT_ERR, abs=0.026)  # CPA 测量误差被时钟偏移吸收
    assert _recording_start(r, ev1) == pytest.approx(sy.REC_START, abs=0.05)
    assert r["scale1"] == pytest.approx(1 / F0_ERR, abs=0.006)  # f0 误差被比例吸收（亮度打分的 1% 网格）
    assert r["elev"] == sy.GROUND_M
    assert (r["icao1"], r["icao2"]) == (sy.PLANE1.icao, sy.PLANE2.icao)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_polish_and_confidence_region_with_noisy_trace(monkeypatch, search_globals, parquet, seed, tmp_path):
    """真实格式的描线（0.125 s 一个点）+ 0.4 Hz 噪声：位置 < 30 m、声速 ±1 m/s、95% 区域包含真值。"""
    sigma = 0.4
    scfg = _scfg()
    store, (ev1, ev2) = _install(monkeypatch, parquet, sy.scene_traces(hop=0.125, sigma=sigma, seed=seed), scfg)
    r = polish_pair(_start_row(store, scfg), ev1, ev2, scfg)
    assert _err_m(r) < 30.0
    assert r["c"] == pytest.approx(sy.C_TRUE, abs=1.0)
    assert 0.75 * sigma < r["rms"] < 1.25 * sigma  # 残差 ≈ 噪声水平：模型没有系统偏差
    assert _recording_start(r, ev1) == pytest.approx(sy.REC_START, abs=0.25)

    # 声速剖面用 ±2 m/s（测试要快；声速已经由 polish 拟合到 ±1 m/s 以内）
    df, info = confidence_region(r, ev1, ev2, scfg, half_m=150.0, step_m=10.0, c_span=2.0, c_step=1.0)
    assert len(df) == 31 * 31
    assert {"lat", "lon", "x", "y", "rms", "rms1", "rms2", "c_best", "d_chi2", "inside95"} <= set(df.columns)
    assert not info["touches_c_edge"]
    lo, hi = info["c_range_95"]
    assert lo <= sy.C_TRUE + 1.0 and hi >= sy.C_TRUE - 1.0  # 声速的 95% 范围覆盖真值附近
    assert info["rms_min"] == pytest.approx(float(df["rms"].min()))
    assert 0 < info["area_m2"] < np.pi * 100.0**2
    assert not info["touches_edge"]
    assert info["n_eff"] == pytest.approx(180.0)  # 两条描线各 90 s，按 1 s 一个独立样本
    # 真值所在格子在 95% 区域内
    x, y = to_local(sy.OBS_LAT, sy.OBS_LON, r["lat"], r["lon"])
    nearest = df.iloc[int(np.argmin((df.x - float(x)) ** 2 + (df.y - float(y)) ** 2))]
    assert bool(nearest.inside95), f"真值处 Δχ²={nearest.d_chi2:.2f}"
    # 区域外的点 Δχ² 都超过 5.991
    assert np.all(df.loc[~df.inside95, "d_chi2"] > 5.991)
    if seed == 0:  # 出图（每个事件单独一张 + 合起来一张）不报错
        from dopgeo.report import confidence_report

        confidence_report(str(tmp_path), df, info, truth_xy=(float(x), float(y)))
        assert (tmp_path / "confidence.png").stat().st_size > 10_000


def test_locked_rms_is_minimal_at_truth(monkeypatch, search_globals, parquet):
    """在真值和它周围几个点上直接算锁定描线误差：真值处最小，离开 50 m 明显变大。"""
    scfg = _scfg()
    store, (ev1, ev2) = _install(monkeypatch, parquet, sy.scene_traces(hop=0.25), scfg)
    row = _start_row(store, scfg, offset=(0.0, 0.0))
    L1, L2 = _pair_legs(row)
    cfg = replace(scfg, c=sy.C_TRUE, score_grid=replace(scfg.score_grid, dt_step=0.05))
    xs = np.array([0.0, 50.0, -50.0, 0.0, 0.0])
    ys = np.array([0.0, 0.0, 0.0, 50.0, -50.0])
    _, _, E, sc = _rms_at(L1, L2, sy.OBS_LAT, sy.OBS_LON, xs, ys, ev1, ev2, cfg)
    assert sc["rms"].argmin() == 0
    assert sc["rms"][0] < 0.01
    assert np.all(sc["rms"][1:] > 0.1)
    # 真值处模拟出的延迟 CPA 时刻和"录音里测到的"一致（差的正是故意加的测量误差）
    assert E["T1"][0] - sy.REC_START == pytest.approx(ev1.t_cpa - DT_ERR, abs=0.01)
    assert E["T2"][0] - sy.REC_START == pytest.approx(ev2.t_cpa - DT_ERR, abs=0.01)


def test_refine_pair_heatmap_points_to_truth(monkeypatch, search_globals, parquet):
    """⑧ 加密细化：声速正确时，25 m 网格上描线误差最小的格子就是离真值最近的格子；
    声速错 4 m/s 时最佳格子会被"拉"开几十米——这正是 polish_pair 要把声速一起拟合的原因。"""
    scfg = _scfg()
    store, (ev1, ev2) = _install(monkeypatch, parquet, sy.scene_traces(hop=0.25), scfg)
    row = _start_row(store, scfg)

    def best_err(c):
        ref = refine_pair(row, ev1, ev2, replace(scfg, c=c), half_m=150.0, step_m=25.0)
        assert len(ref) == 13 * 13
        assert (ref["ac1"].iloc[0], ref["ac2"].iloc[0]) == (row.ac1, row.ac2)
        best = ref.loc[ref["rms"].idxmin()]
        d = haversine_m(ref["lat"], ref["lon"], sy.OBS_LAT, sy.OBS_LON)
        return float(haversine_m(best["lat"], best["lon"], sy.OBS_LAT, sy.OBS_LON)), float(d.min()), best

    err, nearest, best = best_err(sy.C_TRUE)
    assert err == pytest.approx(nearest, abs=1e-6)
    assert abs(best["offset_err"]) < 0.5  # 两事件时间差和测量值一致
    err_wrong_c, _, _ = best_err(C_START)
    assert err_wrong_c > err + 10
