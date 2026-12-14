"""score：ScoreGrid 扫描网格、TraceScorer（描线误差）、BrightnessScorer（亮度）。

核心思路：用 doppler.modeled_curve 生成"完全正确"的合成曲线，打分器在真值处应该
误差为 0（亮度最高），偏离真值（时间错位 / f0 错误）时变差。
"""

import numpy as np
import pytest

import synth as sy
from dopgeo.score import BrightnessScorer, EventSpec, ScoreGrid, TraceScorer

STEP = 0.25


def _event(t, f, **kw):
    d = dict(
        name="e",
        t_cpa=float(np.mean(t)),
        f0=115.0,
        v_range=(60.0, 150.0),
        d_range=(500.0, 5000.0),
        window=(float(t[0]), float(t[-1])),
        band=(80.0, 180.0),
        harmonics=[1.0],
        trace_t=t,
        trace_f=f,
    )
    d.update(kw)
    return EventSpec(**d)


def _curve(t_audio, scale=1.0):
    """合成场景里事件 1 的真值曲线（录音时间轴）。"""
    return sy.heard_curve(sy.PLANE1, t_audio, sy.F0[0] * scale, sy.C_TRUE, sy.OBS_H)


def _delta_scan(t, grid: ScoreGrid, scale=1.0):
    """对每个 δ 计算"模拟曲线在 (t − δ) 处的频率"，形状 (1, D, K)，和 search 里的约定一致。"""
    return np.stack([_curve(t - d, scale) for d in grid.deltas])[None]


# ---------------------------------------------------------------------------
# ScoreGrid
# ---------------------------------------------------------------------------


def test_score_grid_axes():
    g = ScoreGrid(dt_max=5.0, dt_step=0.25, fs_max=0.05, fs_step=0.0025)
    assert len(g.deltas) == 41 and len(g.scales) == 41
    np.testing.assert_allclose(g.deltas, -g.deltas[::-1])  # 对称
    assert 0.0 in g.deltas and 1.0 in g.scales
    assert g.deltas[0] == pytest.approx(-5.0) and g.deltas[-1] == pytest.approx(5.0)
    assert g.scales[0] == pytest.approx(0.95) and g.scales[-1] == pytest.approx(1.05)


def test_score_grid_rounds_non_multiple_ranges():
    g = ScoreGrid(dt_max=1.0, dt_step=0.3, fs_max=0.02, fs_step=0.015)
    np.testing.assert_allclose(g.deltas, [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9])
    np.testing.assert_allclose(g.scales, [0.985, 1.0, 1.015])


# ---------------------------------------------------------------------------
# TraceScorer
# ---------------------------------------------------------------------------


def _trace(hop=STEP):
    tc = sy.audio_cpa(sy.PLANE1, sy.C_TRUE, sy.OBS_H)
    t = np.arange(np.round(tc) - 40, np.round(tc) + 40, hop)
    return t, _curve(t)


def test_trace_scorer_zero_error_on_perfect_curve():
    t, f = _trace()
    ts = TraceScorer(_event(t, f), fs_max=0.05, step=STEP)
    np.testing.assert_allclose(ts.t, t)
    rms = ts.rms(_curve(ts.t)[None, None, :])
    assert rms.shape == (1, 1)
    assert rms[0, 0] < 1e-9


@pytest.mark.parametrize("scale", [0.96, 1.0, 1.03])
def test_trace_scorer_solves_f0_scale_in_closed_form(scale):
    """描线的 f0 比模型差几个百分点（在 fs_max 以内）时，闭式解把它完全吸收。"""
    t, f = _trace()
    ts = TraceScorer(_event(t, f * scale), fs_max=0.05, step=STEP)
    assert ts.rms(_curve(ts.t)[None, None, :])[0, 0] < 1e-9


def test_trace_scorer_clips_scale_to_fs_max():
    t, f = _trace()
    ts = TraceScorer(_event(t, f * 1.08), fs_max=0.05, step=STEP)
    model = _curve(ts.t)
    rms = ts.rms(model[None, None, :])[0, 0]
    # 比例被截到 1.05，剩下 3% 的偏差变成误差
    expected = np.sqrt(np.mean((model * 1.05 - f * 1.08) ** 2))
    assert rms == pytest.approx(expected, rel=1e-9)
    assert rms > 1.0


def test_trace_scorer_delta_scan_minimum_at_truth():
    """沿 ScoreGrid 的 δ 扫描：真值 δ=0 处误差为 0，离得越远误差越大。"""
    t, f = _trace()
    grid = ScoreGrid(dt_max=3.0, dt_step=STEP)
    ts = TraceScorer(_event(t, f), fs_max=grid.fs_max, step=grid.dt_step)
    rms = ts.rms(_delta_scan(ts.t, grid))[0]
    j0 = int(np.flatnonzero(grid.deltas == 0.0)[0])
    assert rms.argmin() == j0
    assert rms[j0] < 1e-9
    assert np.all(np.diff(rms[j0:]) > 0) and np.all(np.diff(rms[: j0 + 1]) < 0)  # 两侧单调变大
    assert rms[j0 + 4] > 0.1  # 错 1 秒就有明显误差


def test_trace_scorer_deduplicates_to_step_grid():
    t = np.array([0.0, 0.1, 0.24, 0.5, 0.51, 1.0])
    ts = TraceScorer(_event(t, 100 + t), step=0.25)
    np.testing.assert_allclose(ts.t, [0.0, 0.25, 0.5, 1.0])
    assert len(ts.f) == len(ts.t)


def test_trace_scorer_keeps_values_aligned_with_snapped_times():
    t = np.arange(2089.25, 2095.0, 0.125)  # 和 runs/ref_pair/event1.csv 一样的时间格式
    f = 100.0 + 2.0 * t  # 频率 = 时刻的线性函数，方便看错位
    ts = TraceScorer(_event(t, f), step=0.25)
    # 网格点上本来就有原始点时，应该用那个点的频率。
    # （末尾 2095.0 那一格只有 2094.875 一个点，吸附误差半步是没法避免的，不算在内）
    on_grid = np.isin(ts.t, t)
    assert on_grid.sum() == len(ts.t) - 1
    np.testing.assert_allclose(ts.f[on_grid], 100.0 + 2.0 * ts.t[on_grid], atol=1e-9)


# ---------------------------------------------------------------------------
# BrightnessScorer
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def painted():
    """一张"画"出来的频谱图：事件 1 的真值曲线是一条亮线。"""
    tc = sy.audio_cpa(sy.PLANE1, sy.C_TRUE, sy.OBS_H)
    t = np.arange(np.round(tc) - 60, np.round(tc) + 60, 0.125)
    spec = sy.painted_spectrogram([(t, _curve(t))], t[0] - 5, t[-1] + 5, 60.0, 210.0)
    ev = _event(t, _curve(t), window=(t[0] + 10, t[-1] - 10), f0=sy.F0[0])
    return spec, ev


def test_brightness_scorer_peaks_at_truth(painted):
    spec, ev = painted
    grid = ScoreGrid(dt_max=3.0, dt_step=0.25, fs_max=0.02, fs_step=0.005)
    bs = BrightnessScorer(spec, ev)
    freq = _delta_scan(bs.t, grid)  # (1, D, K) 基频（scale=1）
    B = bs.score(freq, grid.scales)[0]  # (D, S)
    j, s = np.unravel_index(B.argmax(), B.shape)
    assert grid.deltas[j] == 0.0
    assert grid.scales[s] == pytest.approx(1.0)
    assert B[j, s] > 10  # 沿真值曲线平均亮度接近画上去的 15 dB
    # 错 3 秒亮度明显下降。只降到约 65%：远离 CPA 处曲线近乎水平，f0 比例能部分"补偿"时间错位——
    # 这正是亮度打分区分度不如描线打分的原因
    assert B[0].max() < 0.8 * B[j, s] and B[-1].max() < 0.8 * B[j, s]


def test_brightness_scorer_scale_compensates_f0_error(painted):
    """模型 f0 偏低 1% 时，最佳 scale ≈ 1.01。"""
    spec, ev = painted
    grid = ScoreGrid(dt_max=1.0, dt_step=0.25, fs_max=0.02, fs_step=0.005)
    bs = BrightnessScorer(spec, ev)
    freq = _delta_scan(bs.t, grid, scale=1 / 1.01)
    B = bs.score(freq, grid.scales)[0]
    j, s = np.unravel_index(B.argmax(), B.shape)
    assert grid.deltas[j] == 0.0
    assert grid.scales[s] == pytest.approx(1.01, abs=0.003)


def test_brightness_scorer_ignores_points_outside_band(painted):
    """模拟曲线完全落在裁剪频段外时，得分为 0（没有可数的像素），不会越界取值。"""
    spec, ev = painted
    bs = BrightnessScorer(spec, ev)
    freq = np.full((2, 3, len(bs.t)), 5000.0)
    out = bs.score(freq, np.array([1.0]))
    assert out.shape == (2, 3, 1)
    assert np.all(out == 0)


# ---------------------------------------------------------------------------
# 漏斗的速度 / 斜距判断：矩形 vs 山谷
# ---------------------------------------------------------------------------


def _band():
    from dopgeo.doppler import VDBand

    v = np.array([40.0, 50.0, 60.0, 70.0])
    return VDBand(v=v, d_lo=np.array([np.nan, 1000.0, 2000.0, 3000.0]), d_hi=np.array([np.nan, 2000.0, 4000.0, 6000.0]),
                  f0_lo=100.0, f0_hi=130.0, rms_min=0.5, rms_thr=0.65, c_ref=343.0, c_range=None)


def test_box_gate_is_a_rectangle():
    ev = _event(np.arange(3.0), np.ones(3))
    assert list(ev.v_ok([59.0, 60.0, 150.0, 151.0])) == [False, True, True, False]
    assert list(ev.vd_ok([80.0, 80.0, 80.0], [499.0, 500.0, 5001.0])) == [False, True, False]
    lo, hi = ev.d_bounds([70.0, 140.0])
    assert list(lo) == [500.0, 500.0] and list(hi) == [5000.0, 5000.0]


def test_band_gate_ties_distance_to_the_aircraft_speed():
    ev = _event(np.arange(3.0), np.ones(3), v_range=(0.0, 1000.0), d_range=(0.0, 1e9), vd_band=_band())
    # 50 m/s → 1–2 km；65 m/s（插值）→ 2.5–5 km；40 m/s 不允许；表外不允许
    assert list(ev.v_ok([45.0, 50.0, 65.0, 70.0, 71.0])) == [False, True, True, True, False]
    assert list(ev.vd_ok([50.0, 50.0, 65.0, 65.0], [1500.0, 3000.0, 3000.0, 1500.0])) == [True, False, True, False]
    lo, hi = ev.d_bounds([65.0])
    assert lo[0] == pytest.approx(2500.0) and hi[0] == pytest.approx(5000.0)
    # 配置里另外写的 d_range 会再限制一次
    ev2 = _event(np.arange(3.0), np.ones(3), v_range=(0.0, 1000.0), d_range=(0.0, 3500.0), vd_band=_band())
    assert list(ev2.vd_ok([65.0, 65.0], [3000.0, 4000.0])) == [True, False]


def test_trace_scorer_widens_f0_clip_to_the_band_f0_range():
    """山谷模式：f0 沿山谷会变，打分时 f0 比例的允许范围放宽到山谷的 f0 范围（各再放 fs_max）。"""
    t = np.arange(0.0, 10.0, STEP)
    f = np.full_like(t, 100.0)
    ts = TraceScorer(_event(t, f, f0=100.0, f0_range=(90.0, 120.0)), fs_max=0.02, step=STEP)
    assert ts.s_lo == pytest.approx(0.9 * 0.98) and ts.s_hi == pytest.approx(1.2 * 1.02)
    # 曲线是 115 Hz、模型是 100 Hz：矩形模式被 ±2% 卡住，山谷模式能解到 1.15
    freq = np.full((1, 1, len(t)), 100.0)
    ts_box = TraceScorer(_event(t, f * 1.15), fs_max=0.02, step=STEP)
    ts_band = TraceScorer(_event(t, f * 1.15, f0=100.0, f0_range=(90.0, 120.0)), fs_max=0.02, step=STEP)
    assert ts_box.rms(freq)[0, 0] > 10 and ts_band.rms(freq)[0, 0] < 1e-9
