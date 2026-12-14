"""物理部分的单元测试：闭式解、迭代解、拟合、CPA 计算互相印证。"""

import numpy as np
import pytest

from dopgeo.doppler import (
    VDBand,
    delayed_cpa,
    fit_straight_line,
    fit_vd_band,
    modeled_curve,
    modeled_curve_naive,
    straight_line_curve,
    vd_profile,
)
from dopgeo.geo import from_local, haversine_m, snap_to_grid, to_local

C = 343.0


def _straight_traj(v=100.0, d_h=1500.0, h=800.0, t_cpa=1000.0):
    """一架飞机沿 x 轴匀速飞行，在 t_cpa 时刻经过听者正侧方。听者在原点。"""
    t = np.arange(t_cpa - 300, t_cpa + 300, 0.5)
    xyz = np.c_[v * (t - t_cpa), np.full_like(t, d_h), np.full_like(t, h)]
    vel = np.c_[np.full_like(t, v), np.zeros_like(t), np.zeros_like(t)]
    return t, xyz, vel


def test_closed_form_matches_iterative_model():
    v, d_h, h, tc = 110.0, 2000.0, 900.0, 1000.0
    t, xyz, vel = _straight_traj(v, d_h, h, tc)
    d = np.hypot(d_h, h)
    t_obs = np.arange(tc - 60, tc + 80, 0.5)
    f_iter = modeled_curve(t_obs, t, xyz, vel, np.zeros((1, 3)), 120.0, C)[0]
    f_closed = straight_line_curve(t_obs, 120.0, v, d, tc + d / C, C)
    assert np.max(np.abs(f_iter - f_closed)) < 0.01  # 迭代 6 次，误差约 0.003 Hz


def test_naive_model_is_wrong():
    """忽略声音传播时间的"错误做法"，误差远大于测量精度。"""
    t, xyz, vel = _straight_traj(120.0, 1500.0, 1000.0)
    t_obs = np.arange(900, 1100, 0.5)
    good = modeled_curve(t_obs, t, xyz, vel, np.zeros((1, 3)), 130.0, C)[0]
    bad = modeled_curve_naive(t_obs, t, xyz, vel, np.zeros((1, 3)), 130.0, C)[0]
    assert np.max(np.abs(good - bad)) > 5.0  # 差好几 Hz


def test_doppler_limits():
    """远处靠近 / 远离时的频率 = f0·c/(c∓v)。"""
    f_far = straight_line_curve(np.array([-1e5, 1e5]), 100.0, 80.0, 500.0, 0.0, C)
    assert abs(f_far[0] - 100 * C / (C - 80)) < 0.05
    assert abs(f_far[1] - 100 * C / (C + 80)) < 0.05


def test_fit_recovers_parameters():
    rng = np.random.default_rng(1)
    t = np.arange(0, 120, 0.125)
    f = straight_line_curve(t, 140.0, 95.0, 2500.0, 70.0, C) + rng.normal(0, 0.3, t.size)
    r = fit_straight_line(t, f, c=C, n_boot=40)
    assert abs(r.v - 95.0) < 3
    assert abs(r.d - 2500.0) < 250
    assert abs(r.t_cpa - 70.0) < 1.0
    assert r.v_range[0] <= 95.0 <= r.v_range[1] + 1


def test_delayed_cpa():
    v, d_h, h, tc = 90.0, 3000.0, 1200.0, 500.0
    t, xyz, _ = _straight_traj(v, d_h, h, tc)
    t_c, d_c, T, _ = delayed_cpa(t, xyz, np.zeros((1, 3)), C)
    d = np.hypot(d_h, h)
    assert abs(t_c[0] - tc) < 0.1
    assert abs(d_c[0] - d) < 1.0
    assert abs(T[0] - (tc + d / C)) < 0.1


def test_geo_roundtrip_and_grid():
    lat0, lon0 = 40.87, -73.5
    x, y = to_local(np.array([40.9]), np.array([-73.45]), lat0, lon0)
    la, lo = from_local(x, y, lat0, lon0)
    assert abs(la[0] - 40.9) < 1e-9 and abs(lo[0] + 73.45) < 1e-9
    assert abs(np.hypot(x, y)[0] - haversine_m(lat0, lon0, 40.9, -73.45)) < 5
    # 吸附到 200 m 网格后，离原点不超过 200·√2/2 ≈ 141 米（视频里提到的数字）
    rng = np.random.default_rng(0)
    lat = 40 + rng.random(1000)
    lon = -74 + rng.random(1000)
    _, _, lc, oc = snap_to_grid(lat, lon, 200.0)
    assert haversine_m(lat, lon, lc, oc).max() < 145


# ---------------------------------------------------------------------------
# 速度–斜距山谷（VDBand）
# ---------------------------------------------------------------------------

# 测试用小网格（默认网格算一次要几秒）
_VG = np.arange(20.0, 132.0, 4.0)
_DG = np.geomspace(100.0, 20000.0, 70)


def test_curve_invariant_under_joint_scaling_of_v_d_c():
    """(k·v, k·d, k·c) 和 (v, d, c) 是同一条曲线——山谷按声速范围展开的依据。"""
    t = np.linspace(0, 120, 300)
    a = straight_line_curve(t, 130.0, 60.0, 2500.0, 60.0, 340.0)
    for k in (0.95, 1.04):
        b = straight_line_curve(t, 130.0, 60.0 * k, 2500.0 * k, 60.0, 340.0 * k)
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_vd_band_keeps_truth_that_the_box_fit_misses():
    """远处飞过、只描到 CPA 附近一小段：曲线分不清"快而远 / 慢而近"。

    直线拟合的自助法区间很窄而且偏（合成基准里实测到的失败方式），山谷却包含真值，
    同时排除明显不对的组合（同样的速度、斜距差 10 倍）。描线用真值声速 338，拟合用猜的 344。
    """
    rng = np.random.default_rng(3)
    v, d, tc, c_true = 60.0, 4000.0, 40.0, 338.0
    t = np.arange(10.0, 70.0, 0.125)   # CPA 前后各 30 s，远小于 d/v ≈ 67 s
    f = straight_line_curve(t, 150.0, v, d, tc, c_true) + rng.normal(0, 0.5, t.size)
    # 用较紧的容差测形状（默认容差更宽，见 test_vd_band_default_tolerance）
    band = fit_vd_band(t, f, c=344.0, tol=0.3, floor_hz=0.15, v_grid=_VG, d_grid=_DG, max_points=150)
    assert bool(band.contains(v, d))
    assert not bool(band.contains(v, d / 10)) and not bool(band.contains(v, d * 10))
    lo, hi = band.bounds(v)
    assert lo < d < hi and hi / lo < 10
    assert band.f0_lo <= 150.0 <= band.f0_hi
    assert band.rms_min <= band.rms_thr == pytest.approx(band.rms_min + max(0.3 * band.rms_min, 0.15))
    # 不允许的速度查表给 NaN
    assert np.isnan(band.bounds(500.0)[0])


def test_vd_band_is_tight_when_the_curve_is_well_resolved():
    """近处飞过、描线覆盖了整个转折：山谷很窄，接近直线拟合的结果。"""
    rng = np.random.default_rng(4)
    v, d = 70.0, 600.0
    t = np.arange(0.0, 80.0, 0.125)
    f = straight_line_curve(t, 120.0, v, d, 40.0, 343.0) + rng.normal(0, 0.3, t.size)
    band = fit_vd_band(t, f, c=343.0, tol=0.3, floor_hz=0.15, c_range=None, v_grid=_VG, d_grid=_DG,
                       max_points=200)
    assert bool(band.contains(v, d))
    lo, hi = band.bounds(v)
    assert hi / lo < 2.0
    vr = band.v_range
    assert vr[0] > 50 and vr[1] < 95


def test_vd_band_default_tolerance():
    """默认容差（校准值）：不超过最佳的 2 倍、或比最佳多不到 1 Hz，取较宽的；比紧容差的山谷宽、且包含它。"""
    rng = np.random.default_rng(5)
    t = np.arange(0.0, 80.0, 0.125)
    f = straight_line_curve(t, 120.0, 70.0, 900.0, 40.0, 343.0) + rng.normal(0, 0.3, t.size)
    wide = fit_vd_band(t, f, c=343.0, v_grid=_VG, d_grid=_DG, max_points=200)
    tight = fit_vd_band(t, f, c=343.0, tol=0.3, floor_hz=0.15, v_grid=_VG, d_grid=_DG, max_points=200)
    assert wide.rms_thr == pytest.approx(wide.rms_min + max(wide.rms_min, 1.0))
    ok = np.isfinite(tight.d_lo)
    assert np.isfinite(wide.d_lo[ok]).all()
    assert (wide.d_lo[ok] <= tight.d_lo[ok]).all() and (wide.d_hi[ok] >= tight.d_hi[ok]).all()


def test_vd_band_roundtrips_through_json():
    import json

    t = np.arange(0.0, 80.0, 0.25)
    f = straight_line_curve(t, 120.0, 70.0, 900.0, 40.0, 343.0)
    band = fit_vd_band(t, f, c=343.0, v_grid=_VG, d_grid=_DG, max_points=100)
    b2 = VDBand.from_dict(json.loads(json.dumps(band.to_dict())))
    vv = np.linspace(20, 130, 57)
    for x, y in zip(band.bounds(vv), b2.bounds(vv)):
        np.testing.assert_allclose(x, y, rtol=1e-3, equal_nan=True)
    assert b2.c_range == band.c_range and b2.rms_thr == pytest.approx(band.rms_thr, abs=1e-4)


def test_vd_profile_never_reports_unreachable_rms():
    """剖面误差必须是某条直线模型曲线真能达到的值（不能被 t_cpa 的抛物线细化低估）。

    半条曲线（只听到飞机远去的一段，像真实录音里 326–340 s 那条 106→100 Hz 的线）上，
    斜距很小、速度很大的格子曲线接近阶跃，误差随 t_cpa 呈尖 V 形；以前抛物线顶点掉到 0 以下，
    剖面最小值变成 0.000 Hz，山谷整个落在这个假最小值上。逐格用细的 t_cpa 网格暴力求最小值来核对。
    """
    rng = np.random.default_rng(3)
    t = np.arange(326.0, 341.0, 0.125)
    f = straight_line_curve(t, 103.0, 70.0, 2500.0, 333.0, 343.0) + rng.normal(0, 0.3, t.size)
    prof = vd_profile(t, f, 343.0, t_cpa=333.0, v_grid=np.array([40.0, 100.0, 150.0]),
                      d_grid=np.array([30.0, 60.0, 300.0, 2500.0]), max_points=200)
    tcs = prof["t_cpa"] + np.arange(-15.0, 15.0 + 1e-9, 0.002)
    for i, v in enumerate(prof["v"]):
        for k, d in enumerate(prof["d"]):
            g = straight_line_curve(t[None, :], 1.0, v, d, tcs[:, None], 343.0)
            f0 = (g * f).sum(-1) / (g * g).sum(-1)
            brute = np.sqrt((((f0[:, None] * g) - f) ** 2).mean(-1).min())
            assert prof["rms"][i, k] >= brute - 1e-3, (v, d, prof["rms"][i, k], brute)
    assert prof["rms"].min() > 0.2  # 噪声 0.3 Hz：最好的格子也不可能比噪声小很多
