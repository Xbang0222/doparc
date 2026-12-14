"""GPU 后端和 CPU 的对比（需要 NVIDIA GPU + cupy；没有时自动跳过，见 conftest.py）。

GPU 内核按 NumPy 的运算顺序（含成对求和）逐步对应，预期和 CPU **逐位相同**。
这里的断言分两层：
  - 容差（写明数值）：模拟频率 / 描线误差 rms 相对误差 ≤ 1e-12，亮度 ≤ 1e-6，
    δ、f0 比例这类"网格上选出来的值"必须相同；连续优化的位置差 < 0.5 m、声速差 < 0.01 m/s、rms 差 < 1e-9 Hz。
  - 逐位相同（`_exact`）：当前的 NumPy（1.24–2.x 的 pairwise_sum）下成立。将来如果 NumPy 改了求和算法，
    这一层可能失败而容差层仍通过——那时结果只差 1e-15 量级，不影响搜索结论。
"""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from dopgeo import backend, engine, search
from dopgeo.doppler import modeled_curve
from dopgeo.engine import ScoreJob, Track
from dopgeo.geo import haversine_m
from test_engine import (  # noqa: F401 (fixture)
    SG,
    SG_COARSE,
    _install,
    _scfg,
    _start_row,
    make_scene,
    parquet,  # noqa: F401  (pytest fixture)
)

pytestmark = pytest.mark.gpu

TOL = {"rms": 1e-12, "rms1": 1e-12, "rms2": 1e-12, "s1": 1e-6, "s2": 1e-6, "score": 1e-6}
GRID_KEYS = ("delta", "delta_rms", "scale1", "scale2")


@pytest.fixture(scope="module")
def gpu():
    """(GPU 后端, gpu_engine 模块)。conftest 默认设了 DOPGEO_BACKEND=cpu，这里不经过 resolve 直接构造。"""
    from dopgeo import gpu_engine

    p = backend.probe_gpu()
    return backend.Backend("gpu", "gpu", "测试", device=p.get("name"), mem_total=p.get("mem_total")), gpu_engine


def _curvy(track: Track, seed: int) -> Track:
    """给直线航迹加上转弯和高度起伏（让插值的斜率处处不同），速度保持和位置一致。"""
    rng = np.random.default_rng(seed)
    t = track.t - track.t[0]
    a, w = rng.uniform(200, 400), rng.uniform(0.01, 0.03)
    P = track.P.copy()
    P[:, 0] += a * np.sin(w * t)
    P[:, 2] += 30 * np.cos(0.02 * t)
    V = np.gradient(P, axis=0)
    return Track(track.t.copy(), P, V)


@pytest.fixture(scope="module")
def scene():
    tracks, obs, T1, events, scorers, coarse, tracers = make_scene(n_side=40, half_m=900.0)
    tracks = [_curvy(tr, i) for i, tr in enumerate(tracks)]
    return tracks, obs, T1, events, scorers, coarse, tracers


def _compare(got: dict, want: dict, exact: bool):
    assert list(got) == list(want)
    for k in want:
        g, w = np.asarray(got[k]), np.asarray(want[k])
        if exact:
            np.testing.assert_array_equal(g, w, err_msg=k)
        elif k in GRID_KEYS:
            np.testing.assert_array_equal(g, w, err_msg=k)
        else:
            np.testing.assert_allclose(g, w, rtol=TOL[k], atol=0, equal_nan=True, err_msg=k)


def test_model_curve_kernel_bitwise(scene, gpu):
    """模拟曲线（推迟时间迭代 + 插值 + 多普勒公式）：每个值和 NumPy 逐位相同，包括时刻超出航迹两端的外推。"""
    _, gm = gpu
    tracks, obs, T1, events, *_ = scene
    u = np.arange(-500.0, 500.0, 0.05)        # 远超航迹两端：测外推
    for tr, c in zip(tracks, (339.5, 351.25)):
        want = modeled_curve(T1[:200, None] + u[None, :], tr.t, tr.P, tr.V, obs[:200], 123.4, c)
        got = gm.model_curve_points(T1[:200], obs[:200], u, tr, 123.4, c)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("mode", ["trace", "brightness", "coarse"])
@pytest.mark.parametrize("exact", [False, True], ids=["tol", "exact"])
def test_score_jobs_gpu_matches_cpu(scene, gpu, monkeypatch, mode, exact):
    b, gm = gpu
    tracks, obs, T1, events, scorers, coarse, tracers = scene
    ev1, ev2 = events
    sg, sc, tr = {"trace": (SG, scorers, tracers), "brightness": (SG, scorers, None),
                  "coarse": (SG_COARSE, coarse, None)}[mode]
    plan = engine.make_plan(ev1, ev2, sg, ev1.t_cpa, sc, tr)
    n = len(T1)
    jobs = [ScoreJob(tuple(tracks), obs[a:b_], T1[a:b_], c)
            for a, b_, c in ((0, 700, 340.0), (700, 700, 341.0), (700, n, 347.5))]
    jobs.append(ScoreJob((tracks[1], tracks[0]), obs[:300], T1[:300], 344.0))  # 另一对航迹
    # 点数 % 256 == 1：CPU 版最后一块只有 1 个点（求和顺序不同，见 gpu_engine 内核说明）；单点任务同理
    jobs += [ScoreJob(tuple(tracks), obs[:257], T1[:257], 342.0), ScoreJob(tuple(tracks), obs[5:6], T1[5:6], 343.0)]
    monkeypatch.setattr(gm, "_MAX_POINTS", 256)                                # 强制分块、拆开大任务
    got = engine.score_jobs(jobs, plan, b)
    for g, job in zip(got, jobs):
        _compare(g, engine.score_job_cpu(job, plan), exact)


def _gpu_globals(search_globals, b):
    search_globals["backend"] = b
    search_globals["_pid"] = os.getpid()


@pytest.mark.parametrize("fine_top_n", [0, 15])
def test_run_groups_gpu_matches_cpu(monkeypatch, search_globals, parquet, gpu, fine_top_n):  # noqa: F811
    b, _ = gpu
    scfg = _scfg(fine_top_n=fine_top_n, gpu_batch_points=50)
    store, (ev1, ev2) = _install(monkeypatch, parquet, scfg)
    groups = search.group_pairs(search.find_pairs(store, ev1, ev2, scfg, log=lambda *a: None), max_span_s=60.0)
    search_globals["backend"] = backend.CPU   # 参照组一定用 CPU（即使 DOPGEO_BACKEND=gpu 跑全部测试）
    ref, tot_ref = search.run_groups(groups, log=lambda *a: None, workers=1)
    _gpu_globals(search_globals, b)
    got, tot = search.run_groups(groups, log=lambda *a: None, workers=1)
    tot.pop("gpu_score_s")
    assert tot == tot_ref
    pd.testing.assert_frame_equal(got, ref, check_exact=False, rtol=1e-6)
    np.testing.assert_allclose(got["rms"], ref["rms"], rtol=1e-12)


def test_refine_polish_ci_gpu_matches_cpu(monkeypatch, search_globals, parquet, gpu):  # noqa: F811
    """⑧⑨ 整条链路：GPU（攒批 + 齐步走的 Nelder-Mead）和 CPU 的结果。"""
    b, _ = gpu
    scfg = _scfg(c=341.0)
    store, (ev1, ev2) = _install(monkeypatch, parquet, scfg)
    rows = [_start_row(store, scfg, off) for off in ((60.0, -45.0), (-30.0, 80.0), (0.0, 0.0))]
    search_globals["backend"] = backend.CPU
    ref_ref = search.refine_pairs(rows, ev1, ev2, scfg, half_m=150.0, step_m=25.0)
    ref_pol = search.polish_pairs(rows, ev1, ev2, scfg)
    ref_ci = search.confidence_region(ref_pol[0], ev1, ev2, scfg, half_m=100.0, step_m=10.0, c_span=2.0)

    _gpu_globals(search_globals, b)
    got_ref = search.refine_pairs(rows, ev1, ev2, scfg, half_m=150.0, step_m=25.0)
    got_pol = search.polish_pairs(rows, ev1, ev2, scfg)
    got_ci = search.confidence_region(got_pol[0], ev1, ev2, scfg, half_m=100.0, step_m=10.0, c_span=2.0)

    for a, r in zip(got_ref, ref_ref):
        pd.testing.assert_frame_equal(a, r, check_exact=False, rtol=1e-6)
        np.testing.assert_allclose(a["rms"], r["rms"], rtol=1e-12)
    for a, r in zip(got_pol, ref_pol):
        dx = float(haversine_m(a["lat"], a["lon"], r["lat"], r["lon"]))
        assert dx < 0.5 and abs(a["c"] - r["c"]) < 0.01 and abs(a["rms"] - r["rms"]) < 1e-9
    np.testing.assert_allclose(got_ci[0]["rms"], ref_ci[0]["rms"], rtol=1e-9)
    assert abs(got_ci[1]["area_m2"] - ref_ci[1]["area_m2"]) <= 2 * 10.0**2
    # 逐位相同时，整条链路的结果也完全一样
    assert got_pol == ref_pol
    pd.testing.assert_frame_equal(got_ci[0], ref_ci[0])
    assert got_ci[1] == ref_ci[1]


def test_spawned_children_after_gpu_use_compute_on_cpu(monkeypatch, search_globals, parquet, gpu):  # noqa: F811
    """主进程用过 GPU 后启动 CPU 工作进程，比较细化结果。"""
    b, gm = gpu
    scfg = _scfg(c=341.0)
    store, (ev1, ev2) = _install(monkeypatch, parquet, scfg)
    rows = [_start_row(store, scfg, off) for off in ((60.0, -45.0), (-30.0, 80.0))]
    _gpu_globals(search_globals, b)
    got_gpu = search.refine_pairs(rows, ev1, ev2, scfg, half_m=100.0, step_m=25.0)
    assert gm.initialized()
    got_cpu = search.pool_map(search.refine_pair, [(r, ev1, ev2, scfg) for r in rows], workers=2,
                               half_m=100.0, step_m=25.0)
    for a, r in zip(got_cpu, got_gpu):
        pd.testing.assert_frame_equal(a, r, check_exact=False, rtol=1e-6)


def test_setup_uses_gpu_when_requested(monkeypatch, search_globals, parquet, gpu):  # noqa: F811
    monkeypatch.setenv("DOPGEO_BACKEND", "gpu")
    _install(monkeypatch, parquet, replace(_scfg(), backend="auto"))
    assert search_globals["backend"].is_gpu
    assert search._backend() is search_globals["backend"]


def test_single_preparation_in_workers_matches_serial(monkeypatch, search_globals, parquet, gpu):  # noqa: F811
    """子进程只准备几何，主进程打分。输入顺序、CPU 结果以及粗筛保留行都不变。"""
    from types import SimpleNamespace

    import synth as sy

    be, _ = gpu
    cfg = _scfg(fine_top_n=10)
    store, (ev, _) = _install(monkeypatch, parquet, cfg)
    t = sy.REC_START + ev.t_cpa
    ac = list(store.icao).index(sy.PLANE1.icao)
    rows = [SimpleNamespace(ac=ac, tmin=t-40, tmax=t+i) for i in (8, 12, 18)]
    search_globals["backend"] = backend.CPU
    ref = search.run_single_groups(rows, ev, t, 2.0, replace(cfg, workers=1), 8)
    assert all(len(frame) for frame in ref)
    _gpu_globals(search_globals, be)
    got = search.run_single_groups(rows, ev, t, 2.0, replace(cfg, workers=2), 8)
    for a, b in zip(ref, got):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
