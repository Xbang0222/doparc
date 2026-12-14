"""打分引擎重构（engine.py）和计算后端（backend.py）：CPU 上的"结果不变"检查。

1. 新的物理建模（doppler.modeled_curve / delayed_cpa 按分量计算）和旧写法逐位相同；
2. 新的打分引擎和旧版 search.score_points（下面原样保留了一份）逐位相同；
3. GPU 模式下用的"攒批"代码路径（run_groups / refine_pairs / polish_pairs / confidence_region），
   在 CPU 上跑时和原来的逐个计算结果逐位相同——这样没有 GPU 的 CI 也能检查批处理逻辑本身；
4. backend 的解析规则（auto 退回 CPU、gpu 不可用时报错、环境变量覆盖）。

GPU 和 CPU 的对比见 tests/test_gpu.py（需要 GPU）。
"""

from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import synth as sy
from dopgeo import backend, engine, pipeline, search
from dopgeo.doppler import delayed_cpa, modeled_curve
from dopgeo.engine import ScoreJob, Track
from dopgeo.geo import from_local
from dopgeo.score import BrightnessScorer, ScoreGrid, TraceScorer

# ---------------------------------------------------------------------------
# 旧实现（7ad2fb8 原样复制），作为"结果不变"的参照
# ---------------------------------------------------------------------------


def _old_emission_times(t_obs, traj_t, traj_xyz, obs_xyz, c=343.0, n_iter=6):
    obs = np.atleast_2d(obs_xyz)[:, None, :]
    t_obs = np.asarray(t_obs, float)
    if t_obs.ndim == 1:
        t_obs = np.broadcast_to(t_obs, (obs.shape[0], t_obs.size))

    def pos(tq):
        return np.stack([np.interp(tq, traj_t, traj_xyz[:, k]) for k in range(3)], axis=-1)

    t_e = t_obs.copy()
    for _ in range(n_iter):
        p = pos(t_e)
        t_e = t_obs - np.linalg.norm(p - obs, axis=-1) / c
    return t_e, pos(t_e)


def _old_modeled_curve(t_obs, traj_t, traj_xyz, traj_vel, obs_xyz, f0, c=343.0):
    t_e, p = _old_emission_times(t_obs, traj_t, traj_xyz, obs_xyz, c)
    vel = np.stack([np.interp(t_e, traj_t, traj_vel[:, k]) for k in range(3)], axis=-1)
    obs = np.atleast_2d(obs_xyz)[:, None, :]
    rvec = p - obs
    r = np.linalg.norm(rvec, axis=-1)
    v_r = np.sum(vel * rvec, axis=-1) / np.maximum(r, 1e-6)
    return f0 / (1.0 + v_r / c)


def _old_delayed_cpa(traj_t, traj_xyz, obs_xyz, c=343.0):
    obs = np.atleast_2d(obs_xyz)
    d = np.empty((len(obs), len(traj_t)))
    for s in range(0, len(obs), 2000):
        diff = traj_xyz[None, :, :] - obs[s:s + 2000, None, :]
        d[s:s + 2000] = np.sqrt((diff * diff).sum(-1))
    i = np.argmin(d, axis=1)
    K = d.shape[1]
    ii = np.clip(i, 1, K - 2)
    rows = np.arange(len(i))
    y0, y1, y2 = d[rows, ii - 1], d[rows, ii], d[rows, ii + 1]
    denom = y0 - 2 * y1 + y2
    off = np.where(np.abs(denom) > 1e-9, 0.5 * (y0 - y2) / denom, 0.0)
    off = np.clip(off, -1, 1)
    dt = np.diff(traj_t).mean() if K > 1 else 1.0
    t_c = traj_t[ii] + off * dt
    d_c = y1 - 0.25 * (y0 - y2) * off
    at_edge = (i == 0) | (i == K - 1)
    t_c = np.where(at_edge, traj_t[i], t_c)
    d_c = np.where(at_edge, d[rows, i], d_c)
    return t_c, d_c, t_c + d_c / c, i


def _old_brightness(sc: BrightnessScorer, freq, scales):
    F = sc.P.shape[0]
    K = sc.P.shape[1]
    out = np.zeros(freq.shape[:2] + (len(scales),), np.float32)
    kk = np.arange(K)
    for si, s in enumerate(scales):
        acc = np.zeros(freq.shape[:2], np.float32)
        cnt = np.zeros(freq.shape[:2], np.float32)
        for h in sc.ev.harmonics:
            fb = np.rint((freq * (s * h) - sc.f0) / sc.df).astype(np.int64)
            inside = (fb >= 0) & (fb < F)
            vals = sc.P[np.clip(fb, 0, F - 1), kk]
            acc += np.where(inside, vals, 0).sum(-1)
            cnt += inside.sum(-1)
        out[..., si] = acc / np.maximum(cnt, 1)
    return out


def _old_score_points(traj_t, L1, L2, obs, T1, ev1, ev2, c, a1, sg, scorers, tracers):
    """7ad2fb8 的 search.score_points（_event_models / _trace_models / _score_chunk_*）。"""
    D = len(sg.deltas)
    res = {k: [] for k in engine.RESULT_KEYS}
    use_trace = bool(tracers) and "e1" in tracers and "e2" in tracers

    def models(obs, T1):
        out = {}
        for key, (P, V), ev in (("e1", L1, ev1), ("e2", L2, ev2)):
            tk = scorers[key].t
            step = sg.dt_step
            u = np.arange(tk[0] - a1 - sg.dt_max, tk[-1] - a1 + sg.dt_max + step / 2, step)
            f = _old_modeled_curve(T1[:, None] + u[None, :], traj_t[key], P, V, obs, ev.f0, c)
            kk = np.rint((tk - tk[0]) / step).astype(int)
            idx = np.clip(kk[None, :] + (D - 1 - np.arange(D))[:, None], 0, f.shape[1] - 1)
            out[key] = f[:, idx]
        return out

    for s in range(0, len(obs), 256):
        o, t = obs[s:s + 256], T1[s:s + 256]
        mods = models(o, t)
        scales, deltas = sg.scales, sg.deltas
        if use_trace:
            R = {}
            for key, (P, V), ev in (("e1", L1, ev1), ("e2", L2, ev2)):
                ts = tracers[key]
                tt = ts.t
                u = np.arange(tt[0] - a1 - sg.dt_max, tt[-1] - a1 + sg.dt_max + sg.dt_step / 2, sg.dt_step)
                f = _old_modeled_curve(t[:, None] + u[None, :], traj_t[key], P, V, o, ev.f0, c)
                kk = np.rint((tt - tt[0]) / sg.dt_step).astype(int)
                idx = np.clip(kk[None, :] + (D - 1 - np.arange(D))[:, None], 0, f.shape[1] - 1)
                R[key] = ts.rms(f[:, idx])
            jr = R["e1"].argmin(-1)
            r = np.arange(len(jr))
            r1, r2 = R["e1"][r, jr], R["e2"][r, jr]
            res["rms1"].append(r1)
            res["rms2"].append(r2)
            res["rms"].append(np.sqrt((r1 * r1 + r2 * r2) / 2))
            res["delta_rms"].append(deltas[jr])
            B1 = _old_brightness(scorers["e1"], mods["e1"][r, jr][:, None, :], scales)[:, 0]
            B2 = _old_brightness(scorers["e2"], mods["e2"][r, jr][:, None, :], scales)[:, 0]
            s1, s2 = B1.max(-1), B2.max(-1)
            res["s1"].append(s1)
            res["s2"].append(s2)
            res["score"].append(s1 + s2)
            res["delta"].append(deltas[jr])
            res["scale1"].append(scales[B1.argmax(-1)])
            res["scale2"].append(scales[B2.argmax(-1)])
        else:
            B1 = _old_brightness(scorers["e1"], mods["e1"], scales)
            B2 = _old_brightness(scorers["e2"], mods["e2"], scales)
            S1 = B1.max(-1)
            j = S1.argmax(-1)
            r = np.arange(len(j))
            s1 = S1[r, j]
            s2 = B2[r, j].max(-1)
            res["s1"].append(s1)
            res["s2"].append(s2)
            res["score"].append(s1 + s2)
            res["delta"].append(deltas[j])
            res["scale1"].append(scales[B1[r, j].argmax(-1)])
            res["scale2"].append(scales[B2[r, j].argmax(-1)])
            for k in ("rms1", "rms2", "rms", "delta_rms"):
                res[k].append(np.full(len(j), np.nan))
    return {k: np.concatenate(v) for k, v in res.items()}


# ---------------------------------------------------------------------------
# 合成场景：两段航迹 + 一批候选点（tests/synth.py 的场景）
# ---------------------------------------------------------------------------

SG = ScoreGrid(dt_max=3.0, dt_step=0.25, fs_max=0.03, fs_step=0.01)
SG_COARSE = ScoreGrid(dt_max=3.0, dt_step=1.0, fs_max=0.03, fs_step=0.01)


def make_scene(n_side: int = 18, half_m: float = 400.0, c: float = sy.C_TRUE, seed: int = 0):
    """返回 (tracks, obs, T1, events, scorers, coarse_scorers, tracers)。候选点 n_side² 个（> 256，测分块）。"""
    traces = sy.scene_traces(hop=0.125, sigma=0.3, seed=seed)
    events = sy.scene_events(traces)
    spec = sy.scene_spectrogram(traces)
    scorers = {f"e{i + 1}": BrightnessScorer(spec, e) for i, e in enumerate(events)}
    coarse = {f"e{i + 1}": BrightnessScorer(spec, e, frame_step=0.5, freq_tol_bins=3) for i, e in enumerate(events)}
    tracers = {f"e{i + 1}": TraceScorer(e, fs_max=SG.fs_max, step=SG.dt_step) for i, e in enumerate(events)}
    tracks = []
    for plane in (sy.PLANE1, sy.PLANE2):
        t, xyz, vel = plane.traj(plane.t_ref - 400, plane.t_ref + 400)
        tracks.append(Track(t, xyz, vel))
    g = np.linspace(-half_m, half_m, n_side)
    X, Y = np.meshgrid(g, g)
    rng = np.random.default_rng(seed)
    obs = np.c_[X.ravel(), Y.ravel(), sy.GROUND_M + sy.OBS_H + rng.uniform(-20, 20, X.size)]
    T1 = delayed_cpa(tracks[0].t, tracks[0].P, obs, c)[2]
    return tracks, obs, T1, events, scorers, coarse, tracers


@pytest.fixture(scope="module")
def scene():
    return make_scene()


def _assert_same(a: dict, b: dict):
    assert list(a) == list(b)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


# ---------------------------------------------------------------------------
# 1. 物理建模：新写法和旧写法逐位相同
# ---------------------------------------------------------------------------


def test_modeled_curve_bitwise_identical_to_old(scene):
    tracks, obs, T1, events, *_ = scene
    tr = tracks[0]
    u = np.arange(-60.0, 60.0, 0.25)
    t_abs = T1[:, None] + u[None, :]
    new = modeled_curve(t_abs, tr.t, tr.P, tr.V, obs, events[0].f0, 344.3)
    old = _old_modeled_curve(t_abs, tr.t, tr.P, tr.V, obs, events[0].f0, 344.3)
    np.testing.assert_array_equal(new, old)
    # 一维 t_obs（所有听者同一组时刻）也一样；时刻超出航迹两端时按端点外推
    t1d = tr.t[0] + np.linspace(-30, len(tr.t) + 30, 500)
    np.testing.assert_array_equal(modeled_curve(t1d, tr.t, tr.P, tr.V, obs[:5], 100.0),
                                  _old_modeled_curve(t1d, tr.t, tr.P, tr.V, obs[:5], 100.0))


def test_delayed_cpa_bitwise_identical_to_old(scene):
    tracks, obs, *_ = scene
    for tr in tracks:
        for got, want in zip(delayed_cpa(tr.t, tr.P, obs, 341.0), _old_delayed_cpa(tr.t, tr.P, obs, 341.0)):
            np.testing.assert_array_equal(got, want)
    # 最近点落在航迹端点上（航迹只有一小段）
    tr = tracks[0]
    for got, want in zip(delayed_cpa(tr.t[:40], tr.P[:40], obs), _old_delayed_cpa(tr.t[:40], tr.P[:40], obs)):
        np.testing.assert_array_equal(got, want)


def test_brightness_scorer_bitwise_identical_to_old(scene):
    tracks, obs, T1, events, scorers, *_ = scene
    sc = scorers["e1"]
    rng = np.random.default_rng(1)
    freq = events[0].f0 * (1 + rng.normal(0, 0.03, (40, 7, len(sc.t))))
    freq[0, 0, :5] = np.nan       # NaN、超出频谱图范围的频率都要和以前一样处理
    freq[1, 1, :5] = 1e6
    with np.errstate(invalid="ignore"):  # the legacy reference casts NaN directly to an integer
        expected = _old_brightness(sc, freq, SG.scales)
    with np.errstate(invalid="raise"):
        np.testing.assert_array_equal(sc.score(freq, SG.scales), expected)


# ---------------------------------------------------------------------------
# 2. 打分引擎：和旧版 score_points 逐位相同
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["trace", "brightness", "coarse"])
def test_engine_matches_old_score_points(scene, mode):
    tracks, obs, T1, events, scorers, coarse, tracers = scene
    ev1, ev2 = events
    sg, sc, tr = {"trace": (SG, scorers, tracers), "brightness": (SG, scorers, None),
                  "coarse": (SG_COARSE, coarse, None)}[mode]
    a1, c = ev1.t_cpa, 343.7
    plan = engine.make_plan(ev1, ev2, sg, a1, sc, tr)
    assert plan.use_trace == (mode == "trace")
    job = ScoreJob(tuple(tracks), obs, T1, c)
    new = engine.score_jobs([job], plan)[0]
    traj_t = {"e1": tracks[0].t, "e2": tracks[1].t}
    old = _old_score_points(traj_t, (tracks[0].P, tracks[0].V), (tracks[1].P, tracks[1].V), obs, T1,
                            ev1, ev2, c, a1, sg, sc, tr)
    _assert_same(new, old)


def test_score_jobs_batch_equals_one_by_one(scene):
    """很多任务（不同声速、不同点数，含空任务）一起算 = 一个个算。"""
    tracks, obs, T1, events, scorers, _, tracers = scene
    plan = engine.make_plan(*events, SG, events[0].t_cpa, scorers, tracers)
    jobs = [ScoreJob(tuple(tracks), obs[a:b], T1[a:b], c)
            for a, b, c in ((0, 10, 340.0), (10, 10, 341.0), (10, 300, 345.5), (300, 324, 350.0))]
    batch = engine.score_jobs(jobs, plan)
    for job, res in zip(jobs, batch):
        _assert_same(res, engine.score_job_cpu(job, plan))
    assert len(batch[1]["rms"]) == 0


# ---------------------------------------------------------------------------
# 3. GPU 模式的"攒批"代码路径（在 CPU 上算）和逐个计算逐位相同
# ---------------------------------------------------------------------------


def _scfg(**kw):
    base = search.SearchConfig(c=sy.C_TRUE, obs_height_m=sy.OBS_H, workers=1, grid_m=200.0,
                               score_grid=SG, coarse_grid=SG_COARSE)
    return replace(base, **kw)


@pytest.fixture(scope="module")
def parquet(tmp_path_factory):
    return sy.write_parquet(tmp_path_factory.mktemp("engine") / "flights.parquet", sy.scene_frames())


def _install(monkeypatch, parquet, scfg):
    traces = sy.scene_traces(hop=0.125, sigma=0.3, seed=0)
    events = sy.scene_events(traces)
    monkeypatch.setattr(pipeline, "_spectrogram_for", lambda cfg, evs: sy.scene_spectrogram(traces))
    cfg = {"adsb": {"parquet": parquet}, "dem": {"flat_m": sy.GROUND_M}, "audio": {}}
    store, _ = pipeline._setup(cfg, events, scfg, log=lambda *a: None)
    return store, events


class _FakeBatchBackend:
    """让 search 走 GPU 模式的攒批代码路径，但打分仍用 CPU（engine.score_jobs 看 is_gpu）。"""
    is_gpu = False


def _start_row(store, scfg, offset):
    obs = np.array([[offset[0], offset[1], sy.GROUND_M + scfg.obs_height_m]])
    T = [float(delayed_cpa(*p.traj(p.t_ref - 600, p.t_ref + 600)[:2], obs, scfg.c)[2][0])
         for p in (sy.PLANE1, sy.PLANE2)]
    lat, lon = from_local(offset[0], offset[1], sy.OBS_LAT, sy.OBS_LON)
    ac = {str(icao): i for i, icao in enumerate(store.icao)}
    return SimpleNamespace(lat=float(lat), lon=float(lon), T1=T[0], T2=T[1], ac1=ac[sy.PLANE1.icao],
                           ac2=ac[sy.PLANE2.icao], icao1=sy.PLANE1.icao, icao2=sy.PLANE2.icao)


@pytest.mark.parametrize("fine_top_n", [0, 15])
def test_run_groups_batched_path_identical(monkeypatch, search_globals, parquet, fine_top_n):
    scfg = _scfg(fine_top_n=fine_top_n, gpu_batch_points=40)   # 批很小：要攒好几批、跨组
    store, (ev1, ev2) = _install(monkeypatch, parquet, scfg)
    groups = search.group_pairs(search.find_pairs(store, ev1, ev2, scfg, log=lambda *a: None),
                                max_span_s=60.0)
    assert len(groups) >= 2
    search_globals["backend"] = backend.CPU   # 参照组一定用 CPU（即使 DOPGEO_BACKEND=gpu 跑全部测试）
    ref, tot_ref = search.run_groups(groups, log=lambda *a: None, workers=1)
    monkeypatch.setattr(search, "_backend", lambda: _FakeBatchBackend())
    got, tot = search.run_groups(groups, log=lambda *a: None, workers=1)
    assert tot.pop("gpu_score_s") >= 0
    assert tot == tot_ref
    assert len(ref) > 0 and ref["rms"].notna().any()
    pd.testing.assert_frame_equal(got, ref)


def test_spawned_search_and_geometry_return_the_same_groups(monkeypatch, search_globals, parquet):
    from functools import partial

    from dopgeo import worker_arrays

    # Exercise mapped reads on the smallest scene. Short invalid groups also
    # force the parallel branch without multiplying the actual score workload.
    monkeypatch.setattr(worker_arrays, "stage_columns", partial(worker_arrays.stage_columns, threshold=1))
    cfg = _scfg(gpu_batch_points=40)
    store, (a, b) = _install(monkeypatch, parquet, cfg)
    search_globals["backend"] = backend.CPU
    groups = search.group_pairs(search.find_pairs(store, a, b, cfg, log=lambda *args: None))
    invalid = groups.iloc[[0]].copy()
    invalid[["t1min", "t1max"]] -= 86400
    tasks = pd.concat([groups, *[invalid] * 51], ignore_index=True)
    expected, counters = search.run_groups(tasks, workers=1)
    assert not expected.empty
    for geometry in (False, True):
        if geometry:
            monkeypatch.setattr(search, "_backend", lambda: _FakeBatchBackend())
        actual, totals = search.run_groups(tasks, workers=2)
        totals.pop("gpu_score_s", None)
        assert counters == totals
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_spawned_refinement_matches_serial(monkeypatch, search_globals, parquet):
    cfg = _scfg()
    store, (a, b) = _install(monkeypatch, parquet, cfg)
    search_globals["backend"] = backend.CPU
    rows = [_start_row(store, cfg, off) for off in ((60.0, -45.0), (-30.0, 80.0))]
    tasks = [(r, a, b, cfg) for r in rows]
    opts = dict(half_m=100.0, step_m=25.0)
    expected = search.pool_map(search.refine_pair, tasks, workers=1, **opts)
    actual = search.pool_map(search.refine_pair, tasks, workers=2, **opts)
    for left, right in zip(expected, actual, strict=True):
        pd.testing.assert_frame_equal(left, right, check_exact=True)


def test_refine_polish_ci_batched_paths_identical(monkeypatch, search_globals, parquet):
    scfg = _scfg(c=341.0)
    store, (ev1, ev2) = _install(monkeypatch, parquet, scfg)
    rows = [_start_row(store, scfg, off) for off in ((60.0, -45.0), (-30.0, 80.0), (0.0, 0.0))]
    bad = SimpleNamespace(**{**vars(rows[0]), "T1": rows[0].T1 + 50_000})  # 航迹缺失 → 空表 / None
    rows_all = rows + [bad]
    search_globals["backend"] = backend.CPU
    ref_ref = search.refine_pairs(rows_all, ev1, ev2, scfg, half_m=150.0, step_m=25.0)
    ref_pol = search.polish_pairs(rows_all, ev1, ev2, scfg)
    ref_ci = search.confidence_region(ref_pol[0], ev1, ev2, scfg, half_m=60.0, step_m=10.0, c_span=2.0)

    monkeypatch.setattr(search, "_backend", lambda: _FakeBatchBackend())
    got_ref = search.refine_pairs(rows_all, ev1, ev2, scfg, half_m=150.0, step_m=25.0)
    got_pol = search.polish_pairs(rows_all, ev1, ev2, scfg)
    got_ci = search.confidence_region(got_pol[0], ev1, ev2, scfg, half_m=60.0, step_m=10.0, c_span=2.0)

    assert len(got_ref[-1]) == 0 and got_pol[-1] is None
    for a, b in zip(got_ref, ref_ref):
        pd.testing.assert_frame_equal(a, b)
    assert got_pol == ref_pol                      # 齐步走的 Nelder-Mead 每一步都和单独跑一样
    assert {r["nfev"] for r in got_pol[:3]} != {0}
    pd.testing.assert_frame_equal(got_ci[0], ref_ci[0])
    assert got_ci[1] == ref_ci[1]


def test_lockstep_runs_batches_and_propagates_errors():
    seen = []

    def run_batch(req):
        seen.append(sorted(req))
        if any(v == "boom" for v in req.values()):
            raise ValueError("boom")
        return {i: v * 2 for i, v in req.items()}

    lock = search._Lockstep(3, run_batch)
    out = {}

    def work(i, n):
        try:
            out[i] = [lock.call(i, k) for k in range(n)]
        finally:
            lock.leave()

    ts = [threading.Thread(target=work, args=(i, n)) for i, n in enumerate((3, 1, 2))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert out == {0: [0, 2, 4], 1: [0], 2: [0, 2]}
    assert seen == [[0, 1, 2], [0, 2], [0]]          # 每一批都等所有还在跑的线程

    lock = search._Lockstep(2, run_batch)
    errs = []

    def work2(i, v):
        try:
            lock.call(i, v)
        except RuntimeError as e:
            errs.append(type(e.__cause__))
        finally:
            lock.leave()

    ts = [threading.Thread(target=work2, args=(0, 1)), threading.Thread(target=work2, args=(1, "boom"))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=10)
    assert errs == [ValueError, ValueError]           # 两个线程都收到错误，没有谁卡住


def test_child_processes_never_use_gpu(search_globals):
    """_backend()：只有设置后端的那个进程用 GPU；进程号不同的子进程一律用 CPU。"""
    gpu = backend.Backend("gpu", "gpu", "测试")
    search._init_globals(backend=gpu)
    assert search._backend() is gpu
    search_globals["_pid"] = -1
    assert search._backend() is None
    search._init_globals(backend=backend.CPU)
    assert search._backend() is None


# ---------------------------------------------------------------------------
# 4. 后端解析
# ---------------------------------------------------------------------------


def test_backend_resolution(monkeypatch):
    monkeypatch.delenv("DOPGEO_BACKEND", raising=False)
    monkeypatch.setattr(backend, "probe_gpu", lambda: {"ok": False, "reason": "没有显卡"})
    assert backend.resolve("cpu").name == "cpu"
    b = backend.resolve("auto")
    assert b.name == "cpu" and "没有显卡" in b.reason and not b.is_gpu
    with pytest.raises(RuntimeError, match="没有显卡"):
        backend.resolve("gpu")
    with pytest.raises(ValueError):
        backend.resolve("tpu")
    monkeypatch.setattr(backend, "probe_gpu", lambda: {"ok": True, "name": "Fake L4", "mem_total": 24 << 30,
                                                      "cupy": "14.0"})
    b = backend.resolve("auto")
    assert b.is_gpu and b.device == "Fake L4" and b.info == {"cupy": "14.0"}
    assert "Fake L4" in b.describe() and b.to_dict()["name"] == "gpu"
    monkeypatch.setenv("DOPGEO_BACKEND", "cpu")          # 环境变量优先于配置
    assert backend.resolve("gpu").name == "cpu"


def test_probe_without_cupy(monkeypatch):
    monkeypatch.setattr(backend, "_probe_cache", None)
    monkeypatch.setattr(backend.importlib.util, "find_spec", lambda name: None)
    p = backend.probe_gpu()
    assert p["ok"] is False and "cupy" in p["reason"]


def test_search_config_backend_and_summary(monkeypatch, search_globals, parquet):
    """[search] backend 能写进配置；实际后端记进 _G 和 provenance（summary.json）。"""
    scfg = pipeline.build_search_config({"backend": "cpu", "gpu_batch_points": 1000})
    assert scfg.backend == "cpu" and scfg.gpu_batch_points == 1000
    monkeypatch.delenv("DOPGEO_BACKEND", raising=False)
    _install(monkeypatch, parquet, replace(_scfg(), backend="cpu"))
    assert search_globals["backend"].name == "cpu"
    prov = pipeline.provenance({}, 0.0)
    assert prov["backend"]["name"] == "cpu" and prov["backend"]["requested"] == "cpu"


# ---------------------------------------------------------------------------
# 5. 漏斗提速（④ 近距离预筛、⑥ 静音过滤）：判定和旧算法完全相同
# ---------------------------------------------------------------------------


def _old_near(cx, cy, qx, qy, thr):
    near = np.zeros(len(cx), bool)
    for s in range(0, len(cx), 4096):
        dd = np.hypot(cx[s:s + 4096, None] - qx[None, :], cy[s:s + 4096, None] - qy[None, :])
        near[s:s + 4096] = dd.min(1) <= thr
    return near


def test_near_mask_matches_bruteforce():
    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, 300)
    qx, qy = 8000 * t - 4000, 3000 * np.sin(4 * t)
    cx, cy = rng.uniform(-12000, 12000, 20000), rng.uniform(-12000, 12000, 20000)
    thr = 7200.0
    # 正好落在阈值上、远一个 ulp 的点（KD 树的舍入和 hypot 不同，必须走精确判定）。
    # 放在折线起点 (-4000, 0) 的西边，最近的就是起点，距离正好 7200 / 多一点点
    edge_x = np.array([qx[0] - thr, np.nextafter(qx[0] - thr, -np.inf), qx[-1] + thr])
    cx = np.r_[cx, edge_x]
    cy = np.r_[cy, qy[0], qy[0], qy[-1]]
    got = search._near_mask(cx, cy, qx, qy, thr)
    np.testing.assert_array_equal(got, _old_near(cx, cy, qx, qy, thr))
    assert got[-3] and not got[-2]
    assert not search._near_mask(cx, cy, qx[:0], qy[:0], thr).any()


def _old_silence(store, obs_lat, obs_lon, obs_z, lat0, lon0, x, y, T1, T2, cfg):
    from dopgeo.geo import haversine_m

    ok = np.ones(len(x), bool)
    if not cfg.silence or len(x) == 0:
        return ok
    t_a = float(T1.min() + cfg.silence_margin_s - 30)
    t_b = float(T2.max() - cfg.silence_margin_s + 5)
    if t_b <= t_a:
        return ok
    lat_c, lon_c = float(np.mean(obs_lat)), float(np.mean(obs_lon))
    rad = float(np.max(haversine_m(obs_lat, obs_lon, lat_c, lon_c))) + cfg.silence_radius_m
    segs = [L for a in store.aircraft_near(t_a, t_b, lat_c, lon_c, rad) for L in store.segments(int(a), t_a, t_b)]
    for L in segs:
        P, _ = search._leg_xyz(L, lat0, lon0)
        for s in range(0, len(x), 1000):
            sl = slice(s, s + 1000)
            if not ok[sl].any():
                continue
            dx = P[None, :, 0] - x[sl, None]
            dy = P[None, :, 1] - y[sl, None]
            dz = P[None, :, 2] - obs_z[sl, None]
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            arr = L.t[None, :] + r / cfg.c
            bad = ((r < cfg.silence_radius_m) & (dz < cfg.silence_max_agl_m)
                   & (arr > T1[sl, None] + cfg.silence_margin_s) & (arr < T2[sl, None] - cfg.silence_margin_s))
            ok[sl] &= ~bad.any(1)
    return ok


def test_silence_mask_matches_old(tmp_path):
    """好几架"吵"飞机（不同距离、高度、时间），一大片候选点：新旧静音过滤的判定逐点相同。"""
    from dopgeo.geo import to_local
    from dopgeo.store import FlightStore

    loud = [sy.Plane("f00f00", sy.REC_START + 560, 0.0, 0.0, 0.0, 60.0, sy.GROUND_M + 300),
            sy.Plane("f00f01", sy.REC_START + 300, 2500.0, -3000.0, 45.0, 70.0, sy.GROUND_M + 1500),
            sy.Plane("f00f02", sy.REC_START + 900, -1800.0, 800.0, 300.0, 50.0, sy.GROUND_M + 3200),
            sy.Plane("f00f03", sy.REC_START + 1030, 600.0, 200.0, 90.0, 80.0, sy.GROUND_M + 200)]
    path = sy.write_parquet(tmp_path / "loud.parquet",
                            sy.scene_frames() + [sy.adsb_frame(p, *sy.SCENE_SPAN) for p in loud])
    store = FlightStore(path)
    rng = np.random.default_rng(5)
    n = 2500
    x, y = rng.uniform(-5000, 5000, n), rng.uniform(-5000, 5000, n)
    lat, lon = from_local(x, y, sy.OBS_LAT, sy.OBS_LON)
    x, y = to_local(lat, lon, sy.OBS_LAT, sy.OBS_LON)
    z = sy.GROUND_M + sy.OBS_H + rng.uniform(0, 400, n)
    T1 = sy.REC_START + 106.0 + rng.uniform(-30, 30, n)
    T2 = T1 + 918.0 + rng.uniform(-8, 8, n)
    for cfg in (_scfg(), _scfg(silence_radius_m=3500.0, silence_max_agl_m=1000.0, silence_margin_s=60.0)):
        new = search._silence_mask(store, lat, lon, z, sy.OBS_LAT, sy.OBS_LON, x, y, T1, T2, cfg)
        old = _old_silence(store, lat, lon, z, sy.OBS_LAT, sy.OBS_LON, x, y, T1, T2, cfg)
        np.testing.assert_array_equal(new, old)
        assert 0 < (~new).sum() < n          # 确实有被排除的点，也有通过的点
