"""锁住"GPU 和 CPU 逐位一致"所依赖的 NumPy 求和顺序（纯 CPU，不需要 GPU）。

gpu_engine 的内核照抄了 NumPy `x.sum(-1)` 的求和顺序（docs/06-架构.md §9.3 第 4 条）：
CPU 版的 `f[:, idx]` 在一块里有多个点时是"依次相加"，只有 1 个点时是"成对求和"；
描线模式选中 δ 上的亮度（`(m, 1, K)` 连续数组）总是成对求和。

tests/test_gpu.py 的逐位测试只在有 GPU 的机器上跑，没有 GPU 的 CI 发现不了 NumPy 的变化。
这里用 NumPy 模拟内核的求和规则，和 `TraceScorer.rms` / `BrightnessScorer.score` 逐位比较。
**升级 NumPy 后这里如果失败**，说明 NumPy 改了求和方式，GPU 内核（gpu_engine.py 的 np_sum）要跟着改，
否则 GPU 和 CPU 会在最后一位上不同（差别在 1e-15 量级，不影响结论，但逐位复现就没了）。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import synth as sy
from dopgeo import engine
from dopgeo.doppler import delayed_cpa, modeled_curve
from dopgeo.engine import Track
from dopgeo.score import BrightnessScorer, ScoreGrid, TraceScorer

SG = ScoreGrid(dt_max=3.0, dt_step=0.25, fs_max=0.03, fs_step=0.01)
C = 345.0

# ---------------------------------------------------------------------------
# 内核求和规则的 NumPy 模拟（对应 gpu_engine.py 的 np_sum）
# ---------------------------------------------------------------------------


def _pw_block(A, a, n):
    """NumPy pairwise_sum 的叶子：少于 8 个数从 -0.0 依次加；否则 8 个累加器展开再两两合并。"""
    if n < 8:
        res = np.full(A.shape[0], -0.0, A.dtype)
        for i in range(n):
            res = res + A[:, a + i]
        return res
    r = [A[:, a + j].copy() for j in range(8)]
    i = 8
    while i < n - (n % 8):
        for j in range(8):
            r[j] = r[j] + A[:, a + i + j]
        i += 8
    res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    while i < n:
        res = res + A[:, a + i]
        i += 1
    return res


def _pw_sum(A, a, n):
    if n <= 128:
        return _pw_block(A, a, n)
    n2 = n // 2
    n2 -= n2 % 8
    return _pw_sum(A, a, n2) + _pw_sum(A, a + n2, n - n2)


def _np_sum(A, pairwise: bool):
    """A: (R, K) → (R,)。pairwise=True：0 + 成对求和；False：从 0 依次相加。"""
    if pairwise:
        return np.zeros(A.shape[0], A.dtype) + _pw_sum(A, 0, A.shape[1])
    acc = np.zeros(A.shape[0], A.dtype)
    for k in range(A.shape[1]):
        acc = acc + A[:, k]
    return acc


def _emu_trace(freq, ts: TraceScorer, pw_rows):
    """模拟描线误差内核。freq: (m, D, K)；pw_rows: (m,) 每个点用不用成对求和。"""
    m, D, K = freq.shape
    X = np.ascontiguousarray(freq).reshape(m * D, K)
    p = np.repeat(pw_rows, D)
    out = np.empty(m * D)
    for flag in (False, True):
        sel = p == flag
        if not sel.any():
            continue
        x = X[sel]
        num = _np_sum(x * ts.f, flag)
        den = _np_sum(x * x, flag)
        s = num / np.maximum(den, 1e-9)
        s = np.minimum(np.maximum(s, 1 - ts.fs_max), 1 + ts.fs_max)
        r = x * s[:, None] - ts.f
        out[sel] = np.sqrt(_np_sum(r * r, flag) / float(K))
    return out.reshape(m, D)


def _emu_bright(freq, sc: BrightnessScorer, scales, pw_rows):
    """模拟亮度内核（float32 累加）。freq: (m, D, K)。"""
    m, D, K = freq.shape
    F = sc.P.shape[0]
    X = np.ascontiguousarray(freq).reshape(m * D, K)
    p = np.repeat(pw_rows, D)
    out = np.zeros((m * D, len(scales)), np.float32)
    for si, s in enumerate(scales):
        acc = np.zeros(m * D, np.float32)
        cnt = np.zeros(m * D, np.float32)
        for h in sc.ev.harmonics:
            v = np.rint((X * (s * h) - sc.f0) / sc.df)
            inside = (v >= 0) & (v < F)
            j = np.clip(np.nan_to_num(v, nan=0, posinf=0, neginf=0), 0, F - 1).astype(np.int64)
            vals = np.where(inside, sc.P[j, np.arange(K)], np.float32(0)).astype(np.float32)
            tot = np.zeros(m * D, np.float32)
            for flag in (False, True):
                sel = p == flag
                if sel.any():
                    tot[sel] = _np_sum(vals[sel], flag)
            acc = acc + tot
            cnt = cnt + inside.sum(-1).astype(np.float32)
        out[:, si] = acc / np.maximum(cnt, np.float32(1))
    return out.reshape(m, D, len(scales))


# ---------------------------------------------------------------------------
# 场景
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scene():
    traces = sy.scene_traces(hop=0.125, sigma=0.3, seed=0)
    events = sy.scene_events(traces)
    spec = sy.scene_spectrogram(traces)
    scorers = {f"e{i + 1}": BrightnessScorer(spec, e) for i, e in enumerate(events)}
    tracers = {f"e{i + 1}": TraceScorer(e, fs_max=SG.fs_max, step=SG.dt_step) for i, e in enumerate(events)}
    plan = engine.make_plan(events[0], events[1], SG, events[0].t_cpa, scorers, tracers)
    t, xyz, vel = sy.PLANE1.traj(sy.PLANE1.t_ref - 400, sy.PLANE1.t_ref + 400)
    track = Track(t, xyz, vel)
    rng = np.random.default_rng(0)
    n = 256
    obs = np.c_[rng.uniform(-900, 900, n), rng.uniform(-900, 900, n),
                sy.GROUND_M + sy.OBS_H + rng.uniform(-20, 20, n)]
    T1 = delayed_cpa(track.t, track.P, obs, C)[2]
    return dict(spec=spec, events=events, plan=plan, track=track, obs=obs, T1=T1)


def _model(sc, m, u, idx):
    tr, ep = sc["track"], sc["plan"].events[0]
    f = modeled_curve(sc["T1"][:m, None] + u[None, :], tr.t, tr.P, tr.V, sc["obs"][:m], ep.f0, C)
    return f[:, idx]   # 花式索引：和 CPU 引擎里一样的数组排列


@pytest.mark.parametrize("m", [1, 2, 3, 7, 256])
def test_trace_rms_sum_order(scene, m):
    ep = scene["plan"].events[0]
    fi = _model(scene, m, ep.u_t, ep.idx_t)
    assert fi.shape[2] > 128   # 帧数超过 128，才会走到成对求和的递归分支
    expect = _emu_trace(fi, ep.tracer, np.full(m, m == 1))
    assert np.array_equal(ep.tracer.rms(fi), expect)


@pytest.mark.parametrize("m", [1, 2, 3, 7, 256])
def test_brightness_sum_order(scene, m):
    ep, scales = scene["plan"].events[0], scene["plan"].scales
    fbi = _model(scene, m, ep.u_b, ep.idx_b)
    # 全网格（亮度模式）：多个点依次相加，1 个点成对求和
    assert np.array_equal(ep.scorer.score(fbi, scales), _emu_bright(fbi, ep.scorer, scales, np.full(m, m == 1)))
    # 描线模式选中 δ 上的亮度：(m, 1, K) 连续数组，总是成对求和
    sel = fbi[:, 0, :].copy()[:, None, :]
    assert np.array_equal(ep.scorer.score(sel, scales), _emu_bright(sel, ep.scorer, scales, np.ones(m, bool)))


@pytest.mark.parametrize("m", [1, 2, 256])
def test_brightness_sum_order_harmonics(scene, m):
    """多个谐波（含 0.5 倍）：每个谐波各自求和再相加，和内核一致。"""
    ev = replace(scene["events"][0], harmonics=[1.0, 2.0, 0.5])
    sc = BrightnessScorer(scene["spec"], ev)
    D = len(SG.deltas)
    rng = np.random.default_rng(2)
    base = ev.f0 * (1 + rng.normal(0, 0.02, (m, 400)))
    idx = np.clip(np.arange(len(sc.t))[None, :] + (D - 1 - np.arange(D))[:, None], 0, 399)
    f = base[:, idx]
    assert np.array_equal(sc.score(f, SG.scales), _emu_bright(f, sc, SG.scales, np.full(m, m == 1)))
