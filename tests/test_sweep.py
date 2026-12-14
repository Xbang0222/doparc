"""同一曲线不同时钟的复用，对照直接计算以及 GPU 分块。"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import synth as sy
from dopgeo import backend
from dopgeo.doppler import modeled_curve, vd_profile
from dopgeo.engine import Track
from dopgeo.score import BrightnessScorer, TraceScorer
from dopgeo.search import SearchConfig
from dopgeo.single import Candidates, score_single
from dopgeo.sweep import Sweep

GPU = backend.Backend("gpu", "gpu", "test")


def _scene():
    traces = sy.scene_traces(hop=0.125, sigma=0.2, half_s=12)
    ev = sy.scene_events(traces)[0]
    spec = sy.scene_spectrogram(traces)
    t = sy.PLANE1.t_ref
    track = Track(*sy.PLANE1.traj(t-200, t+200))
    obs = np.array([[0.0, 0.0, 52.0], [250, 0, 52.0], [300, -300, 52.0]])
    return ev, spec, track, obs


@pytest.mark.parametrize("step", [0.125, 0.25, 1.0])
def test_sweep_agrees_with_brute_force(step):
    ev, _, tr, obs = _scene()
    ev = replace(ev, trace_t=ev.trace_t[::3], trace_f=ev.trace_f[::3])
    trace = TraceScorer(ev, step=step)
    delays = np.arange(0, 3, step)
    plan = Sweep.build(trace, ev.f0, delays, step)
    t = sy.REC_START + np.array([1.25, 2.5, 3.25])
    q = t[:, None, None] + (trace.t - delays[:, None])
    expected = modeled_curve(q.reshape(len(t), -1), tr.t, tr.P, tr.V, obs, ev.f0, 343.0)
    np.testing.assert_array_equal(plan.score(tr, obs, t, 343.0), trace.rms(expected.reshape(q.shape)))
    assert len(plan.offsets) < q.size / len(t)


def test_device_budget(monkeypatch):
    monkeypatch.setenv("DOPGEO_GPU_MEMORY_FRACTION", "0.5")
    assert backend.batch_size(100, 64, available=1000) == 5
    assert backend.batch_size(100, 4, available=1000) == 4
    with pytest.raises(MemoryError):
        backend.batch_size(100, 64, available=100)
    monkeypatch.setenv("DOPGEO_GPU_MEMORY_FRACTION", "1")
    with pytest.raises(ValueError):
        backend.batch_size(100, 1, available=1000)


@pytest.mark.gpu
@pytest.mark.parametrize("traced,fine,tol", [(True, 0, 3), (True, 1, 90), (False, 0, 3)])
def test_cpu_gpu_single(monkeypatch, traced, fine, tol):
    ev, spec, tr, obs = _scene()
    batch = Candidates(tr, obs, pd.DataFrame(dict(T=sy.REC_START+ev.t_cpa+np.arange(len(obs)))))
    tracer = TraceScorer(ev) if traced else None
    cfg = SearchConfig(fine_top_n=fine, single_keep_coarse=True)
    args = (batch, ev, sy.REC_START + ev.t_cpa, tol, cfg, tracer, BrightnessScorer(spec, ev))
    expected = score_single(*args, backend.CPU)
    monkeypatch.setattr("dopgeo.sweep.batch_size", lambda *a: 1)
    monkeypatch.setattr("dopgeo.single.batch_size", lambda *a: 1)
    got = score_single(*args, GPU)
    pd.testing.assert_frame_equal(expected, got, check_exact=True)


@pytest.mark.gpu
def test_vd_profile_gpu():
    ev, _, _, _ = _scene()
    kw = dict(v_grid=np.arange(80, 130, 5), d_grid=np.geomspace(500, 3000, 52), t_cpa=ev.t_cpa)
    cpu = vd_profile(ev.trace_t, ev.trace_f, **kw)
    gpu = vd_profile(ev.trace_t, ev.trace_f, **kw, backend=GPU)
    for k in ["rms", "f0"]:
        np.testing.assert_allclose(cpu[k], gpu[k], rtol=1e-10, atol=1e-9)
