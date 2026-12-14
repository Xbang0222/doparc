"""Regression oracles for irregular trajectories, sparse grid fusion and CUDA dispatch."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from dopgeo.backend import CPU, resolve
from dopgeo.dem import FlatDEM
from dopgeo.geo import haversine_m
from dopgeo.joint import Settings, within_range
from dopgeo.retrieval.batch import BatchInput, prefetch
from dopgeo.retrieval.demo import scene
from dopgeo.retrieval.grid import Grid, GridInputs, Source, _shared_cells, fuse, intersect
from dopgeo.retrieval.search import SearchPlan, evaluate, prepare_grid, retrieve
from dopgeo.retrieval.trace import TraceFrames
from dopgeo.spectral import audio_frames


@pytest.fixture
def sample():
    banks, signals, _, sr, truth = scene()
    cfg = Settings(delay_max_s=0, c=340.0, max_range_m=25000.0)
    frames = [audio_frames(str(i), x, sr, cfg) for i, x in enumerate(signals)]
    plan = SearchPlan(
        grid=Grid(400, 2400),
        stages=((10, 400, 100), (4, 120, 30), (3, 40, 10)),
        low_hz=180,
        high_hz=310,
        boundary_retries=3,
    )
    return banks, frames, FlatDEM(), cfg, plan, truth


def test_prefetch_order_failure_and_no_consumer_work_when_empty():
    for depth in range(5):
        assert list(prefetch(range(7), lambda i: i * i, depth=depth)) == [(i, i * i) for i in range(7)]
        assert not list(prefetch([], lambda v: 1 / 0, depth=depth))
    with pytest.raises(ValueError):
        list(prefetch([1], str, depth=5))
    stream = prefetch([2, 0], lambda i: 12 // i)
    assert next(stream) == (2, 6)
    with pytest.raises(ZeroDivisionError):
        next(stream)


def test_cache_identity_and_holdout_does_not_rerank(sample):
    banks, frames, terrain, cfg, plan, truth = sample
    cached = prepare_grid(banks, frames, terrain, cfg, plan)
    expected = retrieve(banks, frames, terrain, terrain, cfg=cfg, plan=plan, prepared=cached)
    best = expected["ranked"][0]
    assert haversine_m(*truth, best["lat"], best["lon"]) < 250
    for _, held in frames:
        held.P.fill(0)
    result = BatchInput.load(lambda: (banks, frames), plan).predict(terrain, terrain, cfg, plan, CPU)
    assert result["ranked"] == expected["ranked"]
    assert not any(c["supported"] for c in result["checks"])
    assert result["status"] == "inconclusive"
    with pytest.raises(ValueError, match="复用"):
        retrieve(banks, frames, terrain, terrain, cfg=cfg, plan=replace(plan, low_hz=181), prepared=cached)
    raw = GridInputs.prepare(banks, plan.grid)
    with pytest.raises(ValueError, match="预取"):
        intersect(banks[::-1], plan.grid, inputs=raw)
    with pytest.raises(ValueError, match="预取"):
        intersect(banks, Grid(500, 2500), inputs=raw)


def test_periodic_and_broadcast(sample):
    banks, *_ = sample
    bank = replace(banks[0], lon=np.array([179.999, -179.999]), lat=np.zeros(2))
    xyz = bank.xyz(np.array([0, 1]), 0.0, -180.0, 5.0)
    assert xyz.shape == (2, 3)
    assert 100 < xyz[0, 0] < 120 and -120 < xyz[1, 0] < -100
    grid = Grid(400, 1000)
    keys, idx = grid.around(bank.lat, bank.lon)
    assert len(np.intersect1d(keys[idx == 0], keys[idx == 1])) > 0
    lat, lon = grid.decode(keys)
    assert np.all(np.abs(lat) < 0.02) and np.all(np.abs(lon) > 179.98)


def test_exact_fusion_distinct_aircraft_and_ties():
    rng = np.random.default_rng(55021)
    total = 91
    pos = np.arange(total)
    banks = [SimpleNamespace(code=np.array(["a", "b", "a", "c"])), SimpleNamespace(code=np.array(["b", "a", "a", "d"]))]
    for _ in range(4):
        src = [Source(rng.integers(0, 4, 151), rng.integers(0, total, 151)) for _ in banks]
        scores = [rng.integers(0, 4, len(s.cells)).astype(float) for s in src]
        out = fuse(pos, pos, banks, src, scores)
        oracle = {}
        for i, cell in enumerate(src[0].cells):
            for j in np.flatnonzero(src[1].cells == cell):
                if banks[0].code[src[0].ids[i]] != banks[1].code[src[1].ids[j]]:
                    score = 0.5 * (np.log1p(scores[0][i]) + np.log1p(scores[1][j]))
                    oracle[cell] = max(score, oracle.get(cell, -np.inf))
        assert out.lat.tolist() == sorted(oracle)
        np.testing.assert_allclose(out.scores, [oracle[i] for i in sorted(oracle)], rtol=0, atol=1e-14)
        assert np.all(banks[0].code[out.ids[0]] != banks[1].code[out.ids[1]])
    src = [Source(np.arange(4), np.zeros(4, int))] * 2
    tied = fuse(np.zeros(1), np.zeros(1), banks, src, [np.ones(4)] * 2)
    assert [i.item() for i in tied.ids] == [0, 0]


def compare_join(backend, n):
    rng = np.random.default_rng(338)
    for m in (0, n):
        a = rng.integers(-10000, 10000, size=m, dtype=np.int64)
        b = rng.integers(-8000, 9000, size=n + 11, dtype=np.int64)
        values, ids = _shared_cells(a, b, backend)
        expected = np.intersect1d(a, b)
        keys = np.r_[a, b]
        assert ids.shape == keys.shape
        np.testing.assert_array_equal(values, expected)
        np.testing.assert_array_equal(ids, np.where(np.isin(keys, expected), np.searchsorted(expected, keys), -1))


def test_integer_join():
    compare_join(CPU, 193)


def gpu_backend(monkeypatch):
    monkeypatch.delenv("DOPGEO_BACKEND", raising=False)
    gpu = resolve("gpu")
    assert gpu.is_gpu
    return gpu


@pytest.mark.gpu
def test_large_integer_join(monkeypatch):
    compare_join(gpu_backend(monkeypatch), 40000)


@pytest.mark.gpu
def test_range_ragged_and_exact_boundaries(sample):
    from dopgeo.retrieval.coverage import device_mask

    bank = sample[0][0]
    rng = np.random.default_rng(9927)
    first = bank.track(0)
    start = bank.epoch - 3.0
    end = bank.epoch + 27.0
    n = 7651
    ids = rng.integers(0, 2, size=n, dtype=np.int32)
    points = rng.uniform(-26000.0, 26000.0, size=(n, 3))
    bank = replace(bank, length=bank.length - np.array([0, 16]))
    for j, offset in enumerate((0.0, 1e-7, -1e-7)):
        ids[j] = 0
        points[j] = first.P[0] + np.array([(start - first.t[0]) * 340.0 + offset, 0, 0])
        ids[3 + j] = 0
        points[3 + j] = first.P[0] + np.array([0.0, 25000.0 + offset, 0.0])
    for radius in (25000.0, 10535.0, 6100.0):
        expected = np.zeros(len(ids), bool)
        for i in range(2):
            rows = ids == i
            expected[rows] = within_range(
                bank.track(i), points[rows], np.array([start]), np.array([end]), 340.0, radius
            )[:, 0]
        actual = device_mask(bank, ids, points, start, end, 340.0, radius)
        assert expected.any() and not expected.all()
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="编号"):
        device_mask(bank, np.array([2]), points[:1], start, end, 340.0, 25000.0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("motion", "weight", "traced"),
    [
        ("reported", 0.0, False),
        ("reported", 0.35, False),
        ("arrival", 0.0, False),
        ("reported", 0.0, True),
        ("arrival", 0.0, True),
    ],
)
def test_cuda_search_batches(sample, monkeypatch, motion, weight, traced):
    banks, frames, _, cfg, plan, _ = sample
    bank = banks[0]
    gpu = gpu_backend(monkeypatch)
    plan = replace(plan, motion=motion, harmonic_weight=weight, batch=17)
    f = frames[0]
    if traced:
        t = np.linspace(0.25, 31.75, 88)
        f = TraceFrames.from_samples(t, 250.0 - 22 * np.tanh((t - 16.0) / 6), cfg)
    xyz = np.random.default_rng(12).uniform(-500, 500, size=(61, 3))
    ids = np.arange(len(xyz)) % 2
    args = bank, f, ids, xyz, cfg
    cpu = evaluate(*args, plan, CPU)
    small = evaluate(*args, plan, gpu)
    large = evaluate(*args, replace(plan, batch=512), gpu)
    for ref, a, b in zip(cpu, small, large, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(a, ref, rtol=4e-6, atol=5e-6)
