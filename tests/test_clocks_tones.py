"""Scientific invariants for automatic curves, common clocks and multi-event assignment."""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from dopgeo.dem import FlatDEM
from dopgeo.geo import haversine_m
from dopgeo.joint import Settings
from dopgeo.retrieval import search
from dopgeo.retrieval.clock import Clip, ClockPlan, search_clock
from dopgeo.retrieval.demo import scene
from dopgeo.retrieval.grid import Grid, Source, fuse, intersect
from dopgeo.retrieval.search import SearchPlan, retrieve
from dopgeo.retrieval.selection import choose
from dopgeo.retrieval.trace import TraceFrames
from dopgeo.spectral import audio_frames
from dopgeo.tones import _path, survey, trace_tones


@pytest.fixture()
def context():
    banks, signals, _, sr, truth = scene()
    cfg = Settings(delay_max_s=0, c=340.0, max_range_m=25000.0)
    frames = [audio_frames(str(i), x, sr, cfg) for i, x in enumerate(signals)]
    plan = SearchPlan(
        grid=Grid(500, 2000),
        stages=((12, 500, 100), (5, 150, 25), (3, 40, 10)),
        low_hz=200,
        high_hz=290,
        boundary_retries=2,
    )
    return banks, frames, cfg, plan, truth


def test_moving_tone_and_training_boundaries(context):
    _, frames, _, _, _ = context
    train, held = frames[0]
    curves = survey(train)
    ridge, info = curves[0]
    assert ridge.fall > 0.12 and ridge.continuity >= 0.66
    assert info["curve_quality"] > 2 and info["fit"]["relative_rms"] < 0.04
    before = TraceFrames.automatic(frames[0])
    held.P[:] = 0
    after = TraceFrames.automatic(frames[0])
    np.testing.assert_array_equal(before.f, after.f)
    assert before.measured == after.measured
    train.P[:] = 0
    assert trace_tones(train)[0].quality == 0


def test_two_moving_tones_in_broadband_noise():
    sr = 8000
    t = np.arange(30 * sr) / sr
    rng = np.random.default_rng(232)
    x = 0.35 * np.sin(2 * np.pi * (255 * t - 1.2 * t**2)) + 0.24 * np.sin(2 * np.pi * (840 * t - 4 * t**2))
    x += 0.65 * rng.normal(size=len(t)) + 0.6 * np.cos(2 * np.pi * 166 * t)
    cfg = Settings(delay_max_s=0)
    a, b = audio_frames("a", x, sr, cfg)
    tracks = trace_tones(a)
    assert len(tracks) == 2
    low, high = sorted(tracks, key=lambda r: np.median(r.hz))
    for r, expected in ((low, 255 - 2.4 * a.t), (high, 840 - 8 * a.t)):
        assert np.median(np.abs(r.hz - expected)) < 4 and r.continuity > 0.75
    enhanced, check = audio_frames("a", x, sr, cfg, transform="coherent")
    assert enhanced.P.shape == a.P.shape and np.isfinite(enhanced.P).all()
    np.testing.assert_array_equal(b.P, check.P)
    with pytest.raises(ValueError):
        trace_tones(b)
    with pytest.raises(ValueError):
        trace_tones(a, limit=0)


def test_known_slope_has_no_wrapped_predecessors():
    scores = np.zeros((50, 10), dtype=np.float32)
    truth = 45 - 5 * np.arange(10)
    scores[truth, np.arange(10)] = 12
    np.testing.assert_array_equal(_path(scores), truth)


def test_training_only_shared_lag_refines_and_checks_once(context, monkeypatch):
    banks, frames, cfg, plan, truth = context
    clips = [Clip(str(i), b.epoch + 7, b.duration, f) for i, (b, f) in enumerate(zip(banks, frames, strict=True))]
    calls = []
    real = search._validate

    def validate(*args):
        calls.append(True)
        return real(*args)

    monkeypatch.setattr(search, "_validate", validate)

    def loader(items, lag):
        return [replace(bank, epoch=c.epoch - lag) for bank, c in zip(banks, items, strict=True)]

    out = search_clock(clips, loader, FlatDEM(), FlatDEM(), cfg=cfg, plan=plan, clock=ClockPlan(3, 11, 2, 1))
    # A loud, clipped brightness field has several *identical* peaks. Reporting
    # the earliest maximum as the true delay would be a precision error.
    assert len(calls) == 1 and out["lag_s"] is None and out["candidate"] is None
    assert "time_ambiguous" in out["reasons"] and 7 in out["plausible_lags_s"]
    assert len(out["plausible_lags_s"]) > 1
    assert len(out["clock_trials"]) == len({t["lag_s"] for t in out["clock_trials"]})
    assert {t["phase"] for t in out["clock_trials"]} == {"coarse", "fine"}
    for _, held in frames:
        held.P.fill(0)
    other = search_clock(clips, loader, FlatDEM(), FlatDEM(), cfg=cfg, plan=plan, clock=ClockPlan(3, 11, 2, 1), depth=0)
    assert out["lag_s"] == other["lag_s"] and out["clock_trials"] == other["clock_trials"]
    assert other["candidate"] is None
    with pytest.raises(ValueError, match="同一个时钟"):
        search_clock(clips, lambda a, b: banks, FlatDEM(), FlatDEM(), cfg=cfg, plan=plan)
    with pytest.raises(ValueError, match="重叠"):
        search_clock([clips[0], replace(clips[0], name="b")], loader, FlatDEM(), FlatDEM(), cfg=cfg, plan=plan)


def test_multi_intersection_and_consistent_lock(context):
    banks, frames, cfg, plan, truth = context
    four = banks + [replace(b, code=np.char.add(b.code, "_2")) for b in banks]
    allframes = frames * 2
    result = retrieve(four, allframes, FlatDEM(), FlatDEM(), cfg=replace(cfg, min_events=3), plan=plan, groups=True)
    assert len(result["checks"]) == 4 and len({r["track"] for r in result["checks"]}) == 4
    assert len(result["flight_groups"]) == 1
    assert haversine_m(*truth, result["ranked"][0]["lat"], result["ranked"][0]["lon"]) < 150
    result = retrieve(banks * 2, allframes, FlatDEM(), FlatDEM(), cfg=cfg, plan=plan)
    assert result["reasons"] == ["no_coverage"]
    fourth = replace(banks[1], lat=np.full(2, 40.0))
    lat, lon, sources = intersect(four[:3] + [fourth], plan.grid)
    assert len(lat) == len(lon) == sum(len(s.cells) for s in sources) == 0


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_multievent_assignment_agrees_with_exhaustive_products(n):
    rng = np.random.default_rng(n)
    for _ in range(10):
        banks = [SimpleNamespace(code=rng.integers(n + 1, size=4).astype(str)) for _ in range(n)]
        src = [Source(np.arange(4), np.zeros(4, dtype=int)) for _ in banks]
        scores = [rng.random(4) for _ in banks]
        expected = max(
            (
                sum(np.log1p(scores[k][i]) for k, i in enumerate(indices)) / n
                for indices in product(range(4), repeat=n)
                if len({banks[k].code[i] for k, i in enumerate(indices)}) == n
            ),
            default=None,
        )
        rank = fuse(np.array([1.0]), np.array([2.0]), banks, src, scores)
        if expected is None:
            assert len(rank) == 0
        else:
            assert len(rank) == 1 and rank.scores[0] == pytest.approx(expected)
            assert len({b.code[ids[0]] for b, ids in zip(banks, rank.ids, strict=True)}) == n


def test_screening_choices_and_clock_bounds():
    values = np.array([0.1, 0.8, 0.8, 0.1, 0.9, 0.9, 0.2])
    choice = choose(values, 7 * 40000, seconds=10)
    assert choice.start_s == 20 and choice.detected and choice.consecutive == 2
    assert not choose(np.zeros(2), 80000).detected
    for params in ((0, 1, 2, 1), (5, 3, 1, 1), (0, 10, 5, 2), (0, 10, 1, 0)):
        with pytest.raises(ValueError):
            ClockPlan(*params)


def test_common_lag_disentangled_from_position_by_reverse_passes(context):
    """Mirror the original paths about the receiver. Time is unchanged but velocity reverses."""
    cfg, plan = context[2:4]
    originals, signals, _, sr, truth = scene()
    rng = np.random.default_rng(942)
    clips = []
    source = []
    for i in range(4):
        b = originals[i % 2]
        x = signals[i % 2] + 5 * rng.normal(size=len(signals[i % 2]))
        if i >= 2:
            path = b.table.copy()
            path[:, 0] += 200
            path[:, 1:3] = [320.0, -200.0] - path[:, 1:3]
            path[:, 4:6] *= -1
            b = replace(b, table=path, code=np.char.add(b.code, "r"), epoch=b.epoch + 200)
        source.append(b)
        clips.append(Clip(str(i), b.epoch + 7, b.duration, audio_frames(str(i), x, sr, cfg)))

    def load(items, lag):
        return [replace(b, epoch=c.epoch - lag) for b, c in zip(source, items, strict=True)]

    out = search_clock(
        clips, load, FlatDEM(), FlatDEM(), cfg=replace(cfg, min_events=3), plan=plan, clock=ClockPlan(0, 15, 5, 1)
    )
    assert out["lag_s"] == 7, out["clock_trials"]
    top = out["ranked"][0]
    assert haversine_m(*truth, top["lat"], top["lon"]) < 100
    assert len({c["track"] for c in out["checks"] if c["supported"]}) >= 3
