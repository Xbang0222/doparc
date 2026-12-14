"""Offline scientific controls and recovery cases for the Colab campaign."""

from __future__ import annotations

import hashlib
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dopgeo.joint import Settings
from dopgeo.spectral import audio_frames, tonal_power


def test_continuous_midnight_and_fingerprints(tmp_path):
    from experiments.field import window_index as window
    from experiments.us50 import cache

    root = tmp_path
    days = root / "days"
    days.mkdir()
    (root / "input").mkdir()
    inp = root / "input/queries.json"
    midnight = 1704067200
    queries = [[dict(epoch=midnight - 15, duration_s=30), dict(epoch=midnight + 30, duration_s=30)]]
    inp.write_text(json.dumps(queries))
    todo = window.windows(queries, continuous=True)
    assert set(todo) == {"2023-12-31", "2024-01-01"}
    assert all(window.covered_dates(t) == ["2023-12-31", "2024-01-01"] for t in todo.values())
    for d, offsets in zip(sorted(todo), ([-500, -140, -1], [2, 410, 3600, 4900]), strict=True):
        table = pa.table({"icao": ["abc123"] * len(offsets), "t": midnight + np.asarray(offsets, dtype=float)})
        pq.write_table(table, days / f"{d}.parquet")
        pq.write_table(pa.table({"icao": ["abc123"], "reg": ["sample"]}), days / f"{d}_aircraft.parquet")
        (days / f"{d}.json").write_text(json.dumps({"points": len(offsets)}))
    assert not window.build(root, continuous=True, workers=2, reuse=True)
    out = root / "compact"
    assert window.build(root, continuous=True, workers=2, reuse=True)
    corrupt = out / "2024-01-01.parquet"
    expected = corrupt.read_bytes()
    corrupt.write_bytes(b"0" * len(expected))
    assert not window.build(root, continuous=True, workers=2, reuse=True)
    assert corrupt.read_bytes() == expected
    assert not window.build(root, continuous=True, clock_pad=5, reuse=True)
    assert not window.build(root, continuous=True, reuse=True)
    (days / "2023-12-31.json").write_text(json.dumps({"points": 3, "updated": True}))
    assert not window.build(root, continuous=True, reuse=True)
    assert window.build(root, continuous=True, reuse=True)
    assert cache.continuous_index(out, inp)
    early = pq.read_table(out / "2023-12-31.parquet")["t"].to_numpy() - midnight
    late = pq.read_table(out / "2024-01-01.parquet")["t"].to_numpy() - midnight
    np.testing.assert_array_equal(early, [-140, -1, 2, 3600])
    np.testing.assert_array_equal(late, [-1, 2, 3600])
    assert pq.read_table(out / "2023-12-31_aircraft.parquet").num_rows == 1
    (out / "legacy.json").write_text("{}")
    with pytest.raises(ValueError, match="混合"):
        cache.continuous_index(out, inp)
    (out / "legacy.json").unlink()
    inp.write_text("[]")
    with pytest.raises(ValueError, match="不一致"):
        cache.continuous_index(out, inp)
    with pytest.raises(ValueError, match="为空"):
        window.build(root, continuous=True)


def test_wait_for_complete_input_before_publish(tmp_path):
    from experiments.field import window_index as w

    with pytest.raises(ValueError, match="为空"):
        w.windows([])
    path = tmp_path / "queries.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="为空"):
        importlib.import_module("experiments.us50.cache").continuous_index(tmp_path / "missing", path)
    for dt in (0, -1, np.nan):
        with pytest.raises(ValueError, match="无效"):
            w.windows([[dict(epoch=1704067200.0, duration_s=dt)]], continuous=True)


def test_second_builder_is_excluded_and_lock_released(tmp_path):
    fcntl = pytest.importorskip("fcntl")
    from experiments.field import window_index as w

    with (tmp_path / ".compact.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="已有任务"):
            w.build(tmp_path)
    # A stale empty lock file has no effect after process cleanup.
    with pytest.raises(FileNotFoundError):
        w.build(tmp_path)


def test_vireo_refetch_on_bad_cache_and_skip_incomplete(tmp_path, monkeypatch):
    from experiments.regional import vireo_fetch as v

    x = np.arange(240000, dtype=np.float32)
    a = dict(status="complete", offset=2, sha256=hashlib.sha256(x).hexdigest())
    for bad in ({}, dict(status="complete"), dict(a, status="unknown"), a):
        assert not v._cached(tmp_path, bad)
    assert v._cached(tmp_path, dict(status="incomplete"))
    path = tmp_path / "2.npy"
    np.save(path, x)
    assert v._cached(tmp_path, a)
    np.save(path, -x)
    assert not v._cached(tmp_path, a)
    path.write_bytes(b"broken")
    assert not v._cached(tmp_path, a)
    readme = b"public sample"
    (tmp_path / "README.md").write_bytes(readme)
    monkeypatch.setattr(v, "README_MD5", hashlib.md5(readme, usedforsecurity=False).hexdigest())
    record = SimpleNamespace(header_offset=2, CRC=7, filename="clip", compress_size=12)
    monkeypatch.setattr(v, "members", lambda *_: [record])
    monkeypatch.setattr(v, "blocks", lambda catalog: [catalog])
    calls = []
    monkeypatch.setattr(v, "slice_bytes", lambda *a: calls.append(a) or b"ok")
    monkeypatch.setattr(v, "decode", lambda *_: ("complete", x))
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "2.json").write_text('{"offset":')
    v.fetch(tmp_path, workers=1)
    v.fetch(tmp_path, workers=1)
    assert len(calls) == 1 and v._cached(clips, a)
    record.CRC = 8
    with pytest.raises(ValueError, match="不一致"):
        v.fetch(tmp_path, workers=1)


def test_ambient_selection_and_assisted_window_bounds():
    from experiments.regional import by_station as b

    rows = [dict(name=str(i), epoch=i * 60, curve_quality=2.0) for i in range(13)]
    chosen = b.choose(rows[::-1])
    assert [r["epoch"] for r in chosen] == list(range(0, 720, 120))
    with pytest.raises(ValueError):
        b.choose(rows[:9])
    from experiments.regional import arctic as arc

    e = {"epoch": 1704067200}
    passes = [dict(closest_approach_utc="2024-01-01T00:00:30Z", slant_distance_m=3400.0)]
    assert arc.centre(e, passes, 60 * 8000) == 25 * 8000
    assert arc.centre(e, passes, 32 * 8000) == 2 * 8000
    passes[0].update(closest_approach_utc="2024-01-01T00:00:00Z", slant_distance_m=170.0)
    assert arc.centre(e, passes, 32 * 8000) == 0


@pytest.mark.parametrize("n", [8191, 8192])
def test_phase_control_preserves_spectral_magnitudes(n):
    from experiments.us50 import injection as inj

    rng = np.random.default_rng(17)
    x = rng.standard_normal(n)
    y = inj.surrogate(x, rng)
    np.testing.assert_allclose(np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y)), atol=1.0e-9)
    assert abs(np.corrcoef(x, y)[0, 1]) < 0.08
    with pytest.raises(ValueError):
        inj.normalize(np.ones(20))


def test_emitter_independent_of_velocity_and_known_clock():
    from experiments.us50 import injection as inj

    t = np.arange(-4.0, 15.0)
    tr = SimpleNamespace(t=t, P=np.column_stack([np.zeros(len(t)), np.zeros(len(t)), 680.0 + 34.0 * t]))
    wave, coverage = inj.emit(tr, 0.0, np.zeros(3), 80000, 8000, 220.0)
    assert coverage == 1
    peak = np.argmax(abs(np.fft.rfft(wave))) / 10
    assert peak == pytest.approx(200.0, abs=0.1)
    assert np.mean(wave**2) == pytest.approx(1.0)


def test_emitter_separates_sound_speed_and_frequency_drift():
    from experiments.us50 import injection as inj

    t = np.arange(-5.0, 15.0)
    tr = SimpleNamespace(t=t, P=np.column_stack([52 * t, np.zeros_like(t), np.full_like(t, 810.0)]))
    args = (tr, 0.0, np.zeros(3), 80000, 8000, 220.0)
    modes = {(d, c): inj.emit(*args, drift=d, sound_speed=c)[0] for d in (True, False) for c in (340.0, 343.0)}
    np.testing.assert_array_equal(modes[False, 340], inj.emit(*args)[0])
    np.testing.assert_array_equal(modes[True, 343], inj.emit(*args, drift=True)[0])
    assert len({a.tobytes() for a in modes.values()}) == 4
    for bad in (0, -340, np.inf, np.nan):
        with pytest.raises(ValueError, match="声速"):
            inj.emit(*args, sound_speed=bad)


def test_bright_tone_headroom_and_isolated_validation():
    cfg = Settings(c=340, max_range_m=25000, delay_max_s=0)
    t = np.arange(12 * 8000) / 8000
    x = np.sin(2 * np.pi * (320 * t - 5 * t * t))
    base, held = audio_frames("q", x, 8000, cfg)
    assert base.P.max() == 20
    for method in ("softcap", "partials", "adaptive", "uncapped"):
        first, last = audio_frames("q", x, 8000, cfg, transform=method)
        assert first.P.max() > 20 and np.isfinite(first.P).all()
        np.testing.assert_array_equal(last.P, held.P)
        y = x.copy()
        y[:8000] = 0.25
        y[-8000:] = 0.25
        other, _ = audio_frames("q", y, 8000, cfg, transform=method)
        np.testing.assert_array_equal(other.P, first.P)
    with pytest.raises(ValueError):
        tonal_power(np.zeros((2, 3)), np.ones((3, 2)), 25.0, 1.0)


def test_spectral_gate_is_a_noop_without_saturation():
    cfg = Settings(c=340, max_range_m=25000, delay_max_s=0)
    x = np.random.default_rng(967).normal(size=12 * 8000)
    base, held = audio_frames("q", x, 8000, cfg)
    assert (base.P.max(axis=0) >= 20).mean() < 0.75
    gate, check = audio_frames("q", x, 8000, cfg, transform="adaptive")
    np.testing.assert_array_equal(gate.P, base.P)
    np.testing.assert_array_equal(check.P, held.P)
    unclipped, _ = audio_frames("q", x, 8000, cfg, transform="uncapped")
    np.testing.assert_array_equal(np.minimum(unclipped.P, 20), base.P)


@pytest.mark.parametrize("start,expected", [(0, 0), (99, 0), (350, 50), (700, 400), (1000, 400)])
def test_longer_context_contains_original_samples(start, expected):
    from experiments.regional import context_length as ctx

    off = ctx.expand_bounds(1300, start, 10)
    assert off == expected
    assert 0 <= start - off <= 600
    assert (off / 10) + (start - off) / 10 == pytest.approx(start / 10)
    for n, s in ((899, 0), (1300, -1), (1300, 1001)):
        with pytest.raises(ValueError):
            ctx.expand_bounds(n, s, 10)


def test_prepare_freezes_waveform_and_clock_independently(tmp_path):
    from experiments.regional import common

    wave = np.zeros(10 * common.SR, dtype=np.float32)

    def store(root, t, seconds=10):
        row = [(("site",), epoch, wave, {"detected": False}) for epoch in (110.0, t)]
        common.prepare(root, [row], credits="example", extra={}, defer_reference=True, seconds=seconds)

    store(tmp_path, 120)
    store(tmp_path, 120)
    assert not (tmp_path / "key/reference.json").exists()
    q = json.loads((tmp_path / "input/queries.json").read_bytes())
    assert q[0][1] == dict(name="event_002", duration_s=10.0, epoch=120)
    with pytest.raises(ValueError, match="不覆盖"):
        store(tmp_path, 121)
    with pytest.raises(ValueError, match="重叠"):
        store(tmp_path / "other", 119)
    with pytest.raises(ValueError, match="整秒"):
        store(tmp_path / "bad", 120, 10.0)
    wave[0] = 1
    with pytest.raises(ValueError, match="波形"):
        store(tmp_path, 120)


def test_near_field_license_time_and_distinct_recordings():
    from experiments.regional import propeller as p

    meta = dict(
        title="Solar Eclipse · ESID #0003",
        license=dict(id="cc-by-4.0"),
        creators=[dict(name="Example")],
        description="Latitude: 41.0 Longitude: -90.0 Time &amp; Date Settings: by chime (More information",
    )
    doc = dict(metadata=meta, id=1, created="2024", doi="example")
    assert p.parse(doc)["site"] == "3"
    meta["license"]["id"] = "other"
    assert p.parse(doc) is None
    meta["license"]["id"] = "cc-by-4.0"
    meta["description"] = meta["description"].replace("chime", "unspecified")
    assert p.parse(doc) is None
    a = dict(
        ground_status=False,
        aircraft_category="L1P",
        ground_speed_m_s=37,
        slant_distance_m=1500,
        delta=360,
        closest_approach_utc="2024-04-08T13:00:00Z",
        pass_id=1,
        aircraft_hash="one",
    )
    b = dict(a, closest_approach_utc="2024-04-08T13:04:00Z", pass_id=2, aircraft_hash="two")
    assert p.eligible(a) and p.eligible(b)
    assert not p.eligible(dict(a, ground_status=True))
    assert not p.eligible(dict(a, slant_distance_m=1501))
    assert list(p.combinations([b, a]))[0][1] == (a, b)
    for bad in (
        dict(b, aircraft_hash="one"),
        dict(b, closest_approach_utc="2024-04-08T13:03:59Z"),
        dict(b, closest_approach_utc="2024-04-09T13:04:00Z"),
    ):
        assert list(p.combinations([a, bad])) == []


def test_near_field_selection_blind_and_stable(monkeypatch):
    from experiments.regional import propeller as p

    monkeypatch.setattr(p, "stats", lambda x: dict(curve_quality=float(x[0]), quality=3))
    x = np.zeros(180 * p.RATE)
    x[30 * p.RATE] = 1
    x[75 * p.RATE] = 1
    center, peak = p.select_windows(x)
    assert (center[0], peak[0]) == (60, 30)
    with pytest.raises(ValueError):
        p.select_windows(x[:-1])


def test_simulated_field_pair_identity_and_snr():
    from experiments.regional import park_injection as inj

    def item(name, i, d):
        return dict(code=name, index=i, distance=d)

    a = item("a", 0, 2)
    b = item("b", 1, 4)
    c = item("c", 2, 7)
    assert inj.select([a, b], [a, c]) == (b, a)
    with pytest.raises(ValueError):
        inj.select([a], [a])
    t = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
    x = np.sin(t)
    fixed = inj.normalize(np.cos(2 * t))
    varying = inj.normalize(np.cos(3 * t))
    waves = inj.mix(x, fixed, varying, 5)
    np.testing.assert_array_equal(waves["original"], x)
    np.testing.assert_array_equal(waves["clean"], fixed)
    for name, snr in inj.LEVELS.items():
        delta = waves[name] - inj.normalize(x)
        assert 10 * np.log10(np.mean(delta**2)) == pytest.approx(snr)
    np.testing.assert_array_equal(waves["phase"], inj.mix(x, fixed, varying, 5)["phase"])


def test_regional_prior_does_not_change_grid_or_track_ids():
    from experiments.regional import park_area as mod

    pts = [[33.0, 179.999], [60.0, -179.995], [33.0, 23.0]]
    area = mod.centers(pts, 321)
    np.testing.assert_array_equal(area, mod.centers(pts, 321))
    assert all(mod.inside(*pt, c) for pt, c in zip(pts, area, strict=True))
    assert not np.any(np.isclose(area, np.asarray(pts), atol=1e-6, rtol=0))
    center = area[0]
    assert not mod.inside(35.0, 90.0, center)
    geo = mod.PLAN.grid
    bank = SimpleNamespace(lat=np.array([39.0, 33.0, 33.0]), lon=np.array([80.0, 179.999, -179.995]))
    data = mod.regional_inputs([bank, bank], geo, center)
    keys, ids = geo.around(bank.lat, bank.lon)
    m = mod.inside(*geo.decode(keys), center)
    for k, i in data.raw:
        assert set(i) == {1, 2}
        np.testing.assert_array_equal(k, keys[m])
        np.testing.assert_array_equal(i, ids[m])


def test_carrier_training_isolated_from_both_ends_and_silence():
    from dopgeo.retrieval.carrier import measure

    sr = 8000
    t = np.arange(30 * sr) / sr
    x = np.sin(2 * np.pi * (410 * t - 1.5 * t**2))
    altered = x.copy()
    altered[(t <= 4) | (t >= 26)] = 50
    a, b = [measure(signal, sr, Settings()) for signal in (x, altered)]
    np.testing.assert_array_equal(a.f, b.f)
    np.testing.assert_array_equal(a.keep, b.keep)
    assert not a.hold.any() and a.keep.sum() > 40
    assert a.measured["quality"] > 2
    np.testing.assert_allclose(a.f[a.keep], 410 - 3 * a.t[a.keep], atol=0.25)
    mute = measure(np.zeros_like(x), sr, Settings())
    assert mute.measured["quality"] == mute.measured["supported_frames"] == 0


def test_retrieval_attrition_and_replay_guard():
    from experiments.us50 import retention as r

    rows = dict(matched=2, error_m=999, accepted=False, stages=[])
    assert r.classify(rows) == "hit_but_withheld"
    assert r.classify(dict(rows, matched=1)) == "not_in_coarse_grid"
    assert r.classify(dict(rows, matched=1, stages=[dict(correct=True, correct_survives=False)])) == "pruned_0"
    raw = dict(
        dataset="test",
        seed=3,
        nulls=4,
        diagnostic=True,
        simulated_waveforms=True,
        clips=[],
        summary={},
        groups=[dict(pair=1, paired=True, same=True, tests={"real": dict(hits=1)})],
    )
    other = json.loads(json.dumps(raw))
    other["groups"][0]["tests"]["real"]["stages"] = []
    r.check_replay(raw, other)
    other["groups"][0]["tests"]["real"]["hits"] = 2
    with pytest.raises(ValueError):
        r.check_replay(raw, other)


def test_display_preserves_failed_and_wrong_clock_denominators():
    show = importlib.import_module("experiments.overview").summarize
    a = dict(pair=1, accepted=False, error_m=1000, matched=2, same_site=True)
    b = dict(pair=2, accepted=True, error_m=180, matched=1, same_site=True)
    c = dict(pair=3, accepted=False, error_m=None, matched=0, same_site=True)
    d = dict(pair=4, accepted=True, error_m=None, matched=0, same_site=False)
    metrics = show("test", "example", [a, b, c, d], [a, b, c, d], expected=2)
    assert (metrics["hit"], metrics["assigned"], metrics["n"], metrics["total"]) == (2, 1, 3, 4)
    assert (metrics["missing"], metrics["passed_hit"], metrics["other"], metrics["wrong"]) == (1, 0, 2, 2)
    with pytest.raises(ValueError):
        show("test", "example", [a, b], [b, a])


def test_expanded_clock_covers_midnight_and_control():
    from experiments.field import window_index as w

    epoch = 1704067200
    items = [[dict(epoch=epoch, duration_s=60)]]
    raw = w.windows(items, continuous=True, clock_pad=30)
    intervals = raw["2024-01-01"]
    assert [(a - epoch, b - epoch) for a, b in intervals] == [(-170, 155), (3430, 3755)]
    for v in [True, -1, 0.1, 3601]:
        with pytest.raises(ValueError):
            w.windows(items, continuous=True, clock_pad=v)
    with pytest.raises(ValueError):
        w.windows(items, clock_pad=30)


def test_template_validation_never_overlaps_after_any_shift():
    from experiments.regional import template_audit as audit

    train, check = audit.TRAIN[1], audit.HOLD[1]
    assert train.shape == check.shape == (61, 45)
    assert np.min(np.abs(np.unique(train)[:, None] - np.unique(check))) >= 4
    for relative, source in (audit.TRAIN, audit.HOLD):
        np.testing.assert_array_equal(source * 0.25 + 0.25, np.take_along_axis(audit.STAMPS, relative, axis=1))
    wave = np.random.default_rng(1).standard_normal(180 * audit.SR)
    fit = audit.observe(wave)[0]
    for k in np.unique(check):
        wave[k * 2000 : k * 2000 + 4000] = 0
    masked = audit.observe(wave)[0]
    np.testing.assert_array_equal(fit[np.unique(train)], masked[np.unique(train)])
    assert not np.array_equal(fit[np.unique(check)], masked[np.unique(check)])


def test_template_shift_is_shared_and_ties_get_no_credit():
    from experiments.regional import template_audit as t

    a = np.arange(61, dtype=float)
    b = -3 * a
    c = np.ones(61, dtype=bool)
    s = t.compare((a, a, c), (b, b, c))
    assert s["shared"]["shift"] == s["fixed"]["shift"] == 0
    assert s["transfer"]["shift"] == 30 and s["transfer"]["check"] == b[-1]
    assert t.rank([s["shared"], s["shared"]], 0, "fit") == 2


def test_clock_audit_checks_zero_offset_all_stages_and_winner():
    from experiments.regional import grade_clock as g

    prior = {x: 100.0 - abs(x - 4) for x in g.CLOCK.initial()}
    trials = [dict(phase="coarse", lag_s=x, score=v) for x, v in prior.items()]
    trials.extend(dict(phase="fine", lag_s=x, score=100.0 - abs(x - 4)) for x in g.CLOCK.refine(prior))
    assert g.check_trials(trials, 96.0, 4) == 0
    for data, v, idx in [(trials, 96.0, 5), (trials, 95.0, 4), (trials[:-1], 96.0, 4), (trials[1:], 96.0, 4)]:
        with pytest.raises(ValueError):
            g.check_trials(data, v, idx)


def test_parallel_and_standalone_spectra_are_the_same():
    from dopgeo.retrieval.profiles import profile, waveform_frames
    from dopgeo.retrieval.trace import TraceFrames

    cfg = Settings()
    t = np.arange(10 * 8000) / 8000
    x = np.sin(2 * np.pi * (340 * t - 4 * t**2))
    baseline = waveform_frames("v1", "ex", x, 8000, cfg)
    for method in ("dense", "motion", "carrier-path"):
        other = waveform_frames(method, "ex", x, 8000, cfg)
        if method == "carrier-path":
            assert isinstance(other, TraceFrames)
            other = other.power_frames
        for a, b in zip(baseline, other, strict=True):
            np.testing.assert_array_equal(a.P, b.P)
    assert profile("motion") == profile("carrier-path") != profile("v1")
    with pytest.raises(KeyError):
        waveform_frames("typo", "ex", x, 8000, cfg)
    with pytest.raises(ValueError):
        waveform_frames("trace", "ex", x, 8000, cfg)


def test_ranker_uses_original_day_for_shared_clock(monkeypatch):
    from scripts import rank_worker as worker

    r = object.__new__(worker.Runtime)
    r.continuous = True
    r.cfg = Settings()
    r.queries = [[{"epoch": 1704067200}]]
    r.stores = {"2024-01-01": ("original", None)}
    monkeypatch.setattr(worker, "time_slice", lambda store, t, span, **kw: (store, t, span))
    clip = worker.Clip("clip", 1704067200.0, 30.0, None)
    assert r.banks(1, [clip], 30) == [("original", 1704067170, 30.0)]
    with pytest.raises(ValueError):
        r.banks(1, [clip, clip], 30)


def test_same_scene_mixes_and_nulls():
    from experiments.regional import paired as p

    rng = np.random.default_rng(105)
    xs, clean, phase, drift = [p.normalize(v) for v in rng.normal(size=(4, 4000))]
    waves = p.combine(xs, clean, phase, drift)
    assert tuple(waves) == p.CONDITIONS
    np.testing.assert_array_equal(waves["original"], xs)
    np.testing.assert_array_equal(waves["phase"], phase)
    for key, base, expected in (
        ("minus5", phase, -5),
        ("minus15", phase, -15),
        ("drift", phase, -15),
        ("mix", xs, -15),
    ):
        assert 10 * np.log10(np.mean((waves[key] - base) ** 2)) == pytest.approx(expected)
    with pytest.raises(ValueError):
        p.combine(xs, clean, phase[:-1], drift)


def test_same_scene_accuracy_requires_position_and_both_identities():
    from experiments.regional import paired as p

    guess = dict(accepted=True, supported=2, ids=["x", "y"])

    def f(d=5.0, truth=None, mode="utc", wave="clean"):
        return p.grade(guess, d, truth or guess["ids"], mode, wave)

    assert f(1000)["joint"]
    assert not f(1001)["joint"]
    assert f(1001)["wrong_pass"]
    assert not f(truth=["y", "x"])["joint"]
    assert f(truth=["x", "z"])["wrong_pass"]
    assert f(None)["wrong_pass"]
    assert not f(wave="original")["wrong_pass"]
    assert f(wave="phase")["wrong_pass"]
    for wave in p.CONDITIONS:
        assert f(mode="control", wave=wave)["wrong_pass"]
        assert f(mode="control", wave=wave)["joint"] is None
    assert f(wave="original")["both"] is None


def test_interpolated_emission_keeps_knots_and_matches_radial_motion():
    from experiments.regional import path_replay as e

    times = np.array([-5.0, 1.103, 6.0])
    xyz = np.column_stack((760.0 + 42.0 * times, np.zeros((3, 2))))
    t, p = e.fill(times, xyz)
    assert np.max(np.diff(t)) <= 0.0100000001
    np.testing.assert_array_equal(p[np.searchsorted(t, times)], xyz)
    with pytest.raises(ValueError):
        e.fill(times[::-1], xyz)
    with pytest.raises(ValueError):
        e.fill(times, xyz, 0)
    centers = np.arange(0.25, 3, 0.25)
    for dense in (False, True):
        x, f = e.generate(times, xyz, 200.0, centers, dense=dense, n=e.SR * 3)
        assert x.shape == (e.SR * 3,)
        assert np.std(x) == pytest.approx(1)
        np.testing.assert_allclose(f, 200.0 / (1.0 + 42.0 / e.CFG.c), atol=1e-9)
    with pytest.raises(ValueError):
        e.generate(times, xyz, 200.0, centers, dense=True)


def test_ideal_line_preserves_holdout_and_rejects_shifted_frames():
    from experiments.regional import path_replay as e

    t = np.arange(e.SR * 20) / e.SR
    x = np.sin(2 * np.pi * (230 * t - t * t))
    carrier = e.waveform_frames("carrier-path", "test", x, e.SR, e.CFG)
    line = 230 - 2 * carrier.t
    perfect = e.ideal(carrier, carrier.t, line)
    assert perfect.keep.all() and not perfect.hold.any()
    assert perfect.measured is carrier.measured and perfect.power_frames is carrier.power_frames
    assert perfect.coverage == carrier.coverage
    line[0] = 12.0
    assert perfect.f[0] != 12.0
    with pytest.raises(ValueError):
        e.ideal(carrier, carrier.t + 0.25, line)
    with pytest.raises(ValueError):
        e.ideal(carrier, carrier.t, line * np.nan)


def test_waveform_controls_do_not_grant_ground_truth_to_unlabelled_cases():
    from experiments.regional import path_replay as e

    assert e.variants("ideal-fine", False) == []
    assert e.variants("carrier", False) == ["original"]
    assert e.variants("ideal", True) == ["knots", "dense"]
    assert e.configuration("carrier-fine").grid.spacing == 500
    assert e.token(["a", "b"]) != e.token(["b", "a"]) and e.token(["ab", "c"]) != e.token(["a", "bc"])
    assert len(e.conditions(dict(entries={}), 1)) == 3
    with pytest.raises(ValueError):
        e.conditions(dict(entries={"event_001": {}}), 1)
    v = dict(site=1, near=True, both=None, joint=None, accepted=False, wrong_pass=False)
    assert e.summarize([v], 1)["joint"] is None
    with pytest.raises(ValueError):
        e.summarize([v, v], 2)
