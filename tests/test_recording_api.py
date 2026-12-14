"""Cross-interface and anonymisation tests. All waveforms and flights are synthetic."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from importlib import import_module

import numpy as np
import pytest
from scipy.io.wavfile import write

import synth as sy
from dopgeo.api import Area, ClockPlan, analyze, options, recording_schema
from dopgeo.cli import main
from dopgeo.dem import FlatDEM
from dopgeo.geo import haversine_m
from dopgeo.retrieval.demo import scene
from dopgeo.retrieval.regional import points
from dopgeo.screening import SR

media = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="需要 FFmpeg")


def test_options_and_validation(tmp_path):
    assert options() == dict(clock=ClockPlan(), near=None)
    assert options(near=(3, 5)) == dict(clock=ClockPlan(-2, 2, step=1, fine=0.5), near=Area(3, 5))
    assert options(live=True)["clock"] == ClockPlan(0, 60)
    assert options(near=(3, 4), lag=(-3, 3), radius_km=2)["near"].radius_m == 2000
    for kw in (
        dict(near=(1, 1), radius_km=25.1),
        dict(live=True, lag=(-1, 1)),
        dict(radius_km=3),
        dict(near=(90, 1)),
        dict(near=(np.nan, 9)),
        dict(near=(2, 181)),
        dict(near=(0, 0), radius_km=0),
    ):
        with pytest.raises(ValueError):
            options(**kw)
    for kw in (
        dict(near=[1, 2]),
        dict(near=Area(3, 4)),
        dict(profile="carrier-path"),
        dict(workers=True),
        dict(starts=["a", "b"], use_creation_time=True),
        dict(clock=(1, 2)),
    ):
        with pytest.raises(ValueError):
            analyze(["does-not-exist", "other"], tmp_path / "out", **kw)


@media
def test_first_sample_datetime_and_iterables_match_iso(tmp_path):
    path = tmp_path / "plain.wav"
    write(path, SR, np.zeros(SR, dtype=np.int16))
    instant = datetime(2025, 6, 2, 8, tzinfo=timezone.utc)
    expected = analyze(path, tmp_path / "iso", starts=instant.isoformat())
    assert analyze(path, tmp_path / "datetime", starts=instant) == expected
    assert analyze(iter([path]), tmp_path / "stream", starts=iter([instant])) == expected
    with pytest.raises(ValueError, match="时区"):
        analyze(path, tmp_path / "naive", starts=instant.replace(tzinfo=None))


@media
def test_contract_preserves_unconfirmed_status_and_rejects_private_fields(tmp_path, validate_recording):
    from jsonschema import ValidationError

    path = tmp_path / "test.wav"
    write(path, SR, np.zeros(SR, dtype=np.int16))
    data = analyze(path, tmp_path / "audit")
    validate_recording(data)
    for change in (
        dict(status="verified"), dict(candidate={}), dict(schema="dopgeo.recording/2"),
        dict(files=[dict(data["files"][0], original_name="example.wav")]),
    ):
        with pytest.raises(ValidationError):
            validate_recording(dict(data, **change))
    changed = recording_schema()
    changed["properties"].clear()
    assert recording_schema()["properties"]["schema"]["const"] == data["schema"]


def test_polar_and_dateline_grid_is_circular():
    area = Area(70, 179.999, 1450)
    assert area.bounds()[2:] == (-180.0, 180.0)
    lat, lon, ids = points(area, 200, 1600)
    assert ids is None and min(lon) < 0 < max(lon)
    assert np.all(haversine_m(*area.center, lat, lon) <= area.radius_m)
    assert np.all(abs(lon) <= 180)


def recording(folder):
    banks, signals, _, sr, _ = scene()
    path = folder / "do-not-report-this.wav"
    write(path, sr, (signals[0] * 12000).clip(-32768, 32767).astype(np.int16))
    return path, banks[0]


@media
def test_single_regional_vs_joint_and_privacy(tmp_path, monkeypatch, validate_recording):
    service = import_module("dopgeo.analyze")
    file, bank = recording(tmp_path)
    start = datetime.fromtimestamp(bank.epoch, timezone.utc).isoformat()
    positions = sy.Plane("a1b2c3", bank.epoch + 14, 0.0, 230.0, 90.0, 92.0, 740.0)
    archive = tmp_path / (start[:10] + ".parquet")
    sy.write_parquet(archive, [sy.adsb_frame(positions, bank.epoch - 155, bank.epoch + 80, step=1.0)])
    monkeypatch.setattr(service, "Terrain", lambda *_: FlatDEM())
    joint = analyze(file, tmp_path / "joint", archive=tmp_path, starts=start)
    validate_recording(joint)
    assert joint["search"] is None and joint["reasons"] == ["insufficient_passages"]
    area = Area(40.80012345, -73.40012345, 250)
    args = dict(starts=start, near=area, clock=ClockPlan(), backend="cpu", archive=tmp_path)
    out = tmp_path / "python"
    first = analyze(file, out, **args, save_private=True)
    validate_recording(first)
    assert first["selected"] == 1 and first["status"] == "inconclusive" and first["candidate"] is None
    assert "single_pass" in first["reasons"] and first["search"]["accepted"] is False
    assert len(first["search"]["checks"]) == 1 and first["search"]["charts"][0]
    assert first["search"]["endpoint_gate"] is None
    private = out / "private-ranking.json"
    assert private.stat().st_mode & 0o077 == 0
    detail = json.loads(private.read_bytes())
    assert detail["checks"][0]["track"] == "a1b2c3"
    first_point = detail["ranked"][0]
    assert haversine_m(*area.center, first_point["lat"], first_point["lon"]) <= area.radius_m
    public = (out / "index.html").read_text() + json.dumps(first)
    for word in (start, positions.icao, str(file), file.name, str(area.lat), str(area.lon), "private-ranking"):
        assert word not in public
    dest = tmp_path / "cli"
    main(
        [
            "analyze",
            str(file),
            "--start",
            start,
            "--archive",
            str(tmp_path),
            "--near",
            str(area.lat),
            str(area.lon),
            "--lag",
            "0",
            "0",
            "--step",
            "5",
            "--fine",
            "1",
            "--radius-km",
            "0.25",
            "--backend",
            "cpu",
            "--out",
            str(dest),
        ]
    )
    assert json.loads((dest / "analysis.json").read_bytes()) == json.loads((out / "analysis.json").read_bytes())
    assert not (dest / "private-ranking.json").exists()


@media
def test_auto_fetch_only_when_screen_time_and_consent_allow(tmp_path, monkeypatch):
    prep = import_module("dopgeo.preparation")
    calls = []
    monkeypatch.setattr(prep, "prepare_days", lambda root, days, **kw: calls.append(days))
    file, _ = recording(tmp_path)
    kw = dict(near=Area(2, 2), archive=tmp_path)
    a = analyze(file, tmp_path / "none", fetch=True, **kw)
    assert a["reasons"] == ["missing_clock"]
    b = analyze(file, tmp_path / "missing", starts="2026-04-12T00:00Z", **kw)
    assert not calls and b["missing_dates"] == ["2026-04-11", "2026-04-12"]
    c = analyze(file, tmp_path / "fetch", starts="2026-04-12T00:00Z", fetch=True, **kw)
    assert calls == [b["missing_dates"]] and c["missing_dates"] == b["missing_dates"]
    blank = tmp_path / "silence.wav"
    write(blank, SR, np.zeros(11 * SR, dtype=np.int16))
    d = analyze(blank, tmp_path / "quiet", starts="2026-04-12T00:00Z", fetch=True, **kw)
    assert d["reasons"] == ["no_passage"] and len(calls) == 1


@media
def test_cached_preview_only_traces_once(tmp_path, monkeypatch):
    service = import_module("dopgeo.analyze")
    path, _ = recording(tmp_path)
    survey = service.survey
    counts = []

    def count(*args, **kwargs):
        counts.append(True)
        return survey(*args, **kwargs)

    monkeypatch.setattr(service, "survey", count)
    report = analyze(str(path), tmp_path / "report", near=Area(0, 0))
    assert len(counts) == 1 and report["selected"] == 1
