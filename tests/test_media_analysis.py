"""Offline integration checks for the no-tracing workflow."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import replace

import numpy as np
import pytest

from dopgeo.analyze import Window, analyze, local_offsets, local_trace, partitions, select
from dopgeo.cli import main
from dopgeo.joint import Settings
from dopgeo.media import Recording, decode
from dopgeo.retrieval.clock import ClockPlan, MissingArchive, open_archive
from dopgeo.retrieval.demo import scene
from dopgeo.screening import SR
from dopgeo.spectral import audio_frames

media = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="缺少 FFmpeg")


def pcm(path, samples, stereo=False):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1 + stereo)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(np.repeat(np.clip(12000 * samples, -32768, 32767).astype("<i2"), 1 + stereo).tobytes())
    return path


def test_fixed_windows_cover_tail_once():
    assert partitions(SR * 9, False) == []
    assert partitions(SR * 181, True) == [(0, SR * 181)]
    for n in [90 * SR + 1, 150 * SR, 3601 * SR + 12]:
        windows = partitions(n, False)
        assert windows[0][0] == 0 and windows[-1][1] == n
        assert sum(b - a for a, b in windows) == n
        assert all(b - a <= 90 * SR for a, b in windows)
        assert all(a[1] == b[0] for a, b in zip(windows, windows[1:], strict=False))


def test_duplicates_close_and_overlapping_windows_cannot_vote_twice(tmp_path):
    r = Recording(1, tmp_path, 100 * SR, 1000, "supplied", False, 1, SR, "pcm")
    a = Window(r, 0, r.samples, {"quality": 5, "tracks": [{"quality": 3}]}, "aa")
    later = replace(a, recording=replace(r, number=2, epoch=1300))
    b = replace(later, digest="bb")
    close = replace(b, recording=replace(r, number=4, epoch=1098))
    assert select([a, later, b, close], 4) == [a, b]
    with pytest.raises(ValueError):
        select([a], 1)


@media
def test_anonymous_report_uses_waveform_and_no_private_export(tmp_path, validate_recording):
    _, signals, _, _, _ = scene()
    paths = [pcm(tmp_path / f"my-secret-{i}.wav", x, True) for i, x in enumerate(signals)]
    dest = tmp_path / "report"
    main(["analyze", *map(str, paths), "--out", str(dest)])
    raw = (dest / "index.html").read_text()
    result = json.loads((dest / "analysis.json").read_text())
    validate_recording(result)
    assert "recover_short" not in result
    assert result["selected"] == 2 and result["files"][0]["channels"] == 2
    assert result["status"] == "inconclusive" and result["candidate"] is None
    assert set(result["reasons"]) == {"missing_archive", "missing_clock"}
    assert "my-secret" not in raw and str(tmp_path) not in raw
    assert "/*input*/" not in raw and 'id="detail"' in raw
    assert not (dest / "private-ranking.json").exists()
    assert not list(dest.glob("*.pcm"))
    chart = result["passages"][0]["chart"]
    assert not chart["observed"][0] and not chart["observed"][-1] and any(chart["observed"])
    with pytest.raises(FileExistsError):
        analyze(paths, dest)
    with pytest.raises(ValueError, match="重复"):
        analyze(paths[:1] * 2, tmp_path / "dup")
    with pytest.raises(ValueError, match="时区"):
        analyze(paths, tmp_path / "bad", starts=["2026-06-10T00:00"] * 2)
    missing = analyze(
        paths,
        tmp_path / "missing",
        starts=["2026-06-10T00:00Z", "2026-06-10T00:03Z"],
        clock=ClockPlan(0, 60),
        archive=tmp_path,
    )
    validate_recording(missing)
    assert missing["reasons"] == ["missing_dates"]
    assert missing["missing_dates"] == ["2026-06-09", "2026-06-10"]


@media
def test_no_plane_and_incomplete_media(tmp_path, validate_recording):
    paths = [pcm(tmp_path / f"{i}.wav", np.zeros(n * SR)) for i, n in enumerate((2, 30, 30))]
    a = analyze(paths, tmp_path / "silence")
    validate_recording(a)
    assert a["selected"] == 0 and len(a["windows"]) == 2
    assert not a["passages"][0]["selected"]
    assert "insufficient_passages" in a["reasons"]
    short = analyze(paths[:1], tmp_path / "short")
    validate_recording(short)
    assert "too_short" in short["reasons"] and not short["passages"]
    with pytest.raises(FileNotFoundError):
        decode("https://invalid.example/audio", tmp_path, 90)
    file = tmp_path / "playlist.m3u8"
    file.write_text("#EXTM3U\n#EXTINF:2,\n" + str(paths[0]) + "\n")
    with pytest.raises(ValueError):
        decode(file, tmp_path, 21)


@media
def test_aac_video_clock_requires_explicit_opt_in(tmp_path):
    x = np.sin(np.arange(18 * SR) * 0.3)
    path = pcm(tmp_path / "a.wav", x)
    video = tmp_path / "a.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=80x60:r=1",
            "-i",
            str(path),
            "-metadata",
            "creation_time=2024-01-01T00:00:00Z",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
    )
    raw = decode(video, tmp_path, 1)
    assert raw.epoch is None and raw.video and raw.codec == "aac"
    approved = decode(video, tmp_path, 2, use_creation_time=True)
    assert approved.clock == "metadata" and approved.epoch == 1704067200.0
    with pytest.raises(ValueError):
        decode(video, tmp_path, 3, start="2020-01-02T03:04:00Z", use_creation_time=True)
    with pytest.raises(ValueError):
        raw.read(4, raw.samples + 1)


def test_archive_error_carries_complete_days(tmp_path):
    from types import SimpleNamespace

    clip = SimpleNamespace(epoch=1704067200.0, duration=30.0)
    cfg = SimpleNamespace(max_range_m=25000, c=340.0)
    with pytest.raises(MissingArchive) as exc:
        open_archive(tmp_path, [clip], ClockPlan(), cfg)
    assert exc.value.days == ("2023-12-31", "2024-01-01")


@media
def test_raw_media_research_profiles_are_explicit(tmp_path):
    _, signals, _, _, _ = scene()
    path = pcm(tmp_path / "input.wav", signals[0])
    for name in ("v1", "fine", "carrier-fine"):
        out = tmp_path / name
        main(["analyze", str(path), "--profile", name, "--out", str(out)])
        record = json.loads((out / "analysis.json").read_bytes())
        assert record["profile"] == name and record["candidate"] is None
        assert record["search"] is None
    with pytest.raises(ValueError, match="检索方案"):
        analyze([path], tmp_path / "bad-profile", profile="typo")


def test_short_scan_alignment_and_original_selection_priority(tmp_path):
    assert local_offsets(40 * SR - 1) == ()
    assert local_offsets(40 * SR) == (5 * SR,)
    assert local_offsets(60 * SR + 3) == (15 * SR + 1,)
    assert local_offsets(80 * SR) == (10 * SR, 25 * SR, 40 * SR)
    assert local_offsets(90 * SR) == (15 * SR, 30 * SR, 45 * SR)
    rec = Recording(1, tmp_path, 60 * SR, 1000, "supplied", False, 1, SR, "pcm")
    a = Window(rec, 0, rec.samples, {"quality": 2, "tracks": [{"quality": 3}]}, "aa")
    b = replace(a, recording=replace(rec, number=2, epoch=1300), digest="bb")
    c = replace(a, recording=replace(rec, number=3, epoch=1600), digest="cc", info=dict(a.info, quality=80, local={}))
    d = replace(a, recording=replace(rec, number=4, epoch=1900), digest="dd", info=dict(a.info, quality=1))
    assert select([c, d, b, a], 2, allow_weak=True) == [a, b]
    assert select([c, d, b, a], 4) == [a, b, c]
    assert select([c, d, b, a], 4, allow_weak=True) == [a, b, c, d]
    duplicate = replace(c, digest=a.digest)
    assert select([duplicate, a, b], 3) == [a, b]


def test_local_trace_never_uses_held_out_sound(monkeypatch):
    from importlib import import_module

    module = import_module("dopgeo.analyze")
    monkeypatch.setattr(module, "survey", lambda s, **kwargs: s.P)
    cfg = Settings()
    x = np.random.default_rng(71).normal(size=80 * SR + 81)
    train, held = audio_frames("x", x, SR, cfg)
    changed = x.copy()
    changed[: int((held.t[len(held.t) // 2 - 1] + 0.25) * SR)] = -22
    changed[int((held.t[len(held.t) // 2] - 0.25) * SR) :] = 10
    for start in local_offsets(len(x)):
        t, p = local_trace(x, cfg, train, start)
        assert train.t[0] <= min(t) < max(t) <= train.t[-1]
        np.testing.assert_array_equal(local_trace(changed, cfg, train, start)[1], p)
    with pytest.raises(ValueError, match="超出"):
        local_trace(x, cfg, train, 0)


@media
def test_cli_recovers_without_truncating_or_extrapolating(tmp_path, monkeypatch, validate_recording):
    from importlib import import_module

    module = import_module("dopgeo.analyze")
    original = module.survey

    def stub(train, **kwargs):
        ridge, summary = original(train, **kwargs)[0]
        return [
            (
                replace(ridge, observed=np.ones_like(ridge.observed)),
                dict(summary, curve_quality=3.0 if len(train.t) < 100 else 1.0),
            )
        ]

    monkeypatch.setattr(module, "survey", stub)
    t = np.arange(60 * SR) / SR
    x = np.sin(2 * np.pi * (230 * t - 0.8 * t * t))
    path = pcm(tmp_path / "sample.wav", x)
    base = analyze([path], tmp_path / "base")
    assert base["selected"] == 0
    out = tmp_path / "extra"
    main(["analyze", str(path), "--out", str(out), "--recover-short"])
    report = json.loads((out / "analysis.json").read_bytes())
    validate_recording(report)
    assert report["selected"] == 1 and report["recover_short"]
    w = report["passages"][0]
    assert w["local"] == dict(start_s=15, duration_s=30, whole_quality=1)
    assert w["start_s"] == 0 and w["duration_s"] == 60
    chart = w["chart"]
    visible = np.linspace(chart["t0"], chart["t1"], chart["width"])[chart["observed"]]
    assert 20 < min(visible) < max(visible) < 40 and chart["t1"] > 59
