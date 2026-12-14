"""原始音频路径验收。波形由两条已知航迹生成，不需要人工描线。"""

import json
from dataclasses import replace

import numpy as np
import pytest

import synth as sy
from dopgeo.backend import Backend
from dopgeo.engine import Track
from dopgeo.joint import Settings
from dopgeo.joint_run import run_joint
from dopgeo.spectral import locate_audio, prepare_audio

CFG = Settings(delay_max_s=0, c=sy.C_TRUE, max_range_m=9000, separation_m=800, margin=0.01)


def _waves():
    waves, events = {}, []
    for plane, pitch in zip((sy.PLANE1, sy.PLANE2), [250, 350]):
        t = np.arange(40 * 8000) / 8000
        start = plane.t_ref - sy.REC_START - 15
        hz = sy.heard_curve(plane, t+start, pitch, sy.C_TRUE, sy.OBS_H)
        wave = np.sin(2 * np.pi * np.cumsum(hz) / 8000)
        waves[plane.icao] = wave
        track = Track(*plane.traj(plane.t_ref - 120, plane.t_ref + 120))
        events.append(prepare_audio(plane.icao, sy.REC_START + start, plane.icao, track, wave, 8000, CFG))
    return events, waves


def _solve(events, **kwargs):
    xyz = np.array([[0, 0, 52.], [1200., -1000., 52.], [-800., 600., 52.]])
    return locate_audio(events, xyz, CFG, frequencies=np.arange(210., 411., 2.), **kwargs)


def test_raw_audio_locks_frequency_before_holdout():
    events, _ = _waves()
    info, scores, _ = _solve(events)
    assert info["index"] == 0 and info["supported_tracks"] == 2
    for event in events:
        event.check.P.fill(0)
    rejected, other, _ = _solve(events)
    np.testing.assert_array_equal(scores, other)
    assert rejected["status"] == "inconclusive"
    with pytest.raises(ValueError, match="UTC"):
        locate_audio(events, [[0, 0, 52.]], replace(CFG, delay_max_s=1))


@pytest.mark.gpu
def test_spectral_gpu_matches_cpu():
    events, _ = _waves()
    a, ref, _ = _solve(events)
    b, scores, _ = _solve(events, backend=Backend("gpu", "gpu", "test"))
    assert a["index"] == b["index"]
    np.testing.assert_allclose(scores, ref, atol=2e-6)
    assert [r["f0_hz"] for r in a["checks"]] == [r["f0_hz"] for r in b["checks"]]


def test_spectrum_cli_uses_only_named_passes(tmp_path, monkeypatch):
    _, waves = _waves()
    path = sy.write_parquet(tmp_path / "flights.parquet", sy.scene_frames())
    monkeypatch.setattr("dopgeo.joint_run.load_audio", lambda key, **kwargs: (waves[key], 8000))
    config = tmp_path / "scene.toml"
    config.write_text(f"""
[adsb]
parquet = "{path}"
[search]
mode = "spectrum"
center = [{sy.OBS_LAT}, {sy.OBS_LON}]
half_m = 1000
grid_m = 500
refine_m = [100, 50]
[dem]
flat_m = {sy.GROUND_M}
[joint]
c = {sy.C_TRUE}
delay_max_s = 0
max_range_m = 9000
[output]
dir = "{tmp_path}"
""" + "".join(f"""
[[event]]
name = "{p.icao}"
start_utc = "{sy.iso_utc(p.t_ref-15)}"
audio = "{p.icao}"
icao = ["{p.icao}"]
window = [0, 40]
""" for p in (sy.PLANE1, sy.PLANE2)))
    summary = run_joint(config)
    assert summary["supported_tracks"] == 2
    assert "coarse_loss" in summary and summary["delay_s"] == 0
    assert json.loads((tmp_path / "summary.json").read_text())["cells"] == 25
