"""共用时钟、物理覆盖、留出检验，以及 TOML → 真实仓库格式 → JSON 的回归。"""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import synth as sy
from dopgeo import backend
from dopgeo.engine import Track
from dopgeo.joint import Observation, Settings, locate, prepare, within_range
from dopgeo.joint_run import run_joint, utc_seconds

CFG = Settings(delay_max_s=6, step_s=0.25, c=sy.C_TRUE, max_range_m=11000,
               separation_m=600, tolerance=0.005)
XYZ = np.array([[0, 0, sy.GROUND_M+sy.OBS_H], [1100, 0, sy.GROUND_M+sy.OBS_H],
                [1200, -600, sy.GROUND_M+sy.OBS_H], [0, 2100, sy.GROUND_M+sy.OBS_H]])


def events():
    result = []
    for p, tr in zip((sy.PLANE1, sy.PLANE2), sy.scene_traces(hop=0.25)):
        track = Track(*p.traj(p.t_ref - 200, p.t_ref + 200))
        result.append(Observation(p.icao, sy.REC_START + 3.25, tr.t, tr.f, {p.icao: track}))
    return result


def test_joint_recovers_one_clock_and_is_block_invariant():
    a = events()
    r, losses, delays = locate(a, XYZ, CFG, block=1)
    assert r["status"] == "candidate"
    assert r["delay_s"] == 3.25 and r["index"] == 0
    assert r["supported_tracks"] == 2
    assert max(c["holdout_hz"] for c in r["checks"]) < 1e-7
    r2, v, d = locate(a[::-1], XYZ, CFG, block=3)
    np.testing.assert_allclose(v, losses, atol=1e-12)
    np.testing.assert_array_equal(d, delays)
    assert r2["index"] == r["index"]


def test_holdout_cannot_move_winner():
    a = events()
    clean, scores, delays = locate(a, XYZ, CFG)
    check = prepare(a[0], CFG).check
    a[0].f[check] *= 1.35
    r, v, d = locate(a, XYZ, CFG)
    np.testing.assert_array_equal(scores, v)
    np.testing.assert_array_equal(delays, d)
    assert r["status"] == "inconclusive"
    assert clean["index"] == r["index"] and r["supported_tracks"] == 1


def test_conflicting_clocks_and_reused_track_do_not_validate():
    a = events()
    b = replace(a[1], epoch=a[1].epoch + 10)
    assert locate([a[0], b], XYZ, CFG)[0]["status"] == "inconclusive"
    same = replace(a[1], tracks={a[0].name: next(iter(a[1].tracks.values()))})
    assert locate([a[0], same], XYZ, CFG)[0]["supported_tracks"] == 1
    empty = replace(a[1], tracks={})
    assert locate([a[0], empty], XYZ, CFG)[0]["checks"][1]["track"] is None


def test_range_checks_interior_and_coverage_without_extrapolation():
    p = np.array([[50, 0, 0], [120, 0, 0], [50, 0, 0]], float)
    tr = Track(np.arange(3), p, np.zeros_like(p))
    valid = within_range(tr, np.zeros((1, 3)), np.array([0.5, 0.5, 0, 2.0]),
                         np.array([0.7, 2.3, 0.6, 3.0]), 100, 100)
    np.testing.assert_array_equal(valid, [[True, False, False, False]])


def test_clock_boundaries_and_spatial_ties():
    cfg = replace(CFG, delay_max_s=3.25)
    assert "clock_boundary" in locate(events(), XYZ, cfg)[0]["reasons"]
    assert "spatially_ambiguous" in locate(events(), XYZ[:1], CFG)[0]["reasons"]
    with pytest.raises(ValueError):
        replace(cfg, step_s=0.3)
    with pytest.raises(ValueError):
        utc_seconds("2026-01-01T12:34:56")
    with pytest.raises(ValueError):
        locate(events()[:1], XYZ, CFG)


def test_joint_pipeline(tmp_path):
    path = sy.write_parquet(tmp_path / "scene.parquet", sy.scene_frames())
    out = tmp_path / "result"
    cfg = f"""
[time]
recording_start_utc = "{sy.iso_utc(sy.REC_START + 3)}"
[adsb]
parquet = "{path}"
[dem]
flat_m = {sy.GROUND_M}
[search]
center = [{sy.OBS_LAT}, {sy.OBS_LON}]
grid_m = 100
half_m = 1000
obs_height_m = {sy.OBS_H}
[joint]
delay_max_s = 6
step_s = 0.25
c = {sy.C_TRUE}
max_range_m = 11000
separation_m = 600
tolerance = 0.005
[output]
dir = "{out}"
"""
    for obs in events():
        tr = tmp_path / f"{obs.name}.csv"
        pd.DataFrame(dict(t=obs.t, f=obs.f)).to_csv(tr, index=False)
        cfg += f'\n[[event]]\nname = "{obs.name}"\ntrace = "{tr}"\n'
    (tmp_path / "case.toml").write_text(cfg)
    info = run_joint(tmp_path / "case.toml")
    assert info["delay_s"] == 3 and info["supported_tracks"] == 2
    assert info["diagnostic_best"]["lat"] == pytest.approx(sy.OBS_LAT)
    assert json.loads((out / "summary.json").read_text())["status"] == "candidate"
    assert (out / "ranked.csv").exists()


@pytest.mark.gpu
def test_gpu_joint_matches_cpu():
    cpu = locate(events(), XYZ, CFG)
    gpu = locate(events(), XYZ, CFG, backend.Backend("gpu", "gpu", "test"))
    np.testing.assert_allclose(cpu[1], gpu[1], atol=1e-12)
    np.testing.assert_array_equal(cpu[2], gpu[2])
    assert cpu[0]["status"] == gpu[0]["status"]
