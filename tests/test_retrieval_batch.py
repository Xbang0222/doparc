"""Batched day interpolation must agree with the scalar oracle, even at discontinuities."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import synth as sy
from dopgeo.dem import FlatDEM
from dopgeo.retrieval.day_batch import range_mask
from dopgeo.retrieval.day_rank import STAGES, _prepare, _prepared, _track
from dopgeo.retrieval.interpolate import _lower_bound
from dopgeo.store import FlightStore


def test_multi_searchsorted_at_boundaries():
    t = np.array([1, 1, 2, 2, 3, 5, 6, 8, 8, 8])
    left = np.array([0, 0, 3, 5, 6, 8, 10])
    right = np.array([3, 3, 6, 6, 8, 10, 10])
    values = np.array([0, 1, 2, 9, 8, 8, 9])
    expected = [int(i + np.searchsorted(t[i:j], v)) for i, j, v in zip(left, right, values, strict=True)]
    np.testing.assert_array_equal(_lower_bound(t, left, right, values), expected)


@pytest.fixture
def terminal(tmp_path):
    t = sy.REC_START
    frames = []
    for i in range(8):
        plane = sy.Plane(f"abc00{i}", t, 0.0, i * 75.0, 33.0 + 17 * i, 59 + i, 2150.0)
        df = sy.adsb_frame(plane, t - 180, t + 200, step=2.5)
        if i == 1:
            df.loc[62, "new_leg"] = True
        elif i == 2:
            df.loc[55:70, "gs_kt"] = np.nan
        elif i == 3:
            df.loc[57:72, "vrate_fpm"] = np.nan
        elif i == 4:
            df["track_deg"] = (np.linspace(355, 365, len(df)) % 360).astype(np.float32)
        elif i == 5:
            df.loc[68, "t"] = df.loc[67, "t"]
        elif i == 6:
            df = df.drop(index=list(range(56, 89)))
        else:
            df["track_deg"] = np.linspace(14.3, 100.55, len(df), dtype=np.float32)
            df["gs_kt"] = np.linspace(95.0, 160.0, len(df), dtype=np.float32)
        frames.append(df)
    return FlightStore(sy.write_parquet(tmp_path / "flight.parquet", frames))


def data():
    n = 64
    seeds = pd.DataFrame(
        dict(
            ac0=np.tile(np.arange(8), 8),
            ac1=np.repeat(np.arange(8), 8),
            epoch=sy.REC_START + np.arange(n) * 0.125,
            lat=sy.OBS_LAT,
            lon=sy.OBS_LON,
        )
    )
    fit = SimpleNamespace(t_cpa=16.0, d=2500.0)
    curves = [SimpleNamespace(offset=offset, t=np.array([0.2, 31.72]), fit=fit) for offset in (0.0, 60.65)]
    return seeds, curves


@pytest.mark.parametrize("stage", [STAGES[0], STAGES[-1]])
def test_packet_parity(terminal, stage):
    seeds, curves = data()
    args = terminal, curves, seeds, FlatDEM(50), stage, 340.0
    a = _prepare(*args, batched=False)
    b = _prepare(*args, batched=True)
    assert a[2] == b[2] and len(a[2]) > 6
    for left, right in zip(a[0], b[0], strict=True):
        np.testing.assert_array_equal(left.obs, right.obs)
        np.testing.assert_array_equal(left.T1, right.T1)
        for x, y in zip(left.tracks, right.tracks, strict=True):
            for name in ("t", "P", "V"):
                np.testing.assert_array_equal(getattr(x, name), getattr(y, name))
    for left, right in zip(a[1], b[1], strict=True):
        np.testing.assert_array_equal(left, right)


def test_spawn_day_batches_after_device_initialisation(terminal, monkeypatch):
    from dopgeo import gpu_engine

    monkeypatch.setattr(gpu_engine, "initialized", lambda: True)
    seeds, curves = data()
    seeds = pd.concat([seeds] * 9, ignore_index=True)
    args = terminal, curves, FlatDEM(50), STAGES[-1], 340.0, seeds
    expected = _prepared(*args, workers=1)
    actual = _prepared(*args, workers=2)
    count = 0
    for left, right in zip(expected, actual, strict=True):
        assert left[2] == right[2]
        for a, b in zip(left[0], right[0], strict=True):
            np.testing.assert_array_equal(a.obs, b.obs)
            np.testing.assert_array_equal(a.T1, b.T1)
        count += 1
    assert count == 2


def test_exact_range_only_for_uncertain_tracks(terminal):
    from dopgeo.joint import within_range

    _, curves = data()
    t = sy.REC_START
    leg = _track(terminal, 0, t, sy.OBS_LAT, sy.OBS_LON, curves[0], 15.0, 340.0)
    points = np.array([[[0.0, 0.0, 50.0], [24500.0, 0.0, 0.0], [26000.0, 0.0, 0.0], [0.0, 0.0, 27000.0]]])
    start, end = np.array([t + 3]), np.array([t + 27])
    expected = within_range(leg, points[0], start, end, 340.0, 25000.0)
    actual = range_mask([leg], points, start, end, 340.0)
    np.testing.assert_array_equal(actual[0], expected[:, 0])
    assert actual.any() and not actual.all()


@pytest.mark.parametrize(("offset", "duration"), [(0, 10), (0.375, 42), (-40, 58), (700, 13)])
def test_utc_interpolation_preserves_scalar(terminal, offset, duration):
    from dopgeo.retrieval.tracks import time_slice

    args = terminal, sy.REC_START + offset, duration
    scalar = time_slice(*args, batched=False)
    batched = time_slice(*args, batched=True)
    for name, value in vars(scalar).items():
        np.testing.assert_array_equal(getattr(batched, name), value, err_msg=name)
