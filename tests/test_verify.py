"""verify.predict_flyovers：已知地点 + 录音开始时间 → 预测每架飞机在录音里的延迟 CPA 时刻和斜距。

地形用事先写进缓存目录的常数海拔瓦片，完全不联网；不传录音（不需要 ffmpeg）。
"""

import numpy as np
import pytest

import synth as sy
from dopgeo.doppler import delayed_cpa
from dopgeo.verify import predict_flyovers


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("verify")
    parquet = sy.write_parquet(d / "flights.parquet", sy.scene_frames())
    cache = d / "dem"
    cache.mkdir()
    tx, ty = sy.tile_of(sy.OBS_LAT, sy.OBS_LON, 10)
    sy.write_terrarium_tile(cache, 10, tx, ty, np.full((256, 256), sy.GROUND_M))
    return parquet, str(cache)


def _predict(setup, **kw):
    parquet, cache = setup
    args = dict(audio=None, c=sy.C_TRUE, obs_height_m=sy.OBS_H, dem_cache=cache)
    args.update(kw)
    return predict_flyovers(parquet, sy.OBS_LAT, sy.OBS_LON, sy.REC_START, 0.0, 1100.0, **args)


def _slant_km(plane):
    t, xyz, _ = plane.traj(plane.t_ref - 600, plane.t_ref + 600)
    return delayed_cpa(t, xyz, sy.true_obs_xyz(sy.OBS_H), sy.C_TRUE)[1][0] / 1000


def test_predicts_both_propeller_flyovers(setup):
    df = _predict(setup)
    assert list(df["icao"]) == [sy.PLANE1.icao, sy.PLANE2.icao]  # 按录音时间排序；喷气机默认不列
    for row, plane in zip(df.itertuples(), (sy.PLANE1, sy.PLANE2)):
        assert row.t_rec == pytest.approx(sy.audio_cpa(plane, sy.C_TRUE, sy.OBS_H), abs=0.1)
        assert row.d_km == pytest.approx(_slant_km(plane), abs=0.005)
        assert row.v_ms == pytest.approx(plane.gs, abs=0.01)
        assert row.alt_m == pytest.approx(plane.alt_m, abs=0.01)
    assert "z" not in df.columns  # 没给录音就不做频谱比对


def test_jets_and_distance_filter(setup):
    df = _predict(setup, include_jets=True)
    assert set(df["icao"]) == {sy.PLANE1.icao, sy.PLANE2.icao, sy.JET.icao}
    assert df.set_index("icao").loc[sy.JET.icao, "engine"] == "J"
    near = _predict(setup, max_d_m=1800.0)
    assert list(near["icao"]) == [sy.PLANE2.icao]  # 只有事件 2 的飞机斜距 < 1.8 km


def test_empty_when_nothing_flies_by(setup):
    parquet, cache = setup
    df = predict_flyovers(parquet, sy.OBS_LAT, sy.OBS_LON, sy.REC_START + 50_000, 0.0, 600.0, dem_cache=cache)
    assert df.empty
