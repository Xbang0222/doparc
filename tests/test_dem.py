"""dem：FlatDEM、Terrarium 瓦片解码 + 双线性插值、下载失败时的退路。

不联网：要么事先把合成瓦片写进缓存目录（DEM 优先读缓存），要么把下载函数换成必然失败的假函数。
"""

import os

import numpy as np
import pytest

import synth as sy
from dopgeo import dem as dem_mod
from dopgeo.dem import DEM, FlatDEM

ZOOM = 10


def test_flat_dem_shapes():
    d = FlatDEM(123.0)
    np.testing.assert_array_equal(d.elevation(40.0, -73.0), [123.0])
    out = d.elevation(np.zeros(5), np.zeros(5))
    assert out.shape == (5,) and np.all(out == 123.0)
    assert FlatDEM().elevation([1.0, 2.0], [3.0, 4.0]).tolist() == [0.0, 0.0]


@pytest.fixture
def tile(tmp_path):
    """在缓存目录里放一块合成瓦片：海拔 = 100 + 2·列号 + 0.5·行号（米），一个平面。"""
    tx, ty = sy.tile_of(sy.OBS_LAT, sy.OBS_LON, ZOOM)
    rows, cols = np.mgrid[0:256, 0:256]
    sy.write_terrarium_tile(tmp_path, ZOOM, tx, ty, 100.0 + 2.0 * cols + 0.5 * rows)
    return tmp_path, tx, ty


def test_terrarium_decoding_and_bilinear_interpolation(tile):
    cache, tx, ty = tile
    d = DEM(str(cache), zoom=ZOOM)
    pts = [(10.0, 20.0), (100.25, 37.5), (200.5, 128.75), (3.9, 250.1)]  # (列, 行)，可以落在像素之间
    lat, lon = zip(*(sy.pixel_latlon(tx, ty, lx, ly, ZOOM) for lx, ly in pts))
    got = d.elevation(np.array(lat), np.array(lon))
    want = [100.0 + 2.0 * lx + 0.5 * ly for lx, ly in pts]
    np.testing.assert_allclose(got, want, atol=0.01)  # 平面上双线性插值是精确的；编码精度 1/256 m
    assert set(d._tiles) == {(tx, ty)}  # 只读了这一块瓦片


def test_negative_elevation_clipped_to_sea_level(tmp_path):
    tx, ty = sy.tile_of(sy.OBS_LAT, sy.OBS_LON, ZOOM)
    sy.write_terrarium_tile(tmp_path, ZOOM, tx, ty, np.full((256, 256), -42.0))
    lat, lon = sy.pixel_latlon(tx, ty, 128, 128, ZOOM)
    assert DEM(str(tmp_path), zoom=ZOOM).elevation(lat, lon)[0] == 0.0
    assert DEM(str(tmp_path), zoom=ZOOM, clip_sea_level=False).elevation(lat, lon)[0] == pytest.approx(-42.0, abs=0.01)


@pytest.fixture
def offline(monkeypatch):
    """下载必然失败、重试不睡觉。"""
    calls = []

    def fail(url, timeout=None):
        calls.append(url)
        raise OSError("offline")

    monkeypatch.setattr(dem_mod.urllib.request, "urlopen", fail)
    monkeypatch.setattr(dem_mod.time, "sleep", lambda s: None)
    return calls


def test_download_failure_uses_fallback(tmp_path, offline, capsys):
    d = DEM(str(tmp_path), zoom=ZOOM, fallback_m=7.0)
    out = d.elevation([sy.OBS_LAT, sy.OBS_LAT + 0.001], [sy.OBS_LON, sy.OBS_LON])
    np.testing.assert_array_equal(out, [7.0, 7.0])
    assert len(offline) == 5  # 重试 5 次
    assert "下载失败" in capsys.readouterr().err
    d.elevation(sy.OBS_LAT, sy.OBS_LON)
    assert len(offline) == 5  # 失败结果也会缓存，不会反复重试


def test_download_failure_without_fallback_raises(tmp_path, offline):
    with pytest.raises(RuntimeError, match="下载失败"):
        DEM(str(tmp_path), zoom=ZOOM, fallback_m=None).elevation(sy.OBS_LAT, sy.OBS_LON)


def test_corrupt_cache_file_is_deleted(tmp_path, offline):
    tx, ty = sy.tile_of(sy.OBS_LAT, sy.OBS_LON, ZOOM)
    bad = tmp_path / f"{ZOOM}_{tx}_{ty}.png"
    bad.write_bytes(b"not a png")
    out = DEM(str(tmp_path), zoom=ZOOM, fallback_m=0.0).elevation(sy.OBS_LAT, sy.OBS_LON)
    assert out[0] == 0.0
    assert not os.path.exists(bad)  # 坏的缓存被删掉，下次会重新下载
