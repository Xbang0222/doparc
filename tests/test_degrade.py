"""录音处理（防护评测）：噪声功率、滤波、变速变调、编码往返。"""

import shutil

import numpy as np
import pytest

from dopgeo.degrade import (
    add_noise,
    apply_op,
    band_limit,
    change_pitch,
    change_speed,
    codec_roundtrip,
    colored_noise,
    degrade,
)

SR = 8000
has_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="没有 ffmpeg")


def _tone(f, dur=4.0, sr=SR):
    t = np.arange(int(dur * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def _peak_hz(x, sr=SR):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / sr)[X.argmax()]


def _power_db(x):
    return 10 * np.log10(np.mean(np.asarray(x, float) ** 2))


@pytest.mark.parametrize("color", ["white", "pink", "brown"])
def test_colored_noise_unit_power_and_slope(color):
    w = colored_noise(2 ** 16, color, np.random.default_rng(0))
    assert np.mean(w ** 2) == pytest.approx(1.0, rel=1e-6)
    P = np.abs(np.fft.rfft(w)) ** 2
    lo, hi = P[10:100].mean(), P[10_000:20_000].mean()
    expect = {"white": (0.5, 2), "pink": (100, 1500), "brown": (3e4, 1e6)}[color]   # 理论值 1、约 370、约 2e5
    assert expect[0] < lo / hi < expect[1]


@pytest.mark.parametrize("snr", [20.0, 0.0, -10.0])
def test_add_noise_hits_snr(snr):
    x = _tone(150)
    y = add_noise(x, snr, "pink", np.random.default_rng(1))
    assert _power_db(x) - _power_db(y - x) == pytest.approx(snr, abs=0.05)


def test_band_limit_phone_band_removes_fundamental():
    x = _tone(120) + _tone(1000)
    y = band_limit(x, SR, 300, 3400)
    X = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / SR)
    a120, a1000 = X[np.argmin(abs(f - 120))], X[np.argmin(abs(f - 1000))]
    assert 20 * np.log10(a1000 / a120) > 40
    assert _peak_hz(y) == pytest.approx(1000, abs=0.5)


def test_change_speed_scales_frequency_and_duration():
    y = change_speed(_tone(150), 1.02)
    assert len(y) == pytest.approx(4.0 * SR / 1.02, abs=2)
    assert _peak_hz(y) == pytest.approx(153.0, abs=0.3)


@has_ffmpeg
def test_change_pitch_keeps_duration():
    x = _tone(150)
    y = change_pitch(x, SR, 1.02)
    assert len(y) == len(x)
    assert _peak_hz(y[SR // 2: -SR // 2]) == pytest.approx(153.0, abs=0.5)


@has_ffmpeg
@pytest.mark.parametrize("codec,br", [("mp3", "32k"), ("opus", "16k"), ("aac", "32k")])
def test_codec_roundtrip_keeps_length_and_tone(codec, br):
    x = _tone(150)
    try:
        y = codec_roundtrip(x, SR, codec, br)
    except Exception as e:     # 有的 ffmpeg 没编译这个编码器
        pytest.skip(f"{codec} 编码器不可用：{e}")
    assert len(y) == len(x)
    assert _peak_hz(y) == pytest.approx(150.0, abs=0.5)


def test_degrade_is_reproducible_and_never_clips():
    x = _tone(150)
    a = degrade(x, SR, ["noise:brown:-10", "band:50:"], seed=3)
    b = degrade(x, SR, ["noise:brown:-10", "band:50:"], seed=3)
    np.testing.assert_array_equal(a, b)
    assert np.abs(a).max() <= 1.0


@pytest.mark.parametrize("op", ["noise:purple:0", "noise:pink", "codec:flac:1k", "warp:2", "speed:x"])
def test_bad_ops_are_rejected(op):
    with pytest.raises(ValueError):
        apply_op(_tone(150), SR, op, np.random.default_rng(0))
