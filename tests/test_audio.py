"""audio：分块 STFT、白化、描线（动态规划）、读音频。"""

import shutil

import numpy as np
import pytest
from scipy.signal import stft

from dopgeo.audio import Spectrogram, compute_spectrogram, extract_ridge, load_audio
from dopgeo.doppler import straight_line_curve


def _one_shot_db(x, sr, win_s, hop_s, fmin, fmax):
    """不分块、一次性做 STFT 的参考结果（和 compute_spectrogram 用同样的参数）。"""
    nper = int(round(win_s * sr))
    hop = int(round(hop_s * sr))
    nfft = 1 << int(np.ceil(np.log2(nper * 2)))
    f, t, Z = stft(x, fs=sr, window="hann", nperseg=nper, noverlap=nper - hop, nfft=nfft, boundary=None, padded=False)
    m = (f >= fmin) & (f <= fmax)
    return f[m], t, 10 * np.log10(np.abs(Z[m]) ** 2 + 1e-14)


def _chirp(sr, dur, f_of_t, amp=1.0):
    """瞬时频率为 f_of_t(t) 的正弦（相位 = 频率的积分）。"""
    t = np.arange(int(dur * sr)) / sr
    phase = 2 * np.pi * np.cumsum(f_of_t(t)) / sr
    return t, amp * np.sin(phase)


@pytest.mark.parametrize("whiten", [False, True])
def test_chunked_stft_matches_one_shot(whiten):
    """compute_spectrogram 每 1000 帧分一块算，结果必须和一次性 STFT 完全一样（含跨块边界）。"""
    sr, win_s, hop_s, fmin, fmax = 1000, 0.5, 0.05, 20.0, 400.0
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 130 * sr).astype(np.float32)  # 约 2590 帧 → 3 块
    x += np.sin(2 * np.pi * 123.0 * np.arange(x.size) / sr).astype(np.float32)
    spec = compute_spectrogram(x, sr, win_s=win_s, hop_s=hop_s, fmin=fmin, fmax=fmax, t_offset=7.0, whiten=whiten)
    f_ref, t_ref, p_ref = _one_shot_db(x, sr, win_s, hop_s, fmin, fmax)
    assert spec.t.size == t_ref.size > 2000
    np.testing.assert_allclose(spec.t, t_ref + 7.0, atol=1e-9)
    np.testing.assert_allclose(spec.f, f_ref)
    if whiten:
        p_ref = p_ref - np.median(p_ref, axis=1, keepdims=True)
    assert spec.db.shape == p_ref.shape
    assert spec.db.dtype == np.float32
    np.testing.assert_allclose(spec.db, p_ref, rtol=0, atol=2e-3)


def test_sine_peaks_at_its_frequency():
    sr, f_true = 1000, 137.3
    rng = np.random.default_rng(1)
    t = np.arange(20 * sr) / sr
    x = np.sin(2 * np.pi * f_true * t) + 0.05 * rng.normal(size=t.size)
    spec = compute_spectrogram(x, sr, win_s=1.0, hop_s=0.25, fmin=20, fmax=400, whiten=False)
    peak = spec.f[np.argmax(spec.db, axis=0)]
    assert np.all(np.abs(peak - f_true) <= spec.df)
    assert spec.df == pytest.approx(sr / 2048)  # 1 秒窗口补零一倍 → 2048 点 FFT


def test_whitening_keeps_transient_tone_and_flattens_background():
    """白化 = 每个频率减去自己的中位数：持续的背景音被压平，短暂出现的音调保留。"""
    sr = 1000
    t = np.arange(60 * sr) / sr
    hum = np.sin(2 * np.pi * 60.0 * t)  # 一直存在的"嗡嗡声"
    tone = np.where((t > 20) & (t < 30), np.sin(2 * np.pi * 150.0 * t), 0.0)
    spec = compute_spectrogram(hum + tone + 1e-3 * np.random.default_rng(2).normal(size=t.size), sr, whiten=True)
    i150 = np.argmin(np.abs(spec.f - 150.0))
    i60 = np.argmin(np.abs(spec.f - 60.0))
    during = (spec.t > 22) & (spec.t < 28)
    assert spec.db[i150, during].min() > 20  # 音调出现时远高于背景
    assert np.abs(np.median(spec.db[i60])) < 1e-6  # 持续的嗡嗡声被压到 0 附近
    assert np.allclose(np.median(spec.db, axis=1), 0.0, atol=1e-4)


def test_too_short_audio_raises():
    with pytest.raises(ValueError):
        compute_spectrogram(np.zeros(500), 1000, win_s=1.0)


def test_spectrogram_crop_and_save_load(tmp_path):
    t = np.arange(0, 10, 0.5)
    f = np.arange(50, 60, 1.0)
    db = np.arange(f.size * t.size, dtype=np.float32).reshape(f.size, t.size)
    s = Spectrogram(t, f, db)
    assert s.dt == 0.5 and s.df == 1.0
    c = s.crop(2.0, 4.0, 52.0, 54.0)
    np.testing.assert_array_equal(c.t, [2.0, 2.5, 3.0, 3.5, 4.0])
    np.testing.assert_array_equal(c.f, [52.0, 53.0, 54.0])
    np.testing.assert_array_equal(c.db, db[2:5, 4:9])
    s.save(str(tmp_path / "spec.npz"))
    s2 = Spectrogram.load(str(tmp_path / "spec.npz"))
    np.testing.assert_array_equal(s2.t, t)
    np.testing.assert_array_equal(s2.db, db)


def _doppler_audio(sr=1000, dur=140.0, extra=None):
    """一段合成录音：螺旋桨音调按直线飞过的多普勒曲线变化，叠加白噪声。"""

    def f_of_t(t):
        return straight_line_curve(t, 120.0, 90.0, 1500.0, 70.0, 343.0)

    t, x = _chirp(sr, dur, f_of_t, amp=0.3)
    if extra is not None:
        x = x + extra(t)
    x = x + 0.3 * np.random.default_rng(3).normal(size=t.size)
    return x, f_of_t


def test_extract_ridge_follows_doppler_curve():
    sr = 1000
    x, f_of_t = _doppler_audio(sr)
    spec = compute_spectrogram(x, sr, win_s=1.0, hop_s=0.125, fmin=60, fmax=200)
    t, f, db = extract_ridge(spec, 20, 120, 80, 160)
    assert t.size > 0.9 * (100 / 0.125)  # 几乎每一帧都描到了
    err = np.abs(f - f_of_t(t))
    assert np.median(err) < 0.3
    assert np.percentile(err, 95) < 1.0
    assert np.all(db >= 3.0)  # min_db 默认 3


def test_extract_ridge_anchor_selects_the_right_line():
    """框里有两条一样亮的平行线时，用锚点指定"我要的是这一条"。"""
    sr = 1000

    def f_other(t):  # 另一条同样亮、频率高约 25 Hz 的平行线
        return straight_line_curve(t, 145.0, 90.0, 1500.0, 70.0, 343.0)

    def other_line(t):
        return 0.3 * np.sin(2 * np.pi * np.cumsum(f_other(t)) / sr)

    x, f_of_t = _doppler_audio(sr, extra=other_line)
    spec = compute_spectrogram(x, sr, win_s=1.0, hop_s=0.125, fmin=60, fmax=220)
    for target in (f_of_t, f_other):
        anchors = [(32.0, float(target(32.0))), (108.0, float(target(108.0)))]
        t, f, _ = extract_ridge(spec, 30, 110, 80, 200, anchors=anchors)
        assert t.size > 600
        assert np.median(np.abs(f - target(t))) < 0.5


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="需要 ffmpeg")
def test_load_audio_resamples_and_slices(tmp_path):
    from scipy.io import wavfile

    sr = 8000
    t = np.arange(5 * sr) / sr
    wavfile.write(tmp_path / "tone.wav", sr, (0.5 * np.sin(2 * np.pi * 200.0 * t)).astype(np.float32))
    x, sr2 = load_audio(str(tmp_path / "tone.wav"), sr=4000, start=1.0, duration=2.0)
    assert sr2 == 4000 and x.dtype == np.float32
    assert abs(x.size - 8000) <= 8
    spec = compute_spectrogram(x, sr2, win_s=0.5, hop_s=0.25, fmin=50, fmax=1000, whiten=False)
    assert np.all(np.abs(spec.f[np.argmax(spec.db, axis=0)] - 200.0) <= spec.df)
