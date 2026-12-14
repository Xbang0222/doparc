"""录音处理（防护评测，docs/07 的 C8）：加噪声、有损压缩、限带宽、变速、变调。

问题是："把录音这样处理一下，还能不能从里面定位？" 每种处理都是一个"操作"，写成字符串，按顺序执行：

    noise:white:10      加白噪声，信噪比 10 dB（噪声功率按整段录音的平均功率算）
    noise:pink:0        粉红噪声（1/f，像远处车流），0 dB = 噪声和录音一样响
    noise:brown:-10     褐色噪声（1/f²，像风声、低沉的轰鸣），-10 dB = 噪声比录音响 10 倍（功率）
    codec:mp3:32k       MP3 32 kbps 压缩再解码（也支持 opus、aac）
    band:300:3400       只保留 300–3400 Hz（电话带宽）；band:200: 是 200 Hz 高通，band::1000 是低通
    speed:1.02          整体快放 2%（时间变短、音调变高 2%，像磁带转快了）
    pitch:1.02          只变调不变速（音调高 2%，时长不变）

同一个种子 + 同一串操作 → 同一个结果（可复现）。
"""

from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

NOISE_COLORS = {"white": 0.0, "pink": 1.0, "brown": 2.0}   # 功率谱 ∝ 1/f^α
CODECS = {"mp3": ("libmp3lame", "mp3"), "opus": ("libopus", "ogg"), "aac": ("aac", "m4a")}


def colored_noise(n: int, color: str, rng: np.random.Generator) -> np.ndarray:
    """单位功率的有色噪声：白噪声在频域按 f^(-α/2) 整形。"""
    if color not in NOISE_COLORS:
        raise ValueError(f"不认识的噪声颜色 {color!r}，可选 {sorted(NOISE_COLORS)}")
    alpha = NOISE_COLORS[color]
    w = rng.standard_normal(n)
    if alpha:
        W = np.fft.rfft(w)
        k = np.arange(len(W), dtype=float)
        k[0] = k[1] if len(k) > 1 else 1.0      # 直流分量不放大
        w = np.fft.irfft(W * k ** (-alpha / 2), n)
    return w / max(float(np.sqrt(np.mean(w ** 2))), 1e-20)


def add_noise(x: np.ndarray, snr_db: float, color: str, rng: np.random.Generator) -> np.ndarray:
    p = float(np.mean(x.astype(np.float64) ** 2))
    return (x + np.sqrt(p / 10 ** (snr_db / 10)) * colored_noise(len(x), color, rng)).astype(np.float32)


def band_limit(x: np.ndarray, sr: int, lo: float | None, hi: float | None, order: int = 8) -> np.ndarray:
    """零相位 Butterworth 滤波（不引入时间延迟，否则会把 CPA 时刻挪走）。"""
    nyq = sr / 2
    if lo and hi:
        sos = butter(order, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    elif lo:
        sos = butter(order, lo / nyq, btype="highpass", output="sos")
    elif hi:
        sos = butter(order, hi / nyq, btype="lowpass", output="sos")
    else:
        return x
    return sosfiltfilt(sos, x).astype(np.float32)


def _ffmpeg(args: list[str]) -> bytes:
    return subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
                          check=True, capture_output=True).stdout


def _pcm_in(sr: int) -> list[str]:
    return ["-f", "f32le", "-ar", str(sr), "-ac", "1"]


def codec_roundtrip(x: np.ndarray, sr: int, codec: str, bitrate: str) -> np.ndarray:
    """有损编码再解码回原采样率；长度对齐到原录音（编码器会在开头加几十毫秒延迟，这里不补偿，和真实情况一致）。"""
    if codec not in CODECS:
        raise ValueError(f"不认识的编码 {codec!r}，可选 {sorted(CODECS)}")
    enc, ext = CODECS[codec]
    with tempfile.TemporaryDirectory() as d:
        src, mid = os.path.join(d, "in.f32"), os.path.join(d, f"mid.{ext}")
        x.astype(np.float32).tofile(src)
        extra = ["-ar", "48000"] if codec == "opus" else []      # opus 只接受 8/12/16/24/48 kHz，统一走 48 kHz
        _ffmpeg([*_pcm_in(sr), "-i", src, *extra, "-c:a", enc, "-b:a", bitrate, mid])
        y = np.frombuffer(_ffmpeg(["-i", mid, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]), np.float32)
    y = y[: len(x)]
    return np.pad(y, (0, len(x) - len(y))).astype(np.float32)


def _ratio(factor: float) -> tuple[int, int]:
    """把倍数写成小整数比 up/down（resample_poly 用），误差 < 1e-4。"""
    from fractions import Fraction

    fr = Fraction(factor).limit_denominator(1000)
    return fr.numerator, fr.denominator


def change_speed(x: np.ndarray, factor: float) -> np.ndarray:
    """快放 factor 倍：采样点按原采样率重新解释，时长 ÷ factor、频率 × factor。"""
    up, down = _ratio(factor)
    return resample_poly(x, down, up).astype(np.float32)


def change_pitch(x: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """只变调：先变速（音调 × factor），再用 ffmpeg atempo 把时长拉回原长（保音调的时间伸缩）。"""
    y = change_speed(x, factor)
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in.f32")
        y.tofile(src)
        z = np.frombuffer(_ffmpeg([*_pcm_in(sr), "-i", src, "-af", f"atempo={1 / factor:.6f}",
                                   "-f", "f32le", "-"]), np.float32)
    z = z[: len(x)]
    return np.pad(z, (0, len(x) - len(z))).astype(np.float32)


def apply_op(x: np.ndarray, sr: int, op: str, rng: np.random.Generator) -> np.ndarray:
    kind, *args = op.split(":")
    try:
        if kind == "noise":
            return add_noise(x, float(args[1]), args[0], rng)
        if kind == "codec":
            return codec_roundtrip(x, sr, args[0], args[1])
        if kind == "band":
            lo, hi = (float(a) if a else None for a in (args + [""])[:2])
            return band_limit(x, sr, lo, hi)
        if kind == "speed":
            return change_speed(x, float(args[0]))
        if kind == "pitch":
            return change_pitch(x, sr, float(args[0]))
    except (IndexError, ValueError) as e:
        raise ValueError(f"操作 {op!r} 写法不对：{e}（见 dopgeo.degrade 模块说明）") from e
    raise ValueError(f"不认识的操作 {kind!r}：可选 noise / codec / band / speed / pitch")


def degrade(x: np.ndarray, sr: int, ops: list[str], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    for op in ops:
        x = apply_op(x, sr, op, rng)
    peak = float(np.abs(x).max()) if len(x) else 0.0
    return (x / peak * 0.9 if peak > 1.0 else x).astype(np.float32)   # 加噪声后可能超过满幅：等比缩小，不削波


def write_wav(path: str, x: np.ndarray, sr: int) -> None:
    from scipy.io import wavfile

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wavfile.write(path, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))
