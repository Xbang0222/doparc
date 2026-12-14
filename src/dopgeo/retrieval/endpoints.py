"""固定候选的局部频率检查。只消费既有排名，不重新选择地点、飞机或音高。"""

from __future__ import annotations

import numpy as np

from ..audio import compute_spectrogram
from ..doppler import modeled_curve
from ..joint import within_range
from .arrival import ratio
from .trace import TraceFrames

TOLERANCES = (1, 2, 4)
PRIMARY = 2


def frequency(track, xyz, t, c, pitch, motion):
    if motion == "arrival":
        return pitch * ratio(t, track, xyz, c)[0]
    if motion != "reported":
        raise ValueError("未知的传播模型")
    return modeled_curve(t, track.t, track.P, track.V, xyz, pitch, c)[0]


def leg(bank, code, split, point, cfg, plan):
    """同一标识可对应多条航段。没有唯一解时不展示，也不猜测。"""
    lat, lon, z = point
    pad = 0.25 if plan.motion == "arrival" else 0.0
    span = split.coverage if isinstance(split, TraceFrames) else split[1].t[[0, -1]]
    bounds = bank.epoch + np.asarray(span) + [-pad, pad]
    matches = []
    for i in np.flatnonzero(bank.code == code):
        tr = bank.track(i)
        xyz = bank.xyz(i, lat, lon, z)
        if within_range(tr, xyz, bounds[:1], bounds[1:], cfg.c, cfg.max_range_m)[0, 0]:
            matches.append((tr, xyz))
    return matches[0] if len(matches) == 1 else None


def peak_errors(spec, times, predicted):
    """每帧独立寻找局部谱峰，离开采样范围或证据弱的帧视为失败。"""
    if (
        times.ndim != 1
        or len(times) < 4
        or times.shape != predicted.shape
        or np.any(np.diff(times) <= 0)
        or not np.isfinite([times, predicted]).all()
        or np.any(predicted <= 0)
    ):
        raise ValueError("核验时间和预测频率需对应、有效且按时间排序")
    cols = np.searchsorted(spec.t, times)
    if np.any(cols >= len(spec.t)) or not np.array_equal(spec.t[cols], times):
        raise ValueError("核验帧与波形采样时间不一致")
    err = np.full(len(times), np.inf)
    for j, (col, hz) in enumerate(zip(cols, predicted, strict=True)):
        if hz - 16 < spec.f[0] or hz + 16 > spec.f[-1]:
            continue
        lo, hi = np.searchsorted(spec.f, [hz - 16, hz + 16])
        bins = np.arange(lo, hi)
        delta = np.abs(spec.f[bins] - hz)
        band = bins[delta <= 8]
        nearby = bins[(delta > 8) & (delta <= 16)]
        if not len(band) or not len(nearby):
            continue
        k = band[np.argmax(spec.db[band, col])]
        a, b, c = spec.db[k - 1 : k + 2, col].astype(float)
        if not (b >= a and b >= c and b - np.median(spec.db[nearby, col]) >= 6.0):
            continue
        offset = np.clip(0.5 * (a - c) / min(a + c - 2 * b, -1e-7), -0.5, 0.5)
        err[j] = abs(spec.f[k] + offset * spec.df - hz)
    return err


def check_ends(x, sr, times, predicted):
    """中间拟合区不参加核验，首尾分别统计。阈值没有校准为概率。"""
    spec = compute_spectrogram(x, sr, win_s=0.5, hop_s=0.25, fmin=0, fmax=sr / 2, whiten=False)
    deviations = peak_errors(spec, times, predicted)
    split = int(np.argmax(np.diff(times))) + 1
    if min(split, len(times) - split) < 2 or times[split] - times[split - 1] <= 0.5:
        raise ValueError("需要互相分开的首尾留出帧")
    output = {}
    for tol in TOLERANCES:
        parts = (deviations[:split], deviations[split:])
        hits = [int(np.count_nonzero(v <= tol)) for v in parts]
        counts = [len(v) for v in parts]
        output[str(tol)] = dict(
            hits=hits, counts=counts, supported=all(h * 5 >= n * 3 for h, n in zip(hits, counts, strict=True))
        )
    return output


def inspect(pred, banks, splits, waves, terrain, cfg, plan):
    """对排名第一的解释做独立复核。无候选时给出各段均不可用。"""
    if not pred["ranked"]:
        return [None] * len(banks)
    top = pred["ranked"][0]
    lat, lon = top["lat"], top["lon"]
    point = lat, lon, float(terrain.elevation(lat, lon)[0] + plan.observer_height)
    result = []
    for check, b, split, (x, sr) in zip(pred["checks"], banks, splits, waves, strict=True):
        locked = leg(b, check["track"], split, point, cfg, plan)
        pair = split.power_frames if isinstance(split, TraceFrames) else split
        if locked is None or pair is None:
            result.append(None)
            continue
        t = pair[1].t
        predicted = frequency(*locked, b.epoch + t, cfg.c, check["hz"], plan.motion)
        result.append(check_ends(x, sr, t, predicted))
    return result


def additional_support(pred, checks, required, tolerance=PRIMARY):
    """只允许追加拒绝。已有歧义、无候选或同一架飞机的多个信号都不能放行。"""
    if tolerance not in TOLERANCES or required < 2:
        raise ValueError("无效的端点复核设置")
    if pred["status"] != "candidate":
        return False
    return (
        len(
            {
                v["track"]
                for v, extra in zip(pred["checks"], checks, strict=True)
                if v["supported"] and extra and extra[str(tolerance)]["supported"]
            }
        )
        >= required
    )
