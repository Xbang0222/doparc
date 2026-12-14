"""已知航迹和时钟时，从原始音频直接检索多普勒曲线。独立保留首尾频谱做验证。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .acceleration import native
from .audio import Spectrogram, compute_spectrogram
from .backend import CPU, Backend, batch_size
from .doppler import modeled_curve
from .engine import Track
from .joint import Settings, within_range
from .score import BrightnessScorer, EventSpec


@dataclass(frozen=True)
class AudioEvent:
    name: str
    epoch: float
    aircraft: str
    track: Track
    train: BrightnessScorer
    check: BrightnessScorer


def prepare_audio(name, epoch, aircraft, track, x, sr, cfg: Settings) -> AudioEvent:
    train, check = audio_frames(name, x, sr, cfg)
    return AudioEvent(name, epoch, aircraft, track, train, check)


def ridge_contrast(power, spacing):
    """Training-only local contrast on a uniformly sampled frequency axis."""
    if not np.isfinite(spacing) or spacing <= 0 or power.ndim != 2 or min(power.shape) < 1:
        raise ValueError("需要非空的频率 × 时间矩阵和正频率步长")
    diff = power - power.mean(axis=1, keepdims=True)
    k = max(1, round(12 / spacing))
    index = np.arange(len(diff))
    side = diff[np.maximum(0, index - k)] + diff[np.minimum(len(diff) - 1, index + k)]
    return np.clip(2 + diff - 0.25 * side, 0, 12).astype(np.float32)


def tonal_power(raw, contrast, first, spacing, *, partials=False):
    """Training-only alternative for high dynamic range audio.

    Keep ordering above the old 20 dB ceiling. Downweight tiny leakage in the
    skirts of bright lines, and bound the influence of very loud frames. The
    optional harmonic term can only strengthen a present local peak.
    """
    if raw.shape != contrast.shape or raw.ndim != 2 or raw.shape[0] < 2 or spacing <= 0:
        raise ValueError("输入须为相同网格上的频率 × 时间矩阵")
    level = raw - raw.max(axis=0, keepdims=True)
    weight = np.clip((level + 55.0) / 30.0, 0.0, 1.0)
    power = gaussian_filter1d(np.maximum(contrast, 0) * weight, 2.5 / spacing, axis=0)
    knee = 15.0
    result = np.minimum(power, knee) + knee * np.log1p(np.maximum(power - knee, 0.0) / knee)
    if partials:
        from .tones import _sample

        freq = first + spacing * np.arange(len(result))
        upper = freq[-1]
        reinforcement = np.zeros_like(result)
        for ratio in (2.0, 0.5, 3.0, 1 / 3):
            query = ratio * freq
            peer = _sample(result, query, first, spacing)
            peer[(query < first) | (query > upper)] = 0.0
            np.maximum(reinforcement, peer, out=reinforcement)
        result += 0.35 * np.minimum(result, reinforcement)
    return np.ascontiguousarray(result, dtype=np.float32)


def audio_frames(name, x, sr, cfg: Settings, *, transform="brightness"):
    """只使用波形和固定的时间划分。两部分独立白化，不共享频率、音量统计。"""
    if np.ndim(x) != 1 or len(x) < 10 * sr or not np.isfinite(x).all() or sr < 6000:
        raise ValueError("需要至少 10 秒的单声道音频，采样率至少 6 kHz")
    spec = compute_spectrogram(x, sr, win_s=0.5, hop_s=0.25, fmin=25, fmax=2600, whiten=False)
    dist = np.minimum(spec.t - spec.t[0], spec.t[-1] - spec.t)
    cutoff = cfg.holdout * (spec.t[-1] - spec.t[0])

    def frames(mask, *, training=False):
        if mask.sum() < 6:
            raise ValueError("独立验证或拟合的音频帧不足")
        db = spec.db[:, mask]
        t = spec.t[mask]
        # 消除持续的水平音调、局部平滑容纳转速漂移，抑制说话等宽带瞬态。
        db = db - np.median(db, axis=1, keepdims=True)
        db -= gaussian_filter1d(db, 45 / spec.df, axis=0)
        # The acoustic gate is fixed before the trial. It sees neither test frames
        # nor search results. Regular recordings take the original path exactly.
        contrast = db
        extra = training and transform in ("softcap", "partials")
        if not extra:
            db = gaussian_filter1d(np.clip(contrast, 0, 30), 2.5 / spec.df, axis=0)
            if training and transform == "adaptive":
                extra = np.count_nonzero(db.max(axis=0) >= 20) * 4 >= db.shape[1] * 3
        if extra:
            db = tonal_power(spec.db[:, mask], contrast, spec.f[0], spec.df, partials=transform == "partials")
        ceiling = np.inf if extra or (training and transform == "uncapped") else 20.0
        ev = EventSpec(name, 0, 1, (0, cfg.c), (0, cfg.max_range_m), (t[0], t[-1]), (25, 2600))
        return BrightnessScorer(Spectrogram(t, spec.f, db), ev, freq_tol_bins=0, clip_db=(0.0, ceiling))

    train = frames(dist > cutoff + max(0.5, cfg.guard_s), training=True)
    if transform == "ridge":
        train.P = ridge_contrast(train.P, train.df)
    elif transform == "coherent":
        from .tones import coherent_power

        train.P = coherent_power(train)
    elif transform not in ("brightness", "softcap", "partials", "adaptive", "uncapped"):
        raise ValueError("未知的训练频谱变换")
    return train, frames(dist <= cutoff)


def _energy(event, points, c, freqs, check=False, *, motion="reported"):
    tr = event.track
    sc = event.check if check else event.train
    if motion == "arrival":
        from .retrieval.arrival import ratio as arrival_ratio

        ratio = arrival_ratio(event.epoch + sc.t, tr, points, c)
    elif motion == "reported":
        ratio = modeled_curve(event.epoch + sc.t, tr.t, tr.P, tr.V, points, 1.0, c)
    else:
        raise ValueError("未知的多普勒模型")
    return _sample_power(ratio, sc, freqs)


def _sample_power(ratio, sc, freqs):
    """Retain NumPy summation and float precision in both implementations."""
    engine = native()
    accelerated = (
        engine is not None
        and ratio.dtype == np.float64
        and freqs.dtype == np.float64
        and sc.P.dtype == np.float32
        and 0 < ratio.size <= (8 << 20) // 32
    )
    out = np.empty((len(ratio), len(freqs)))
    for i in range(0, len(freqs), 32):
        sl = slice(i, i + 32)
        if accelerated:
            values, counts = engine.gather(ratio, freqs[sl], sc.P, sc.f0, sc.df)
            out[:, sl] = values.sum(-1) / np.maximum(1, counts)
            continue
        bins = np.rint((ratio[:, None] * freqs[sl, None] - sc.f0) / sc.df).astype(int)
        valid = (bins >= 0) & (bins < len(sc.P))
        values = sc.P[bins.clip(0, len(sc.P) - 1), np.arange(len(sc.t))]
        out[:, sl] = np.where(valid, values, 0).sum(-1) / np.maximum(1, valid.sum(-1))
    return out


def _peaks(event, xyz, cfg, freqs, backend):
    scores, f0 = np.zeros(len(xyz)), np.zeros(len(xyz))
    start = np.array([event.epoch + event.check.t[0]])
    end = np.array([event.epoch + event.check.t[-1]])
    if backend.is_gpu:
        from .gpu_engine import spectral_peaks

        block = batch_size(128 + 8 * len(event.train.t) + 4 * len(freqs), 65536)
    else:
        block = max(1, 1_000_000 // (32 * len(event.train.t)))
    block = min(block, max(1, 8_000_000 // (int(end[0] - start[0]) + 2)))
    for s in range(0, len(xyz), block):
        points = xyz[s : s + block]
        valid = within_range(event.track, points, start, end, cfg.c, cfg.max_range_m)
        ix = np.flatnonzero(valid[:, 0])
        if not len(ix):
            continue
        if backend.is_gpu:
            value, j = spectral_peaks(event.track, points[ix], event.epoch, cfg.c, event.train, freqs)
        else:
            b = _energy(event, points[ix], cfg.c, freqs)
            value, j = b.max(1), b.argmax(1)
        scores[s + ix], f0[s + ix] = value, freqs[j]
    return scores, f0


def locate_audio(events: list[AudioEvent], xyz, cfg: Settings, backend: Backend = CPU, frequencies=None):
    """固定 UTC 和每段候选航迹。只对训练片段扫频，首尾按锁定的频率验证。"""
    if cfg.delay_min_s != 0 or cfg.delay_max_s != 0:
        raise ValueError("频谱直接搜索需要确定的 UTC，请用已校正的录音时间并将延迟设为 0")
    if len(events) < cfg.min_events or len({e.name for e in events}) != len(events):
        raise ValueError("事件不足或重名")
    xyz = np.asarray(xyz, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("需要有效的 N×3 候选点")
    freqs = np.arange(80.0, 1251.0) if frequencies is None else np.asarray(frequencies, dtype=np.float64)
    if freqs.ndim != 1 or not len(freqs) or np.any(freqs <= 0) or not np.isfinite(freqs).all():
        raise ValueError("频率须为正")
    peaks = [_peaks(e, xyz, cfg, freqs, backend) for e in events]
    # 取对数避免一条很响的线独占总分。无航迹覆盖的点不能靠端点外推得分。
    loss = -np.mean([np.log1p(s) for s, _ in peaks], axis=0)
    i = int(loss.argmin())
    checks = []
    for e, (power, pitch) in zip(events, peaks):
        if not pitch[i]:
            checks.append(dict(event=e.name, track=None, supported=False))
            continue
        # 与上下移调的对照轨迹比。这里的标准化差值是诊断指标，没有概率含义。
        controls = np.r_[1.0, np.linspace(0.75, 0.94, 24), np.linspace(1.06, 1.25, 24)] * pitch[i]
        held = _energy(e, xyz[i : i + 1], cfg.c, controls, check=True)[0]
        excess = float(held[0] - np.median(held[1:]))
        contrast = excess / max(float(np.std(held[1:])), 0.1)
        checks.append(
            dict(
                event=e.name,
                track=e.aircraft,
                f0_hz=float(pitch[i]),
                train_db=float(power[i]),
                holdout_excess_db=excess,
                contrast=contrast,
                supported=excess >= 1 and contrast >= 2.5,
            )
        )
    far = np.linalg.norm(xyz[:, :2] - xyz[i, :2], axis=1) >= cfg.separation_m
    gap = float(loss[far].min() - loss[i]) if far.any() else None
    n = len({r["track"] for r in checks if r["supported"]})
    reasons = []
    if n < cfg.min_events:
        reasons.append("insufficient_distinct_tracks")
    if gap is None or gap <= cfg.margin:
        reasons.append("spatially_ambiguous")
    return (
        dict(
            index=i,
            checks=checks,
            reasons=reasons,
            status="inconclusive" if reasons else "candidate",
            loss=float(loss[i]),
            far_gap=gap,
            supported_tracks=n,
            delay_s=0.0,
        ),
        loss,
        np.zeros(len(xyz)),
    )
