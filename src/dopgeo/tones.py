"""Waveform-only evidence for moving tones. Nothing in this module sees flight data.

Use log frequency so the same drift in percent per second applies to every partial.
The time axis must be contiguous. In a blind test pass the training block alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .acceleration import native

OCTAVE = 384
DRIFT = (-1, 0, 1, 2, 3, 5, 7, 10, 14, 19, 26, 34)


def _shift(out, source, df, dt):
    """Add a shifted view without wrapping the beginning onto the end."""
    f, t = source.shape
    if abs(df) >= f or abs(dt) >= t:
        return
    out[max(0, -df) : min(f, f - df), max(0, -dt) : min(t, t - dt)] += source[
        max(0, df) : min(f, f + df), max(0, dt) : min(t, t + dt)
    ]


def _sample(spectrum, freq, first, step):
    z = np.clip((freq - first) / step, 0, len(spectrum) - 1)
    k = np.minimum(z.astype(int), len(spectrum) - 2)
    weight = (z - k).astype(np.float32)[:, None]
    return spectrum[k] + weight * (spectrum[k + 1] - spectrum[k])


@dataclass(frozen=True)
class Evidence:
    hz: np.ndarray
    local: np.ndarray
    sustained: np.ndarray
    harmonic: np.ndarray

    def weighted(self):
        # An octave match can strengthen an existing ridge but never create an
        # imaginary fundamental from a single strong higher partial.
        return self.sustained + 0.26 * np.minimum(self.harmonic, self.sustained)


def evidence(power, first, step):
    """Local contrast and seven-frame support on a fixed 250 ms hop."""
    if (
        power.ndim != 2
        or min(power.shape) < 6
        or not np.isfinite(power).all()
        or not np.isfinite((first, step)).all()
        or first <= 0
        or step <= 0
    ):
        raise ValueError("需要有效的频率、时间矩阵和正的频率步长")
    hz = first + step * np.arange(len(power))
    lo = max(55.0, hz[0])
    hi = min(2500.0, hz[-1])
    if hi <= lo * 1.25:
        raise ValueError("可用频段过窄")
    axis = lo * 2 ** (np.arange(int(OCTAVE * np.log2(hi / lo)) + 1) / OCTAVE)
    # Attenuate stationary lines and transients spanning many adjacent bins.
    p = np.asarray(power, dtype=np.float32)
    floor = p.mean(axis=1, keepdims=True)
    broad = uniform_filter1d(p - floor, max(3, round(40 / step)), axis=0)
    delta = p - floor - 0.45 * broad
    # Bounded frame weights keep a loud consonant from dominating the whole event.
    rms = np.sqrt(np.mean(delta**2, axis=0, keepdims=True))
    delta *= np.clip(np.median(rms) / (rms + 0.01), 0.48, 1.18)
    delta = np.clip(delta, -4.0, 14.0)
    local = _sample(delta, axis, first, step)
    best = np.zeros_like(local)
    norm = np.minimum(3, np.arange(local.shape[1])) + np.minimum(3, np.arange(local.shape[1])[::-1]) + 1
    for drift in DRIFT:
        trace = local.copy()
        for offset in (-3, -2, -1, 1, 2, 3):
            _shift(trace, local, -offset * drift, offset)
        np.maximum(best, trace, out=best)
    best /= norm[None, :]
    coherent = np.sqrt(np.maximum(local, 0) * np.maximum(best - 0.7, 0))
    partial = np.zeros_like(local)
    smooth = gaussian_filter1d(coherent, 1.5, axis=0)
    for ratio in (2.0, 0.5, 1.5, 2 / 3, 3.0, 1 / 3):
        delta_k = round(OCTAVE * np.log2(ratio))
        if abs(delta_k) >= len(smooth):
            continue
        target = slice(max(0, -delta_k), min(len(smooth), len(smooth) - delta_k))
        other = slice(max(0, delta_k), min(len(smooth), len(smooth) + delta_k))
        np.maximum(partial[target], smooth[other], out=partial[target])
    return Evidence(axis, local, coherent, partial)


def coherent_power(scorer):
    """Return training-only evidence on the original linear lookup grid."""
    data = evidence(scorer.P, scorer.f0, scorer.df)
    freq = scorer.f0 + scorer.df * np.arange(len(scorer.P))
    bins = OCTAVE * np.log2(freq / data.hz[0])
    traced = _sample(data.weighted(), bins, 0, 1)
    traced[(freq < data.hz[0]) | (freq > data.hz[-1])] = 0.0
    # Retain a weak broadband floor for missing harmonics and deep fades.
    return np.ascontiguousarray(0.28 * scorer.P + 1.35 * traced, dtype=np.float32)


@dataclass(frozen=True)
class Ridge:
    """One regularized trend, plus a mask for genuinely observed frames."""

    hz: np.ndarray
    observed: np.ndarray
    strength: float
    fall: float
    harmonic_fraction: float
    continuity: float
    quality: float

    def summary(self):
        return dict(
            first_hz=float(self.hz[0]),
            last_hz=float(self.hz[-1]),
            fall=self.fall,
            supported_frames=int(self.observed.sum()),
            frames=len(self.hz),
            strength=self.strength,
            continuity=self.continuity,
            harmonic_fraction=self.harmonic_fraction,
            quality=self.quality,
        )


def _path(weight):
    """Viterbi over pitch and velocity, penalizing bends, not just large pitch changes.

    At 4 frames/s a jump of 1 bin is roughly 0.72%/s. Neighbouring velocity
    states may be exchanged. A small negative drift accommodates RPM variation.
    """
    bins, steps = weight.shape
    rates = np.asarray(DRIFT)
    cost = 0.025 * np.abs(rates - 1).astype(np.float32)[:, None]
    engine = native()
    if engine is not None and weight.dtype == np.float32 and weight.size * len(rates) <= 64 << 20:
        return np.asarray(engine.ridge_path(weight, DRIFT, cost[:, 0].tolist(), 0.48), dtype=int)
    base = np.arange(len(rates), dtype=np.uint8)[:, None]
    previous = base.clip(1, None) - 1
    following = np.minimum(base + 1, len(rates) - 1)
    index = np.arange(bins)[None, :] + rates[:, None]
    valid = (index >= 0) & (index < bins)
    flat = (index.clip(0, bins - 1) + base.astype(np.int32) * bins).ravel()
    back = np.empty((steps, len(rates), bins), dtype=np.uint8)
    scores = np.broadcast_to(weight[:, 0], valid.shape).copy()
    for j in range(1, steps):
        # Fetch the previous pitch at each proposed drift. Comparing adjacent
        # velocities *before* the gather keeps both transitions on that pitch.
        up = scores[np.minimum(base[:, 0] + 1, len(rates) - 1)] - 0.48
        down = scores[np.maximum(base[:, 0].astype(int) - 1, 0)] - 0.48
        choose = (down > scores) & (down >= up)
        back[j] = np.where(choose, previous, np.where(up > scores, following, base))
        branch = np.maximum(np.maximum(up, down), scores)
        scores = branch.ravel()[flat].reshape(valid.shape) + weight[None, :, j] - cost
        scores[~valid] = -np.inf
    rate, k = map(int, np.unravel_index(np.argmax(scores), scores.shape))
    path = np.empty(steps, dtype=int)
    path[-1] = k
    for j in range(steps - 1, 0, -1):
        k += rates[rate]
        rate = int(back[j, rate, k])
        path[j - 1] = k
    return path


def _observation(data, path):
    frames = np.arange(len(path))
    center = data.hz[path]
    track = data.sustained[path, frames]
    harmonic = data.harmonic[path, frames]
    # Sub-bin estimates, avoiding quantization on the upper harmonics.
    mid = np.clip(path, 1, len(data.hz) - 2)
    a, b, c = (data.local[mid + k, frames] for k in (-1, 0, 1))
    offset = np.clip(0.5 * (a - c) / np.minimum(-1.0e-5, a + c - 2 * b), -0.5, 0.5)
    hz = center * 2 ** (offset / OCTAVE)
    usable = (track >= 2.0) & (data.local[path, frames] > 1.5)
    n = max(1, len(path) // 8)
    drop = float(1 - np.median(hz[-n:]) / np.median(hz[:n]))
    # A high score in one isolated burst is not a continuous moving line.
    blocks = np.array_split(usable, min(6, len(path)))
    continuity = float(np.mean([np.mean(block) >= 0.4 for block in blocks]))
    strength = float(np.mean(np.minimum(track, 10.0)))
    harmonics = float(np.mean(usable & (harmonic >= 3.0)))
    quality = float(strength * continuity * np.clip((drop - 0.015) / 0.09, 0.0, 1.0) * (1 + 0.3 * harmonics))
    return Ridge(hz, usable, strength, drop, harmonics, continuity, quality)


def trace_tones(scorer, *, limit=2):
    """Follow several simultaneous ridges. Score only on the given audio block."""
    if type(limit) is not int or not 1 <= limit <= 4 or not np.allclose(np.diff(scorer.t), 0.25):
        raise ValueError("自动追踪需要连续的 0.25 秒帧，最多追踪四条线")
    if len(scorer.t) > 1200:
        raise ValueError("请先分成不超过 300 秒的连续片段")
    data = evidence(scorer.P, scorer.f0, scorer.df)
    weight = np.ascontiguousarray(np.minimum(data.weighted(), 12.0) + 0.15 * data.local, dtype=np.float32)
    output = []
    for _ in range(limit):
        path = _path(weight)
        row = _observation(data, path)
        output.append(row)
        if len(output) == limit or row.strength < 0.5:
            break
        # Suppress the previously tracked band, retaining crossings and other sources.
        distance = np.abs(data.hz[:, None] - row.hz)
        weight[distance < np.maximum(7.0, 0.016 * row.hz)] *= 0.05
    return sorted(output, key=lambda r: -r.quality)


def characterize(scorer, ridge, c=340.0):
    """Use a straight pass as a plausibility check, never as a hard aircraft label."""
    from .doppler import fit_straight_line

    result = dict(**ridge.summary(), curve_quality=0.0, fit=None)
    keep = ridge.observed
    if keep.sum() < 8 or ridge.fall < 0.025 or ridge.continuity < 0.5:
        return result
    t, hz = scorer.t[keep], ridge.hz[keep]
    fit = fit_straight_line(t, hz, c=c, n_boot=0, v_bounds=(15.0, min(0.85 * c, 210.0)))
    relative = fit.rms_hz / fit.f0
    plausible = 1 / (1 + (relative / 0.016) ** 2)
    # A CPA far outside the clip leaves little information about curvature.
    span = max(1.0, float(np.ptp(t)))
    edge = max(t[0] - fit.t_cpa, fit.t_cpa - t[-1], 0.0)
    quality = float(ridge.quality * plausible / (1 + (edge / span * 2) ** 2))
    return dict(
        result,
        curve_quality=quality,
        fit=dict(pitch_hz=fit.f0, speed_m_s=fit.v, slant_m=fit.d, arrival_cpa_s=fit.t_cpa, relative_rms=relative),
    )


def survey(scorer, *, c=340.0, limit=2):
    """Order physically plausible moving tones without using an archive, labels or check samples."""
    curves = trace_tones(scorer, limit=limit)
    reports = [characterize(scorer, r, c) for r in curves]
    order = sorted(range(len(reports)), key=lambda i: (-reports[i]["curve_quality"], -reports[i]["quality"], i))
    return [(curves[i], reports[i]) for i in order]
