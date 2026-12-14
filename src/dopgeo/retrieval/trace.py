"""Fixed-UTC, externally measured frequency trajectories. No waveform normalization here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backend import batch_size
from ..doppler import modeled_curve


@dataclass(frozen=True)
class TraceFrames:
    """Frequency observations and independent train/holdout masks measured in seconds."""

    t: np.ndarray
    f: np.ndarray
    keep: np.ndarray
    hold: np.ndarray
    coverage: tuple[float, float]
    offset: float = 0.0
    power_frames: tuple | None = None
    measured: dict | None = None

    @classmethod
    def automatic(cls, frames):
        """Infer a single training line. Keep both spectral endpoints strictly unseen."""
        from ..tones import trace_tones

        train, check = frames
        ridge = trace_tones(train, limit=2)[0]
        keep = ridge.observed.copy()
        # Forced evaluation of low-information cases is useful for controls,
        # but such estimates are always rejected at validation.
        if keep.sum() < 8:
            keep[:] = True
        return cls(
            train.t,
            ridge.hz,
            keep,
            np.zeros_like(keep),
            (float(check.t[0]), float(check.t[-1])),
            power_frames=frames,
            measured=ridge.summary(),
        )

    @classmethod
    def from_samples(cls, t, f, settings, coverage=None):
        t = np.asarray(t, float)
        f = np.asarray(f, float)
        if (
            t.ndim != 1
            or f.shape != t.shape
            or len(t) < 12
            or not np.isfinite([t, f]).all()
            or t[0] < 0
            or np.any(f <= 0)
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("描线时间和频率应为正且按时间递增")
        distance = np.minimum(t - t[0], t[-1] - t)
        edge = np.ptp(t) * settings.holdout
        keep = distance > edge + settings.guard_s
        hold = distance <= edge
        if keep.sum() < 8 or hold.sum() < 4:
            raise ValueError("描线拟合点或留出点不足")
        if coverage is None:
            coverage = (t[0], t[-1])
        if not np.isfinite(coverage).all() or coverage[0] > coverage[1]:
            raise ValueError("航迹检验时间范围无效")
        span = (min(float(coverage[0]), float(t[0])), max(float(coverage[1]), float(t[-1])))
        return cls(t, f, keep, hold, span)


def trace_fit(ratios, measured):
    """Fit one constant emission pitch by least squares, then score the relative residual.

    log1p is applied later by the common distinct-flight fusion. The 0.2% floor
    prevents small digitization differences from dominating the other recording.
    """
    hz = (ratios * measured).sum(axis=1) / (ratios * ratios).sum(axis=1)
    residual = measured / hz[:, None] - ratios
    variance = (residual * residual).mean(axis=1)
    power = 0.02**2 / (0.002**2 + variance)
    return power, hz


def scores(jobs, trace, backend, limit, *, motion="reported"):
    if motion not in ("reported", "arrival"):
        raise ValueError("未知的运动模型")
    t = trace.t[trace.keep]
    f = trace.f[trace.keep]
    if backend.is_gpu:
        import cupy as cp

        from ..gpu_engine import _check_track, _Chunk, _segments

        for job in jobs:
            _check_track(job.tracks[0])
        size = batch_size(512 + 48 * len(t), min(limit, (2**31 - 1) // len(t)))
        times, values = cp.asarray(t), cp.asarray(f)
        chunks = []
        for segs in _segments(jobs, size):
            group = _Chunk(jobs, segs)
            if motion == "arrival":
                from .arrival import device_ratios

                ratios = device_ratios(group, times)
            else:
                ratios = group.model(0, 1.0, times)
            peaks = trace_fit(ratios, values)
            chunks.append(cp.asnumpy(cp.stack(peaks)))
            del group, ratios, peaks
        return np.concatenate(chunks, axis=1)
    chunks = []
    size = max(1, 200_000 // len(t))
    for job in jobs:
        tr = job.tracks[0]
        for i in range(0, len(job), size):
            t0 = job.T1[i : i + size, None]
            if motion == "arrival":
                from .arrival import ratio

                # All observers in an anonymous event use the same clock. Accept
                # different starts in low-level scoring jobs as well.
                if np.all(t0 == t0[0, 0]):
                    r = ratio(t0[0, 0] + t, tr, job.obs[i : i + size], job.c)
                else:
                    r = np.concatenate(
                        [ratio(b + t, tr, p, job.c) for b, p in zip(t0[:, 0], job.obs[i : i + size], strict=True)]
                    )
            else:
                r = modeled_curve(t0 + t, tr.t, tr.P, tr.V, job.obs[i : i + size], 1.0, job.c)
            chunks.append(np.stack(trace_fit(r, f)))
    return np.concatenate(chunks, axis=1)


def validate(track, point, code, epoch, trace, hz, c, tolerance, *, motion="reported"):
    if motion == "arrival":
        from .arrival import ratio

        r = ratio(epoch + trace.t, track, point, c)[0]
    elif motion == "reported":
        r = modeled_curve(epoch + trace.t, track.t, track.P, track.V, point, 1.0, c)[0]
    else:
        raise ValueError("未知的运动模型")
    err = (trace.f / hz - r) ** 2
    train = float(np.sqrt(err[trace.keep].mean()))
    test = float(np.sqrt(err[trace.hold].mean()))
    return dict(track=str(code), hz=float(hz), train=train, holdout=test, supported=max(train, test) <= tolerance)
