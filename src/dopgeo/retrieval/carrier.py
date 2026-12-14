"""Experimental sub-bin measurement of a sustained, dominant carrier.

Only the fit interval is read. A monotone line alone is not enough for
acceptance: the chosen track still has to predict the original outer frames.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..audio import compute_spectrogram
from ..spectral import audio_frames
from .trace import TraceFrames


def measure(x, sr, cfg, *, frames=None):
    pair = audio_frames("track", x, sr, cfg) if frames is None else frames
    train, check = pair
    spec = compute_spectrogram(x, sr, win_s=0.5, hop_s=0.25, fmin=55, fmax=1800, whiten=False)
    columns = np.searchsorted(spec.t, train.t)
    if np.any(columns >= len(spec.t)) or not np.array_equal(spec.t[columns], train.t):
        raise ValueError("频谱时间轴不一致")
    db = np.asarray(spec.db[:, columns], dtype=np.float64)
    # Work with sub-bin peaks, not the plateau of an already clipped score.
    local = db - gaussian_filter1d(db, 25 / spec.df, axis=0)
    peak = db - db.max(axis=0, keepdims=True)
    moving = local - np.maximum(0, np.median(local, axis=1, keepdims=True))
    support = np.clip(moving, 0, 26) + np.clip(16 + peak * 0.7, 0, 16)
    scores = support.copy()
    # Allow a rapid fall through closest approach and small upward fluctuations.
    ids = np.arange(len(spec.f))
    steps = np.maximum(1, np.rint(0.003 * spec.f / spec.df)).astype(int)
    jumps = np.unique(np.r_[np.arange(-2, 10), [12, 15, 18, 22, 27, 33, 40]])
    parent = ids[None, :] + jumps[:, None]
    allowed = (parent >= 0) & (parent < len(ids)) & (jumps[:, None] <= np.maximum(8, steps * 8))
    parent = np.clip(parent, 0, len(ids) - 1)
    penalty = np.where(allowed, np.abs(jumps[:, None]) * 0.7 / steps + 1.3 * (jumps[:, None] < 0), np.inf)
    back = np.zeros(scores.shape, np.int32)
    for j in range(1, scores.shape[1]):
        values = scores[parent, j - 1] - penalty
        best = np.argmax(values, axis=0)
        scores[:, j] += values[best, ids]
        back[:, j] = parent[best, ids]
    path = np.empty(scores.shape[1], np.int32)
    path[-1] = np.argmax(scores[:, -1])
    for j in range(len(path) - 1, 0, -1):
        path[j - 1] = back[path[j], j]
    # Recenter on an actual spectral maximum before fitting a parabola.
    columns = np.arange(len(path))
    around = np.clip(path + np.arange(-2, 3)[:, None], 1, len(ids) - 2)
    k = around[np.argmax(db[around, columns], axis=0), columns]
    left, center, right = (db[k + n, columns] for n in (-1, 0, 1))
    fine = np.clip(0.5 * (left - right) / np.minimum(-1e-7, left + right - 2 * center), -0.5, 0.5)
    hz = spec.f[k] + fine * spec.df
    good = (center >= left) & (center >= right) & (local[k, columns] >= 5) & (moving[k, columns] >= 3)
    width = max(1, len(path) // 8)
    change = float(1.0 - np.median(hz[-width:]) / np.median(hz[:width]))
    continuity = float(good.mean())
    strength = float(np.median(np.maximum(moving[k, columns], 0.0)))
    measured = dict(
        supported_frames=int(good.sum()),
        continuity=continuity,
        fall=change,
        quality=float(min(10.0, strength) * continuity * np.clip((change - 0.005) / 0.05, 0.0, 1.0)),
    )
    # Forced negative controls still get a rank, with the real measured count
    # used to prevent a sparse line from passing.
    keep = good if good.sum() >= 8 else np.ones_like(good)
    return TraceFrames(
        train.t,
        hz,
        keep,
        np.zeros_like(keep),
        (float(check.t[0]), float(check.t[-1])),
        power_frames=pair,
        measured=measured,
    )
