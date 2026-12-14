"""单事件与多事件共用的描线打分。只对不同的听到时刻建模一次，保留整条延迟剖面。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backend import CPU, Backend, batch_size
from .doppler import modeled_curve
from .engine import Track
from .score import TraceScorer


@dataclass(frozen=True)
class Sweep:
    """第 k 帧、延迟 j 的模型下标为 frame[k] + D - 1 - j。正延迟表示现场早于录制。"""

    offsets: np.ndarray
    frame: np.ndarray
    delays: np.ndarray
    trace: TraceScorer
    f0: float

    @classmethod
    def build(cls, trace: TraceScorer, f0: float, delays, step: float, anchor: float = 0.0) -> Sweep:
        delays = np.asarray(delays, dtype=float)
        t = trace.t
        if (not np.isfinite([step, f0, anchor]).all() or min(step, f0) <= 0 or delays.ndim != 1
                or not delays.size or not np.isfinite(delays).all()
                or not np.allclose(np.diff(delays), step, rtol=0, atol=1e-9)):
            raise ValueError("延迟须为等间隔递增网格，频率和步长须为正数")
        if not t.size or not np.isfinite(t).all() or not np.isfinite(trace.f).all() or np.any(trace.f <= 0):
            raise ValueError("需要有效的描线时间和正频率")
        frame = np.rint((t - t[0]) / step)
        if not np.allclose(t - t[0], frame * step, rtol=0, atol=1e-8):
            raise ValueError("描线必须与扫描步长对齐")
        size = int(frame[-1]) + len(delays)
        if size > 5_000_000:
            raise ValueError("单个事件跨度过长，请按连续片段切分")
        return cls((t[0] - anchor - delays[-1]) + step * np.arange(size),
                   frame.astype(np.int32), delays, trace, float(f0))

    def score(self, track: Track, obs, times, c: float, backend: Backend = CPU) -> np.ndarray:
        """返回 (位置, 延迟) RMS，不在此处选择最佳时钟。大区域由调用方分块归并。"""
        obs = np.asarray(obs, float)
        times = np.broadcast_to(np.asarray(times, float), (len(obs),))
        n, d = len(obs), len(self.delays)
        out = np.empty((n, d))
        if backend.is_gpu:
            from .gpu_engine import sweep_rms

            block = batch_size(128 + 8 * (len(self.offsets) + d), 262144)
            for i in range(0, n, block):
                sl = slice(i, i + block)
                out[sl] = sweep_rms(track, obs[sl], times[sl], c, self)
            return out

        # 先建模后按下标取帧。位置和延迟分别分块，防止长录音撑爆进程池。
        block = max(1, min(256, 250_000 // len(self.offsets), 1_000_000 // len(self.frame)))
        width = max(1, 1_000_000 // (block * len(self.frame)))
        for i in range(0, n, block):
            sl = slice(i, i + block)
            f = modeled_curve(times[sl, None] + self.offsets, track.t, track.P, track.V, obs[sl], self.f0, c)
            for j in range(0, d, width):
                idx = self.frame + (d - 1 - np.arange(j, min(j + width, d)))[:, None]
                out[sl, j:j + width] = self.trace.rms(np.ascontiguousarray(f[:, idx]))
        return out


def shared_profile(jobs, sweeps, backend=CPU, limit=65536):
    """Return the joint relative RMS over a common clock, in input job order."""
    if len(sweeps)!=2 or not np.array_equal(sweeps[0].delays, sweeps[1].delays):
        raise ValueError("两条曲线必须使用同一延迟网格")
    if limit<1:
        raise ValueError("批次上限须为正")
    if backend.is_gpu:
        from .gpu_engine import shared_profile as gpu_profile

        return gpu_profile(jobs, sweeps, limit)
    parts=[]
    for job in jobs:
        scores=[s.score(tr,job.obs,job.T1,job.c)/s.f0 for s,tr in zip(sweeps,job.tracks,strict=True)]
        parts.append(np.sqrt((scores[0]**2+scores[1]**2)/2))
    return np.concatenate(parts) if parts else np.empty((0,len(sweeps[0].delays)))
