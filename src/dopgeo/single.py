"""单航迹任务的打分。几何、调度与求解解耦，CPU 和 GPU 共用筛选与并列规则。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backend import Backend, batch_size
from .doppler import modeled_curve
from .engine import Track
from .score import BrightnessScorer, EventSpec, TraceScorer
from .sweep import Sweep


@dataclass
class Candidates:
    track: Track
    obs: np.ndarray
    rows: pd.DataFrame


def _best(plan, track, obs, times, c, backend):
    """逐块丢弃非最优延迟，单事件不需要整张位置 × 时钟矩阵。"""
    rms = np.empty(len(obs))
    delay = np.empty(len(obs))
    block = max(1, 4_000_000 // len(plan.delays))
    for s in range(0, len(obs), block):
        sl = slice(s, s + block)
        scores = plan.score(track, obs[sl], times[sl], c, backend)
        j = scores.argmin(1)
        rms[sl], delay[sl] = scores[np.arange(len(j)), j], plan.delays[j]
    return rms, delay


def _brightness(track, obs, times, shifts, scorer, scales, c, backend):
    """有描线时每点只算一个延迟，没有描线时扫描全部延迟。"""
    ev = scorer.ev
    offsets = scorer.t - ev.t_cpa
    d = shifts.shape[1]
    if backend.is_gpu:
        block = batch_size(d * (128 + 8 * len(offsets) + 4 * len(scales)), max(1, 262144 // d))
    else:
        block = max(1, 256_000 // (d * max(len(offsets), len(scales))))
    out = np.empty((len(obs), d), np.float32)
    for i in range(0, len(obs), block):
        sl = slice(i, i + block)
        base = times[sl, None] - shifts[sl]
        if backend.is_gpu:
            from .gpu_engine import single_brightness

            out[sl] = single_brightness(track, obs[sl], base, offsets, c, scorer, scales)
        else:
            q = base[..., None] + offsets
            freq = modeled_curve(q.reshape(len(q), -1), track.t, track.P, track.V, obs[sl], ev.f0, c)
            out[sl] = scorer.score(freq.reshape(q.shape), scales).max(-1)
    return out


def score_single(batch: Candidates, ev: EventSpec, t_abs: float, tol_s: float, cfg,
                 tracer: TraceScorer | None, scorer: BrightnessScorer | None, backend: Backend):
    track, obs, out = batch.track, batch.obs, batch.rows.copy()
    sg = cfg.score_grid
    if tol_s <= sg.dt_max:
        times = np.full(len(out), t_abs, dtype=float)
        delays = sg.deltas
    else:
        times = out["T"].to_numpy(float)
        n = int(round(cfg.single_dt_max / sg.dt_step))
        delays = np.arange(-n, n + 1) * sg.dt_step

    rest = None
    if tracer is not None and 0 < cfg.fine_top_n < len(out):
        coarse = TraceScorer(ev, fs_max=sg.fs_max, step=1.0)
        dc = np.arange(np.floor(delays.min()), np.ceil(delays.max()) + 0.5)
        plan = Sweep.build(coarse, ev.f0, dc, 1.0, ev.t_cpa)
        rms, _ = _best(plan, track, obs, times, cfg.c, backend)
        out["rms_coarse"] = rms
        keep = np.sort(np.argsort(rms)[:cfg.fine_top_n])
        if cfg.single_keep_coarse:
            rest = out.drop(out.index[keep])
        out = out.iloc[keep].reset_index(drop=True)
        times, obs = times[keep], obs[keep]

    if tracer is not None:
        plan = Sweep.build(tracer, ev.f0, delays, sg.dt_step, ev.t_cpa)
        out["rms"], out["delta"] = _best(plan, track, obs, times, cfg.c, backend)
    if scorer is not None:
        shifts = (out["delta"].to_numpy()[:, None] if tracer is not None
                  else np.broadcast_to(delays, (len(out), len(delays))))
        b = _brightness(track, obs, times, shifts, scorer, sg.scales, cfg.c, backend)
        out["bright"] = b.max(1)
        if tracer is None:
            out["delta"] = delays[b.argmax(1)]
    return pd.concat([out, rest], ignore_index=True) if rest is not None else out
