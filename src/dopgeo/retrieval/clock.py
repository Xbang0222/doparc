"""Select a common playback delay using only training data. Never shift one pass alone."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from ..backend import CPU
from ..geo import haversine_m
from .batch import BatchInput, prefetch
from .search import SearchPlan, prepare_grid, retrieve
from .tracks import time_slice


@dataclass(frozen=True)
class ClockPlan:
    """Positive lag means the supplied playback clock is later than capture."""

    low: float = 0.0
    high: float = 0.0
    step: float = 5.0
    fine: float = 1.0
    peaks: int = 2

    def __post_init__(self):
        if (
            not np.isfinite([self.low, self.high, self.step, self.fine]).all()
            or not 0.05 <= self.fine <= self.step
            or self.high < self.low
            or type(self.peaks) is not int
            or not 1 <= self.peaks <= 5
        ):
            raise ValueError("延迟或网格设置无效")
        for n, cap in (((self.high - self.low) / self.step, 720), (self.step / self.fine, 120)):
            if n > cap or abs(n - round(n)) > 1.0e-6:
                raise ValueError("粗网格须覆盖两个端点，细网格须整除粗步长，范围不能过大")

    def initial(self):
        return [round(self.low + i * self.step, 8) for i in range(round((self.high - self.low) / self.step) + 1)]

    def refine(self, scores):
        """Choose separated basins, not multiple adjacent samples from one peak."""
        order = sorted((k for k, v in scores.items() if v is not None), key=lambda k: (-scores[k], k))
        peaks = []
        for offset in order:
            if all(abs(offset - x) > self.step + 1e-8 for x in peaks):
                peaks.append(offset)
                if len(peaks) == self.peaks:
                    break
        n = round(self.step / self.fine)
        times = {round(x + self.fine * k, 8) for x in peaks for k in range(1 - n, n)}
        return sorted(t for t in times if self.low <= t <= self.high and t not in scores)


@dataclass(frozen=True)
class Clip:
    name: str
    epoch: float
    duration: float
    frames: object

    def __post_init__(self):
        if not self.name or not np.isfinite((self.epoch, self.duration)).all() or self.duration <= 0:
            raise ValueError("片段名称、时间或时长无效")


def date(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).date().isoformat()


class MissingArchive(FileNotFoundError):
    """UTC dates required for the complete search range, including midnight crossings."""

    def __init__(self, days):
        self.days = tuple(days)
        super().__init__("缺少航迹或飞机表的 UTC 日期 " + "、".join(self.days))


def required_windows(clips, clock, cfg):
    """Union of UTC days and intervals, padded for propagation and sparse samples."""
    windows = []
    days = set()
    for clip in clips:
        a = clip.epoch - clock.high - cfg.max_range_m / cfg.c - 2.0 - 60.0
        b = clip.epoch - clock.low + clip.duration + 2.0 + 60.0
        windows.append((a, b))
        days.update(date(t * 86400) for t in range(int(a // 86400), int(b // 86400) + 1))
    if not days:
        raise ValueError("缺少待检索时窗")
    return sorted(days), windows


def open_archive(root, clips, clock, cfg, *, bbox=None, prepare=None):
    """Single and joint searches use the same clock range, padding and readiness checks."""
    days, windows = required_windows(clips, clock, cfg)
    if prepare is not None:
        prepare(root, days)
    paths = [Path(root) / (day + ".parquet") for day in days]
    missing = [p.stem for p in paths if not p.is_file() or not p.with_name(p.stem + "_aircraft.parquet").is_file()]
    if missing:
        raise MissingArchive(missing)
    from ..store import FlightStore

    return FlightStore(paths, windows=windows, bbox=bbox)


def _gate(result, choices, lag, clock, cfg):
    """Independent time ambiguity and distant spatial competitors across trials."""
    leader = result["ranked"][0]
    score = leader["score"]
    other_time = [
        rows[0]["score"]
        for offset, rows in choices.items()
        if rows and abs(offset - lag) >= clock.step - 1e-8 and offset != lag
    ]
    different = [row for k, rows in choices.items() if k != lag for row in rows]
    far = []
    if different:
        dist = haversine_m(
            leader["lat"],
            leader["lon"],
            np.array([r["lat"] for r in different]),
            np.array([r["lon"] for r in different]),
        )
        far = [r["score"] for r, d in zip(different, dist, strict=True) if d >= cfg.separation_m]
    time_gap = float(score - max(other_time)) if other_time else None
    other_gap = float(score - max(far)) if far else None
    reasons = list(result["reasons"])
    if clock.low != clock.high:
        if time_gap is None or time_gap <= cfg.margin:
            reasons.append("time_ambiguous")
        if lag in (clock.low, clock.high):
            reasons.append("time_boundary")
        if other_gap is not None and other_gap <= cfg.margin and "spatially_ambiguous" not in reasons:
            reasons.append("spatially_ambiguous")
    return reasons, time_gap, other_gap


FIXED_CLOCK = ClockPlan()
DEFAULT_SEARCH = SearchPlan()


def search_clock(
    clips,
    load_banks,
    terrain,
    fine,
    *,
    cfg,
    clock=FIXED_CLOCK,
    plan=DEFAULT_SEARCH,
    backend=CPU,
    depth=1,
    progress=None,
):
    """Globally search each shared lag. Check exactly one winner after the sweep.

    load_banks receives all clips and a single lag in seconds, and returns
    one bank per clip. This also makes the synthetic and real clocks comparable.
    """
    start = perf_counter()
    clips = tuple(clips)
    if not 2 <= len(clips) <= 6 or len({c.name for c in clips}) != len(clips):
        raise ValueError("需 2–6 段不同的录音")
    sorted_clips = sorted(clips, key=lambda c: c.epoch)
    if any(a.epoch + a.duration > b.epoch + 1e-6 for a, b in zip(sorted_clips, sorted_clips[1:])):
        raise ValueError("不能把重叠录音当成独立过飞")
    frames = tuple(c.frames for c in clips)

    def stage(lag):
        banks = tuple(load_banks(clips, lag))
        if any(
            abs(b.epoch - (c.epoch - lag)) > 1.0e-6 or abs(b.duration - c.duration) > 1.0e-6
            for b, c in zip(banks, clips, strict=True)
        ):
            raise ValueError("所有片段必须采用同一个时钟偏差")
        return BatchInput.load(lambda: (banks, frames), plan)

    winner = None
    selected = None
    choices = {}
    trace = []
    scores = {}
    for phase in ("coarse", "fine"):
        offsets = clock.initial() if phase == "coarse" else clock.refine(scores)
        with closing(prefetch(offsets, stage, depth=depth)) as stream:
            for i, (lag, item) in enumerate(stream, 1):
                grid = prepare_grid(item.banks, frames, terrain, cfg, plan, backend=backend, inputs=item.grid)
                training = retrieve(
                    item.banks,
                    frames,
                    terrain,
                    fine,
                    cfg=cfg,
                    plan=plan,
                    backend=backend,
                    prepared=grid,
                    defer=True,
                    groups=True,
                )
                scores[lag] = training.score
                choices[lag] = training.result["ranked"]
                trace.append(
                    dict(lag_s=lag, score=training.score, phase=phase, cells=training.result["stats"]["distinct_cells"])
                )
                if training.score is not None and (
                    winner is None or (-training.score, lag) < (-winner.score, selected)
                ):
                    selected, winner = lag, training
                if progress:
                    progress(phase, i, len(offsets), lag, training.score)
                del grid, training, item
    if winner is None:
        result = dict(ranked=[], status="inconclusive", candidate=None, checks=[], reasons=["no_coverage"], stats={})
        gap = other = None
    else:
        result = winner.validate()
        reasons, gap, other = _gate(result, choices, selected, clock, cfg)
        if reasons:
            result.update(status="inconclusive", candidate=None, reasons=reasons)
    near = [t for t, s in scores.items() if s is not None and winner.score - s <= cfg.margin]
    uncertain = winner is None or "time_ambiguous" in result["reasons"] or "time_boundary" in result["reasons"]
    result.update(
        lag_s=None if uncertain else selected,
        ranked_lag_s=selected,
        plausible_lags_s=sorted(near),
        time_gap=gap,
        other_lag_far_gap=other,
        clock_trials=trace,
    )
    result["stats"]["search_seconds"] = perf_counter() - start
    return result


def archive_loader(store, cfg, *, speeds=(20.0, 180.0)):
    def load(clips, lag):
        return [
            time_slice(store, clip.epoch - lag, clip.duration, c=cfg.c, max_range_m=cfg.max_range_m, speeds=speeds)
            for clip in clips
        ]

    return load
