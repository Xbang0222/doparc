"""First-pass workflow for unannotated local recordings. No dates or coordinates inferred from paths."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from . import scan_pool
from .backend import resolve
from .catalog import ANALYSIS_PROFILES, LOCAL_PROFILES
from .joint import Settings
from .media import Recording, decode
from .reporting.evidence import evidence_row, spectrum_evidence, tone_chart
from .retrieval.carrier import measure
from .retrieval.clock import FIXED_CLOCK, Clip, ClockPlan, MissingArchive, archive_loader, open_archive, search_clock
from .retrieval.endpoints import PRIMARY, additional_support, inspect
from .retrieval.profiles import profile as search_profile
from .retrieval.regional import Area, search_local
from .retrieval.terrain import Terrain
from .screening import LENGTH, SR, Detector, features
from .spectral import audio_frames
from .tones import survey

MIN_CURVE = 2.0
LOCAL_CLOCK = ClockPlan(-2, 2, step=1, fine=0.5)


@dataclass(frozen=True)
class Window:
    recording: Recording
    start: int
    stop: int
    info: dict
    digest: str

    @property
    def epoch(self):
        return None if self.recording.epoch is None else self.recording.epoch + self.start / SR

    @property
    def duration(self):
        return (self.stop - self.start) / SR

    def data(self):
        return self.recording.read(self.start, self.stop)

    def public(self):
        return dict(file=self.recording.number, start_s=self.start / SR, duration_s=self.duration, **self.info)


def partitions(samples, multiple):
    """Fixed disjoint windows keep the endpoint tests out of *all* selection windows.

    Short files supplied separately usually contain a single passage. Preserve them
    intact. Use equal blocks of up to 90 s on longer inputs to avoid a tiny tail.
    """
    if samples < 10 * SR:
        return []
    n = 1 if (multiple and samples <= 210 * SR) else math.ceil(samples / (90 * SR))
    return [(i * samples // n, (i + 1) * samples // n) for i in range(n)]


def _score_detector(detector, x, train):
    # The first and last half-second Fourier frames extend 0.25 s either side.
    start = math.ceil((train.t[0] - 0.25) * SR)
    stop = math.floor((train.t[-1] + 0.25) * SR)
    scores = [float(detector.score(features(x[k : k + LENGTH])[0])) for k in range(start, stop - LENGTH + 1, LENGTH)]
    return max(scores, default=None)


def local_offsets(samples):
    """按长度固定补查位置。返回原始采样偏移，不利用信号或留出段挑选起点。"""
    if samples < 40 * SR:
        return ()
    center = (samples - 30 * SR) // 2
    shifts = (-15, 0, 15) if samples >= 80 * SR else (0,)
    return tuple(center + offset * SR for offset in shifts)


def local_trace(x, cfg, train, start):
    """重算局部中段的白化与描线，检查每个拟合帧都在原拟合区域。"""
    inner, _ = audio_frames("short", x[start : start + 30 * SR], SR, cfg)
    times = inner.t + start / SR
    if times[0] < train.t[0] or times[-1] > train.t[-1]:
        raise ValueError("补查窗口超出原始拟合范围")
    return times, survey(inner, c=cfg.c)


def recover(x, cfg, train, info, *, retained=None):
    """只补充原来低于阈值的候选，联合检索仍使用完整录音。"""
    if info["quality"] >= MIN_CURVE:
        return info
    options = []
    for offset in local_offsets(len(x)):
        times, tracks = local_trace(x, cfg, train, offset)
        top = tracks[0][1]
        if top["curve_quality"] >= MIN_CURVE:
            options.append((top["curve_quality"], top["quality"], -offset, tracks, times))
    if not options:
        return info
    score, _, neg_start, tracks, times = max(options, key=lambda item: item[:3])
    if retained is not None:
        retained[:] = [times, tracks]
    return dict(
        info,
        tracks=[report for _, report in tracks],
        quality=score,
        local=dict(start_s=-neg_start / SR, duration_s=30, whole_quality=info["quality"]),
    )


def priority(w):
    """已有强候选优先。补查结果只占空位，弱信号诊断放在最后。"""
    tier = 2 if w.info["quality"] < MIN_CURVE else int("local" in w.info)
    return tier, -w.info["quality"], -w.info["tracks"][0]["quality"], w.recording.number, w.start


class _PreviewCache:
    """Retain only the leading windows. A miss recomputes the same training-only trace."""

    def __init__(self, limit):
        self.limit = limit
        self._data = {}

    def keep(self, w, split, trace):
        key = priority(w)
        self._data[key] = (split, *trace)
        if len(self._data) > self.limit:
            del self._data[max(self._data)]

    def load(self, w, cfg):
        key = priority(w)
        if key in self._data:
            return self._data[key]
        x = w.data()
        split = audio_frames("scan", x, SR, cfg)
        if "local" in w.info:
            times, tracks = local_trace(x, cfg, split[0], round(w.info["local"]["start_s"] * SR))
        else:
            times, tracks = split[0].t, survey(split[0], c=cfg.c)
        return split, times, tracks


def _scan_one(recording, start, stop, cfg, detector, recover_short, keep):
    x = recording.read(start, stop)
    split = audio_frames("scan", x, SR, cfg)
    train = split[0]
    tracks = survey(train, c=cfg.c)
    info = dict(
        tracks=[report for _, report in tracks],
        quality=tracks[0][1]["curve_quality"],
        detector=_score_detector(detector, x, train) if detector else None,
    )
    trace = [train.t, tracks]
    if recover_short:
        info = recover(x, cfg, train, info, retained=trace)
    window = Window(recording, start, stop, info, hashlib.sha256(x).hexdigest())
    return (window, split, trace) if keep else (window, None, None)


def screen_file(
    recording, cfg, *, multiple=False, detector=None, progress=None, recover_short=False, cache=None, workers=1
):
    windows = partitions(recording.samples, multiple)
    n = scan_pool.capacity(workers, len(windows))
    jobs = ((recording, start, stop, cfg, detector, recover_short, cache is not None) for start, stop in windows)
    ready = {}
    cursor = 0
    for i, (window, split, trace) in enumerate(scan_pool.run(_scan_one, jobs, n), 1):
        if cache is not None:
            cache.keep(window, split, trace)
        ready[window.start] = window
        if progress:
            progress(f"检查第 {recording.number} 个文件 · {i}/{len(windows)} 段 · {n} 个进程")
        while cursor < len(windows) and windows[cursor][0] in ready:
            yield ready.pop(windows[cursor][0])
            cursor += 1


def _independent(a, b):
    if a.digest == b.digest:
        return False
    if a.recording.number == b.recording.number:
        x, y = a.start / SR, b.start / SR
    elif a.epoch is not None and b.epoch is not None:
        x, y = a.epoch, b.epoch
    else:
        # Without clocks this is a shortlist only, never sent to retrieval.
        return True
    if min(x + a.duration, y + b.duration) > max(x, y) + 1.0e-6:
        return False
    return abs((x + a.duration / 2) - (y + b.duration / 2)) >= 90


def select(windows, limit, *, allow_weak=False):
    if type(limit) is not int or not 2 <= limit <= 6:
        raise ValueError("一次可联合检查 2–6 次过飞")
    ordered = sorted(windows, key=priority)
    out = []
    for w in ordered:
        if not allow_weak and w.info["quality"] < MIN_CURVE:
            break
        if all(_independent(w, e) for e in out):
            out.append(w)
            if len(out) == limit:
                break
    return sorted(out, key=lambda w: (w.recording.number, w.start))


def _compare(
    selected, splits, archive, terrain, clock, cfg, backend, progress, profile, *, near=None, fetch=False, workers=4
):
    if profile in ("carrier-fine", "carrier-path"):
        splits = [measure(w.data(), SR, cfg, frames=frames) for w, frames in zip(selected, splits, strict=True)]
    clips = [Clip(str(i), w.epoch, w.duration, f) for i, (w, f) in enumerate(zip(selected, splits, strict=True))]
    prepare = None
    if fetch:
        from .preparation import prepare_days

        prepare = partial(prepare_days, workers=workers, progress=progress)
    store = open_archive(archive, clips, clock, cfg, bbox=near.bounds() if near else None, prepare=prepare)
    loader = archive_loader(store, cfg)
    cache = str(terrain)
    coarse, fine = Terrain(cache, 7), Terrain(cache, 10)
    plan = search_profile(profile)
    device = resolve(backend)

    def update(phase, i, n, lag, score):
        if progress:
            stage = "初搜" if phase == "coarse" else "细搜"
            name = "区域核对" if near else "共同时间偏移"
            progress(f"{name} · {stage} {i}/{n} · {lag:g} 秒")

    options = dict(cfg=cfg, clock=clock, plan=plan, backend=device, progress=update)
    if near:
        p = search_local(clips[0], loader, fine, area=near, **options)
    else:
        p = search_clock(clips, loader, coarse, fine, **options)
    charts = []
    extra = []
    if p["ranked"]:
        banks = loader(clips, p["ranked_lag_s"])
        charts = spectrum_evidence(p, banks, splits, fine, cfg, plan)
        # 固定排名后独立检查首尾。附加记录不参与搜钟、重排或改变旧判分。
        extra = inspect(p, banks, splits, [(w.data(), SR) for w in selected], fine, cfg, plan)
    # The same explicit allowlist as in the experimental viewer. Keep raw guesses private.
    row = evidence_row(1, p, charts)
    for key in ("clock_trials", "plausible_lags_s", "lag_s", "time_gap", "other_lag_far_gap"):
        row[key] = p[key]
    row["backend"] = device.name
    row["min_events"] = cfg.min_events
    row["endpoint_hz"] = PRIMARY
    row["endpoint_gate"] = additional_support(p, extra, cfg.min_events) if extra and not near else None
    for target, item in zip(row["checks"], extra, strict=True):
        target["endpoint"] = item[str(PRIMARY)] if item else None
    return row, p


MediaPath = str | os.PathLike[str]
FirstSample = str | datetime


def analyze(
    paths: MediaPath | Iterable[MediaPath],
    out: MediaPath,
    *,
    starts: FirstSample | Iterable[FirstSample] | None = None,
    use_creation_time: bool = False,
    clock: ClockPlan | None = None,
    near: Area | None = None,
    fetch: bool = False,
    workers: int = 4,
    archive: MediaPath | None = None,
    terrain: MediaPath | None = None,
    detector: MediaPath | None = None,
    limit: int = 4,
    backend: str = "auto",
    profile: str = "v1",
    allow_weak: bool = False,
    recover_short: bool = False,
    save_private: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Screen local media and write analysis.json and index.html in a new or empty directory.

    Supply one time-zone-aware first-sample timestamp per file, or omit all
    times for a sound-only check. A positive clock lag means playback was
    later than capture. An archive enables aircraft comparison. Only fetch=True
    permits downloading flight data. Terrain lookup can request missing tiles.

    The return value follows dopgeo.api.recording_schema(). An internal match
    is always provisional. Only save_private=True writes an additional ranking.
    """
    from .reporting.recording import write_analysis

    if near is not None and not isinstance(near, Area):
        raise ValueError("单段区域请使用 Area")
    if profile not in (LOCAL_PROFILES if near else ANALYSIS_PROFILES):
        raise ValueError("当前模式不支持这个检索方案")
    if not isinstance(fetch, bool) or type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("请明确是否联网下载，建库进程数应为 1–64")
    if type(limit) is not int or not 2 <= limit <= 6:
        raise ValueError("一次可联合检查 2–6 次过飞")
    if fetch and not archive:
        from .preparation import default_archive

        archive = default_archive()
    if clock is None:
        clock = LOCAL_CLOCK if near else FIXED_CLOCK
    if not isinstance(clock, ClockPlan):
        raise ValueError("时间窗口请使用 ClockPlan")
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    if near and len(paths) != 1:
        raise ValueError("区域核对只接受一个文件，多段请使用联合检索")
    if isinstance(starts, (str, datetime)):
        starts = [starts]
    elif starts is not None:
        starts = list(starts)
    if starts and use_creation_time:
        raise ValueError("不能同时指定录音时刻和媒体创建时间")
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("请使用新的或空的报告目录，避免覆盖此前结果")
    if not paths or (starts is not None and len(starts) != len(paths)):
        raise ValueError("每个文件需要一个带时区的首样本时间，或全部不填")
    if len({Path(p).resolve() for p in paths}) != len(paths):
        raise ValueError("不能重复使用同一个文件")
    if terrain and not archive:
        raise ValueError("启用地形缓存时请同时指定航迹目录")
    model = Detector.load(detector) if detector else None
    cfg = Settings(delay_max_s=0, c=340.0, max_range_m=25000.0)
    reasons = []
    with TemporaryDirectory(prefix="dopgeo-audio-") as folder:
        cache = _PreviewCache(1 if near else limit)
        recordings = []
        windows = []
        for i, path in enumerate(paths, 1):
            if progress:
                progress(f"解码第 {i}/{len(paths)} 个文件")
            rec = decode(path, folder, i, start=starts[i - 1] if starts else None, use_creation_time=use_creation_time)
            recordings.append(rec)
            windows.extend(
                screen_file(
                    rec,
                    cfg,
                    multiple=near is not None or len(paths) > 1,
                    detector=model,
                    progress=progress,
                    recover_short=recover_short,
                    cache=cache,
                    workers=workers,
                )
            )
        selected = select(windows, limit, allow_weak=allow_weak)
        if near:
            selected = sorted(selected, key=priority)[:1]
        if not windows:
            reasons.append("too_short")
        elif near and not selected:
            reasons.append("no_passage")
        elif not near and len(selected) < 2:
            reasons.append("insufficient_passages")
        if any(w.epoch is None for w in selected):
            reasons.append("missing_clock")
        if not archive:
            reasons.append("missing_archive")
        result = None
        private = None
        splits = []
        preview = []
        # If nothing is usable, show the strongest rejected curve as a diagnostic.
        shown = selected or sorted(windows, key=lambda w: -w.info["quality"])[:1]
        for w in shown:
            split, times, tracks = cache.load(w, cfg)
            splits.append(split)
            preview.append(
                dict(**w.public(), selected=bool(selected), chart=tone_chart(split, tracks[0][0], times=times))
            )
        missing = []
        if not reasons:
            cfg = Settings(
                delay_max_s=0, c=cfg.c, max_range_m=cfg.max_range_m, min_events=max(2, math.ceil(0.75 * len(selected)))
            )
            try:
                result, private = _compare(
                    selected,
                    splits,
                    archive,
                    terrain or Path(archive) / "terrain",
                    clock,
                    cfg,
                    backend,
                    progress,
                    profile,
                    near=near,
                    fetch=fetch,
                    workers=workers,
                )
            except MissingArchive as err:
                reasons.append("missing_dates")
                missing = list(err.days)
            if result:
                reasons.extend(result["reasons"])
                if not near:
                    reasons.append("uncalibrated_wide_search")
        payload = dict(
            schema="dopgeo.recording/1",
            profile=profile,
            status="inconclusive",
            candidate=None,
            reasons=reasons,
            files=[r.public() for r in recordings],
            windows=[w.public() for w in windows],
            passages=preview,
            selected=len(selected),
            minimum_curve=None if allow_weak else MIN_CURVE,
            clock=asdict(clock),
            missing_dates=missing,
            search=result,
        )
    if near:
        payload["area_radius_m"] = near.radius_m
    if recover_short:
        payload["recover_short"] = True
    write_analysis(out, payload)
    if save_private and private:
        target = out / "private-ranking.json"
        with os.fdopen(os.open(target, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w", encoding="utf-8") as stream:
            json.dump(private, stream, allow_nan=False, indent=2)
    return payload
