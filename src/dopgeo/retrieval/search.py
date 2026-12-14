"""Joint, hierarchical retrieval for two to six anonymous, fixed-clock observations."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..backend import CPU
from ..engine import ScoreJob
from ..geo import haversine_m
from ..joint import Settings, within_range
from ..spectral import AudioEvent, _energy
from . import trace
from .arrival import harmonic_score
from .grid import Grid, Ranking, fuse, intersect
from .tracks import METERS_PER_DEG, wrap


@dataclass(frozen=True)
class SearchPlan:
    grid: Grid = Grid(1000, 15000)
    # Number of spatially distinct seeds, refinement half-width and spacing (m).
    stages: tuple = ((384, 1000, 200), (96, 240, 40), (32, 60, 10))
    low_hz: int = 80
    high_hz: int = 1250
    observer_height: float = 2.0
    batch: int = 131072
    motion: str = "reported"
    harmonic_weight: float = 0.0
    boundary_retries: int = 0

    def __post_init__(self):
        if not all(type(n) is int for n in (self.low_hz, self.high_hz, self.batch, self.boundary_retries)):
            raise ValueError("频带、批大小和边界重试次数须为整数")
        if not 0 <= self.boundary_retries <= 8:
            raise ValueError("边界重试次数应为 0 至 8")
        if not 1 <= self.low_hz <= self.high_hz <= 20000 or self.batch < 1 or not np.isfinite(self.observer_height):
            raise ValueError("无效的频带、批大小或观测高度")
        if self.motion not in ("reported", "arrival") or not 0 <= self.harmonic_weight <= 1:
            raise ValueError("多普勒模型或谐波权重无效")
        last = self.grid.spacing
        for n, half, step in self.stages:
            if (
                not all(type(v) is int for v in (n, half, step))
                or n * (2 * (half // max(1, step)) + 1) ** 2 > 8_000_000
            ):
                raise ValueError("细化网格需要整数参数，每级最多八百万点")
            if not 1 <= n <= 10000 or not 0 < step < last or not step <= half <= step * 100:
                raise ValueError("细化阶段需逐步缩小步长并限制网格规模")
            last = step

    @classmethod
    def exploratory(cls):
        """A denser grid with a position-derived motion model. Not the v1 benchmark."""
        return cls(
            grid=Grid(750, 15000),
            stages=((768, 900, 150), (160, 210, 35), (48, 50, 10)),
            motion="arrival",
            harmonic_weight=0.35,
            batch=65536,
        )

    @classmethod
    def fine(cls):
        """High-recall diagnostic: smaller spacing and more retained hypotheses, v1 physics."""
        return cls(
            grid=Grid(500, 15000),
            stages=((1536, 700, 100), (256, 150, 25), (64, 35, 5)),
            boundary_retries=2,
        )

    @property
    def freqs(self):
        return np.arange(self.low_hz, self.high_hz + 1, dtype=np.float64)


def bounds(split):
    if isinstance(split, trace.TraceFrames):
        return split.coverage
    return float(split[1].t[0]), float(split[1].t[-1])


def _jobs(bank, frames, ids, xyz, cfg, plan, backend=CPU):
    """Group by trajectory; reject extrapolated audio and out-of-range paths."""
    pad = 0.25 if plan.motion == "arrival" else 0.0
    first, last = bounds(frames)
    start = np.array([bank.epoch + first - pad])
    end = np.array([bank.epoch + last + pad])
    mask = None
    if backend.is_gpu and len(ids) >= 65536:
        from .coverage import device_mask

        mask = device_mask(bank, ids, xyz, start[0], end[0], cfg.c, cfg.max_range_m)
    order = np.argsort(ids, kind="stable")
    for ix in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
        if not len(ix):
            continue
        tr = bank.track(ids[ix[0]])
        for pos in range(0, len(ix), 4096):
            j = ix[pos : pos + 4096]
            ok = mask[j] if mask is not None else within_range(tr, xyz[j], start, end, cfg.c, cfg.max_range_m)[:, 0]
            if ok.any():
                j = j[ok]
                yield j, ScoreJob((tr, tr), xyz[j], np.full(len(j), bank.epoch), cfg.c)


def evaluate(bank, frames, ids, xyz, cfg, plan, backend):
    groups = list(_jobs(bank, frames, ids, xyz, cfg, plan, backend))
    return _score(bank, frames, groups, len(ids), cfg, plan, backend)


def _score(bank, frames, groups, n, cfg, plan, backend):
    values = np.full(n, -np.inf)
    pitches = np.zeros(n)
    if not groups:
        return values, pitches
    keep, jobs = zip(*groups, strict=True)
    if isinstance(frames, trace.TraceFrames):
        chosen = np.concatenate(keep)
        values[chosen], pitches[chosen] = trace.scores(jobs, frames, backend, plan.batch, motion=plan.motion)
        return values, pitches
    freqs = plan.freqs
    if backend.is_gpu:
        from ..gpu_engine import spectral_bank

        power, idx = spectral_bank(
            jobs, frames[0], freqs, limit=plan.batch, motion=plan.motion, harmonic_weight=plan.harmonic_weight
        )
        chosen = np.concatenate(keep)
        values[chosen], pitches[chosen] = power, freqs[idx]
    else:
        size = max(1, 1_000_000 // (32 * len(frames[0].t)))
        for indices, job in groups:
            event = AudioEvent("query", bank.epoch, "", job.tracks[0], *frames)
            for start in range(0, len(indices), size):
                sub = slice(start, start + size)
                b = _energy(event, job.obs[sub], cfg.c, freqs, motion=plan.motion)
                b = harmonic_score(b, freqs, plan.harmonic_weight)
                values[indices[sub]], pitches[indices[sub]] = b.max(1), freqs[b.argmax(1)]
    return values, pitches


def _window(frames):
    return tuple(bounds(s) for s in frames)


@dataclass(frozen=True)
class PreparedGrid:
    """Reusable coarse geometry only. Never cache audio, scores or rankings."""

    banks: tuple
    terrain: object
    cfg: Settings
    plan: SearchPlan
    window: tuple
    lat: np.ndarray
    lon: np.ndarray
    sources: list
    jobs: list


def prepare_grid(banks, frames, terrain, cfg, plan, *, backend=CPU, inputs=None):
    lat, lon, sources = intersect(banks, plan.grid, backend, inputs=inputs)
    z = terrain.elevation(lat, lon) + plan.observer_height if len(lat) else np.empty(0)
    jobs = []
    for bank, scorer, src in zip(banks, frames, sources, strict=True):
        cells = src.cells
        xyz = bank.xyz(src.ids, lat[cells], lon[cells], z[cells])
        jobs.append(list(_jobs(bank, scorer, src.ids, xyz, cfg, plan, backend)))
    return PreparedGrid(tuple(banks), terrain, cfg, plan, _window(frames), lat, lon, sources, jobs)


def _coarse(banks, frames, terrain, cfg, plan, backend, prepared=None):
    g = prepared or prepare_grid(banks, frames, terrain, cfg, plan, backend=backend)
    if (
        g.plan != plan
        or g.cfg != cfg
        or g.window != _window(frames)
        or g.terrain is not terrain
        or any(a is not b for a, b in zip(g.banks, banks, strict=True))
    ):
        raise ValueError("复用网格需要相同的航迹、地形、窗口和设置")
    lat, lon = g.lat, g.lon
    active, scores = [], []
    for bank, scorer, src, jobs in zip(banks, frames, g.sources, g.jobs, strict=True):
        value, _ = _score(bank, scorer, jobs, len(src.ids), cfg, plan, backend)
        valid = np.isfinite(value)
        active.append(src.take(valid))
        scores.append(value[valid])
    ranking = fuse(lat, lon, banks, active, scores)
    return ranking, dict(shared_cells=len(lat), evaluated=[len(s) for s in scores], distinct_cells=len(ranking))


def _refine(seeds, banks, frames, terrain, cfg, plan, backend, half, step):
    axis = np.arange(-(half // step), half // step + 1) * step
    xx, yy = np.meshgrid(axis, axis)
    lat = (seeds.lat[:, None] + yy.ravel() / METERS_PER_DEG).ravel()
    scale = METERS_PER_DEG * np.cos(np.deg2rad(seeds.lat))
    lon = wrap(seeds.lon[:, None] + xx.ravel() / scale[:, None]).ravel()
    ids = tuple(np.repeat(ac, xx.size) for ac in seeds.ids)
    z = terrain.elevation(lat, lon) + plan.observer_height
    scores, pitches = [], []
    for bank, scorer, ac in zip(banks, frames, ids, strict=True):
        value, freq = evaluate(bank, scorer, ac, bank.xyz(ac, lat, lon, z), cfg, plan, backend)
        scores.append(value)
        pitches.append(freq)
    valid = np.isfinite(scores).all(axis=0)
    score = np.log1p(np.asarray(scores)[:, valid]).mean(axis=0)
    rank = Ranking(lat[valid], lon[valid], tuple(ac[valid] for ac in ids), score)
    return rank, dict(
        z=z[valid],
        pitches=np.asarray(pitches)[:, valid],
        values=np.asarray(scores)[:, valid],
        parent=np.repeat(np.arange(len(seeds)), xx.size)[valid],
        boundary=np.tile((np.maximum(abs(xx), abs(yy)) >= axis[-1]).ravel(), len(seeds))[valid],
    )


def check_power(event, pos, pitch, value, cfg, plan):
    """Check locked training choices on the untouched waveform endpoints."""
    controls = np.r_[1.0, np.linspace(0.75, 0.94, 24), np.linspace(1.06, 1.25, 24)] * pitch
    held = _energy(event, pos, cfg.c, controls, check=True, motion=plan.motion)[0]
    excess = float(held[0] - np.median(held[1:]))
    contrast = excess / max(0.1, float(np.std(held[1:])))
    return dict(
        track=event.aircraft,
        hz=float(pitch),
        train_db=float(value),
        holdout_excess_db=excess,
        contrast=contrast,
        supported=bool(excess >= 1 and contrast >= 2.5),
    )


def _validate(banks, frames, rank, detail, winner, cfg, plan):
    checks = []
    for j, (bank, scorer) in enumerate(zip(banks, frames, strict=True)):
        i = rank.ids[j][winner]
        pos = bank.xyz(i, rank.lat[winner], rank.lon[winner], detail["z"][winner])
        pitch = detail["pitches"][j, winner]
        if isinstance(scorer, trace.TraceFrames):
            if scorer.power_frames is None:
                checks.append(
                    trace.validate(
                        bank.track(i),
                        pos,
                        bank.code[i],
                        bank.epoch,
                        scorer,
                        pitch,
                        cfg.c,
                        cfg.tolerance,
                        motion=plan.motion,
                    )
                )
            else:
                # The fit has no access to endpoint samples. After choosing a
                # winner, test its locked pitch there using raw brightness.
                event = AudioEvent(str(j), bank.epoch, str(bank.code[i]), bank.track(i), *scorer.power_frames)
                value = _energy(event, pos, cfg.c, np.asarray([pitch]), motion=plan.motion)[0, 0]
                info = check_power(event, pos, pitch, value, cfg, plan)
                info["ridge"] = scorer.measured
                info["supported"] &= scorer.measured["supported_frames"] >= 8 and scorer.measured["quality"] >= 2.0
                checks.append(info)
            continue
        event = AudioEvent(str(j), bank.epoch, str(bank.code[i]), bank.track(i), *scorer)
        checks.append(check_power(event, pos, pitch, detail["values"][j, winner], cfg, plan))
    return checks


@dataclass(frozen=True)
class TrainingMatch:
    """Retain only the locked point and its pitches until all clock trials finish."""

    result: dict
    validation: tuple | None = None

    @property
    def score(self):
        return self.result["ranked"][0]["score"] if self.result["ranked"] else None

    def validate(self):
        if self.validation is None:
            return self.result.copy()
        banks, frames, rank, detail, cfg, plan = self.validation
        checks = _validate(banks, frames, rank, detail, 0, cfg, plan)
        reasons = list(self.result["reasons"])
        if len({c["track"] for c in checks if c["supported"]}) < cfg.min_events:
            reasons.insert(0, "insufficient_distinct_tracks")
        position = dict(lat=float(rank.lat[0]), lon=float(rank.lon[0]))
        return dict(
            self.result,
            status="inconclusive" if reasons else "candidate",
            candidate=None if reasons else position,
            checks=checks,
            reasons=reasons,
        )


def _group_alternatives(banks, rank, top=20):
    """Unique flight combinations, independent of the many points per flight group."""
    seen = set()
    result = []
    for i in np.argsort(-rank.scores, kind="stable"):
        group = tuple(str(b.code[ids[i]]) for b, ids in zip(banks, rank.ids, strict=True))
        if group in seen:
            continue
        seen.add(group)
        result.append(dict(lat=float(rank.lat[i]), lon=float(rank.lon[i]), score=float(rank.scores[i])))
        if len(result) == top:
            break
    return result


def retrieve(
    banks,
    frames,
    terrain,
    detail_terrain,
    *,
    cfg: Settings,
    plan: SearchPlan,
    backend=CPU,
    log=None,
    prepared=None,
    defer=False,
    groups=False,
    on_stage=None,
):
    """Use training frames to lock one winner. Optionally defer validation across clock trials."""
    if (
        not 2 <= len(banks) <= 6
        or len(frames) != len(banks)
        or cfg.delay_min_s != 0
        or cfg.delay_max_s != 0
        or cfg.min_events > len(banks)
        or not plan.stages
    ):
        raise ValueError("需要 2–6 段时钟统一的录音、足够的独立事件和至少一级细化")
    traced = [isinstance(s, trace.TraceFrames) for s in frames]
    if any(traced) and (not all(traced) or plan.harmonic_weight):
        raise ValueError("各段须统一使用描线，且不叠加频谱谐波")
    start = perf_counter()
    rank, stats = _coarse(banks, frames, terrain, cfg, plan, backend, prepared)
    stats.update(
        tracks=[len(b) for b in banks], aircraft=[b.observed for b in banks], coarse_s=perf_counter() - start, stages=[]
    )
    if log:
        log(stats)
    partial = dict(status="inconclusive", candidate=None, ranked=[], checks=[], stats=stats)

    def no_match():
        match = TrainingMatch(dict(**partial, reasons=["no_coverage"]))
        return match if defer else match.validate()

    space = plan.grid.spacing
    rivals = []
    for stage, (count, half, step) in enumerate(plan.stages):
        if not len(rank):
            return no_match()
        seeds = rank.leaders(count, space * 1.5)
        if on_stage is not None:
            on_stage(stage, rank, seeds)
        rivals.append(rank)
        model = detail_terrain if stage == len(plan.stages) - 1 else terrain
        rank, detail = _refine(seeds, banks, frames, model, cfg, plan, backend, half, step)
        stats["stages"].append(dict(step_m=step, seeds=len(seeds), valid=len(rank)))
        space = step
    if not len(rank):
        return no_match()
    i = int(rank.scores.argmax())
    # A local maximum on the last patch edge can be an artefact of truncation.
    # Re-centre only on training scores and keep every alternative for the margin.
    for _ in range(plan.boundary_retries):
        if not detail["boundary"][i]:
            break
        centre = rank.take(np.array([i]))
        extension, extra = _refine(centre, banks, frames, detail_terrain, cfg, plan, backend, half, step)
        if not len(extension):
            break
        best = int(extension.scores.argmax())
        if extension.scores[best] < rank.scores[i]:
            break
        if extension.scores[best] == rank.scores[i]:
            # A stationary winner is now bracketed. A flat plateau reaching
            # the new edge is still ambiguous, so retain the boundary flag.
            same = (extension.lat == centre.lat[0]) & (np.abs(wrap(extension.lon - centre.lon[0])) < 1e-10)
            edge_tie = np.any(extra["boundary"] & (extension.scores == rank.scores[i]))
            tie = np.flatnonzero(same & (extension.scores == rank.scores[i]) & ~extra["boundary"])
            if edge_tie or not len(tie):
                break
            best = int(tie[0])
        stats.setdefault("boundary_expansions", []).append(
            dict(before=float(rank.scores[i]), after=float(extension.scores[best]), step_m=step)
        )
        for j in range(len(banks)):
            detail["pitches"][j, i] = extra["pitches"][j, best]
            detail["values"][j, i] = extra["values"][j, best]
        detail["z"][i] = extra["z"][best]
        detail["boundary"][i] = extra["boundary"][best]
        rivals.extend((centre, extension))
        rank.lat[i], rank.lon[i] = extension.lat[best], extension.lon[best]
        rank.scores[i] = extension.scores[best]
    lat, lon = float(rank.lat[i]), float(rank.lon[i])
    # A final local patch alone would systematically hide distant competitors.
    competing = []
    for other in [*rivals, rank]:
        far = haversine_m(lat, lon, other.lat, other.lon) >= cfg.separation_m
        if far.any():
            competing.append(float(other.scores[far].max()))
    gap = float(rank.scores[i] - max(competing)) if competing else None
    reasons = []
    if gap is None or gap <= cfg.margin:
        reasons.append("spatially_ambiguous")
    if detail["boundary"][i]:
        reasons.append("grid_boundary")
    best = rank.leaders(20, cfg.separation_m)
    ranked = [
        dict(lat=float(a), lon=float(b), score=float(v))
        for a, b, v in zip(best.lat, best.lon, best.scores, strict=True)
    ]
    result = dict(ranked=ranked, reasons=reasons, far_gap=gap, stats=stats)
    if groups:
        result["flight_groups"] = _group_alternatives(banks, rank)
    fixed = {k: np.take(detail[k], [i], axis=-1) for k in ("z", "pitches", "values")}
    match = TrainingMatch(result, (banks, frames, rank.take(np.array([i])), fixed, cfg, plan))
    output = match if defer else match.validate()
    stats["seconds"] = perf_counter() - start
    return output
