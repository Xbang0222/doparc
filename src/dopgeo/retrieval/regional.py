"""A constrained one-pass search with an explicit spatial prior. It cannot certify a location."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geo import from_local, haversine_m
from ..spectral import AudioEvent, _energy
from .grid import Ranking
from .search import check_power, evaluate
from .tracks import wrap


@dataclass(frozen=True)
class Area:
    """Circular prior. Only the radius may appear in an anonymous analysis report."""

    lat: float
    lon: float
    radius_m: float = 4000.0

    def __post_init__(self):
        if not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
            for x in (self.lat, self.lon, self.radius_m)
        ):
            raise ValueError("区域参数必须为有限数值")
        if abs(self.lat) >= 84 or abs(self.lon) > 180 or not 0 < self.radius_m <= 25_000:
            raise ValueError("区域纬度绝对值应小于 84°，经度在 ±180° 内，半径应在 0 至 25 公里之间")

    @property
    def center(self):
        return (self.lat, self.lon)

    def bounds(self):
        # Include the entire audible neighbourhood plus positions before interpolation.
        dy = max(1.0, (self.radius_m + 60_000.0) / 110_000.0)
        dx = max(1.5, dy / math.cos(math.radians(abs(self.lat) + dy)))
        west, east = (self.lon - dx, self.lon + dx) if abs(self.lon) + dx < 180 else (-180.0, 180.0)
        return self.lat - dy, self.lat + dy, west, east


def points(area, step, half, seeds=None):
    """Refine inside the supplied area even when a seed is at its boundary."""
    axis = np.arange(-half, half + step, step)
    x, y = np.meshgrid(axis, axis)
    if seeds is None:
        lat, lon = from_local(x.ravel(), y.ravel(), *area.center)
        ids = None
    else:
        lat, lon = from_local(x.ravel(), y.ravel(), seeds.lat[:, None], seeds.lon[:, None])
        lat, lon = lat.ravel(), lon.ravel()
        ids = np.repeat(seeds.ids[0], x.size)
    lon = np.where(np.abs(lon) > 180, wrap(lon), lon)
    inside = haversine_m(*area.center, lat, lon) <= area.radius_m
    return lat[inside], lon[inside], ids[inside] if ids is not None else None


def refine(bank, split, area, terrain, device, plan, cfg):
    rank = None
    half_width = 200 * math.ceil(area.radius_m / 200)
    for step, half, n in ((200, half_width, 0), (40, 200, 48), (10, 50, 20)):
        seeds = None if rank is None else rank.leaders(n, step * 6.0)
        lat, lon, ids = points(area, step, half, seeds)
        if ids is None:
            near = np.flatnonzero(haversine_m(*area.center, bank.lat, bank.lon) <= area.radius_m + plan.grid.radius + 1)
            if not len(near):
                return None
            # Bound the temporary distance matrix even at a large airport. Keep stable
            # track-major traversal so equal scores always have the same tie-break.
            size = max(1, 1_000_000 // len(lat))
            chunks = []
            for start in range(0, len(near), size):
                subset = near[start : start + size]
                ix, cells = np.nonzero(
                    haversine_m(bank.lat[subset, None], bank.lon[subset, None], lat, lon) <= plan.grid.radius
                )
                chunks.append((subset[ix], cells))
            ids, cells = (np.concatenate(items) for items in zip(*chunks, strict=True))
            lat, lon = lat[cells], lon[cells]
        if not len(ids):
            return None
        h = terrain.elevation(lat, lon) + plan.observer_height
        xyz = bank.xyz(ids, lat, lon, h)
        score, pitch = evaluate(bank, split, ids, xyz, cfg, plan, device)
        ok = np.flatnonzero(np.isfinite(score))
        if not len(ok):
            return None
        rank = Ranking(lat[ok], lon[ok], (ids[ok],), score[ok])
    k = ok[score[ok].argmax()]
    return dict(
        score=float(score[k]),
        point=[float(lat[k]), float(lon[k])],
        hz=float(pitch[k]),
        track=str(bank.code[ids[k]]),
        position=xyz[k : k + 1],
        index=int(ids[k]),
        epoch=bank.epoch,
    )


def search_local(clip, load_banks, terrain, *, area, cfg, clock, plan, backend, progress=None):
    """Fit only the middle frames. Keep the winner locked while testing the endpoints."""
    scores = {}
    trials = []
    winner = None
    selected = None
    chosen_bank = None
    # Exhaust the fine grid for short clock windows. Use adaptive peaks only on a wide clock.
    small = (clock.high - clock.low) / clock.fine <= 32
    stages = ("fine",) if small else ("coarse", "fine")
    for phase in stages:
        if small:
            offsets = [
                round(clock.low + i * clock.fine, 8) for i in range(round((clock.high - clock.low) / clock.fine) + 1)
            ]
        else:
            offsets = clock.initial() if phase == "coarse" else clock.refine(scores)
        for i, lag in enumerate(reversed(offsets), 1):
            (bank,) = load_banks([clip], lag)
            entry = refine(bank, clip.frames, area, terrain, backend, plan, cfg)
            scores[lag] = entry["score"] if entry else None
            trials.append(dict(lag_s=lag, score=scores[lag], phase=phase))
            if entry is not None and (winner is None or (entry["score"], lag) > (winner["score"], selected)):
                winner, selected, chosen_bank = entry, lag, bank
            if progress:
                progress(phase, i, len(offsets), lag, scores[lag])
    reasons = ["single_pass"]
    result = dict(
        status="inconclusive",
        reasons=reasons,
        candidate=None,
        checks=[],
        ranked=[],
        stats=dict(trials=len(trials)),
        clock_trials=trials,
        ranked_lag_s=selected,
        lag_s=None,
        plausible_lags_s=[],
        time_gap=None,
        other_lag_far_gap=None,
    )
    if winner is None:
        reasons.append("no_coverage")
        return result
    peak = winner["score"]
    result["plausible_lags_s"] = sorted(t for t, s in scores.items() if s is not None and peak - s <= cfg.margin)
    if clock.high != clock.low and selected in (clock.high, clock.low):
        reasons.append("time_boundary")
    lat, lon = winner["point"]
    result["ranked"] = [dict(lat=lat, lon=lon, score=peak)]
    frames = getattr(clip.frames, "power_frames", clip.frames)
    event = AudioEvent(clip.name, winner["epoch"], winner["track"], chosen_bank.track(winner["index"]), *frames)
    value = _energy(event, winner["position"], cfg.c, np.array([winner["hz"]]), motion=plan.motion)[0, 0]
    check = check_power(event, winner["position"], winner["hz"], value, cfg, plan)
    result["checks"] = [check]
    if not check["supported"]:
        reasons.append("weak_endpoints")
    return result
