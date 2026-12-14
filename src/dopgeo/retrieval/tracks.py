"""Convert a time slice of a FlightStore to portable, dense 1 Hz trajectory tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..engine import Track
from ..geo import EARTH_R
from .interpolate import _expand, _windows, interpolate, subsonic

METERS_PER_DEG = np.pi * EARTH_R / 180


def wrap(degrees):
    return (degrees + 180) % 360 - 180


@dataclass(frozen=True)
class Bank:
    code: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    start: np.ndarray
    length: np.ndarray
    table: np.ndarray
    epoch: float
    duration: float
    observed: int

    def __len__(self):
        return len(self.code)

    def track(self, i):
        s = self.start[i]
        table = self.table[s : s + self.length[i]]
        return Track(table[:, 0], table[:, 1:4], table[:, 4:])

    def xyz(self, ids, lat, lon, height):
        scale = METERS_PER_DEG * np.cos(np.deg2rad(self.lat[ids]))
        x, y, z = np.broadcast_arrays(wrap(lon - self.lon[ids]) * scale, (lat - self.lat[ids]) * METERS_PER_DEG, height)
        return np.column_stack((x, y, z))

    def write(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez(stream, **vars(self))
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as raw:
            return cls(**{k: raw[k].item() if raw[k].ndim == 0 else raw[k] for k in raw.files})


def _scalar(store, ac, a, b, epoch, duration, delay, c, speeds):
    for leg in store.segments(ac, a, b, min_len_s=1.0):
        if leg.t[0] > epoch + 0.5 or leg.t[-1] < epoch + duration - delay - 0.5:
            continue
        mid = min(len(leg.t) - 1, max(0, int(round(epoch + duration / 2 - 7 - leg.t[0]))))
        speed = np.hypot(leg.ve[mid], leg.vn[mid])
        if not speeds[0] <= speed <= speeds[1]:
            continue
        lat, lon = leg.lat[mid], leg.lon[mid]
        x = wrap(leg.lon - lon) * METERS_PER_DEG * np.cos(np.deg2rad(lat))
        y = (leg.lat - lat) * METERS_PER_DEG
        table = np.column_stack((leg.t, x, y, leg.alt_m, leg.ve, leg.vn, leg.vu))
        if (
            not np.isfinite(table).all()
            or (np.linalg.norm(np.diff(table[:, 1:4], axis=0), axis=1) >= c).any()
            or (np.linalg.norm(table[:, 4:], axis=1) >= c).any()
        ):
            continue
        yield ac, lat, lon, table


def _block(store, aircraft, a, b, epoch, duration, delay, c, speeds):
    """Prepare a bounded group of flight legs and restore the original aircraft order."""
    first, stop, regular = _windows(store, aircraft, a, b)
    # Irregular aircraft can yield several valid legs. Keep every leg, in order.
    output = [[] for _ in aircraft]
    for i in np.flatnonzero(~regular):
        output[i].extend(_scalar(store, aircraft[i], a, b, epoch, duration, delay, c, speeds))
    safe = np.flatnonzero(regular)
    if len(safe):
        left = np.maximum(a, store.t[first[safe]])
        right = np.minimum(b, store.t[stop[safe] - 1])
        start, end = np.ceil(left), np.floor(right)
        keep = (right - left >= 1) & (end > start) & (start <= epoch + 0.5) & (end >= epoch + duration - delay - 0.5)
        chosen = safe[keep]
        if len(chosen):
            starts = start[keep]
            sizes = (end[keep] - starts + 1).astype(np.int64)
            begin = np.cumsum(sizes) - sizes
            rows, t = _expand(np.arange(len(chosen)), starts, sizes)
            la, lo, alt, ve, vn, vu = interpolate(store, first, stop, chosen[rows], t)
            mid = begin + np.clip(np.rint(epoch + duration / 2 - 7 - starts).astype(np.int64), 0, sizes - 1)
            speed = np.hypot(ve[mid], vn[mid])
            x = wrap(lo - lo[mid][rows]) * METERS_PER_DEG * np.cos(np.deg2rad(la[mid]))[rows]
            y = (la - la[mid][rows]) * METERS_PER_DEG
            table = np.column_stack((t, x, y, alt, ve, vn, vu))
            ok = (speed >= speeds[0]) & (speed <= speeds[1]) & subsonic(table[:, 1:4], table[:, 4:], begin, c)
            for j in np.flatnonzero(ok):
                i = chosen[j]
                part = table[begin[j] : begin[j] + sizes[j]]
                output[i].append((aircraft[i], la[mid[j]], lo[mid[j]], part))
    for legs in output:
        yield from legs


def _segments(store, aircraft, a, b, epoch, duration, delay, c, speeds, batched):
    if not batched:
        for ac in aircraft:
            yield from _scalar(store, ac, a, b, epoch, duration, delay, c, speeds)
        return
    # Bound temporary vectors to roughly 128k one-second samples for ordinary windows.
    size = min(512, max(1, int(131072 / max(1.0, b - a + 1))))
    for i in range(0, len(aircraft), size):
        yield from _block(store, aircraft[i : i + size], a, b, epoch, duration, delay, c, speeds)


def time_slice(store, epoch, duration, *, c=340.0, max_range_m=25000.0, speeds=(20.0, 180.0), batched=True):
    """Filter by recording window and speed, without a spatial prior inside the archive."""
    if not np.isfinite([epoch, duration, c, max_range_m, *speeds]).all() or min(duration, c, max_range_m) <= 0:
        raise ValueError("时间、声速或声程设置无效")
    if not 0 <= speeds[0] < speeds[1] < c:
        raise ValueError("速度范围须为非负的亚声速范围")
    delay = max_range_m / c
    a, b = epoch - delay - 2, epoch + duration + 2
    # Include neighbours for sparse tracks whose observations straddle the entire time window.
    lo, hi = store.t_sorted.searchsorted([a - store.max_gap, b + store.max_gap])
    aircraft = np.unique(store.ac[store.by_time[lo:hi]])
    ids, la, lo, rows = [], [], [], []
    for ac, lat, lon, table in _segments(store, aircraft, a, b, epoch, duration, delay, c, speeds, batched):
        ids.append(str(store.icao[ac]))
        la.append(lat)
        lo.append(lon)
        rows.append(table)
    lengths = np.asarray([len(r) for r in rows], dtype=np.int64)
    return Bank(
        np.asarray(ids, dtype=str),
        np.asarray(la),
        np.asarray(lo),
        np.cumsum(lengths) - lengths,
        lengths,
        np.vstack(rows) if rows else np.empty((0, 7)),
        epoch,
        duration,
        len(aircraft),
    )
