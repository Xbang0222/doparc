"""封存后只在公开参考点附近重算 v1。所有位置与航迹标识留在判分端。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dopgeo.backend import resolve
from dopgeo.geo import haversine_m
from dopgeo.media import decode
from dopgeo.retrieval.clock import FIXED_CLOCK, Clip, archive_loader, open_archive
from dopgeo.retrieval.grid import Source, fuse
from dopgeo.retrieval.profiles import profile
from dopgeo.retrieval.search import evaluate
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import METERS_PER_DEG, wrap
from dopgeo.screening import SR
from dopgeo.spectral import audio_frames
from experiments.regional.common import save_once, sha256
from experiments.regional.quartet_search import ARMS, CFG, MODES, audio, jobs, key, manifest, read

EPS = 1e-6
RADIUS = 1000
STEP = 50
PLAN = profile("v1")
BUCKETS = ("unsearched", "hit", "no_assignment", "missing_rank", "local_wins", "local_not_higher")


def neighborhood(point):
    """先放精确的公开参考点，然后按大圆距离裁切网格。"""
    axis = np.arange(-RADIUS, RADIUS + 1, STEP)
    x, y = np.meshgrid(axis, axis)
    lat = point[0] + y.ravel() / METERS_PER_DEG
    lon = wrap(point[1] + x.ravel() / (METERS_PER_DEG * np.cos(np.deg2rad(point[0]))))
    keep = (haversine_m(*point, lat, lon) <= RADIUS) & ((x.ravel() != 0) | (y.ravel() != 0))
    return np.r_[point[0], lat[keep]], np.r_[point[1], lon[keep]]


def event_scores(bank, frames, lat, lon, z, device):
    """仅保留每个格点自身 15 公里内的航迹中点。"""
    near = np.flatnonzero(haversine_m(lat[0], lon[0], bank.lat, bank.lon) <= PLAN.grid.radius + RADIUS + 1)
    ids, cells = np.nonzero(haversine_m(bank.lat[near, None], bank.lon[near, None], lat, lon) <= PLAN.grid.radius)
    ids = near[ids]
    xyz = bank.xyz(ids, lat[cells], lon[cells], z[cells])
    values, _ = evaluate(bank, frames, ids, xyz, CFG, PLAN, device)
    valid = np.isfinite(values)
    return Source(ids[valid], cells[valid]), values[valid]


def local_scores(point, banks, frames, terrain, device):
    lat, lon = neighborhood(point)
    z = terrain.elevation(lat, lon) + PLAN.observer_height
    events = [event_scores(bank, f, lat, lon, z, device) for bank, f in zip(banks, frames, strict=True)]

    def scores(picks):
        if len(picks) < 2:
            return None, None
        sources, values = zip(*(events[i] for i in picks), strict=True)
        rank = fuse(lat, lon, [banks[i] for i in picks], sources, values)
        if not len(rank):
            return None, None
        exact = (rank.lat == lat[0]) & (rank.lon == lon[0])
        peak = float(rank.scores.max())
        return float(rank.scores[exact][0]) if exact.any() else None, peak

    return scores


def compare(national, exact, peak, point, selected):
    if exact is not None and (peak is None or peak < exact):
        raise ValueError("网格必须包含参考点")
    winner = None
    hit = False
    if national is not None and national["ranked"]:
        best = national["ranked"][0]
        winner = best["score"]
        checks = national["checks"]
        if len({c["track"] for c in checks}) != selected or len(checks) != selected:
            raise ValueError("不同的飞机数和所选段数不一致")
        replay = np.log1p([c["train_db"] for c in checks]).mean()
        if not np.isfinite(replay) or abs(replay - winner) > EPS:
            raise ValueError("首位分数与训练能量不符")
        hit = bool(haversine_m(*point, best["lat"], best["lon"]) <= RADIUS)
    if (selected >= 2) != (national is not None):
        raise ValueError("未搜索与段数不一致")
    if national is None:
        bucket = "unsearched"
    elif hit:
        bucket = "hit"
    elif peak is None:
        bucket = "no_assignment"
    elif winner is None:
        bucket = "missing_rank"
    elif peak > winner + EPS:
        bucket = "local_wins"
    else:
        bucket = "local_not_higher"
    return dict(
        selected=selected,
        reason=bucket,
        has_exact=exact is not None,
        has_local=peak is not None,
        exact_gap=exact - winner if exact is not None and winner is not None else None,
        local_gap=peak - winner if peak is not None and winner is not None else None,
    )


def aggregate(rows):
    counts = Counter(r["reason"] for r in rows)
    if not set(counts) <= set(BUCKETS):
        raise ValueError("意外分类")
    return dict(
        n=len(rows),
        **{b: counts[b] for b in BUCKETS},
        exact=sum(r["has_exact"] for r in rows),
        exact_wins_on_miss=sum(
            r["reason"] == "local_wins" and r["exact_gap"] is not None and r["exact_gap"] > EPS for r in rows
        ),
    )


def field(root, out, answer):
    folder = root / "blind"
    seal = out / "sha256.json"
    metric = read(out / "metrics.json")
    if (
        read(seal) != manifest(folder, out)
        or metric["selection"] != sha256(answer)
        or metric["seal_sha256"] != sha256(seal)
    ):
        raise ValueError("四段输入、排名或判分已改变")
    for i, (block, site) in enumerate(zip(jobs(folder), read(answer), strict=True)):
        dest = out / f"{i:02}"
        chosen = read(dest / "screen.json")["picks"]
        waves = [audio(folder, r) for r in block]
        for mode, offset in MODES.items():
            cases = {}
            for arm in ARMS:
                picks = chosen[arm]
                pred = read(dest / f"{mode}-{key(picks)}.json")["result"] if len(picks) >= 2 else None
                cases[arm] = (picks, pred, metric["results"][mode][arm]["rows"][i])
            yield mode, i + 1, site["point"], waves, [r["epoch"] + offset for r in block], cases


def phone(root, out):
    from experiments.us50.ingest import epoch, reference, shift_for
    from experiments.us50.ingest import manifest as phone_manifest

    seal = out / "sha256.json"
    metric = read(out / "metrics.json")
    if read(seal) != phone_manifest(out, True) or metric["seal_sha256"] != sha256(seal):
        raise ValueError("必须使用已完成判分的手机补查报告")
    names, queries, truth, _ = reference(root)
    raw = sorted(root.glob("work/raw_flight_data/*/*/*.wav"), key=epoch)
    if len(raw) != 40 or [epoch(f) for f in raw] != [q["epoch"] for q in queries]:
        raise ValueError("手机输入时刻不一致")
    for i in range(10):
        region = slice(i * 4, i * 4 + 4)
        points = {truth[name] for name in names[region]}
        if len(points) != 1:
            continue
        with TemporaryDirectory() as folder:
            clips = [decode(f, folder, n) for n, f in enumerate(raw[region], 1)]
            waves = [rec.read(0, rec.samples) for rec in clips]
        for mode in MODES:
            path = out / "wav" / mode / f"{i + 1:02}"
            picks = [r["file"] - 1 for r in read(path / "analysis.json")["passages"] if r["selected"]]
            pred = read(path / "private-ranking.json") if len(picks) >= 2 else None
            offset = shift_for(queries[region]) if mode == "control" else 0
            times = [q["epoch"] + offset for q in queries[region]]
            entry = metric["results"]["wav_" + mode]["rows"][i]
            yield mode, i + 1, next(iter(points)), waves, times, {"recovered": (picks, pred, entry)}


def run(dataset, root, out, answer, terrain, dest, device):
    groups = phone(root, out) if dataset == "phone" else field(root, out, answer)
    arms = ("recovered",) if dataset == "phone" else ARMS
    n = 9 if dataset == "phone" else len(jobs(root / "blind"))
    records = {mode: {arm: [] for arm in arms} for mode in MODES}
    tiles = Terrain(str(terrain), 10)
    for count, (mode, number, point, waves, times, cases) in enumerate(groups, 1):
        clips = [
            Clip(str(i), t, len(x) / SR, audio_frames(str(i), x, SR, CFG))
            for i, (x, t) in enumerate(zip(waves, times, strict=True))
        ]
        store = open_archive(root / "days", clips, FIXED_CLOCK, CFG)
        banks = archive_loader(store, CFG)(clips, 0)
        probe = local_scores(point, banks, [c.frames for c in clips], tiles, device)
        for arm, (picks, pred, entry) in cases.items():
            if sorted(set(picks)) != picks or not set(picks) <= set(range(4)):
                raise ValueError("选段有重复或顺序发生变化")
            scores = probe(picks)
            row = compare(pred, *scores, point, len(picks))
            if (
                number != entry["group"]
                or len(picks) != entry["selected"]
                or (row["reason"] == "hit") != (entry["error_m"] is not None and entry["error_m"] <= RADIUS)
            ):
                raise ValueError("没有重现原组的判分")
            records[mode][arm].append(dict(group=number, **row))
        print(f"STEP 参考点补考 · {dataset} · {count}/{2 * n}", flush=True)
    for mode in MODES:
        for arm in arms:
            rows = records[mode][arm]
            if len(rows) != n or len({r["group"] for r in rows}) != n:
                raise ValueError("分母或组别发生变化")
            tally = aggregate(rows)
            print("STEP 参考点补考", dataset, mode, arm, tally, flush=True)
            records[mode][arm] = dict(rows=rows, summary=tally)
    save_once(
        dest,
        dict(
            schema="dopgeo.reference-grid/1",
            posthoc=True,
            uses_reference=True,
            parent=sha256(out / "metrics.json"),
            dataset=dataset,
            radius_m=RADIUS,
            spacing_m=STEP,
            score_tolerance=EPS,
            backend=device.name,
            results=records,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["field", "phone"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--answer", type=Path)
    p.add_argument("--terrain", type=Path, required=True)
    p.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    a = p.parse_args()
    if a.dataset == "field" and a.answer is None:
        p.error("新站复核需要封存后取得的 --answer")
    run(a.dataset, a.root, a.out, a.answer, a.terrain, a.dest, resolve(a.backend))
