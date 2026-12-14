"""Paired ablations. Controls postdate the original park results, and are explicitly exploratory.

Only the grading host has the private seed and reference points during retrieval.
The regional treatment masks the initial grid only. Later refinement is unchanged.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from dopgeo.geo import haversine_m
from dopgeo.retrieval.carrier import measure
from dopgeo.retrieval.grid import GridInputs
from dopgeo.retrieval.search import prepare_grid, retrieve
from dopgeo.retrieval.tracks import METERS_PER_DEG, wrap
from dopgeo.spectral import audio_frames
from experiments.regional.common import save_once, sha256
from experiments.regional.park_injection import CFG, CLOCKS, INDEX, PLAN, TESTS, all_waves, read
from experiments.us50.predict import freeze

HALF = 10_000
# nation-power completes the missing spectral ablation of the first experiment.
# Run national jobs BEFORE the machine is given any regional hints.
VARIANTS = {"nation": ("power-arrival",), "local": ("power-reported", "power-arrival", "line-arrival")}


def centers(points, seed):
    """Put a site uniformly within a square. No reward for choosing its middle."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or np.any(abs(points[:, 0]) > 83):
        raise ValueError("区域坐标越界")
    offsets = np.random.default_rng(seed).uniform(-HALF, HALF, size=points.shape)
    lat = points[:, 0] - offsets[:, 0] / METERS_PER_DEG
    lon = wrap(points[:, 1] - offsets[:, 1] / (METERS_PER_DEG * np.cos(np.deg2rad(lat))))
    return np.column_stack((lat, lon))


def inside(lat, lon, center):
    dy = (lat - center[0]) * METERS_PER_DEG
    dx = wrap(lon - center[1]) * (METERS_PER_DEG * np.cos(np.deg2rad(center[0])))
    return (np.abs(dx) <= HALF) & (np.abs(dy) <= HALF)


def regional_inputs(banks, grid, center):
    # Filter exactly the same cells and aircraft as the wide-area baseline.
    pairs = []
    for bank in banks:
        keys, ids = grid.around(bank.lat, bank.lon)
        mask = inside(*grid.decode(keys), center)
        pairs.append((keys[mask], ids[mask]))
    return GridInputs(tuple(banks), grid, tuple(pairs))


def hints(root, out, seed):
    refs = read(root / "key/reference.json")
    cs = centers([refs[i - 1] for i in INDEX], seed)
    save_once(out / "regions.json", dict(zip(map(str, INDEX), cs.tolist(), strict=True)))
    save_once(out / "region-seed.json", dict(seed=seed))


def signature(folder, i, clock, scope):
    return dict(
        queries=sha256(folder / "packet/manifest.json"),
        code=sha256(Path(__file__)),
        pair=i,
        clock=clock,
        scope=scope,
        regions=sha256(folder / "regions.json") if scope == "local" else None,
    )


def predict(root, out, terrain, scope, part, parts):
    from scripts.rank_worker import Runtime

    if not 0 <= part < parts:
        raise ValueError("分片编号无效")
    r = Runtime(root, terrain, "v1", "gpu", 2)
    target = out / "packet"
    manifest = read(target / "manifest.json")
    if not r.continuous or r.plan != PLAN or r.cfg != CFG or manifest["queries"] != sha256(root / "input/queries.json"):
        raise ValueError("任务与已验证输入不一致")
    if scope == "nation" and (out / "regions.json").exists():
        raise ValueError("请在收到区域文件之前独立完成全国检索")
    regions = read(out / "regions.json") if scope == "local" else None
    dest = out / ("area-" + scope)
    dest.mkdir(exist_ok=True)
    for j, i in enumerate(INDEX):
        if j % parts != part:
            continue
        pair = r.queries[i - 1]
        sources = [all_waves(root, target, manifest, entry) for entry in pair]
        power = {
            name: [audio_frames(e["name"], a[name], sr, CFG) for e, (a, sr) in zip(pair, sources, strict=True)]
            for name in TESTS
        }
        lines = (
            {
                name: [measure(a[name], sr, CFG, frames=p) for (a, sr), p in zip(sources, frames, strict=True)]
                for name, frames in power.items()
            }
            if regions
            else {}
        )
        for clock in CLOCKS:
            path = dest / f"{i}-{clock}.json"
            sign = signature(out, i, clock, scope)
            if path.exists():
                if read(path)["signature"] != sign:
                    raise ValueError("断点签名不匹配")
                continue
            banks, _ = r.load(i, clock)
            inputs = regional_inputs(banks, PLAN.grid, regions[str(i)]) if regions else None
            results = {}
            for mode in VARIANTS[scope]:
                kind, motion = mode.split("-")
                frames = power if kind == "power" else lines
                plan = replace(PLAN, motion=motion)
                g = prepare_grid(banks, frames["original"], r.terrain, CFG, plan, backend=r.backend, inputs=inputs)
                results[mode] = {}
                for name, values in frames.items():
                    v = retrieve(banks, values, r.terrain, r.fine, cfg=CFG, plan=plan, backend=r.backend, prepared=g)
                    results[mode][name] = dict(
                        accepted=v["status"] == "candidate",
                        reasons=v["reasons"],
                        top=v["ranked"][:1],
                        ids=[e["track"] for e in v["checks"]],
                        supported=sum(e["supported"] for e in v["checks"]),
                        cells=v["stats"]["shared_cells"],
                    )
                del g
            freeze(path, dict(signature=sign, results=results))
            print(f"STEP 区域对照 · {j + 1}/{len(INDEX)} · {clock} · {scope}", flush=True)


def seal(out, scope):
    hashes = {}
    for i in INDEX:
        for clock in CLOCKS:
            path = out / ("area-" + scope) / f"{i}-{clock}.json"
            run = read(path)
            if run["signature"] != signature(out, i, clock, scope) or set(run["results"]) != set(VARIANTS[scope]):
                raise ValueError("区域对照编号或方法不匹配")
            if any(set(d) != set(TESTS) for d in run["results"].values()):
                raise ValueError("缺少声音条件")
            hashes[path.name] = sha256(path)
    save_once(out / f"area-{scope}-seal.json", hashes)


def score(root, out, scope):
    seal(out, scope)
    refs = read(root / "key/reference.json")
    answers = read(out / "key.json")
    queries = read(root / "input/queries.json")
    if scope == "local":
        hints(root, out, read(out / "region-seed.json")["seed"])
    report = dict(
        schema="dopgeo.regional-ablation/1",
        scope=scope,
        exploratory=True,
        seed=read(out / "region-seed.json")["seed"] if scope == "local" else None,
        initial_square_m=2 * HALF if scope == "local" else None,
        packet=sha256(out / "packet/manifest.json"),
        seal=sha256(out / f"area-{scope}-seal.json"),
        results={},
    )
    if report["packet"] != read(out / "metrics.json")["packet_sha256"]:
        raise ValueError("输入不一致")
    for clock in CLOCKS:
        files = {i: read(out / ("area-" + scope) / f"{i}-{clock}.json")["results"] for i in INDEX}
        for mode in VARIANTS[scope]:
            for name in TESTS:
                positive = clock == "utc" and name not in {"original", "phase"}
                rows = []
                for i in INDEX:
                    res = files[i][mode][name]
                    key = [answers[e["name"]]["code"] for e in queries[i - 1]]
                    peak = next(iter(res["top"]), None)
                    error = None if peak is None else float(haversine_m(*refs[i - 1], peak["lat"], peak["lon"]))
                    near = error is not None and error <= 1000
                    both = res["ids"] == key if positive else None
                    joint = both and near if positive else None
                    wrong = res["accepted"] and not (
                        joint if positive else clock == "utc" and name == "original" and near
                    )
                    rows.append(
                        dict(
                            pair=i,
                            error_m=error,
                            near=near,
                            both=both,
                            joint=joint,
                            accepted=res["accepted"],
                            supported=res["supported"],
                            wrong_pass=wrong,
                            reasons=res["reasons"],
                            cells=res["cells"],
                        )
                    )
                metrics = {
                    k: sum(r[k] for r in rows) if rows[0][k] is not None else None
                    for k in ("near", "both", "joint", "accepted", "wrong_pass")
                }
                summary = dict(n=len(rows), **metrics, reasons=dict(Counter(a for r in rows for a in r["reasons"])))
                report["results"].setdefault(mode, {}).setdefault(clock, {})[name] = dict(summary=summary, rows=rows)
                print("STEP", scope, mode, clock, name, metrics, flush=True)
    save_once(out / f"area-{scope}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("hints", "predict", "seal", "score"))
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--terrain", type=Path, default=Path("/content/terrain"))
    p.add_argument("--scope", choices=tuple(VARIANTS), required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    if a.action == "hints":
        if a.seed is None or a.scope != "local":
            p.error("只有区域组需要独立给定的随机种子")
        hints(a.root, a.out, a.seed)
    elif a.action == "predict":
        predict(a.root, a.out, a.terrain, a.scope, a.part, a.parts)
    elif a.action == "seal":
        seal(a.out, a.scope)
    else:
        score(a.root, a.out, a.scope)
