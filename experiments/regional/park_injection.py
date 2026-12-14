"""Controlled acoustic additions to frozen field recordings, on separate scoring and retrieval hosts.

Entry points have distinct inputs. The ranker never opens the ground-truth data,
and the emitter never consults the winners of the original study.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dopgeo.geo import haversine_m
from dopgeo.joint import Settings, within_range
from dopgeo.retrieval.search import SearchPlan, bounds
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from dopgeo.spectral import audio_frames
from experiments.regional.common import save_once, sha256
from experiments.us50.injection import emit, normalize, oracle, surrogate
from experiments.us50.predict import freeze

INDEX = tuple(range(13, 25))
METHODS = ("brightness", "adaptive")
TESTS = ("original", "clean", "snr_minus5", "snr_minus15", "snr_minus30", "drift", "phase")
CLOCKS = ("utc", "control")
LEVELS = dict(snr_minus5=-5, snr_minus15=-15, snr_minus30=-30, drift=-15)
CFG = Settings(c=340, max_range_m=25000, delay_max_s=0)
PLAN = SearchPlan()


def read(path):
    return json.loads(path.read_bytes())


def options(bank, point, interval):
    """Admissibility is purely geometric. No signal strength, test labels or ranking."""
    ids = np.flatnonzero(haversine_m(bank.lat, bank.lon, *point[:2]) <= PLAN.grid.radius)
    xyz = bank.xyz(ids, *point)
    start, end = (np.array([bank.epoch + t]) for t in interval)
    result = []
    for i, pos in zip(ids, xyz, strict=True):
        tr = bank.track(i)
        if not within_range(tr, pos[None, :], start, end, CFG.c, CFG.max_range_m)[0, 0]:
            continue
        slant = np.linalg.norm(tr.P - pos, axis=1)
        time = tr.t + slant / CFG.c - bank.epoch
        mask = (time >= 0) & (time < bank.duration)
        if mask.any():
            result.append(dict(code=str(bank.code[i]), index=int(i), distance=float(slant[mask].min())))
    return result


def select(a, b):
    eligible = [(u, v) for u in a for v in b if u["code"] != v["code"]]
    if not eligible:
        raise ValueError("两条不同航迹不可用，须报告缺失，禁止替换试题")

    def cost(uv):
        u, v = uv
        return max(u["distance"], v["distance"]), u["distance"] + v["distance"], u["index"], v["index"]

    return min(eligible, key=cost)


def mix(x, fixed, varying, number):
    x0 = normalize(x)
    return dict(
        original=x,
        clean=fixed,
        phase=surrogate(x0, np.random.default_rng(53300 + number)),
        **{key: x0 + (varying if key == "drift" else fixed) * 10 ** (snr / 20) for key, snr in LEVELS.items()},
    )


def raw(root, e, digest):
    with np.load(root / "input" / (e["name"] + ".npz"), allow_pickle=False) as z:
        x, sr = z["x"], int(z["sr"])
    if sr != 8000 or x.shape != (240000,) or hashlib.sha256(x.tobytes()).hexdigest() != digest:
        raise ValueError("原始选段不一致")
    return x, sr


def prepare(root, out, terrain):
    refs = np.asarray(read(root / "key/reference.json"))
    source = read(root / "source.json")
    schedule = read(root / "input/queries.json")
    if sha256(root / "input/queries.json") != source["inputs_sha256"] or len(schedule) != 24 or len(refs) != 24:
        raise ValueError("公园清单不一致")
    target = out / "packet"
    target.mkdir(parents=True, exist_ok=True)
    z = Terrain(str(terrain), 10).elevation(*refs.T) + PLAN.observer_height
    key = {}
    manifest = {}
    for i in INDEX:
        point = (*refs[i - 1], z[i - 1])
        group = schedule[i - 1]
        records = []
        for e, meta in zip(group, source["windows"][i - 1], strict=True):
            if e["name"] != meta["name"]:
                raise ValueError("编号不一致")
            bank = Bank.load(root / "banks/utc" / (e["name"] + ".npz"))
            if bank.epoch != e["epoch"]:
                raise ValueError("时钟不一致")
            x, sr = raw(root, e, meta["waveform_sha256"])
            interval = bounds(audio_frames(e["name"], x, sr, CFG))
            records.append((bank, x, sr, meta, options(bank, point, interval)))
        selected = select(*(r[-1] for r in records))
        for entry, (bank, x, sr, meta, _), ref in zip(group, records, selected, strict=True):
            name = entry["name"]
            number = int(name.split("_")[-1])
            ix = ref["index"]
            xyz = bank.xyz(np.array([ix]), *point)[0]
            args = bank.track(ix), bank.epoch, xyz, len(x), sr, 160 + 20 * (number % 5)
            fixed, cov = emit(*args)
            varied, drift_cov = emit(*args, drift=True)
            path = target / (name + ".npz")
            if not path.exists():
                with path.with_suffix(".partial").open("wb") as f:
                    np.savez(f, fixed=fixed, varied=varied)
                path.with_suffix(".partial").replace(path)
            with np.load(path, allow_pickle=False) as p:
                if not (np.array_equal(fixed, p["fixed"]) and np.array_equal(varied, p["varied"])):
                    raise ValueError("同一题的模拟波形发生变化")
            manifest[name] = dict(input=meta["waveform_sha256"], added=sha256(path))
            key[name] = dict(**ref, coverage=cov, drift_coverage=drift_cov)
        print("STEP 公园过飞合成", i - 12, "/12", flush=True)
    save_once(out / "key.json", key)
    save_once(target / "manifest.json", dict(queries=source["inputs_sha256"], waves=manifest))


def all_waves(root, target, manifest, e):
    name = e["name"]
    digests = manifest["waves"][name]
    x, sr = raw(root, e, digests["input"])
    path = target / (name + ".npz")
    if sha256(path) != digests["added"]:
        raise ValueError("模拟波形发生变化")
    with np.load(path, allow_pickle=False) as p:
        return mix(x, p["fixed"], p["varied"], int(name.split("_")[-1])), sr


def predict(root, out, terrain, part, parts):
    from dopgeo.retrieval.search import prepare_grid, retrieve
    from scripts.rank_worker import Runtime

    r = Runtime(root, terrain, "v1", "gpu", 3)
    if not r.continuous or r.plan != PLAN or r.cfg != CFG or not 0 <= part < parts:
        raise ValueError("非约定的档案、评分器或分片编号")
    target = out / "packet"
    manifest = read(target / "manifest.json")
    if manifest["queries"] != sha256(root / "input/queries.json"):
        raise ValueError("匿名时钟校验失败")
    dest = out / "ranks"
    dest.mkdir(parents=True, exist_ok=True)
    for j, i in enumerate(INDEX):
        if j % parts != part:
            continue
        pair = r.queries[i - 1]
        sources = [all_waves(root, target, manifest, e) for e in pair]
        for mode in CLOCKS:
            path = dest / f"{i}-{mode}.json"
            identity = dict(
                manifest=sha256(target / "manifest.json"), script=sha256(Path(__file__)), pair=i, clock=mode
            )
            if path.exists():
                if read(path)["identity"] != identity:
                    raise ValueError("断点数据已变更")
                continue
            banks, real = r.load(i, mode)
            g = prepare_grid(banks, real, r.terrain, CFG, PLAN, backend=r.backend)
            results = {}
            for variant in TESTS:
                baseline = None
                for method in METHODS:
                    frames = [
                        audio_frames(e["name"], waves[variant], sr, CFG, transform=method)
                        for e, (waves, sr) in zip(pair, sources, strict=True)
                    ]
                    reuse = baseline is not None and all(
                        np.array_equal(a.P, b.P) and np.array_equal(a.t, b.t)
                        for u, v in zip(frames, baseline, strict=True)
                        for a, b in zip(u, v, strict=True)
                    )
                    if not reuse:
                        p = retrieve(
                            banks, frames, r.terrain, r.fine, cfg=CFG, plan=PLAN, backend=r.backend, prepared=g
                        )
                        item = dict(
                            accepted=p["status"] == "candidate",
                            top=p["ranked"][:1],
                            tracks=[e["track"] for e in p["checks"]],
                        )
                        baseline = frames
                    results.setdefault(variant, {})[method] = dict(**item, reused=reuse)
                print(f"STEP 公园注入 · {i - 12}/12 · {mode} · {variant}", flush=True)
            freeze(path, dict(identity=identity, results=results))
            del g, banks, real
    print(f"STEP 公园注入分片 {part + 1}/{parts} 已完成", flush=True)


def seal(out):
    target = out / "packet"
    files = {}
    for i in INDEX:
        for clock in CLOCKS:
            path = out / "ranks" / f"{i}-{clock}.json"
            v = read(path)
            if v["identity"] != dict(
                manifest=sha256(target / "manifest.json"), script=sha256(Path(__file__)), pair=i, clock=clock
            ):
                raise ValueError("实验实际条件与计划不一致")
            if set(v["results"]) != set(TESTS) or any(set(t) != set(METHODS) for t in v["results"].values()):
                raise ValueError("缺少实验组")
            files[path.name] = sha256(path)
    save_once(out / "sha256.json", files)


def score(root, out, terrain):
    seal(out)
    manifest = read(out / "packet/manifest.json")
    key = read(out / "key.json")
    refs = np.asarray(read(root / "key/reference.json"))
    z = Terrain(str(terrain), 10).elevation(*refs.T) + PLAN.observer_height
    schedule = read(root / "input/queries.json")
    result = dict(
        schema="dopgeo.park-mix/1",
        simulated=True,
        original_files=24,
        source_sha256=sha256(root / "source.json"),
        packet_sha256=sha256(out / "packet/manifest.json"),
        prediction_sha256=sha256(out / "sha256.json"),
        results={},
        local={},
        geometry=[],
    )
    for i in INDEX:
        pair = schedule[i - 1]
        keys = [key[e["name"]] for e in pair]
        truth = [k["code"] for k in keys]
        result["geometry"].append(
            dict(pair=i, max_minimum_m=max(k["distance"] for k in keys), min_coverage=min(k["coverage"] for k in keys))
        )
        for e, k in zip(pair, keys, strict=True):
            bank = Bank.load(root / "banks/utc" / (e["name"] + ".npz"))
            waves, sr = all_waves(root, out / "packet", manifest, e)
            ix = k["index"]
            if str(bank.code[ix]) != k["code"]:
                raise ValueError("航迹变化")
            pos = bank.xyz(np.array([ix]), *refs[i - 1], z[i - 1])[0]
            for method in METHODS:
                for variant in TESTS:
                    frames = audio_frames(e["name"], waves[variant], sr, CFG, transform=method)
                    check = oracle(bank, ix, pos, frames, CFG, PLAN)
                    dest = result["local"].setdefault(method, {}).setdefault(variant, dict(n=0, supported=0))
                    dest["n"] += 1
                    dest["supported"] += int(check["supported"])
        for clock in CLOCKS:
            scores = read(out / "ranks" / f"{i}-{clock}.json")["results"]
            original = read(root / "predictions" / clock / f"{i:02}.json")["prediction"]
            for variant in TESTS:
                for method in METHODS:
                    item = scores[variant][method]
                    if variant == "original" and method == "brightness":
                        if (
                            original["ranked"][:1] != item["top"]
                            or (original["status"] == "candidate") != item["accepted"]
                            or [s["track"] for s in original["checks"]] != item["tracks"]
                        ):
                            raise ValueError(f"复跑原声不一致 {i} {clock}")
                    distance = None
                    if item["top"]:
                        t = item["top"][0]
                        distance = float(haversine_m(*refs[i - 1], t["lat"], t["lon"]))
                    positive = clock == "utc" and variant not in ("original", "phase")
                    near = distance is not None and distance <= 1000
                    matched = item["tracks"] == truth if positive else None
                    joint = bool(matched and near) if positive else None
                    wrong = item["accepted"] and not (
                        joint if positive else variant == "original" and clock == "utc" and near
                    )
                    row = dict(
                        pair=i,
                        error_m=distance,
                        near=near,
                        both=matched,
                        joint=joint,
                        reused=item["reused"],
                        accepted=item["accepted"],
                        wrong_pass=wrong,
                    )
                    result["results"].setdefault(method, {}).setdefault(clock, {}).setdefault(variant, dict(rows=[]))[
                        "rows"
                    ].append(row)
        print(f"STEP 公园声学核验 · {i - 12}/12", flush=True)
    for method, clocks in result["results"].items():
        for clock, variants in clocks.items():
            for variant, group in variants.items():
                rows = group["rows"]
                fields = ("near", "both", "joint", "reused", "accepted", "wrong_pass")
                group["summary"] = dict(
                    n=len(rows), **{k: sum(r[k] for r in rows) if rows[0][k] is not None else None for k in fields}
                )
                if clock == "utc":
                    local = result["local"][method][variant]["supported"]
                    print("STEP", method, variant, local, group["summary"], flush=True)
    result["original_replay_identical"] = True
    save_once(out / "metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "predict", "seal", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--terrain", type=Path, default=Path("/content/terrain"))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if args.action == "seal":
        seal(args.out)
    elif args.action == "predict":
        predict(args.root, args.out, args.terrain, args.part, args.parts)
    else:
        (prepare if args.action == "prepare" else score)(args.root, args.out, args.terrain)
