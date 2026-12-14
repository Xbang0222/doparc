"""Paired national controls for the 14 close-pass sites. See PROPELLER.md.

Only the prepare and score entry points read reference data. Prediction
receives the same anonymous query and flight index as the field search plus
three unlabelled 60 s waveforms per event. No receiver location, flight
identity or tone parameters are placed in the transport packet.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np

from dopgeo.geo import haversine_m
from dopgeo.retrieval.profiles import profile, waveform_frames
from dopgeo.retrieval.search import prepare_grid, retrieve
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from experiments.regional.common import save_once, sha256
from experiments.regional.park_injection import CFG, CLOCKS, PLAN, options, read, select
from experiments.regional.template_audit import SR, inputs
from experiments.us50.injection import emit, normalize, surrogate
from experiments.us50.predict import freeze

METHODS = ("v1", "carrier-path")
CONDITIONS = ("original", "clean", "phase", "minus5", "minus15", "mix", "drift")
N = 14


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def prepare(root, out, terrain):
    sites, _, signals = inputs(root, terrain)
    if len(sites) != N:
        raise ValueError("近飞条件对应的设备数变化")
    refs = np.asarray(read(root / "key/reference.json")[:16])
    pos = np.column_stack((refs, Terrain(str(terrain), 10).elevation(*refs.T) + PLAN.observer_height))
    packet = out / "packet"
    packet.mkdir(parents=True, exist_ok=True)
    source = read(root / "source.json")
    key = {}
    records = {}
    for i, waves in zip(sites, signals, strict=True):
        banks = [Bank.load(root / "banks/utc" / f"event_{2 * i + j + 1:03}.npz") for j in (0, 1)]
        choices = select(*[[v for v in options(b, pos[i], (0.25, 59.75)) if v["distance"] <= 3000] for b in banks])
        for j, (bank, r, wave) in enumerate(zip(banks, choices, waves, strict=True)):
            k = 2 * i + j
            meta = source["windows"][i][j]
            name = f"event_{k + 1:03}"
            with np.load(root / "clips" / f"clip_{k:02}.npz", allow_pickle=False) as data:
                x = data["x"]
            if (
                meta["name"] != name
                or digest(x) != meta["original"]
                or digest(x[60 * SR : 120 * SR]) != meta["waveform_sha256"]
            ):
                raise ValueError("母录音与原声居中片段不一致")
            phase = normalize(surrogate(x, np.random.default_rng(67102 + k)))[67 * SR : 127 * SR]
            xyz = bank.xyz(np.array([r["index"]]), *pos[i])[0]
            args = bank.track(r["index"]), bank.epoch, xyz, 60 * SR, SR, 160 + 20 * ((k + 1) % 5)
            fixed, cover = emit(*args, sound_speed=340)
            drift, _ = emit(*args, sound_speed=340, drift=True)
            if not np.array_equal(fixed, wave):
                raise ValueError("合成输入未重现")
            path = packet / (name + ".npz")
            if not path.exists():
                with path.with_suffix(".partial").open("wb") as f:
                    np.savez(f, clean=fixed, drift=drift, phase=phase)
                path.with_suffix(".partial").replace(path)
            with np.load(path, allow_pickle=False) as saved:
                if any(
                    not np.array_equal(saved[w], y) for w, y in (("clean", wave), ("phase", phase), ("drift", drift))
                ):
                    raise ValueError("先前的发声器输出有误")
            records[name] = dict(original=meta["waveform_sha256"], generated=sha256(path))
            key[name] = dict(code=r["code"], coverage=cover)
        print("STEP 配对模拟 · 准备", len(key) // 2, "/", N, flush=True)
    save_once(out / "key.json", key)
    save_once(
        packet / "manifest.json",
        dict(queries=sha256(root / "input/queries.json"), sites=[i + 1 for i in sites], entries=records),
    )


def combine(x, clean, phase, drift):
    if any(v.shape != x.shape or not np.isfinite(v).all() for v in (clean, phase, drift, x)):
        raise ValueError("模拟波形异常")
    quiet = 10 ** (-15 / 20)
    return dict(
        original=x,
        clean=clean,
        phase=phase,
        minus5=phase + clean * 10 ** (-5 / 20),
        minus15=phase + clean * quiet,
        mix=normalize(x) + clean * quiet,
        drift=phase + drift * quiet,
    )


def observations(root, packet, manifest, entry):
    name = entry["name"]
    with np.load(root / "input" / (name + ".npz"), allow_pickle=False) as z:
        x = z["x"]
        if int(z["sr"]) != SR or x.shape != (60 * SR,) or entry["duration_s"] != 60:
            raise ValueError("原声长度错误")
    path = packet / (name + ".npz")
    if manifest["entries"][name] != dict(original=digest(x), generated=sha256(path)):
        raise ValueError("传输波形摘要不符")
    with np.load(path, allow_pickle=False) as z:
        return combine(x, z["clean"], z["phase"], z["drift"])


def schedule(out):
    manifest = read(out / "packet/manifest.json")
    sites = manifest["sites"]
    if len(sites) != N or sites != sorted(set(sites)) or not all(1 <= i <= 16 for i in sites):
        raise ValueError("冻结名单不一致")
    return manifest


def identity(out, method, i, clock):
    return dict(
        packet=sha256(out / "packet/manifest.json"), method=method, site=i, clock=clock, code=sha256(Path(__file__))
    )


def predict(root, out, terrain, method, part, parts):
    from scripts.rank_worker import Runtime

    if not 0 <= part < parts:
        raise ValueError("切分设置错误")
    runner = Runtime(root, terrain, method, "gpu", 2)
    manifest = schedule(out)
    if (
        manifest["queries"] != sha256(root / "input/queries.json")
        or not runner.continuous
        or runner.plan != profile(method)
    ):
        raise ValueError("全国检索输入不符")
    folder = out / method
    folder.mkdir(parents=True, exist_ok=True)
    for index, i in enumerate(manifest["sites"]):
        if index % parts != part:
            continue
        group = runner.queries[i - 1]
        obs = [observations(root, out / "packet", manifest, entry) for entry in group]
        frames = {
            v: [
                waveform_frames(method, entry["name"], source[v], SR, CFG)
                for entry, source in zip(group, obs, strict=True)
            ]
            for v in CONDITIONS
        }
        for clock in CLOCKS:
            sig = identity(out, method, i, clock)
            path = folder / f"{i:02}-{clock}.json"
            if path.exists():
                if read(path)["identity"] != sig:
                    raise ValueError("旧断点不兼容")
                continue
            banks, _ = runner.load(i, clock)
            grid = prepare_grid(banks, frames["original"], runner.terrain, CFG, runner.plan, backend=runner.backend)
            results = {}
            for condition, v in frames.items():
                pred = retrieve(
                    banks,
                    v,
                    runner.terrain,
                    runner.fine,
                    cfg=CFG,
                    plan=runner.plan,
                    backend=runner.backend,
                    prepared=grid,
                )
                results[condition] = dict(
                    top=pred["ranked"][:1],
                    ids=[c["track"] for c in pred["checks"]],
                    accepted=pred["status"] == "candidate",
                    supported=sum(c["supported"] for c in pred["checks"]),
                )
            freeze(path, dict(identity=sig, results=results))
            print(
                f"STEP 配对模拟 · {method} · {clock} · 第 {i} 站 · {len(list(folder.glob('*.json')))}/{2 * N}",
                flush=True,
            )
            del grid


def seal(out):
    manifest = schedule(out)
    hashes = {}
    for method in METHODS:
        for i in manifest["sites"]:
            for clock in CLOCKS:
                name = f"{method}/{i:02}-{clock}.json"
                result = read(out / name)
                if result["identity"] != identity(out, method, i, clock) or set(result["results"]) != set(CONDITIONS):
                    raise ValueError("预期版本或实验条件不完整")
                hashes[name] = sha256(out / name)
    save_once(out / "seal.json", hashes)


def grade(v, d, expected, clock, condition):
    labelled = clock == "utc" and condition not in ("original", "phase")
    near = d is not None and d <= 1000
    matched = v["ids"] == expected if labelled else None
    joint = near and matched if labelled else None
    correct = joint if labelled else (clock == "utc" and condition == "original" and near)
    return dict(
        error_m=d,
        near=near,
        both=matched,
        joint=joint,
        accepted=v["accepted"],
        supported=v["supported"],
        wrong_pass=v["accepted"] and not correct,
    )


def score(root, out, baseline):
    seal(out)
    paired = schedule(out)
    refs = read(root / "key/reference.json")
    key = read(out / "key.json")
    groups = read(root / "input/queries.json")
    if paired["queries"] != sha256(root / "input/queries.json") or set(key) != set(paired["entries"]):
        raise ValueError("判分波形或时钟不一致")
    report = dict(
        schema="dopgeo.paired/1",
        packet=sha256(out / "packet/manifest.json"),
        seal=sha256(out / "seal.json"),
        simulated=True,
        min_signal_coverage=min(r["coverage"] for r in key.values()),
        sites=N,
        conditions=list(CONDITIONS),
        results={},
    )
    for method in METHODS:
        src = baseline if method == "v1" else baseline / method
        prev = read(src / "metrics.json")
        if (
            prev["seal_sha256"] != sha256(src / "sha256.json")
            or prev["dataset"] != "newfield"
            or prev.get("profile", "v1") != method
        ):
            raise ValueError("需要原先的检索方法和封存文件")
        report["results"][method] = {}
        for clock in CLOCKS:
            results = {}
            original = prev["subsets"]["center"][clock]["rows"]
            for condition in CONDITIONS:
                rows = []
                for i in paired["sites"]:
                    prediction = read(out / method / f"{i:02}-{clock}.json")["results"][condition]
                    top = next(iter(prediction["top"]), None)
                    d = None if top is None else float(haversine_m(*refs[i - 1], top["lat"], top["lon"]))
                    if condition == "original":
                        old = original[i - 1]
                        if (
                            old["pair"] != i
                            or old["accepted"] != prediction["accepted"]
                            or (d is None) != (old["error_m"] is None)
                            or (d is not None and not math.isclose(old["error_m"], d, rel_tol=0, abs_tol=0.01))
                        ):
                            raise ValueError(f"未重现原声结果 {method} {i} {clock}")
                    target = [key[q["name"]]["code"] for q in groups[i - 1]]
                    rows.append(dict(site=i, **grade(prediction, d, target, clock, condition)))
                stats = {
                    k: sum(r[k] for r in rows) if rows[0][k] is not None else None
                    for k in ("near", "both", "joint", "accepted", "wrong_pass")
                }
                results[condition] = dict(rows=rows, summary=dict(n=len(rows), **stats))
                print("STEP", method, clock, condition, stats, flush=True)
            report["results"][method][clock] = results
    save_once(out / "metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "predict", "seal", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--terrain", type=Path, default=Path("/content/terrain"))
    parser.add_argument("--method", choices=METHODS, default="v1")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--baseline", type=Path, default=Path("results/regional/newfield"))
    a = parser.parse_args()
    if a.action == "prepare":
        prepare(a.root, a.out, a.terrain)
    elif a.action == "predict":
        predict(a.root, a.out, a.terrain, a.method, a.part, a.parts)
    elif a.action == "seal":
        seal(a.out)
    else:
        score(a.root, a.out, a.baseline)
