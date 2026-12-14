"""Follow-up diagnosis after the park mixture pilot. No engineered tone parameters in ranking."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from dopgeo.geo import haversine_m
from dopgeo.retrieval.carrier import measure
from dopgeo.retrieval.search import prepare_grid, retrieve
from experiments.regional.common import save_once, sha256
from experiments.regional.park_injection import CFG, CLOCKS, INDEX, PLAN, TESTS, all_waves, read
from experiments.us50.predict import freeze

MOTIONS = ("reported", "arrival")


def predict(root, out, terrain, part, parts):
    from scripts.rank_worker import Runtime

    if not 0 <= part < parts:
        raise ValueError("分片参数错误")
    runner = Runtime(root, terrain, "v1", "gpu", 2)
    folder = out / "trace-ranks"
    folder.mkdir(parents=True, exist_ok=True)
    target = out / "packet"
    manifest = read(target / "manifest.json")
    if manifest["queries"] != sha256(root / "input/queries.json") or not runner.continuous:
        raise ValueError("原始输入不一致")
    for j, i in enumerate(INDEX):
        if j % parts != part:
            continue
        waves = [all_waves(root, target, manifest, e) for e in runner.queries[i - 1]]
        frames = {v: [measure(x[v], sr, CFG) for x, sr in waves] for v in TESTS}
        for clock in CLOCKS:
            path = folder / f"{i}-{clock}.json"
            signature = dict(inputs=sha256(target / "manifest.json"), code=sha256(Path(__file__)), pair=i, clock=clock)
            if path.exists():
                if read(path)["signature"] != signature:
                    raise ValueError("断点签名不一致")
                continue
            banks, _ = runner.load(i, clock)
            result = {}
            for motion in MOTIONS:
                plan = replace(PLAN, motion=motion)
                grid = prepare_grid(banks, frames["original"], runner.terrain, CFG, plan, backend=runner.backend)
                result[motion] = {}
                for name, observation in frames.items():
                    pred = retrieve(
                        banks,
                        observation,
                        runner.terrain,
                        runner.fine,
                        cfg=CFG,
                        plan=plan,
                        backend=runner.backend,
                        prepared=grid,
                    )
                    result[motion][name] = dict(
                        accepted=pred["status"] == "candidate",
                        top=pred["ranked"][:1],
                        ids=[t["track"] for t in pred["checks"]],
                        supported=sum(t["supported"] for t in pred["checks"]),
                        quality=[f.measured["quality"] for f in observation],
                    )
                print(f"STEP 连续音调 · {i - 12}/12 · {clock} · {motion}", flush=True)
                del grid
            freeze(path, dict(signature=signature, results=result))


def seal(out):
    hashes = {}
    for clock in CLOCKS:
        for i in INDEX:
            path = out / "trace-ranks" / f"{i}-{clock}.json"
            doc = read(path)
            expected = dict(
                inputs=sha256(out / "packet/manifest.json"), code=sha256(Path(__file__)), pair=i, clock=clock
            )
            if doc["signature"] != expected or any(set(doc["results"][k]) != set(TESTS) for k in MOTIONS):
                raise ValueError("缺少对照或版本不匹配")
            hashes[path.name] = sha256(path)
    save_once(out / "trace-seal.json", hashes)


def score(root, out):
    seal(out)
    refs = read(root / "key/reference.json")
    answers = read(out / "key.json")
    schedule = read(root / "input/queries.json")
    report = dict(
        schema="dopgeo.park-trace/1",
        exploratory=True,
        packet=sha256(out / "packet/manifest.json"),
        sealed=sha256(out / "trace-seal.json"),
        results={},
    )
    if report["packet"] != read(out / "metrics.json")["packet_sha256"]:
        raise ValueError("模拟音频与原对照不同")
    for motion in MOTIONS:
        for clock in CLOCKS:
            for name in TESTS:
                rows = []
                positive = clock == "utc" and name not in ("phase", "original")
                for i in INDEX:
                    v = read(out / "trace-ranks" / f"{i}-{clock}.json")["results"][motion][name]
                    target = [answers[entry["name"]]["code"] for entry in schedule[i - 1]]
                    peak = next(iter(v["top"]), None)
                    d = None if peak is None else float(haversine_m(*refs[i - 1], peak["lat"], peak["lon"]))
                    near = d is not None and d <= 1000
                    matched = v["ids"] == target if positive else None
                    right = near and matched if positive else None
                    wrong = v["accepted"] and not (
                        right if positive else clock == "utc" and name == "original" and near
                    )
                    rows.append(
                        dict(
                            pair=i,
                            error_m=d,
                            near=near,
                            both=matched,
                            joint=right,
                            accepted=v["accepted"],
                            wrong_pass=wrong,
                            supported=v["supported"],
                            quality=v["quality"],
                        )
                    )
                stats = {
                    k: sum(r[k] for r in rows) if rows[0][k] is not None else None
                    for k in ("near", "both", "joint", "accepted", "wrong_pass")
                }
                report["results"].setdefault(motion, {}).setdefault(clock, {})[name] = dict(
                    rows=rows, summary=dict(n=len(rows), **stats)
                )
                print("STEP", motion, clock, name, stats, flush=True)
    save_once(out / "trace-metrics.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("predict", "seal", "score"))
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--terrain", type=Path, default=Path("/content/terrain"))
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    if a.action == "predict":
        predict(a.root, a.out, a.terrain, a.part, a.parts)
    elif a.action == "seal":
        seal(a.out)
    else:
        score(a.root, a.out)
