"""Simultaneously rank four disjoint real passages. No initial pair-wise position guesses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from dopgeo.backend import resolve
from dopgeo.geo import haversine_m
from dopgeo.joint import Settings
from dopgeo.retrieval.batch import BatchInput, prefetch
from dopgeo.retrieval.search import SearchPlan, prepare_grid, retrieve
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from dopgeo.spectral import audio_frames
from experiments.us50.predict import freeze
from experiments.us50.prepare import KEY_MD5, check
from experiments.us50.score import make_grader


def read(path):
    return json.loads(path.read_bytes())


def blocks(queries, layout):
    if layout == "sequential":
        return [(k, k + 1) for k in range(0, len(queries), 2)]
    if layout == "independent":
        half = len(queries) // 2
        return [(k, k + half) for k in range(half)]
    if layout == "site_day":
        if len(queries) != 108:
            raise ValueError("站点日数量错误")
        return [(36 + k, 72 + k) for k in range(36)]
    if layout == "pilot":
        return [(k, 18 + k) for k in range(18)]
    raise ValueError("未知配对方案")


def predict(a):
    plan = SearchPlan()
    gpu = resolve("gpu")
    cfg = Settings(delay_max_s=0, max_range_m=25000.0, c=340.0, min_events=3)
    base, fine = Terrain(str(a.terrain), 7), Terrain(str(a.terrain), 10)
    queries = read(a.inputs / "queries.json")
    jobs = []
    for i, group in enumerate(blocks(queries, a.layout), 1):
        for mode in ("utc", "control"):
            dest = a.output / mode / f"{i:02}.json"
            if not dest.is_file() and (i - 1) % a.parts == a.part:
                jobs.append((i, group, mode, dest))
            dest.parent.mkdir(exist_ok=True, parents=True)

    def stage(item):
        i, group, mode, _ = item
        banks = []
        frames = []
        for k in group:
            for e in queries[k]:
                file = e["name"] + ".npz"
                with np.load(a.inputs / file) as data:
                    b = Bank.load(a.banks / mode / file)
                    x, sr = data["x"], int(data["sr"])
                    if (
                        abs(abs(e["epoch"] - b.epoch) - (3600 if mode == "control" else 0)) > 1e-5
                        or len(x) / sr != b.duration
                    ):
                        raise ValueError("航迹与波形不一致")
                    frames.append(audio_frames(e["name"], x, sr, cfg))
                    banks.append(b)
        return BatchInput.load(lambda: (banks, frames), plan)

    for (i, group, mode, dest), item in prefetch(jobs, stage):
        grid = prepare_grid(item.banks, item.frames, base, cfg, plan, backend=gpu, inputs=item.grid)
        result = retrieve(
            item.banks, item.frames, base, fine, cfg=cfg, plan=plan, backend=gpu, prepared=grid, groups=True
        )
        freeze(dest, dict(pairs=[j + 1 for j in group], mode=mode, layout=a.layout, prediction=result))
        print(f"STEP 四次过飞 {a.layout} · {mode} · {i} · {len(grid.lat):,} 个共同网格", flush=True)
        del grid


def fingerprint(a):
    out = {}
    q = read(a.inputs / "queries.json")
    for i, group in enumerate(blocks(q, a.layout), 1):
        for mode in ("utc", "control"):
            name = f"{mode}/{i:02}.json"
            raw = (a.output / name).read_bytes()
            record = json.loads(raw)
            if (
                record["pairs"] != [j + 1 for j in group]
                or record["layout"] != a.layout
                or record["mode"] != mode
                or len(record["prediction"]["checks"]) not in (0, 4)
            ):
                raise ValueError("编号或实验数量错误")
            out[name] = hashlib.sha256(raw).hexdigest()
    return out


def grade(a):
    seal = a.output / "sha256.json"
    if fingerprint(a) != read(seal):
        raise ValueError("预测已更改")
    q = read(a.inputs / "queries.json")
    phone = a.layout in ("sequential", "independent")
    if phone:
        check(a.work / "key.csv", KEY_MD5)
        one, _, mapping, _ = make_grader(a.work / "blinded", a.work / "key.csv", a.work / "days")
        with (a.work / "key.csv").open() as f:
            truth = {r["case"]: (float(r["observer_lat"]), float(r["observer_lon"])) for r in csv.DictReader(f)}
        grouped = [{truth[file] for file in pair} for pair in mapping["pairs"]]
    else:
        grouped = [{tuple(row)} for row in read(a.work / "key/reference.json")]
    result = dict(layout=a.layout, labels=phone, seal_sha256=hashlib.sha256(seal.read_bytes()).hexdigest())
    for mode in ("utc", "control"):
        rows = []
        for i, (j, k) in enumerate(blocks(q, a.layout), 1):
            p = read(a.output / mode / f"{i:02}.json")["prediction"]
            labels = grouped[j] | grouped[k]
            same = len(labels) == 1
            reference = next(iter(labels))
            err = [float(haversine_m(*reference, r["lat"], r["lon"])) for r in p["ranked"]] if same else []
            matched = None
            if phone:
                matched = sum(
                    one(dict(p, checks=p["checks"][s : s + 2]), index + 1)["matched"] for s, index in ((0, j), (2, k))
                )
            if p["checks"] and len({c["track"] for c in p["checks"]}) != 4:
                raise ValueError("同一飞机重复计分")
            rows.append(
                dict(
                    group=i,
                    pairs=[j + 1, k + 1],
                    accepted=p["status"] == "candidate",
                    reasons=p["reasons"],
                    same_site=same,
                    matched=matched,
                    supported=sum(r["supported"] for r in p["checks"]),
                    error_m=err[0] if err else None,
                    best_20_m=min(err, default=None),
                )
            )
        hits = [r for r in rows if r["error_m"] is not None and r["error_m"] <= 1000]
        joint = [r for r in hits if not phone or r["matched"] == 4]
        stats = dict(
            planned=len(rows),
            same=sum(r["same_site"] for r in rows),
            valid=sum(r["error_m"] is not None for r in rows),
            within_1km=len(hits),
            within_250m=sum(r["error_m"] <= 250 for r in hits),
            joint_1km=len(joint) if phone else None,
            accepted=sum(r["accepted"] for r in rows),
            wrong_pass=sum(r["accepted"] and (mode == "control" or r not in joint) for r in rows),
        )
        result[mode] = dict(summary=stats, rows=rows)
        print("STEP 四次过飞判分", mode, stats, flush=True)
    freeze(a.output / "metrics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("predict", "seal", "grade"))
    p.add_argument("layout", choices=("sequential", "independent", "pilot", "site_day"))
    for name in ("work", "inputs", "banks", "terrain", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.part < a.parts:
        p.error("分片编号无效")
    if a.action == "predict":
        predict(a)
    elif a.action == "seal":
        freeze(a.output / "sha256.json", fingerprint(a))
    else:
        grade(a)
