"""Unlabelled waveform prediction with one shared, unknown playback delay.

One process per shard. It receives file tokens and playback timestamps. Capture
times, injected lags and station or registration keys belong to separate steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from dopgeo.backend import resolve
from dopgeo.geo import haversine_m
from dopgeo.joint import Settings
from dopgeo.retrieval.clock import Clip, ClockPlan, archive_loader, open_archive, search_clock
from dopgeo.retrieval.search import SearchPlan
from dopgeo.retrieval.terrain import Terrain
from dopgeo.spectral import audio_frames
from experiments.us50.cache import shift_for
from experiments.us50.predict import freeze
from experiments.us50.score import make_grader

MODES = {"phone": ("shared", "wrong", "jump"), "park": ("original", "wrong")}
COUNT = {"phone": 20, "park": 18}
CLOCK = {"phone": ClockPlan(0, 45, 5, 1, 2), "park": ClockPlan(-30, 30, 5, 1, 2)}
PROFILE = SearchPlan()


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(path, data):
    if path.is_file():
        if read(path) != json.loads(json.dumps(data)):
            raise ValueError("封存设置发生变化")
    else:
        freeze(path, data)


def schedule(a):
    queries = read(a.inputs / "queries.json")[: COUNT[a.dataset]]
    a.dest.mkdir(parents=True, exist_ok=True)
    keys = {}
    for mode in MODES[a.dataset]:
        jobs = []
        truth = []
        for i, pair in enumerate(queries):
            start = (7, 16, 29, 37)[i % 4] if a.dataset == "phone" else 0
            jump = (12 if start <= 29 else -12) if mode == "jump" else 0
            offset = shift_for(pair) if mode == "wrong" else 0
            truth.append([start, start + jump])
            request = []
            for j, r in enumerate(pair):
                name = r["name"]
                path = a.inputs / (name + ".npz")
                with np.load(path, allow_pickle=False) as z:
                    duration = len(z["x"]) / int(z["sr"])
                request.append(
                    dict(
                        name=name,
                        epoch=r["epoch"] + offset + start + j * jump,
                        duration_s=duration,
                        sha256=digest(path),
                    )
                )
            jobs.append(request)
        bind(a.dest / (mode + ".json"), jobs)
        keys[mode] = truth
    bind(a.dest / "key.json", keys)
    bind(
        a.dest / "plan.json",
        dict(
            dataset=a.dataset,
            count=COUNT[a.dataset],
            modes=MODES[a.dataset],
            clock=asdict(CLOCK[a.dataset]),
            plan=asdict(PROFILE),
            inputs={m: digest(a.dest / (m + ".json")) for m in MODES[a.dataset]},
        ),
    )
    print("STEP 回放时钟已固定", a.dataset, flush=True)


def predict(a):
    gpu = resolve("gpu")
    terrain, fine = Terrain(str(a.terrain), 7), Terrain(str(a.terrain), 10)
    cfg = Settings(delay_max_s=0, c=340.0, max_range_m=25000.0)
    period = CLOCK[a.dataset]
    mode = a.mode
    source = a.dest / (mode + ".json")
    stamp = digest(source)
    if read(a.dest / "plan.json")["inputs"][mode] != stamp:
        raise ValueError("输入时钟在封存后变化")
    requests = read(source)
    out = a.dest / mode
    out.mkdir(parents=True, exist_ok=True)
    todo = []
    for i, pair in enumerate(requests, 1):
        if (i - 1) % a.parts != a.part:
            continue
        path = out / f"{i:02}.json"
        if not path.exists():
            todo.append((i, pair, path))
        else:
            valid(read(path), i, mode, stamp, a.dataset)
    if not todo:
        return
    allclips = [Clip(r["name"], r["epoch"], r["duration_s"], None) for _, pair, _ in todo for r in pair]
    print(f"STEP 读取回放航迹 · {mode} · {len(todo)} 对", flush=True)
    store = open_archive(a.days, allclips, period, cfg)
    load = archive_loader(store, cfg)
    start = perf_counter()
    for counter, (i, pair, path) in enumerate(todo, 1):
        clips = []
        for descriptor in pair:
            name = descriptor["name"]
            file = a.inputs / (name + ".npz")
            if digest(file) != descriptor["sha256"]:
                raise ValueError("原始波形发生变化")
            with np.load(file, allow_pickle=False) as z:
                x, sr = z["x"], int(z["sr"])
            frames = audio_frames(name, x, sr, cfg)
            clips.append(Clip(name, descriptor["epoch"], len(x) / sr, frames))

        def progress(phase, n, total, lag, value, i=i, mode=mode):
            label = "粗搜" if phase == "coarse" else "细搜"
            if n == 1 or n % 3 == 0 or n == total:
                print(f"STEP 共享延迟 · {mode} · 第 {i} 对 · {label} {n}/{total}", flush=True)

        prediction = search_clock(
            clips, load, terrain, fine, cfg=cfg, plan=PROFILE, clock=period, backend=gpu, progress=progress
        )
        freeze(
            path,
            dict(
                pair=i,
                mode=mode,
                request_sha256=stamp,
                cfg=asdict(cfg),
                profile=asdict(PROFILE),
                clock=asdict(period),
                prediction=prediction,
            ),
        )
        print(f"STEP 定位 · 共享延迟 {mode} · {counter}/{len(todo)} · 已用 {perf_counter() - start:.1f} 秒", flush=True)


def valid(obj, i, mode, stamp, dataset):
    if (
        obj["pair"] != i
        or obj["mode"] != mode
        or obj["request_sha256"] != stamp
        or obj["clock"] != asdict(CLOCK[dataset])
        or obj["profile"] != json.loads(json.dumps(asdict(PROFILE)))
        or obj["cfg"] != asdict(Settings(delay_max_s=0, c=340.0, max_range_m=25000.0))
    ):
        raise ValueError("回放参数、摘要或编号不符")
    result = obj["prediction"]
    times = result["clock_trials"]
    coarse = {t["lag_s"]: t["score"] for t in times if t["phase"] == "coarse"}
    expected = CLOCK[dataset].initial() + CLOCK[dataset].refine(coarse)
    if [t["lag_s"] for t in times] != expected or result["status"] not in ("inconclusive", "candidate"):
        raise ValueError("回放搜索时刻不完整")


def fingerprint(a):
    seal = {}
    for mode in MODES[a.dataset]:
        stamp = digest(a.dest / (mode + ".json"))
        if read(a.dest / "plan.json")["inputs"][mode] != stamp:
            raise ValueError("与原始登记不同")
        for i in range(1, COUNT[a.dataset] + 1):
            name = f"{mode}/{i:02}.json"
            file = a.dest / name
            valid(read(file), i, mode, stamp, a.dataset)
            seal[name] = digest(file)
    return seal


def grade(a):
    seal = a.dest / "sha256.json"
    if read(seal) != fingerprint(a):
        raise ValueError("预测与封存版本不一致")
    phone = a.dataset == "phone"
    if phone:
        one, _, _, _ = make_grader(a.work / "blinded", a.work / "key.csv", a.days)
    else:
        refs = read(a.work / "key/reference.json")
    truth = read(a.dest / "key.json")
    result = dict(
        dataset=a.dataset,
        clock=asdict(CLOCK[a.dataset]),
        simulated_delay=phone,
        labels=phone,
        waveform="real",
        seal_sha256=digest(seal),
    )
    for mode in MODES[a.dataset]:
        rows = []
        for i in range(1, COUNT[a.dataset] + 1):
            pred = read(a.dest / mode / f"{i:02}.json")["prediction"]
            if phone:
                r = one(pred, i)
            else:
                errors = [float(haversine_m(*refs[i - 1], pt["lat"], pt["lon"])) for pt in pred["ranked"]]
                r = dict(
                    pair=i,
                    same_site=True,
                    error_m=errors[0] if errors else None,
                    matched=None,
                    accepted=pred["status"] == "candidate",
                    reasons=pred["reasons"],
                )
            lag = pred["ranked_lag_s"]
            expected = truth[mode][i - 1][0] if mode == "shared" else None
            rows.append(
                dict(
                    r,
                    ranked_lag_s=lag,
                    reported_lag_s=pred["lag_s"],
                    injected_lags_s=truth[mode][i - 1] if phone else None,
                    delay_error_s=abs(lag - expected) if lag is not None and expected is not None else None,
                    plausible_lags_s=pred["plausible_lags_s"],
                    trials=len(pred["clock_trials"]),
                    elapsed_s=pred["stats"]["search_seconds"],
                )
            )
        same = [r for r in rows if r["same_site"]]
        win = [r for r in same if r["error_m"] is not None and r["error_m"] <= 1000]
        identified = [r for r in win if r["matched"] == 2 or not phone]
        full = [
            r
            for r in identified
            if mode == "original" or (mode == "shared" and r["delay_error_s"] is not None and r["delay_error_s"] <= 2)
        ]
        info = dict(
            n=len(rows),
            same=len(same),
            valid=sum(r["error_m"] is not None for r in same),
            within_1km=len(win),
            both_and_within_1km=len(identified) if phone else None,
            within_2s=sum(r["delay_error_s"] is not None and r["delay_error_s"] <= 2 for r in same)
            if mode == "shared"
            else None,
            joint_1km_2s=len(full) if mode == "shared" else None,
            passed=sum(r["accepted"] for r in rows),
            wrong_pass=sum(r["accepted"] and r not in full for r in rows),
            searched=sum(r["trials"] for r in rows),
            time_specified=sum(r["reported_lag_s"] is not None for r in rows),
        )
        result[mode] = dict(rows=rows, summary=info)
        print("STEP 回放判分", mode, info, flush=True)
    freeze(a.dest / "metrics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("schedule", "predict", "seal", "grade"))
    p.add_argument("dataset", choices=list(MODES))
    for name in ("inputs", "days", "terrain", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--mode")
    p.add_argument("--work", type=Path)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    if (
        not 0 <= args.part < args.parts
        or args.action == "predict"
        and args.mode not in MODES[args.dataset]
        or args.action == "grade"
        and args.work is None
    ):
        p.error("回放分片、模式或判分目录无效")
    if args.action == "schedule":
        schedule(args)
    elif args.action == "predict":
        predict(args)
    elif args.action == "seal":
        bind(args.dest / "sha256.json", fingerprint(args))
    else:
        grade(args)
