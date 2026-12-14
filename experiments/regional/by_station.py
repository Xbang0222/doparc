"""Rank 2, 4 or 6 waveform-only passages from the same monitored device, across six days."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from dopgeo.backend import resolve
from dopgeo.geo import haversine_m
from dopgeo.joint import Settings
from dopgeo.retrieval.batch import BatchInput, prefetch
from dopgeo.retrieval.search import SearchPlan
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from dopgeo.spectral import audio_frames
from experiments.regional.common import save_once, sha256

COUNTS = (2, 4, 6)
MODES = ("utc", "control")


def read(path):
    return json.loads(path.read_bytes())


def choose(rows):
    picked = []
    for row in sorted(rows, key=lambda r: (-r["curve_quality"], r["epoch"], r["name"])):
        if all(abs(row["epoch"] - p["epoch"]) >= 120 for p in picked):
            picked.append(row)
            if len(picked) == max(COUNTS):
                break
    if len(picked) != max(COUNTS):
        raise ValueError("无法取得六段独立录音")
    return picked


def plan(root):
    path = root / "input/queries.json"
    queries = read(path)
    source = read(root / "source.json")
    if sha256(path) != source["inputs_sha256"] or len(queries) != 108 or len(source["windows"]) != 108:
        raise ValueError("需要完整的复现实验输入")
    groups = []
    for site in range(6):
        items = []
        for j in range(36 + site, 108, 6):
            for a, b in zip(queries[j], source["windows"][j], strict=True):
                if a["name"] != b["name"]:
                    raise ValueError("录音编号不一致")
                items.append(dict(a, curve_quality=b["curve_quality"], digest=b["waveform_sha256"]))
        if len(items) != 24 or len({r["epoch"] for r in items}) != 24:
            raise ValueError("重复或缺失站点录音")
        groups.append(choose(items))
    return groups


def jobs(root, folder):
    for i, group in enumerate(plan(root)):
        for n in COUNTS:
            clips = sorted(group[:n], key=lambda e: e["epoch"])
            for mode in MODES:
                yield (folder / f"{n}-{mode}-{i + 1:02}.json", i, n, mode, clips)


def predict(root, folder, terrain):
    backend = resolve("gpu")
    search = SearchPlan()
    coarse, fine = Terrain(str(terrain), 7), Terrain(str(terrain), 10)

    def stage(job):
        _, _, n, mode, clips = job
        cfg = Settings(c=340, max_range_m=25000, delay_max_s=0, min_events=math.ceil(0.75 * n))
        banks = []
        frames = []
        for e in clips:
            f = e["name"] + ".npz"
            bank = Bank.load(root / "banks" / mode / f)
            with np.load(root / "input" / f) as z:
                x, sr = z["x"], int(z["sr"])
            if (
                hashlib.sha256(x.tobytes()).hexdigest() != e["digest"]
                or bank.duration != len(x) / sr
                or bank.epoch != e["epoch"] + (3600 if mode == "control" else 0)
            ):
                raise ValueError("波形或航迹缓存有变")
            banks.append(bank)
            frames.append(audio_frames(e["name"], x, sr, cfg))
        return BatchInput.load(lambda: (banks, frames), search), cfg

    todo = [job for job in jobs(root, folder) if not job[0].exists()]
    for k, ((path, i, n, mode, clips), (item, cfg)) in enumerate(prefetch(todo, stage), 1):
        result = item.predict(coarse, fine, cfg, search, backend)
        save_once(path, dict(mode=mode, station=i + 1, n=n, inputs=[e["name"] for e in clips], prediction=result))
        print(f"STEP 跨日 {n} 段 · 设备 {i + 1} · {mode} · {k}/{len(todo)}", flush=True)
    save_once(folder / "sha256.json", fingerprint(root, folder))


def fingerprint(root, folder):
    seals = {"source": sha256(root / "source.json")}
    for path, i, n, mode, clips in jobs(root, folder):
        row = read(path)
        if (
            row["mode"] != mode
            or row["station"] != i + 1
            or row["n"] != n
            or row["inputs"] != [e["name"] for e in clips]
        ):
            raise ValueError("预测记录和方案不符")
        checks = row["prediction"]["checks"]
        if checks and (len(checks) != n or len({r["track"] for r in checks}) != n):
            raise ValueError("同架飞机重复计分")
        seals[path.name] = sha256(path)
    return seals


def grade(root, folder):
    seal = folder / "sha256.json"
    if read(seal) != fingerprint(root, folder):
        raise ValueError("原始预测发生变化")
    refs = read(root / "key/reference.json")
    if len(refs) != 108 or any(p != refs[i % 6] for i, p in enumerate(refs)):
        raise ValueError("同一站点跨日不一致")
    result = dict(seal_sha256=sha256(seal), independent_of_daily=False, subsets={})
    for n in COUNTS:
        both = {}
        for mode in MODES:
            rows = []
            for i in range(6):
                p = read(folder / f"{n}-{mode}-{i + 1:02}.json")["prediction"]
                err = [float(haversine_m(*refs[i], r["lat"], r["lon"])) for r in p["ranked"]]
                rows.append(
                    dict(
                        station=i + 1,
                        error_m=err[0] if err else None,
                        best20_m=min(err, default=None),
                        supported=sum(r["supported"] for r in p["checks"]),
                        reasons=p["reasons"],
                        accepted=p["status"] == "candidate",
                    )
                )
            hits = [r for r in rows if r["error_m"] is not None and r["error_m"] <= 1000]
            stats = dict(
                planned=len(rows),
                valid=sum(r["error_m"] is not None for r in rows),
                within_250m=sum(r["error_m"] <= 250 for r in hits),
                within_1km=len(hits),
                accepted=sum(r["accepted"] for r in rows),
                wrong_pass=sum(r["accepted"] and (mode == "control" or r not in hits) for r in rows),
            )
            both[mode] = dict(summary=stats, rows=rows)
            print("STEP 跨日判分", n, mode, stats, flush=True)
        result["subsets"][str(n)] = both
    save_once(folder / "metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "grade"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--terrain", type=Path)
    a = parser.parse_args()
    if a.action == "predict":
        predict(a.root, a.output, a.terrain)
    else:
        grade(a.root, a.output)
