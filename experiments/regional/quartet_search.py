"""四段新站原声的配对预测和封存后复核。参见 QUARTETS.md。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from dopgeo.analyze import MIN_CURVE, recover
from dopgeo.backend import resolve
from dopgeo.geo import haversine_m
from dopgeo.joint import Settings
from dopgeo.retrieval.clock import FIXED_CLOCK, Clip, archive_loader, open_archive, search_clock
from dopgeo.retrieval.profiles import profile
from dopgeo.retrieval.terrain import Terrain
from dopgeo.screening import SR
from dopgeo.spectral import audio_frames
from dopgeo.tones import survey
from experiments.regional.common import save_once, sha256

CFG = Settings(delay_max_s=0, c=340.0, max_range_m=25000.0)
MODES = {"utc": 0, "control": 3600}
ARMS = ("original", "recovered", "all")


def read(p):
    return json.loads(p.read_bytes())


def jobs(folder):
    schedule = read(folder / "jobs.json")
    if not 1 <= len(schedule) <= 12 or any(len(row) != 4 for row in schedule):
        raise ValueError("四段输入分组不完整")
    names = [f"clip_{i:02}.npz" for i in range(4 * len(schedule))]
    all_items = [x for block in schedule for x in block]
    if [r["file"] for r in all_items] != names or len({r["wave"] for r in all_items}) != len(names):
        raise ValueError("重复或缺失的匿名输入")
    for row in schedule:
        if any(set(q) != {"file", "epoch", "wave"} for q in row) or np.diff([q["epoch"] for q in row]).min() < 90:
            raise ValueError("匿名时钟或文件清单无效")
    return schedule


def audio(folder, entry):
    with np.load(folder / entry["file"], allow_pickle=False) as z:
        if z.files != ["x"]:
            raise ValueError("意外的音频元数据")
        x = z["x"]
    if x.shape != (60 * SR,) or not np.isfinite(x).all() or hashlib.sha256(x.tobytes()).hexdigest() != entry["wave"]:
        raise ValueError("原声与封存数据不符")
    return x


def selections(data):
    if len(data) != 4 or not np.isfinite(data).all() or any(a != b and not a < MIN_CURVE <= b for a, b in data):
        raise ValueError("未保留原始强候选")
    return dict(
        original=[i for i, (a, _) in enumerate(data) if a >= MIN_CURVE],
        recovered=[i for i, (_, b) in enumerate(data) if b >= MIN_CURVE],
        all=list(range(4)),
    )


def windows(folder, block):
    frames = []
    scores = []
    for item in block:
        x = audio(folder, item)
        frame = audio_frames(item["file"], x, SR, CFG)
        a = survey(frame[0], c=CFG.c)[0][1]["curve_quality"]
        b = recover(x, CFG, frame[0], dict(quality=a))["quality"]
        scores.append([a, b])
        frames.append(frame)
    return frames, scores


def key(picks):
    return "".join(map(str, picks))


def bank_for(block, frames, days, offset):
    clips = [Clip(r["file"], r["epoch"] + offset, 60, split) for r, split in zip(block, frames, strict=True)]
    store = open_archive(days, clips, FIXED_CLOCK, CFG)
    banks = archive_loader(store, CFG)(clips, 0)
    return clips, {c.name: b for c, b in zip(clips, banks, strict=True)}


def predict(folder, days, terrain, out, part, parts, *, expand=None):
    schedule = jobs(folder)
    if not 0 <= part < parts <= len(schedule):
        raise ValueError("分片设置错误")
    coarse = Terrain(str(terrain), 7)
    fine = Terrain(str(terrain), 10)
    backend = resolve("gpu")
    for i, block in enumerate(schedule):
        if i % parts != part:
            continue
        frames, scores = windows(folder, block)
        keep = selections(scores)
        dest = out / f"{i:02}"
        save_once(dest / "screen.json", dict(scores=scores, picks=keep, inputs=sha256(folder / "jobs.json")))
        for mode, offset in MODES.items():
            clips, banks = bank_for(block, frames, days, offset)

            def load(items, lag, banks=banks):
                if lag != 0:
                    raise ValueError("此实验不允许移动时钟")
                return [banks[item.name] for item in items]

            variants = expand(scores) if expand is not None else keep.values()
            for picks in variants:
                target = dest / f"{mode}-{key(picks)}.json"
                if len(picks) < 2 or target.exists():
                    continue
                cfg = replace(CFG, min_events=max(2, math.ceil(0.75 * len(picks))))
                row = search_clock(
                    [clips[k] for k in picks], load, coarse, fine, cfg=cfg, plan=profile("v1"), backend=backend
                )
                save_once(target, dict(mode=mode, picks=picks, screen=sha256(dest / "screen.json"), result=row))
            print(
                f"STEP 近飞 · {i + 1}/{len(schedule)} 站 · {mode} · {len(list(out.glob('*/[uc]*.json')))} 次",
                flush=True,
            )


def manifest(folder, out, *, expand=None):
    stamp = sha256(folder / "jobs.json")
    files = {}
    for i, block in enumerate(jobs(folder)):
        for item in block:
            audio(folder, item)
        dest = out / f"{i:02}"
        scan = read(dest / "screen.json")
        if scan["inputs"] != stamp or scan["picks"] != selections(scan["scores"]):
            raise ValueError("输入或选段已变化")
        files[f"{i:02}/screen"] = sha256(dest / "screen.json")
        for mode in MODES:
            variants = expand(scan["scores"]) if expand is not None else scan["picks"].values()
            for picks in variants:
                if len(picks) < 2:
                    continue
                name = f"{mode}-{key(picks)}"
                path = dest / (name + ".json")
                row = read(path)
                if row["screen"] != files[f"{i:02}/screen"] or row["picks"] != picks or row["mode"] != mode:
                    raise ValueError("筛查与检索不一致")
                files[f"{i:02}/" + name] = sha256(path)
    return dict(inputs=stamp, files=files)


def distinct(sets):
    """不同窗口能分配到的最多不同航迹数，同一飞机不能重复投票。"""
    columns = sorted(set().union(*sets))
    if not columns:
        return 0
    mask = np.array([[int(c in codes) for c in columns] for codes in sets])
    return int(mask[linear_sum_assignment(mask, maximize=True)].sum())


def inspect_reference(block, frames, days, point, offset):
    from experiments.regional.audit_reference import measure

    _, banks = bank_for(block, frames, days, offset)
    info = [measure(banks[r["file"]], split, point, CFG, profile("v1")) for r, split in zip(block, frames, strict=True)]

    def count(rule):
        return distinct([{a["code"] for a in group if rule(a)} for group in info])

    return dict(
        geometric=count(lambda a: True),
        near=count(lambda a: a["minimum"] is not None and a["minimum"] <= 3000),
        supported=count(lambda a: a["supported"]),
        near_supported=count(lambda a: a["supported"] and a["minimum"] is not None and a["minimum"] <= 3000),
    )


def metrics(leader, picks, point, number):
    ranked = leader["ranked"][:20] if leader else []
    dist = [float(haversine_m(*point, row["lat"], row["lon"])) for row in ranked]
    return dict(
        group=number,
        selected=len(picks),
        searched=leader is not None,
        accepted=leader is not None and leader["status"] == "candidate",
        error_m=dist[0] if dist else None,
        top20=any(d <= 1000 for d in dist),
        distinct_support=len({c["track"] for c in leader["checks"] if c["supported"]}) if leader else 0,
    )


def hit(row, meters=1000):
    return row["error_m"] is not None and row["error_m"] <= meters


def summary(rows, mode):
    return dict(
        n=len(rows),
        selected=sum(r["selected"] for r in rows),
        searched=sum(r["searched"] for r in rows),
        within_1km=sum(hit(r) for r in rows),
        within_250m=sum(hit(r, 250) for r in rows),
        top20=sum(r["top20"] for r in rows),
        accepted=sum(r["accepted"] for r in rows),
        wrong_pass=sum(r["accepted"] and (mode == "control" or not hit(r)) for r in rows),
    )


def grade(folder, days, terrain, out, answer):
    if read(out / "sha256.json") != manifest(folder, out):
        raise ValueError("必须先封存全部输出")
    sites = read(answer)
    schedule = jobs(folder)
    from experiments.field.catalog import REVISION
    from experiments.regional.propeller import PASS_SHA

    details = dict(
        schema="dopgeo.quartets/1",
        label="proximity only",
        origin="Eclipse Soundscapes",
        license="CC BY 4.0",
        version=REVISION,
        passes=PASS_SHA,
        selection=sha256(answer),
        sources=sorted([dict(doi=r["doi"], creators=r["credit"]) for r in sites], key=lambda r: r["doi"]),
        clips=sum(len(s["windows"]) for s in sites),
        files=len({(w["url"], w["member"]) for s in sites for w in s["windows"]}),
        seal_sha256=sha256(out / "sha256.json"),
        sites=len(sites),
        results={},
        audit={},
        transitions={},
    )
    tiles = Terrain(str(terrain), 10)
    runs = 0
    for mode, offset in MODES.items():
        records = {name: [] for name in ARMS}
        audits = []
        for i, (site, block) in enumerate(zip(sites, schedule, strict=True)):
            if any(abs(e["epoch"] - w["epoch"] - 60) > 1e-5 for e, w in zip(block, site["windows"], strict=True)):
                raise ValueError("录音时刻与参考表不匹配")
            dest = out / f"{i:02}"
            screen = read(dest / "screen.json")
            used = set()
            point = site["point"]
            for arm in ARMS:
                picks = screen["picks"][arm]
                trial = None
                if len(picks) >= 2:
                    used.add(key(picks))
                    trial = read(dest / f"{mode}-{key(picks)}.json")["result"]
                records[arm].append(metrics(trial, picks, point, i + 1))
            runs += len(used)
            frames = [audio_frames(r["file"], audio(folder, r), SR, CFG) for r in block]
            z = float(tiles.elevation(*point)[0]) + 2.0
            audits.append(inspect_reference(block, frames, days, (*point, z), offset))
            print(f"STEP 事后航迹与声音复核 · {mode} · {i + 1}/{len(sites)} 站", flush=True)
        both = list(zip(records["original"], records["recovered"], strict=True))
        details["transitions"][mode] = dict(
            gained=sum(not hit(a) and hit(b) for a, b in both),
            retained=sum(hit(a) and hit(b) for a, b in both),
            lost=sum(hit(a) and not hit(b) for a, b in both),
        )
        details["results"][mode] = {k: dict(rows=v, summary=summary(v, mode)) for k, v in records.items()}
        details["audit"][mode] = dict(
            rows=audits,
            summary={
                k: dict(
                    events=sum(r[k] for r in audits),
                    at_least_two=sum(r[k] >= 2 for r in audits),
                    all_four=sum(r[k] == 4 for r in audits),
                )
                for k in audits[0]
            },
        )
        for k, v in records.items():
            print("STEP 四段结果", mode, k, summary(v, mode), flush=True)
        print("STEP 四段参考复核", mode, details["audit"][mode]["summary"], flush=True)
    details["searches"] = runs
    save_once(out / "metrics.json", details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["predict", "seal", "grade"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--terrain", type=Path, required=True)
    p.add_argument("--answer", type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    a = p.parse_args()
    folder = a.root / "blind"
    days = a.root / "days"
    if a.action == "predict":
        predict(folder, days, a.terrain, a.out, a.part, a.parts)
    elif a.action == "seal":
        save_once(a.out / "sha256.json", manifest(folder, a.out))
        print("STEP 预测全部封存", sha256(a.out / "sha256.json"))
    elif a.answer:
        grade(folder, days, a.terrain, a.out, a.answer)
    else:
        p.error("需要 --answer")
