"""独立检查实际导入、短窗补查和固定五秒筛查器，参见 DATASEC.md。"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from dopgeo.analyze import MIN_CURVE, screen_file
from dopgeo.joint import Settings
from dopgeo.media import decode
from dopgeo.screening import SR, Detector, features
from dopgeo.spectral import audio_frames
from dopgeo.tones import survey
from experiments.transfer.aero_fetch import download, md5
from experiments.transfer.esc50 import MODEL, digest, publish

FILE = "DATASEC.zip"
MD5 = "11e0ae0098ecf3d982ab5f7375c56844"
TOTAL = 4292
CFG = Settings(delay_max_s=0, c=340.0, max_range_m=25000.0)
KINDS = {
    "Jet aircrafts": "jet",
    "Propeller aircrafts/Airplanes": "propeller",
    "Propeller aircrafts/Helicopters": "helicopter",
    "Voices": "voice",
    "Train": "train",
}


def inventory(path):
    if md5(path) != MD5:
        raise ValueError("需要 DataSEC v4 的原始完整归档")
    with ZipFile(path) as z:
        keys = sorted(p for p in z.namelist() if p.startswith("DATASEC/") and p.lower().endswith(".wav"))
    if len(set(keys)) != TOTAL or len(keys) != TOTAL:
        raise ValueError("公开目录数量不一致或有重名")
    random.Random(23097290).shuffle(keys)
    return keys


def label(key):
    folder = key.split("/", 1)[1].rsplit("/", 1)[0]
    if folder.startswith("Vehicle pass-by/"):
        return "vehicle"
    if folder.startswith(("Jet aircrafts", "Propeller aircrafts")) and folder not in KINDS:
        raise ValueError("航空器目录未识别")
    return KINDS.get(folder, "rest")


def prepare(source, out):
    keys = inventory(source)
    folder = out / "blind"
    folder.mkdir(exist_ok=True, parents=True)
    with ZipFile(source) as z:
        for n, key in enumerate(keys):
            target = folder / f"{n:04}.wav"
            payload = z.read(key)
            if target.is_file():
                if digest(target.read_bytes()) != digest(payload):
                    raise ValueError("匿名输入已变化")
            else:
                temp = target.with_suffix(".partial")
                temp.write_bytes(payload)
                temp.replace(target)
            if (n + 1) % 500 == 0:
                print(f"STEP 匿名化 DataSEC · {n + 1}/{TOTAL} 个文件", flush=True)
    print("STEP 所有匿名片段准备就绪", len(keys), flush=True)


def centered(rec, seconds):
    start = (rec.samples - seconds * SR) // 2
    return rec.read(start, start + seconds * SR)


def inspect(job):
    path, detector = job
    with TemporaryDirectory() as tmp:
        rec = decode(path, tmp, 1)
        x = rec.read(0, rec.samples)
        result = dict(samples=len(x), wave=digest(x.tobytes()), source=digest(path.read_bytes()))
        if len(x) >= 5 * SR:
            result["classifier"] = float(detector.score(features(centered(rec, 5))[0]))
        if len(x) >= 10 * SR:
            train, _ = audio_frames("center", centered(rec, 10), SR, CFG)
            result["center"] = survey(train, c=CFG.c)[0][1]["curve_quality"]
            windows = list(screen_file(rec, CFG, recover_short=True))
            result["original"] = max(w.info.get("local", {}).get("whole_quality", w.info["quality"]) for w in windows)
            result["recovered"] = max(w.info["quality"] for w in windows)
            result["windows"] = len(windows)
        return result


def predict(out, model, workers):
    if digest(model.read_bytes()) != MODEL or not 1 <= workers <= 32:
        raise ValueError("筛查器或进程数无效")
    detector = Detector.load(model)
    folder = out / "blind"
    paths = sorted(folder.glob("*.wav"))
    if [p.name for p in paths] != [f"{n:04}.wav" for n in range(TOTAL)]:
        raise ValueError("匿名输入缺失或意外增加")
    dest = out / "checkpoints"
    dest.mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for first in range(0, TOTAL, 100):
            checkpoint = dest / f"{first:04}.json"
            chunk = paths[first : first + 100]
            if not checkpoint.exists():
                batch = list(pool.map(inspect, ((p, detector) for p in chunk), chunksize=2))
                publish(checkpoint, dict(model=MODEL, rows=batch))
            data = json.loads(checkpoint.read_bytes())
            if data["model"] != MODEL or any(
                row["source"] != digest(p.read_bytes()) for p, row in zip(chunk, data["rows"], strict=True)
            ):
                raise ValueError("断点与输入不符")
            rows.extend(data["rows"])
            print(f"STEP DataSEC 真实音频 · {len(rows)}/{TOTAL}", flush=True)
    sha = publish(out / "predictions.json", rows)
    seal = dict(source=MD5, detector=MODEL, predictions=sha)
    publish(out / "seal.json", seal)
    print("STEP DataSEC 预测已封存", sha, flush=True)


def counts(items):
    def triggered(row, key):
        return row[key] >= MIN_CURVE

    rows = [r for r in items if r["samples"] >= 10 * SR]
    long = [r for r in rows if r["samples"] >= 40 * SR]
    for row in items:
        if row["samples"] <= 0 or ("classifier" in row) != (row["samples"] >= 5 * SR):
            raise ValueError("五秒分母不符")
        if any((k in row) != (row["samples"] >= 10 * SR) for k in ("original", "recovered", "center")):
            raise ValueError("选段分母不符")
    for row in rows:
        if row["recovered"] != row["original"] and (
            row["samples"] < 40 * SR or not row["original"] < MIN_CURVE <= row["recovered"]
        ):
            raise ValueError("补查改变了原始合格候选或短片")

    def scores(group):
        return dict(
            n=len(group),
            original=sum(triggered(x, "original") for x in group),
            recovered=sum(triggered(x, "recovered") for x in group),
            center=sum(triggered(x, "center") for x in group),
        )

    classified = [r for r in items if r["samples"] >= 5 * SR]
    return dict(
        files=len(items),
        short=len(items) - len(rows),
        five=dict(n=len(classified), hit=sum(r["classifier"] >= 0.5 for r in classified)),
        eligible=scores(rows),
        long=scores(long),
    )


def grade(source, out):
    path = out / "predictions.json"
    seal = json.loads((out / "seal.json").read_bytes())
    if seal != dict(source=MD5, detector=MODEL, predictions=digest(path.read_bytes())):
        raise ValueError("外部评估的封存摘要不符")
    rows = json.loads(path.read_bytes())
    keys = inventory(source)
    with ZipFile(source) as z:
        if any(row["source"] != digest(z.read(k)) for row, k in zip(rows, keys, strict=True)):
            raise ValueError("判分文件不对应")
    labels = [label(k) for k in keys]
    n = Counter(labels)
    if (n["jet"], n["propeller"], n["helicopter"], n["voice"]) != (103, 50, 58, 1900):
        raise ValueError("发布方类别数量发生变化")
    groups = {kind: {kind} for kind in sorted(n)}
    groups["fixed"] = {"jet", "propeller"}
    groups["other"] = set(n) - groups["fixed"] - {"helicopter"}
    results = {
        name: counts([r for r, k in zip(rows, labels, strict=True) if k in names]) for name, names in groups.items()
    }
    metrics = dict(
        schema="dopgeo.datasec/1",
        source="10.5281/zenodo.23097290",
        total=len(rows),
        seal=seal,
        duplicates=len(rows) - len({r["wave"] for r in rows}),
        min_curve=MIN_CURVE,
        min_classifier=0.5,
        results=results,
    )
    publish(out / "metrics.json", metrics)
    for name, table in results.items():
        print("STEP DataSEC", name, table, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fetch", "prepare", "predict", "grade"])
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--model", type=Path)
    a = p.parse_args()
    if a.action == "fetch":
        a.folder.mkdir(exist_ok=True, parents=True)
        download(
            a.folder,
            FILE,
            workers=a.workers,
            base="https://zenodo.org/records/23097290/files/",
            digests={FILE: MD5},
            label="DataSEC",
        )
    elif a.action == "prepare":
        prepare(a.folder / FILE, a.out)
    elif a.action == "predict":
        if not a.model:
            p.error("需要固定的 --model")
        predict(a.out, a.model, a.workers)
    else:
        grade(a.folder / FILE, a.out)
