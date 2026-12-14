"""End-to-end recording workflow on 40 real phone WAVs and paired simulated AAC containers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from dopgeo.analyze import analyze
from dopgeo.geo import haversine_m
from experiments.us50.cache import date, shift_for
from experiments.us50.predict import freeze
from experiments.us50.prepare import KEY_MD5, check, epoch

FORMATS = ("wav", "aac")
MODES = ("utc", "control")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(out, recover_short=False):
    seals = {}
    for kind in FORMATS:
        for mode in MODES:
            for i in range(10):
                folder = out / kind / mode / f"{i + 1:02}"
                report = read(folder / "analysis.json")
                if report.get("recover_short", False) is not recover_short:
                    raise ValueError("新旧选段结果不能混用")
                if len(report["files"]) != 4 or any(r["video"] != (kind == "aac") for r in report["files"]):
                    raise ValueError("媒体读取不一致")
                private = folder / "private-ranking.json"
                if (report["search"] is not None) != private.is_file():
                    raise ValueError("私有结果丢失")
                for target in (private, folder / "analysis.json", folder / "index.html"):
                    if target.exists():
                        seals[str(target.relative_to(out))] = digest(target)
    return seals


def encode(src, tmp):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(src),
            "-f",
            "lavfi",
            "-i",
            "color=black:s=160x90:r=2",
            "-map",
            "1:v:0",
            "-map",
            "0:a:0",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-b:a",
            "24k",
            "-shortest",
            "-y",
            str(tmp),
        ],
        check=True,
    )
    return tmp


def predict(root, out, *, recover_short=False, part=0, parts=1):
    if not 0 <= part < parts <= 10:
        raise ValueError("请用 0 起始分片编号，分片总数须在 1 和 10 之间")
    queries = read(root / "blinded/utc/queries.json")
    raw = sorted(root.glob("work/raw_flight_data/*/*/*.wav"), key=epoch)
    if len(raw) != 40 or [epoch(p) for p in raw] != [q["epoch"] for pair in queries for q in pair]:
        raise ValueError("非预期的原始文件或时钟")
    for j in range(0, len(raw), 4):
        if (j // 4) % parts != part:
            continue
        group = raw[j : j + 4]
        offset = shift_for([dict(epoch=epoch(p)) for p in group])
        if offset is None:
            raise ValueError("没有统一的共同错时")
        with TemporaryDirectory() as td:
            for kind in FORMATS:
                paths = group if kind == "wav" else [encode(p, Path(td) / f"{k}.mp4") for k, p in enumerate(group)]
                for mode in MODES:
                    dest = out / kind / mode / f"{j // 4 + 1:02}"
                    if (dest / "analysis.json").exists():
                        continue
                    times = [
                        datetime.fromtimestamp(
                            epoch(p) + (offset if mode == "control" else 0), timezone.utc
                        ).isoformat()
                        for p in group
                    ]
                    report = analyze(
                        paths,
                        dest,
                        starts=times,
                        archive=root / "days",
                        terrain=root / "terrain",
                        backend="gpu",
                        save_private=True,
                        recover_short=recover_short,
                    )
                    print(
                        f"STEP 直接导入 · {kind} · {mode} · 第 {j // 4 + 1}/10 组 · 自动选中 {report['selected']} 段",
                        flush=True,
                    )
    if parts == 1:
        freeze(out / "sha256.json", manifest(out, recover_short))


def verify_parent(metrics, baseline):
    """Check that only groups with additional passages can have changed predictions."""
    if set(metrics["results"]) != set(baseline["results"]) or baseline.get("recover_short", False):
        raise ValueError("参照结果不匹配")
    for name, result in metrics["results"].items():
        old = baseline["results"][name]["rows"]
        for previous, row in zip(old, result["rows"], strict=True):
            if any(previous[k] != row[k] for k in ("group", "same_site")) or row["selected"] < previous["selected"]:
                raise ValueError("选段数量下降或对照组不一致")
            if row["selected"] == previous["selected"]:
                for k, v in previous.items():
                    if k == "error_m" and v is not None and row[k] is not None and abs(v - row[k]) < 0.01:
                        continue
                    if row[k] != v:
                        raise ValueError(f"{name} 第 {row['group']} 组未补入片段却改变了 {k}")


def reference(root):
    check(root / "key.csv", KEY_MD5)
    names = [k for pair in read(root / "blinded/key/mapping.json")["pairs"] for k in pair]
    q = [e for pair in read(root / "blinded/utc/queries.json") for e in pair]
    with (root / "key.csv").open() as f:
        truth = {row["case"]: (float(row["observer_lat"]), float(row["observer_lon"])) for row in csv.DictReader(f)}
    lookup = {}
    for day in {date(e["epoch"]) for e in q}:
        table = pd.read_parquet(root / "days" / f"{day}_aircraft.parquet", columns=["icao", "reg"])
        lookup[day] = dict(zip(table.icao, table.reg, strict=True))
    return names, q, truth, lookup


def evaluate_group(folder, i, key):
    names, q, truth, lookup = key
    report = read(folder / "analysis.json")
    picked = [4 * i + w["file"] - 1 for w in report["passages"] if w["selected"]]
    sites = {truth[k] for k in names[4 * i : 4 * i + 4]}
    same = len(sites) == 1
    if len(set(picked)) != len(picked) or len(picked) != report["selected"]:
        raise ValueError("原声文件的段数与选择结果不一致")
    accepted = False
    error = None
    matched = 0
    if report["search"]:
        p = read(folder / "private-ranking.json")
        accepted = p["status"] == "candidate"
        if p["ranked"] and same:
            top = p["ranked"][0]
            error = float(haversine_m(*next(iter(sites)), top["lat"], top["lon"]))
        if p["checks"]:
            matched = sum(
                lookup[date(q[k]["epoch"])].get(s["track"]) == names[k].split("_")[0]
                for k, s in zip(picked, p["checks"], strict=True)
            )
    return dict(
        group=i + 1,
        same_site=same,
        selected=len(picked),
        searched=bool(report["search"]),
        accepted=accepted,
        public_candidate=report["candidate"] is not None,
        reasons=report["reasons"],
        error_m=error,
        matched=matched,
    )


def summarize(rows, mode):
    hits = [r for r in rows if r["error_m"] is not None and r["error_m"] <= 1000]
    summary = dict(
        planned=len(rows),
        same=sum(r["same_site"] for r in rows),
        selected=sum(r["selected"] for r in rows),
        searched=sum(r["searched"] for r in rows),
        within_1km=len(hits),
        within_250m=sum(r["error_m"] <= 250 for r in hits),
        joint=sum(r["matched"] == r["selected"] for r in hits),
        accepted=sum(r["accepted"] for r in rows),
        public_candidate=sum(r["public_candidate"] for r in rows),
        wrong_pass=sum(
            r["accepted"] and (mode == "control" or r not in hits or r["matched"] != r["selected"]) for r in rows
        ),
    )
    return summary


def grade(root, out, *, recover_short=False):
    if read(out / "sha256.json") != manifest(out, recover_short):
        raise ValueError("结果已变更")
    key = reference(root)
    metrics = dict(
        dataset="10.5281/zenodo.24075029",
        original_wav=True,
        synthetic_video=True,
        groups=10,
        seal_sha256=digest(out / "sha256.json"),
        results={},
    )
    for kind in FORMATS:
        for mode in MODES:
            rows = []
            for i in range(10):
                folder = out / kind / mode / f"{i + 1:02}"
                rows.append(evaluate_group(folder, i, key))
            summary = summarize(rows, mode)
            metrics["results"][kind + "_" + mode] = dict(rows=rows, summary=summary)
            print("STEP 文件回归", kind, mode, summary, flush=True)
    if recover_short:
        path = Path(__file__).resolve().parents[2] / "results/media/metrics.json"
        verify_parent(metrics, read(path))
        metrics.update(recover_short=True, parent=digest(path))
    freeze(out / "metrics.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "seal", "grade"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--recover-short", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    a = parser.parse_args()
    if a.action == "predict":
        predict(a.root, a.out, recover_short=a.recover_short, part=a.part, parts=a.parts)
    elif a.action == "seal":
        freeze(a.out / "sha256.json", manifest(a.out, a.recover_short))
    else:
        grade(a.root, a.out, recover_short=a.recover_short)
