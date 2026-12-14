"""四段压缩实录的共同时钟检索。两种模式均只交给分析器播放时刻。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from dopgeo.analyze import analyze
from dopgeo.retrieval.clock import ClockPlan
from experiments.us50.cache import shift_for
from experiments.us50.ingest import digest, encode, epoch, read
from experiments.us50.predict import freeze

MODES = ("utc", "control")
LIVE = ClockPlan(0, 60)


def bind(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError("封存设置变化")
        return digest(path)
    return freeze(path, data)


def prepare(root, out):
    raw = sorted(root.glob("work/raw_flight_data/*/*/*.wav"), key=epoch)
    if len(raw) != 40 or [epoch(p) for p in raw] != [
        q["epoch"] for pair in read(root / "blinded/utc/queries.json") for q in pair
    ]:
        raise ValueError("原始手机录音清单不匹配")
    target = out / "input"
    target.mkdir(exist_ok=True, parents=True)

    def convert(job):
        i, path = job
        f = target / f"clip-{i:02}.mp4"
        if not f.is_file():
            encode(path, f.with_suffix(".partial.mp4")).replace(f)
        return dict(file=f.name, sha256=digest(f))

    with ThreadPoolExecutor(max_workers=5) as pool:
        files = list(pool.map(convert, enumerate(raw)))
    tasks = []
    injected = []
    for i in range(10):
        lag = (7, 16, 29, 37)[i % 4]
        times = [epoch(f) for f in raw[4 * i : 4 * i + 4]]
        shift = shift_for([dict(epoch=t) for t in times])
        if shift is None:
            raise ValueError("无统一错时对照")
        injected.append(lag)
        tasks.append(
            {
                k: [
                    dict(
                        entry,
                        start=datetime.fromtimestamp(
                            t + lag + (shift if k == "control" else 0), timezone.utc
                        ).isoformat(),
                    )
                    for entry, t in zip(files[4 * i : 4 * i + 4], times, strict=True)
                ]
                for k in MODES
            }
        )
    bind(out / "delays.json", injected)
    print("STEP 已生成匿名压缩录音", bind(target / "tasks.json", tasks), flush=True)


def predict(folder, days, terrain, dest, part, parts):
    if not 0 <= part < parts <= 10:
        raise ValueError("分片设置错误")
    tasks = read(folder / "tasks.json")
    for j, block in enumerate(tasks):
        if j % parts != part:
            continue
        for mode in MODES:
            work = dest / mode / f"{j + 1:02}"
            if (work / "complete.json").exists():
                continue
            files = [folder / q["file"] for q in block[mode]]
            if any(digest(f) != entry["sha256"] for f, entry in zip(files, block[mode], strict=True)):
                raise ValueError("输入发生了变化")

            def update(msg, j=j, mode=mode):
                if "偏移" in msg:
                    print(f"STEP 模拟直播 · 第 {j + 1}/10 组 · {mode} · {msg}", flush=True)

            report = analyze(
                files,
                work,
                starts=[q["start"] for q in block[mode]],
                clock=LIVE,
                archive=days,
                terrain=terrain,
                backend="gpu",
                recover_short=True,
                save_private=True,
                progress=update,
            )
            if report["missing_dates"]:
                raise ValueError("共享延迟试验缺少日期索引")
            freeze(work / "complete.json", fingerprint(work, block[mode]))
            print(f"STEP 时钟复核 · {len(list(dest.glob('*/*/complete.json')))}/20 个试验完成", flush=True)


def fingerprint(work, items):
    report = read(work / "analysis.json")
    paths = [work / "analysis.json", work / "index.html"]
    if report["search"]:
        paths.append(work / "private-ranking.json")
    return dict(inputs=items, files={p.name: digest(p) for p in paths})


def manifest(folder, dest):
    tasks = read(folder / "tasks.json")
    if len(tasks) != 10:
        raise ValueError("需要全部十组")
    checks = {}
    for j, block in enumerate(tasks):
        for mode in MODES:
            work = dest / mode / f"{j + 1:02}"
            target = work / "complete.json"
            if read(target) != fingerprint(work, block[mode]):
                raise ValueError("试验文件发生变化")
            checks[f"{mode}/{j + 1:02}"] = digest(target)
    return dict(tasks=digest(folder / "tasks.json"), predictions=checks)


def score_clock(rows, mode):
    from experiments.us50.ingest import summarize

    totals = summarize(rows, mode)
    for field, label in (("ranked_error_s", "ranked"), ("clock_error_s", "released")):

        def near(r, field=field):
            return r[field] is not None and abs(r[field]) <= 2

        joint = [
            r
            for r in rows
            if r["error_m"] is not None and r["error_m"] <= 1000 and r["matched"] == r["selected"] and near(r)
        ]
        totals[label + "_lag"] = sum(r["same_site"] and near(r) for r in rows)
        totals[label + "_joint"] = len(joint)
        if label == "released":
            totals["wrong_with_clock"] = sum(r["accepted"] and (mode == "control" or r not in joint) for r in rows)
    return totals


def grade(root, out, baseline):
    from experiments.us50.ingest import evaluate_group, reference
    from experiments.us50.ingest import manifest as original_manifest

    seal = out / "sha256.json"
    if read(seal) != manifest(out / "input", out / "pred") or read(baseline / "sha256.json") != original_manifest(
        baseline, True
    ):
        raise ValueError("对应版本的报告没有封存")
    base = read(baseline / "metrics.json")
    if not base["recover_short"] or base["seal_sha256"] != digest(baseline / "sha256.json"):
        raise ValueError("基准结果并非相同的补查版本")
    key = reference(root)
    expected = read(out / "delays.json")
    if expected != [(7, 16, 29, 37)[i % 4] for i in range(10)]:
        raise ValueError("延迟条件发生变化")
    tasks = read(out / "input/tasks.json")
    result = dict(
        dataset=base["dataset"],
        parent=digest(baseline / "metrics.json"),
        synthetic_video=True,
        simulated_delay=True,
        seal_sha256=digest(seal),
        results={},
    )
    for mode in MODES:
        rows = []
        for i, lag in enumerate(expected):
            folder = out / "pred" / mode / f"{i + 1:02}"
            old = baseline / "aac" / mode / f"{i + 1:02}"
            report = read(folder / "analysis.json")
            previous = read(old / "analysis.json")
            if report["windows"] != previous["windows"] or report["passages"] != previous["passages"]:
                raise ValueError("模拟延迟改变了入选片段")
            start = key[1][4 * i : 4 * i + 4]
            shift = shift_for(start) if mode == "control" else 0
            for t, entry in zip(start, tasks[i][mode], strict=True):
                if abs(datetime.fromisoformat(entry["start"]).timestamp() - t["epoch"] - lag - shift) > 1e-5:
                    raise ValueError("提供的播放时刻不匹配")
            if evaluate_group(old, i, key) != base["results"]["aac_" + mode]["rows"][i]:
                raise ValueError("未重现已知时钟的同组判分")
            data = evaluate_group(folder, i, key)
            details = read(folder / "private-ranking.json") if data["searched"] else {}

            def error(k, details=details, lag=lag):
                return None if details.get(k) is None else details[k] - lag

            data.update(
                injected_s=lag,
                ranked_error_s=error("ranked_lag_s"),
                clock_error_s=error("lag_s"),
                trials=len(details.get("clock_trials", [])),
            )
            rows.append(data)
        totals = score_clock(rows, mode)
        result["results"][mode] = dict(summary=totals, rows=rows)
        print("STEP 模拟直播", mode, totals, flush=True)
    bind(out / "metrics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "predict", "seal", "grade"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--baseline", type=Path)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.root, a.out)
    elif a.action == "predict":
        predict(a.out / "input", a.root / "days", a.root / "terrain", a.out / "pred", a.part, a.parts)
    elif a.action == "seal":
        print("STEP 共同延迟结果已封存", bind(a.out / "sha256.json", manifest(a.out / "input", a.out / "pred")))
    else:
        if not a.baseline:
            p.error("需要 --baseline 已知时钟复测目录")
        grade(a.root, a.out, a.baseline)
