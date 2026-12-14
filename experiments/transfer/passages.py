"""检查真实导入程序会选中哪些片段。控制条件、评测分母见 PASSAGES.md。"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from dopgeo.analyze import MIN_CURVE, Window, screen_file, select
from dopgeo.joint import Settings
from dopgeo.media import decode
from dopgeo.screening import SR, Detector
from experiments.transfer.aero_fetch import md5
from experiments.transfer.esc50 import MODEL, digest, publish
from experiments.transfer.screen import check_files

CFG = Settings(delay_max_s=0, c=340.0, max_range_m=25000.0)
COUNTS = {"phone": 40, "clips": 416, "stream": 6}
PHONE_MD5 = "3f41bfd6ebaaddb86bdc50ae306c4093"


def load(path):
    return json.loads(path.read_bytes())


def inventory(root, name):
    """只在分组阶段接触发布者标签。压缩包成员必须唯一，不按源文件名写盘。"""
    if name == "phone":
        source = root / "raw_flight_data.zip"
        if md5(source) != PHONE_MD5:
            raise ValueError("手机录音版本不符")
        with ZipFile(source) as z:
            pairs = [(p, "phone") for p in z.namelist() if p.startswith("raw_flight_data/") and p.endswith(".wav")]
    elif name == "clips":
        check_files(root, ("sample_meta.csv", "audio.zip"))
        source = root / "audio.zip"
        with source.with_name("sample_meta.csv").open(encoding="utf-8-sig") as f:
            test = [r for r in csv.DictReader(f) if r["train-test"] == "test"]
        with ZipFile(source) as z:
            members = [k for k in z.namelist() if k.lower().endswith(".wav")]
            files = {Path(k).name: k for k in members}
            if len(files) != len(members):
                raise ValueError("压缩包内重名文件")
            pairs = [(files[r["filename"]], r["engtype"] if r["class"] == "1" else "negative") for r in test]
    else:
        check_files(root, ("environment_class_mappings.csv", "env_audio.zip"))
        source = root / "env_audio.zip"
        pairs = [(f"env_audio/{i + 1}_AUDIO.wav", str(i)) for i in range(6)]
    if len(pairs) != COUNTS[name] or len(set(p for p, _ in pairs)) != len(pairs):
        raise ValueError("目录数量或唯一性错误")
    random.Random(8371595).shuffle(pairs)
    return source, pairs


def prepare(root, out, name):
    source, pairs = inventory(root, name)
    folder = out / "blind"
    folder.mkdir(exist_ok=True, parents=True)
    answers = {}
    with ZipFile(source) as z:
        for i, (key, label) in enumerate(pairs):
            file = folder / f"{i:04}.wav"
            with z.open(key) as raw, file.with_suffix(".partial").open("wb") as stream:
                shutil.copyfileobj(raw, stream, 1 << 20)
            file.with_suffix(".partial").replace(file)
            answers[file.name] = label
    publish(out / "groups.json", answers)
    print("STEP 已核对并匿名化", name, len(answers), flush=True)


class Capture:
    """只记录生产筛查器已计算的五秒分数，不改变选择、次序和窗口。"""

    def __init__(self, model):
        self.model = model
        self.values = []

    def score(self, vector):
        value = float(self.model.score(vector))
        self.values.append(value)
        return value

    def consume(self):
        values, self.values = self.values, []
        return values


def describe(window, scores, *, first=0):
    return dict(
        first=first + window.start,
        stop=first + window.stop,
        quality=window.info["quality"],
        rank=window.info["tracks"][0]["quality"],
        scores=scores,
        selected=False,
    )


def scan(rec, clf, *, multiple, recover_short=False):
    monitor = Capture(clf)
    rows = []
    windows = []
    for w in screen_file(rec, CFG, multiple=multiple, detector=monitor, recover_short=recover_short):
        windows.append(w)
        rows.append(describe(w, monitor.consume()))
    for w in select(windows, 4):
        rows[windows.index(w)]["selected"] = True
    return rows


def views(rec, clf, cache, slices, *, recover_short=False):
    # 窗口使用相同解码结果。首尾重新按新时长划分，不能复用原拟合。
    file = cache / "variant.pcm"
    rows = []
    for start, stop, reverse in slices:
        samples = rec.read(start, stop)
        if reverse:
            samples = samples[::-1]
        samples.tofile(file)
        segment = replace(rec, pcm=file, samples=len(samples))
        (w,) = scan(segment, clf, multiple=True, recover_short=recover_short)
        rows.append(dict(w, first=start, stop=stop))
    return rows


def inspect(job):
    file, number, name, detector, recover_short = job
    with TemporaryDirectory() as temp:
        cache = Path(temp)
        rec = decode(file, cache, number)
        n = rec.samples
        series = {}
        if name == "stream":
            if n != 3600 * SR:
                raise ValueError(f"整小时长度不符，采样点数 {n}")
            series["90"] = scan(rec, detector, multiple=False, recover_short=recover_short)
            size = 30 * SR
            series["30"] = views(rec, detector, cache, [(i, i + size, False) for i in range(0, n, size)])
            # 30 秒的单窗调用不能取代整小时的间隔约束，在同一录音时轴上重排。
            windows = []
            for r in series["30"]:
                rank = r["rank"]
                block = rec.read(r["first"], r["stop"])
                w = Window(
                    rec,
                    r["first"],
                    r["stop"],
                    dict(quality=r["quality"], tracks=[dict(quality=rank)]),
                    digest(block.tobytes()),
                )
                windows.append(w)
            picks = {w.start for w in select(windows, 4)}
            for r in series["30"]:
                r["selected"] = r["first"] in picks
        elif name == "phone":
            series["full"] = scan(rec, detector, multiple=True, recover_short=recover_short)
        else:
            if n not in (10 * SR, 60 * SR):
                raise ValueError(f"测试文件长度不符，采样点数 {n}")
            for seconds in (10, 30, 60):
                if n >= seconds * SR:
                    start = (n - seconds * SR) // 2
                    series[str(seconds)] = (
                        scan(rec, detector, multiple=True, recover_short=recover_short)
                        if seconds * SR == n
                        else views(rec, detector, cache, [(start, start + seconds * SR, False)])
                    )
            if n == 60 * SR:
                series["reverse"] = views(rec, detector, cache, [(0, n, True)], recover_short=recover_short)
        if any(len(rows) != (3600 // int(tag) if name == "stream" else 1) for tag, rows in series.items()):
            raise ValueError("候选时段数量异常")
        return file.name, dict(wave=digest(file.read_bytes()), series=series)


def predict(folder, out, name, model, workers, recover_short=False):
    if digest(model.read_bytes()) != MODEL or MIN_CURVE != 2:
        raise ValueError("需使用已登记的五秒与曲线门槛")
    files = sorted(folder.glob("*.wav"))
    if len(files) != COUNTS[name] or [p.name for p in files] != [f"{i:04}.wav" for i in range(len(files))]:
        raise ValueError("匿名录音缺失")
    clf = Detector.load(model)
    rows = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(f, i + 1, name, clf, recover_short) for i, f in enumerate(files)]
        for k, r in pool.map(inspect, jobs):
            rows[k] = r
            if len(rows) % 20 == 0 or len(rows) == len(files) or name == "stream":
                print("STEP 自动选段", name, f"{len(rows)}/{len(files)}", flush=True)
    sha = publish(out / "predictions.json", rows)
    meta = dict(predictions=sha, detector=MODEL, group=name)
    if recover_short:
        meta["recover_short"] = True
    publish(out / "seal.json", meta)
    print("STEP 选段预测已封存", name, sha, flush=True)


def consecutive(mask):
    return any(a and b for a, b in zip(mask, mask[1:], strict=False))


def reference(labels):
    """不把过渡窗和孤立的单个五秒目标列为背景。"""
    if not labels or any(v not in ("1", "0", "ignore") for v in labels):
        raise ValueError("未知或空白的时间标记")
    if consecutive([x == "1" for x in labels]):
        return "positive"
    return "negative" if all(x == "0" for x in labels) else "unclear"


def scores(rows, *, short=False):
    curve = selected = paired = both = 0
    for r in rows:
        v = r["scores"]
        if not np.isfinite(r["quality"]) or r["quality"] < 0 or not all(0 <= s <= 1 for s in v):
            raise ValueError("选段值或分类值不符")
        found = r["quality"] >= MIN_CURVE
        if r["selected"] and not found:
            raise ValueError("弱于原门槛的窗口被推荐")
        curve += int(found)
        selected += int(r["selected"])
        if not short:
            if len(v) < 2:
                raise ValueError("训练部分少于两块")
            adjacent = consecutive([s >= 0.5 for s in v])
            paired += int(adjacent)
            both += int(found and adjacent)
    result = dict(n=len(rows), curve=curve, selected=selected)
    if not short:
        result.update(adjacent=paired, both=both)
    return result


def stream_report(raw, groups, clock, seconds):
    per_hour = []
    classes = {key: [] for key in ("positive", "negative", "unclear")}
    any_label = []
    for name, item in raw.items():
        labels = clock[groups[name]]
        rows = item["series"][str(seconds)]
        if len(rows) != 3600 // seconds or len(labels) != 720:
            raise ValueError("分段数量与标签不符")
        picks = []
        for j, r in enumerate(rows):
            if (r["first"], r["stop"]) != (j * seconds * SR, (j + 1) * seconds * SR):
                raise ValueError("选段时间轴错位")
            sub = labels[j * seconds // 5 : (j + 1) * seconds // 5]
            tag = reference(sub)
            classes[tag].append(r)
            if "1" in sub:
                any_label.append(r)
            if r["selected"]:
                picks.append((tag, r["first"]))
        if len(picks) > 4 or any(b[1] - a[1] < 90 * SR for a, b in zip(picks, picks[1:], strict=False)):
            raise ValueError("推荐时段过多或间隔过短")
        counts = {tag: sum(p[0] == tag for p in picks) for tag in classes}
        per_hour.append(dict(number=int(groups[name]) + 1, recommended=len(picks), **counts))
    return dict(
        seconds=seconds,
        hours=sorted(per_hour, key=lambda d: d["number"]),
        recommended=sum(r["recommended"] for r in per_hour),
        two_or_more=sum(r["positive"] >= 2 for r in per_hour),
        one_or_more_blocks=scores(any_label),
        **{k: scores(rows) for k, rows in classes.items()},
    )


def verify_pair(old, new):
    """短窗补查不得替换已推荐的有效长窗，也不能修改测量用的原信号。"""
    if old.keys() != new.keys():
        raise ValueError("补查时遗漏文件")
    for file, row in old.items():
        updated = new[file]
        if row["wave"] != updated["wave"] or row["series"].keys() != updated["series"].keys():
            raise ValueError("补查时改变了输入")
        for tag, block in row["series"].items():
            for a, b in zip(block, updated["series"][tag], strict=True):
                if any(a[k] != b[k] for k in ("first", "stop", "scores")) or (a["selected"] and not b["selected"]):
                    raise ValueError("补查时改变了原来的候选或五秒判断")
                if (a["quality"] >= MIN_CURVE or a["stop"] - a["first"] < 40 * SR) and a != b:
                    raise ValueError("补查时改变了独立短片或强候选")
                if a != b and not a["quality"] < MIN_CURVE <= b["quality"]:
                    raise ValueError("补查应只增加通过门槛的片段")


def grade(root, out, name, baseline=None):
    seal = load(out / "seal.json")
    path = out / "predictions.json"
    expected = dict(predictions=digest(path.read_bytes()), detector=MODEL, group=name)
    if baseline is not None:
        expected["recover_short"] = True
    if seal != expected:
        raise ValueError("预测封存已改变")
    data = load(path)
    if baseline is not None:
        ref = baseline / "predictions.json"
        parent = load(baseline / "metrics.json")["seal"]
        if parent != dict(predictions=digest(ref.read_bytes()), detector=MODEL, group=name):
            raise ValueError("补查试验使用了不匹配的基线")
        verify_pair(load(ref), data)
    groups = load(out / "groups.json")
    source, pairs = inventory(root, name)
    if set(groups) != set(data) or [groups[f"{i:04}.wav"] for i in range(len(pairs))] != [v for _, v in pairs]:
        raise ValueError("匿名编号或分组与原始清单不符")
    with ZipFile(source) as z:
        if not all(digest(z.read(src)) == data[f"{i:04}.wav"]["wave"] for i, (src, _) in enumerate(pairs)):
            raise ValueError("匿名录音与原始文件不符")
    if name == "stream":
        with (root / "environment_class_mappings.csv").open(encoding="utf-8-sig") as f:
            table = list(csv.DictReader(f))
        clock = {str(i): [r[str(i)] for r in table] for i in range(6)}
        results = {str(n): stream_report(data, groups, clock, n) for n in (90, 30)}
    elif name == "phone":
        results = scores([v["series"]["full"][0] for v in data.values()])
        if baseline is None and results["curve"] != 29:
            raise ValueError("没有重现原手机导入中选出的 29 段")
    else:
        counts = {"Piston": 8, "Turboprop": 18, "Turbofan": 73, "negative": 317}
        if {k: list(groups.values()).count(k) for k in counts} != counts:
            raise ValueError("机型与测试集不符")
        results = {}
        for label in ("positive", *counts):
            subset = [
                v["series"]
                for k, v in data.items()
                if groups[k] == label or (label == "positive" and groups[k] != "negative")
            ]
            trials = ("10",) if label == "negative" else ("10", "30", "60", "reverse")
            results[label] = {k: scores([r[k][0] for r in subset], short=k == "10") for k in trials}
            if label != "negative":
                pairs = [(r["60"][0]["quality"] >= MIN_CURVE, r["reverse"][0]["quality"] >= MIN_CURVE) for r in subset]
                results[label]["directions"] = dict(
                    forward_only=sum(a and not b for a, b in pairs),
                    reverse_only=sum(b and not a for a, b in pairs),
                    both=sum(a and b for a, b in pairs),
                    neither=sum(not a and not b for a, b in pairs),
                )
    report = dict(
        schema="dopgeo.passage-selection/1",
        source="10.5281/zenodo." + ("24075029" if name == "phone" else "8371595"),
        input_count=COUNTS[name],
        minimum_curve=MIN_CURVE,
        minimum_classifier=0.5,
        seal=seal,
        results=results,
    )
    if baseline is not None:
        report["parent"] = parent["predictions"]
    publish(out / "metrics.json", report)
    print("STEP 选段复核完成", name, flush=True)
    for key, v in results.items():
        print(key, {k: item for k, item in v.items() if k != "hours"} if isinstance(v, dict) else v, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "predict", "grade"])
    p.add_argument("name", choices=list(COUNTS))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--recover-short", action="store_true", help="预测时另查内部 30 秒")
    p.add_argument("--baseline", type=Path, help="补查判分时必须提供原始预测目录")
    a = p.parse_args()
    if a.baseline is not None and a.action != "grade" or a.recover_short and a.action != "predict":
        p.error("补查与判分参数不适用于该阶段")
    if a.action == "predict":
        if a.model is None or a.source or not 1 <= a.workers <= 32:
            p.error("预测只读取匿名目录和原筛选器，需提供 --model 及有效并发数")
        predict(a.out / "blind", a.out, a.name, a.model, a.workers, a.recover_short)
    elif a.source is None:
        p.error("准备或复核需要 --source")
    elif a.action == "prepare":
        prepare(a.source, a.out, a.name)
    else:
        grade(a.source, a.out, a.name, a.baseline)
