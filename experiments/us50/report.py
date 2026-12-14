"""Build a shareable study after grading. No calls to retrieve() or rank_day()."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from dopgeo.joint import Settings
from dopgeo.reporting.evidence import evidence_row, spectrum_evidence, trace_evidence
from dopgeo.reporting.study import SCHEMA, write_report
from dopgeo.retrieval.day import Curve
from dopgeo.retrieval.day_rank import STAGES, _track
from dopgeo.retrieval.grid import Grid
from dopgeo.retrieval.search import SearchPlan
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.trace import TraceFrames
from dopgeo.retrieval.tracks import Bank
from dopgeo.spectral import audio_frames
from dopgeo.store import FlightStore


def read(path):
    return json.loads(path.read_bytes())


def verified(root, *, series=False):
    metrics = read(root / "metrics.json")
    seal = root / "sha256.json"
    if hashlib.sha256(seal.read_bytes()).hexdigest() != metrics["seal_sha256"]:
        raise ValueError("判分与冻结清单不匹配")
    for name, digest in read(seal).items():
        if series:
            if not re.fullmatch(r"(date|shift)/[0-9]{2}", name):
                raise ValueError("全日实验编号格式异常")
            name += "/prediction.json"
        elif not re.fullmatch(r"(?:(utc|control)/[0-9]{2}|(full|date)/prediction)\.json", name):
            raise ValueError("预测清单未通过文件名校验")
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"预测摘要不匹配 {name}")
    return metrics


def raw_cases(work, root, mode, metrics, terrain, audit, *, profile):
    inputs = work / ("traces" if profile == "trace" else "input" if profile == "field" else "blinded/utc")
    locations = work / ("broadbanks" if profile == "broad" else "banks")
    transform = "ridge" if profile == "ridge" else "brightness"
    manifest = read(root / "sha256.json")
    queries = read(inputs / "queries.json")
    results = []
    for grade, pair in zip(metrics[mode]["rows"], queries, strict=True):
        n = grade["pair"]
        key = f"{mode}/{n:02}.json"
        if key not in manifest:
            raise ValueError(f"清单未包含评分项 {key}")
        doc = read(root / key)
        if (
            doc["pair"] != n
            or doc["mode"] != mode
            or doc.get("profile", "v1") != ("v1" if profile == "field" else profile)
        ):
            raise ValueError(f"模型、时钟或编号不符 {key}")
        cfg = Settings(**doc["cfg"])
        settings = doc["plan"].copy()
        settings["grid"] = Grid(**settings["grid"])
        plan = SearchPlan(**settings)
        banks, frames = [], []
        for item in pair:
            name = item["name"]
            with np.load(inputs / (name + ".npz")) as blob:
                if profile == "trace":
                    frames.append(TraceFrames.from_samples(blob["t"], blob["f"], cfg, blob["coverage"]))
                else:
                    frames.append(audio_frames(name, blob["x"], int(blob["sr"]), cfg, transform=transform))
            banks.append(Bank.load(locations / mode / (name + ".npz")))
        pred = doc["prediction"]
        charts = spectrum_evidence(pred, banks, frames, terrain, cfg, plan)
        grade = dict(grade, audit=next((a for a in audit if a["mode"] == mode and a["case"] == n), None))
        results.append(evidence_row(n, pred, charts, grade=grade))
    return results, dict(
        plan=asdict(plan),
        cfg=asdict(cfg),
        device=doc["backend"]["device"],
        transform="trace" if profile == "trace" else transform,
        speeds=[0, 300] if profile == "broad" else [20, 180],
        sha256=metrics["seal_sha256"],
    )


def day_case(work, root, metrics, terrain, mode, *, grade=None):
    key = mode if grade is None else f"{mode}/{grade['pair']:02}"
    inputs = work / "blinded/date" if grade is None else work / "dayinputs" / key
    query = read(inputs / "query.json")
    if grade is None:
        grade = metrics[mode]
    elif key not in read(root / "sha256.json"):
        raise ValueError("清单中缺少日期实验")
    doc = read(root / key / "prediction.json")
    pred = doc["prediction"]
    charts = []
    if pred["ranked"]:
        w = pred["ranked"][0]
        t0 = w["epoch"]
        z = float(terrain.elevation(w["lat"], w["lon"])[0] + 2.0)
        store = FlightStore(
            str(work / "days" / (query["day"] + ".parquet")),
            t0 - 100,
            t0 + query["delta_s"] + 300,
            icaos=[ch["track"] for ch in pred["checks"]],
        )
        for i, check in enumerate(pred["checks"]):
            with np.load(inputs / f"trace{i}.npz") as raw:
                ev = Curve.from_trace(raw["t"], raw["f"], i * query["delta_s"])
            (ac,) = np.flatnonzero(store.icao == check["track"])
            tr = _track(store, ac, t0, w["lat"], w["lon"], ev, 0.0, 340.0)
            charts.append(trace_evidence(ev, tr, t0, z, check["hz"], 340.0) if tr else None)
    params = dict(
        delta_s=query["delta_s"],
        c=340.0,
        stages=[asdict(s) for s in STAGES],
        search=grade["funnel"],
        device=doc["backend"]["device"],
        sha256=metrics["seal_sha256"],
    )
    if mode == "full" or key != mode:
        params["stages"][0]["count"] = grade["funnel"]["shortlist"]
    return [evidence_row(grade["pair"], pred, charts, grade=grade)], params


def release(work, root, terrain, *, profile):
    m = verified(root)
    audit = read(work / "audit.json") if profile == "v1" and (work / "audit.json").is_file() else []
    note = (
        f"Pathak v2 · {m['sites']} 个录音点，按时间相邻配对。算法未读取位置或飞机标签。"
        "异址对只统计是否放行，不能计算单个位置误差。"
    )
    for mode in ("utc", "control"):
        print(f"STEP 生成实测频谱 · {profile} · {mode}", flush=True)
        rows, params = raw_cases(work, root, mode, m, terrain, audit, profile=profile)
        kind = "已知 UTC" if mode == "utc" else "错时对照"
        detail = (
            note if mode == "utc" else "录音不变，两段时钟一起平移 1 小时。错误接受用于诊断，不能外推为总体误报率。"
        )
        if profile == "trace":
            detail += " 用已发表的频率标注，检索前已去除原始文件名与绝对时钟。"
        if profile != "v1":
            detail += " 见过首轮答案后的探索复测。"
        yield dict(suite="us50", profile=profile, kind=mode, name=kind, note=detail, params=params, cases=rows)
    if profile == "v1":
        for mode in ("full", "date"):
            rows, params = day_case(work, root, m, terrain, mode)
            yield dict(
                suite="us50",
                profile=mode,
                kind="day",
                name="日期与描线",
                note="只有一组。给定日期、录音间隔与人工描线，联合估计一个起始时间和位置。"
                "与已知时刻的原声实验分开解读。",
                params=params,
                cases=rows,
            )


def calendar(work, terrain):
    root = work / "series"
    m = verified(root, series=True)
    for mode in ("date", "shift"):
        rows = []
        runs = {}
        print(f"STEP 全日证据 · {mode}", flush=True)
        for grade in m[mode]["rows"]:
            cases, params = day_case(work, root, m, terrain, mode, grade=grade)
            runs[grade["pair"]] = params
            rows.extend(cases)
        label = "原日期" if mode == "date" else "错日对照"
        note = (
            "17 组同日实录，输入为 UTC 日期、间隔与人工描线。跨日的三组按事先约定不参与。"
            "联合命中要求两架飞机正确、位置 ≤ 1 km、时间差 ≤ 30 秒。"
        )
        if mode == "date":
            note += " 已注明复用的首轮输入，不能作为全新的独立样本。"
        else:
            note += " 整体改到下一个研究日。通过规则即为误放行。"
        yield dict(
            suite="calendar",
            kind=mode,
            profile="full",
            name=label,
            note=note,
            params=dict(sha256=m["seal_sha256"], runs=runs),
            cases=rows,
        )


def environmental(work, terrain):
    root = work / "predictions"
    m = verified(root)
    if m["input_sha256"] != hashlib.sha256((work / "input/queries.json").read_bytes()).hexdigest():
        raise ValueError("环境录音的输入时间清单已变更")
    for mode in ("utc", "control"):
        rows, params = raw_cases(work, root, mode, m, terrain, [], profile="field")
        yield dict(
            suite="field",
            profile="v1",
            kind=mode,
            name="已知 UTC" if mode == "utc" else "错时对照",
            note="北美日食环境录音，按公开记录组及时间顺序配对。用发布方参考点计分，"
            "有无可闻飞机、航班身份及录音时钟精度未知。不能把缺少支持当作录音造假。",
            params=params,
            cases=rows,
        )


def simulated(root, terrain, suite, profile):
    destination = root if profile == "v1" else root / "explore"
    metrics = read(destination / "metrics.json")
    plan = SearchPlan() if profile == "v1" else SearchPlan.exploratory()
    cfg = Settings(delay_min_s=0, delay_max_s=0, c=340.0, max_range_m=25000.0)
    banks = [Bank.load(root / f"bank{i}.npz") for i in (0, 1)]
    n = metrics["summary"]["n"]
    payloads = [(destination / f"{mode}-{i:02}.json").read_bytes() for mode in ("tone", "background") for i in range(n)]
    digest = hashlib.sha256(b"".join(payloads)).hexdigest()
    if digest != metrics["summary"]["prediction_sha256"]:
        raise ValueError("回放预测摘要不匹配")
    for mode in ("tone", "background"):
        rows = []
        for row in metrics["rows"]:
            i = row["index"]
            with np.load(root / f"case{i:02}.npz") as raw:
                frames = [audio_frames(f"q{j}", x, 8000, cfg) for j, x in enumerate(raw[mode])]
            pred = read(destination / f"{mode}-{i:02}.json")
            charts = spectrum_evidence(pred, banks, frames, terrain, cfg, plan)
            grade = dict(row, same_site=True) if mode == "tone" else None
            rows.append(evidence_row(i + 1, pred, charts, grade=grade))
        params = dict(cfg=asdict(cfg), plan=asdict(plan), sha256=digest)
        name = "跨区回放" if mode == "tone" else "纯背景"
        yield dict(
            suite=suite,
            profile=profile,
            kind=mode,
            name=name,
            note="真实航迹上正向合成的录音。生成机制更接近位置模型，不能替代实录。纯背景只测错误放行。",
            params=params,
            cases=rows,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--explore", action="store_true")
    p.add_argument("--playback", action="store_true")
    p.add_argument("--ablations", action="store_true")
    p.add_argument("--series", action="store_true")
    p.add_argument("--field", type=Path, help="已评分的日食录音工作目录")
    p.add_argument("--compact", action="store_true", help="只写独立 HTML 与表格")
    a = p.parse_args()
    terrain = Terrain(str(a.work / "terrain"), 10)
    groups = list(release(a.work, a.work / "frozen", terrain, profile="v1"))
    if a.ablations:
        for name, where in (
            ("dense", "ablate/dense"),
            ("motion", "ablate/motion"),
            ("harmonic", "ablate/harmonic"),
            ("ridge", "retest/ridge"),
            ("broad", "retest/broad"),
            ("trace", "assisted"),
        ):
            groups.extend(release(a.work, a.work / where, terrain, profile=name))
    if a.series:
        groups.extend(calendar(a.work, terrain))
    if a.field:
        groups.extend(environmental(a.field, terrain))
    if a.explore:
        groups.extend(release(a.work, a.work / "explore", terrain, profile="explore"))
    if a.playback:
        for suite in ("transfer", "hold"):
            for profile in ("v1", "explore"):
                groups.extend(simulated(a.work / suite, terrain, suite, profile))
    sources = [
        "Pathak v2 (10.5281/zenodo.24075029) · CC BY 4.0",
        "ADSB.lol · ODbL 1.0",
        "AWS Terrain Tiles · Mapzen / Tilezen",
    ]
    if a.field:
        sources.append(
            "Eclipse Soundscapes · ARISA Lab, Henry Winter, MaryKay Severino, Volunteer Scientists · "
            "CC BY 4.0 · 已取片并重采样 · 目录由 AircraftWitness 提供"
        )
    study = dict(schema=SCHEMA, groups=groups, sources=sources, initial_pair=12)
    path = write_report(a.out, study, include_json=not a.compact)
    print(f"STEP 研究报告 {path} · {path.stat().st_size:,} 字节", flush=True)


if __name__ == "__main__":
    main()
