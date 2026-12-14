"""One input contract for two independent engines. Local files only, including all terrain and flight data."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

from dopgeo.api import ClockPlan, analyze
from experiments.paired.provenance import core_digest
from experiments.regional.common import save_once, sha256
from experiments.us50.cache import date

REFERENCE = "c271b82c683ee1c86f7198a3c27ebafdad93a90a"
CONFIG = Path(__file__).with_name("still.toml")
CLOCK = ClockPlan(-2, 2, step=1, fine=0.5)
MODES = ("utc", "control")
SETS = ("single", "phone", "field")
ENGINES = ("dopplerprint", "dopgeo", "carrier-path")


def read(path):
    return json.loads(path.read_bytes())


def controls(epoch, duration):
    # Keep negative controls on the same day, including the external program's 900 s archive guard if possible.
    for offset in (3600, -3600):
        if date(epoch + offset - 902) == date(epoch + offset + duration + 902) == date(epoch):
            return offset
    raise ValueError("当天无法构造完整的错时对照")


def inputs(folder, dataset):
    if dataset not in SETS:
        raise ValueError("未知题库")
    rows = read(folder / "input.json")
    keys = {"file", "wave", "epoch"}
    if dataset == "single":
        keys |= {"center", "terrain"}
    if not rows or len({x["wave"] for x in rows}) != len(rows):
        raise ValueError("音频缺失或重复")
    if dataset != "field" and len(rows) != {"phone": 10, "single": 40}[dataset]:
        raise ValueError("样本数量改变")
    for i, row in enumerate(rows):
        if set(row) != keys or row["file"] != f"audio_{i:02}.wav" or not math.isfinite(row["epoch"]):
            raise ValueError("任务格式有误或包含额外提示")
        path = folder / row["file"]
        if sha256(path) != row["wave"]:
            raise ValueError("音频发生变化")
        if dataset == "single":
            if [sha256(path.with_suffix(s)) for s in (".u16", ".json")] != row["terrain"]:
                raise ValueError("地形文件不一致")
        with wave.open(str(path)) as wav:
            duration = wav.getnframes() / wav.getframerate()
            if duration < 10 or (dataset == "field" and duration != 1200):
                raise ValueError("时长有误")
        yield dict(row, duration=duration, offset=controls(row["epoch"], duration))


def unbox(report, local, epoch):
    status = report["status"]
    if status == "needs_input":
        if local or not (report["message"] or "").startswith("Searched the whole country:"):
            raise RuntimeError("对照工具缺少输入、元数据或索引")
    elif status not in ("found", "inconclusive"):
        raise RuntimeError("未知的对照工具状态")
    prior = report["start"]
    if prior is None or any(
        abs(prior[key] - epoch - diff) > 1e-5 for key, diff in (("nominal", 0), ("lo", -2), ("hi", 2))
    ):
        raise ValueError("两种算法的时间条件不同")
    if local and (
        not math.isclose(report["area"]["radius_km"], 4)
        or not report["terrain"].startswith("DEM ")
        and report["tracks_considered"]
    ):
        raise ValueError("缺少区域提示或共用地形")
    p = report["location"]
    return dict(
        status=status,
        events=report["events_found"],
        used=report["events_used"],
        passed=status == "found",
        point=[p["lat"], p["lon"]] if p else None,
        offset=report["clock"]["offset_from_given_s"] if report["clock"] else None,
        # The pinned engine returns an empty string for an event it cannot associate.
        # It is neither a second aircraft nor evidence that the other event was correct.
        tracks=[v["icao24"] for v in report["aircraft"] if v["icao24"] != ""],
        unexplained=sum(v["icao24"] == "" for v in report["aircraft"]),
        reported=bool(p),
        decoy=bool(report["decoy"]),
        cells=report["cells_scored"],
    )


def external(path, row, epoch, binary, cache, workspace):
    cmd = [
        str(binary),
        "locate",
        str(path),
        "--start",
        str(epoch),
        "--start-tolerance",
        "2s",
        "--json",
        "--offline",
        "--no-weather",
        "--config",
        str(CONFIG),
        "--out",
        str(workspace),
        "--cache",
        str(cache),
    ]
    if "center" in row:
        lat, lon = row["center"]
        cmd += ["--near", f"{lat},{lon},4", "--dem", str(path.with_suffix(".u16"))]
    p = subprocess.run(cmd, capture_output=True, timeout=3600)
    if p.returncode not in (0, 2, 3):
        # Only a redacted error class goes to the shared monitor.
        msg = p.stderr.decode(errors="replace")
        reason = next(
            (k for k in ("CUDA", "cuda", "driver", "NVRTC", "config", "memory", "audio", "Parquet") if k in msg),
            "unclassified",
        )
        raise RuntimeError(f"dopplerprint exit {p.returncode} ({reason})")
    report = json.loads(p.stdout)
    if p.returncode != {"found": 0, "inconclusive": 3, "needs_input": 2}.get(report["status"]):
        raise ValueError("外部进程状态不符")
    return unbox(report, "center" in row, epoch)


def national(path, epoch, archive, terrain, workspace):
    start = datetime.fromtimestamp(epoch, timezone.utc).isoformat()
    report = analyze(
        [path],
        workspace,
        starts=[start],
        archive=archive,
        terrain=terrain,
        backend="gpu",
        clock=CLOCK,
        limit=4,
        save_private=True,
        recover_short=True,
    )
    if report["missing_dates"] or "missing_clock" in report["reasons"]:
        raise ValueError("缺少录音时钟或日索引")
    target = workspace / "private-ranking.json"
    if target.exists() != (report["search"] is not None):
        raise ValueError("缺少检索结果")
    p = read(target) if target.exists() else {}
    first = next(iter(p.get("ranked", [])), None)
    return dict(
        status=p.get("status", "not_searched"),
        events=sum(w["quality"] >= report["minimum_curve"] for w in report["windows"]),
        used=report["selected"],
        passed=p.get("status") == "candidate",
        reported=report["candidate"] is not None,
        point=[first["lat"], first["lon"]] if first else None,
        offset=-p["ranked_lag_s"] if p.get("ranked_lag_s") is not None else None,
        tracks=[r["track"] for r in p.get("checks", [])],
        checks=sum(r["supported"] for r in p.get("checks", [])),
        reasons=p.get("reasons", report["reasons"]),
    )


def one(engine, path, row, epoch, root, archive, workspace):
    if engine == "dopplerprint":
        return external(path, row, epoch, root / "dpv1", root / "dpdata", workspace)
    if "center" in row:
        from experiments.paired.local_rank import run

        return run(path, row["center"], epoch, archive, root / "terrain", "v1" if engine == "dopgeo" else engine)
    if engine != "dopgeo":
        raise ValueError("该对照只允许用于单段")
    return national(path, epoch, archive, root / "terrain", workspace)


def tasks(root, dataset, engine):
    folder = root / "paired" / dataset
    if engine not in ENGINES or (engine == "carrier-path" and dataset != "single"):
        raise ValueError("比较条件无效")
    rows = list(inputs(folder / "blind", dataset))
    version = dict(
        schema="dopgeo.matched/2",
        dataset=dataset,
        engine=engine,
        input=sha256(folder / "blind/input.json"),
        code=sha256(Path(__file__)),
    )
    if engine == "dopplerprint":
        version.update(config=sha256(CONFIG), revision=REFERENCE, binary=sha256(root / "dpv1"))
    else:
        version.update(runtime=core_digest())
        if dataset == "single":
            version.update(adapter=sha256(Path(__file__).with_name("local_rank.py")))
    for idx, row in enumerate(rows):
        for mode in MODES:
            epoch = row["epoch"] + (0 if mode == "utc" else row["offset"])
            path = folder / engine / f"{mode}-{idx:02}.json"
            yield row, dict(version, index=idx, mode=mode), path, epoch


def verify(result):
    p = result["point"]
    if p is not None and (len(p) != 2 or not -90 <= p[0] <= 90 or not -180 <= p[1] <= 180):
        raise ValueError("坐标无效")
    if p is None and (result["passed"] or result["tracks"] or result["reported"]):
        raise ValueError("输出字段冲突")
    if any(not re.fullmatch(r"~?[a-f0-9]{6}", ac) for ac in result["tracks"]):
        raise ValueError("航迹编号格式不符")


def fingerprint(root, dataset, engine):
    seals = {}
    for _, stamp, path, _ in tasks(root, dataset, engine):
        report = read(path)
        if report["signature"] != stamp or not math.isfinite(report["seconds"]) or report["seconds"] <= 0:
            raise ValueError("试验计划或程序版本改变")
        verify(report["result"])
        seals[path.name] = sha256(path)
    return dict(manifest=stamp["input"], files=seals, engine=engine, dataset=dataset)


def predict(root, dataset, engine, part, parts, ready=False):
    folder = root / "paired" / dataset
    archive = root / ("fourE/days" if dataset == "field" else "days")
    work = list(tasks(root, dataset, engine))
    if not 0 <= part < parts <= len(work) or ready and engine != "dopplerprint":
        raise ValueError("分片或就绪条件错误")
    done = 0
    for i, (row, stamp, path, epoch) in enumerate(work):
        if i % parts != part:
            continue
        if path.exists():
            if read(path)["signature"] != stamp:
                raise ValueError("续跑输入有变")
            continue
        if ready:
            days = {date(epoch - 902), date(epoch + row["duration"] + 902)}
            if not all((root / "dpdata/adsb/store" / ("date=" + d) / "manifest.json").exists() for d in days):
                continue
        start = time.perf_counter()
        with tempfile.TemporaryDirectory() as t:
            trial = one(engine, folder / "blind" / row["file"], row, epoch, root, archive, Path(t))
            took = time.perf_counter() - start
        verify(trial)
        save_once(path, dict(signature=stamp, result=trial, seconds=took))
        done += 1
        n = len(list(path.parent.glob("*-??.json")))
        print(f"STEP 同题 · {dataset} · {engine} · {n}/{len(work)} · {took:.2f} s", flush=True)
    print("STEP 本分片新增", done, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["predict", "seal"])
    p.add_argument("root", type=Path)
    p.add_argument("dataset", choices=SETS)
    p.add_argument("engine", choices=ENGINES)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--ready", action="store_true")
    a = p.parse_args()
    if a.action == "predict":
        predict(a.root, a.dataset, a.engine, a.part, a.parts, a.ready)
    else:
        result = fingerprint(a.root, a.dataset, a.engine)
        save_once(a.root / "paired" / a.dataset / a.engine / "seal.json", result)
        print("STEP 同输入对照已封存", a.dataset, a.engine, len(result["files"]), flush=True)
