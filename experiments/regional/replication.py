"""Run the prespecified Vireo device-day replication without access to reference coordinates."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from dopgeo.screening import Detector
from experiments.regional.common import save_once, select, sha256
from experiments.regional.line_selection import one
from experiments.regional.vireo_fetch import fetch
from experiments.regional.vireo_select import CREDIT

PERIODS = {"april": ("Blackwell", 4, 7), "may": ("Whalon", 5, 13), "june": ("Greene", 6, 10)}


def dates(period):
    _, month, start = PERIODS[period]
    return tuple(f"2026{month:02}{d:02}" for d in range(start, start + 6))


def process(item):
    folder, row, detector = item
    desc = one((folder, row))
    x = np.load(folder / "clips" / (str(row["offset"]) + ".npy"), allow_pickle=False)
    _, old = select(x, detector)
    return dict(desc, consecutive=old["consecutive"], peak=old["peak"])


def separated(rows, key, n):
    chosen = []
    for candidate in sorted(rows, key=key):
        if all(abs(candidate["epoch"] - row["epoch"]) >= 120 for row in chosen):
            chosen.append(candidate)
        if len(chosen) == n:
            break
    return chosen


def waveform(root, r):
    a = np.load(root / "clips" / (str(r["offset"]) + ".npy"), allow_pickle=False)
    if hashlib.sha256(a.tobytes()).hexdigest() != r["waveform_sha256"]:
        raise ValueError("波形已改变")
    return a


def build(root, period, model, workers):
    rows = json.loads((root / "inventory.json").read_bytes())
    complete = [r for r in rows if r["status"] == "complete"]
    if len({r["offset"] for r in rows}) != len(rows):
        raise ValueError("重复成员")
    print("STEP 源录音计数", period, dict(Counter(r["status"] for r in rows)), flush=True)
    detector = Detector.load(model)
    descriptors = root / "private-descriptors"
    descriptors.mkdir(exist_ok=True)
    selected = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(complete), 64):
            batch = complete[start : start + 64]
            file = descriptors / f"{start:05}.json"
            if not file.exists():
                result = list(pool.map(process, [(root, r, detector) for r in batch], chunksize=2))
                save_once(file, dict(model=sha256(model), rows=result))
            data = json.loads(file.read_bytes())
            if data["model"] != sha256(model) or [r["waveform_sha256"] for r in data["rows"]] != [
                r["sha256"] for r in batch
            ]:
                raise ValueError("音频或筛选器不一致")
            selected.extend(data["rows"])
            print(f"STEP {period} · 曲线与分类对照 · {len(selected)}/{len(complete)}", flush=True)
    groups = defaultdict(list)
    for r in selected:
        if r["site"][0] != PERIODS[period][0]:
            raise ValueError("日期与设备组不同")
        date = datetime.fromtimestamp(r["epoch"], timezone.utc).strftime("%Y%m%d")
        groups[date, r["site"][1]].append(r)
    schedule = [(d, str(n)) for d in dates(period) for n in range(1, 7)]
    a, b, c = [], [], []
    incomplete = []
    for key in schedule:
        rows_here = groups[key]
        old = separated(rows_here, lambda r: (-r["consecutive"], -r["peak"], r["epoch"]), 2)
        new = separated(rows_here, lambda r: (-r["curve_quality"], -r["quality"], r["epoch"]), 4)
        if len(new) != 4 or len(old) != 2:
            incomplete.append(key)
        a.append(old)
        b.append(new[:2])
        c.append(new[2:])
    pairs = [sorted(pair, key=lambda r: r["epoch"]) for pair in a + b + c]
    save_once(root / "choices.json", pairs)
    if incomplete:
        save_once(root / "missing.json", incomplete)
        raise ValueError("存在不完整的站点日，需作为缺失保留，禁止换天补测")
    # No reference or metadata-derived names in the anonymous workspace.
    out = root / "input"
    out.mkdir(exist_ok=True)
    clips = []
    requests = []
    for i, pair in enumerate(pairs):
        windows = []
        times = []
        for j, row in enumerate(pair):
            name = f"event_{i * 2 + j + 1:03}"
            data = waveform(root, row)
            file = out / (name + ".npz")
            if not file.exists():
                with file.with_suffix(".partial").open("wb") as writer:
                    np.savez(writer, x=data, sr=8000)
                file.with_suffix(".partial").replace(file)
            with np.load(file, allow_pickle=False) as check:
                if int(check["sr"]) != 8000 or not np.array_equal(check["x"], data):
                    raise ValueError("交换包与源录音不一致")
            times.append(dict(name=name, epoch=row["epoch"], duration_s=30.0))
            windows.append(
                dict(
                    name=name,
                    detected=row["consecutive"] >= 2 if i < 36 else row["curve_quality"] >= 2,
                    waveform_sha256=row["waveform_sha256"],
                    curve_quality=row["curve_quality"],
                    consecutive=row["consecutive"],
                    peak=row["peak"],
                )
            )
        clips.append(windows)
        requests.append(times)
    save_once(out / "queries.json", requests)
    save_once(
        root / "source.json",
        dict(
            credits=CREDIT,
            inputs_sha256=sha256(out / "queries.json"),
            windows=clips,
            extra=dict(
                period=period,
                dates=dates(period),
                model=sha256(model),
                choices_sha256=sha256(root / "choices.json"),
                total=len(rows),
                complete=len(complete),
                distinct_windows=len({r["offset"] for pair in pairs for r in pair}),
                shared=sum(len({r["offset"] for r in u} & {r["offset"] for r in v}) for u, v in zip(a, b, strict=True)),
            ),
        ),
    )
    print(f"STEP {period} · 36 个站点日已固定", flush=True)


def unlock(root):
    """Only for scoring, once both clock modes of every method are sealed."""
    from experiments.regional.grade_external import fingerprint
    from experiments.regional.vireo_select import reference

    if fingerprint(root, "replication") != json.loads((root / "predictions/sha256.json").read_bytes()):
        raise ValueError("尚未封存")
    picks = json.loads((root / "choices.json").read_bytes())
    if sha256(root / "choices.json") != json.loads((root / "source.json").read_bytes())["extra"]["choices_sha256"]:
        raise ValueError("选段发生变化")
    refs = reference(root)
    points = []
    for pair in picks:
        if pair[0]["site"] != pair[1]["site"]:
            raise ValueError("站点不一致")
        points.append(refs[tuple(pair[0]["site"])])
    save_once(root / "key/reference.json", points)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "index", "unlock"))
    p.add_argument("root", type=Path)
    p.add_argument("period", choices=PERIODS)
    p.add_argument("--model", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.action == "select":
        if not args.model:
            p.error("请提供训练好的五秒筛选器")
        fetch(args.root, dates(args.period), workers=2)
        build(args.root, args.period, args.model, args.workers)
    elif args.action == "index":
        from experiments.field.archive_days import prepare

        if not (args.root / "source.json").is_file():
            p.error("需要先锁定选段")
        prepare(
            args.root, args.workers, [datetime.strptime(s, "%Y%m%d").date().isoformat() for s in dates(args.period)]
        )
    else:
        unlock(args.root)
