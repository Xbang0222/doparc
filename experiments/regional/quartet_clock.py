"""对已经揭晓的四段开发组检查共同钟差。固定四段，不利用答案调延迟。"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from dopgeo.backend import resolve
from dopgeo.retrieval.clock import Clip, archive_loader, open_archive, search_clock
from dopgeo.retrieval.profiles import profile
from dopgeo.retrieval.terrain import Terrain
from dopgeo.screening import SR
from dopgeo.spectral import audio_frames
from experiments.regional.common import save_once, sha256
from experiments.regional.grade_clock import CLOCK, check_trials
from experiments.regional.quartet_search import CFG, MODES, audio, jobs, manifest, metrics, read, summary
from experiments.regional.subsets import change

SETTINGS = replace(CFG, min_events=3)


def frozen(root):
    baseline = root / "out/sha256.json"
    if read(baseline) != manifest(root / "blind", root / "out"):
        raise ValueError("原始四段预报发生变化")
    return sha256(baseline)


def metadata(stamp, index, mode):
    return dict(parent=stamp, group=index + 1, mode=mode, clock=asdict(CLOCK), cfg=asdict(SETTINGS), profile="v1")


def predict(root, out, terrain, part, parts):
    folder = root / "blind"
    schedule = jobs(folder)
    if not 0 <= part < parts <= len(schedule):
        raise ValueError("分片设置错误")
    stamp = frozen(root)
    coarse = Terrain(str(terrain), 7)
    fine = Terrain(str(terrain), 10)
    backend = resolve("gpu")
    for i, block in enumerate(schedule):
        if i % parts != part:
            continue
        frames = [audio_frames(r["file"], audio(folder, r), SR, SETTINGS) for r in block]
        for mode, offset in MODES.items():
            path = out / f"{mode}-{i:02}.json"
            if path.exists():
                continue
            clips = [Clip(r["file"], r["epoch"] + offset, 60, f) for r, f in zip(block, frames, strict=True)]
            store = open_archive(root / "days", clips, CLOCK, SETTINGS)

            def update(phase, j, n, lag, score, i=i, mode=mode):
                if j % 4 == 0 or j in (1, n):
                    count = len(list(out.glob("*-??.json")))
                    print(
                        f"STEP 四段钟差 · {count}/{2 * len(schedule)} · 第 {i + 1} 站 · {mode} · {phase} {j}/{n}",
                        flush=True,
                    )

            result = search_clock(
                clips,
                archive_loader(store, SETTINGS),
                coarse,
                fine,
                cfg=SETTINGS,
                clock=CLOCK,
                plan=profile("v1"),
                backend=backend,
                progress=update,
            )
            save_once(path, dict(meta=metadata(stamp, i, mode), result=result))


def fingerprint(root, out):
    stamp = frozen(root)
    entries = {}
    for i, _ in enumerate(jobs(root / "blind")):
        for mode in MODES:
            path = out / f"{mode}-{i:02}.json"
            row = read(path)
            if row["meta"] != metadata(stamp, i, mode):
                raise ValueError("组号、配置或固定时钟预报不一致")
            p = row["result"]
            base = read(root / "out" / f"{i:02}" / f"{mode}-0123.json")["result"]["ranked"]
            e = check_trials(p["clock_trials"], base[0]["score"] if base else None, p["ranked_lag_s"])
            entries[path.name] = dict(sha256=sha256(path), zero_abs_error=e)
    return dict(parent=stamp, entries=entries)


def grade(root, out, answer):
    seal = out / "sha256.json"
    if read(seal) != fingerprint(root, out):
        raise ValueError("延迟预测已变")
    original = root / "out/metrics.json"
    base = read(original)
    if base["selection"] != sha256(answer) or base["seal_sha256"] != read(seal)["parent"]:
        raise ValueError("四段分组不一致")
    info = dict(
        schema="dopgeo.quartet-clock/1",
        exploratory=True,
        ground_truth_lag=False,
        clock=asdict(CLOCK),
        seal_sha256=sha256(seal),
        parent=sha256(original),
        results={},
    )
    for mode in MODES:
        before = base["results"][mode]["all"]["rows"]
        rows = []
        for i, (site, prior) in enumerate(zip(read(answer), before, strict=True)):
            if prior["group"] != i + 1:
                raise ValueError("基准编号错位")
            p = read(out / f"{mode}-{i:02}.json")["result"]
            row = metrics(p, list(range(4)), site["point"], i + 1)
            row.update(trials=len(p["clock_trials"]), ranked_lag_s=p["ranked_lag_s"], lag_s=p["lag_s"])
            rows.append(row)
        s = summary(rows, mode)
        s.update(trials=sum(r["trials"] for r in rows), ambiguous=sum(r["lag_s"] is None for r in rows))
        info["results"][mode] = dict(rows=rows, summary=s, change=change(before, rows))
        print("STEP 四段时钟复核", mode, s, change(before, rows), flush=True)
    save_once(out / "metrics.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["predict", "seal", "grade"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--terrain", type=Path, required=True)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--answer", type=Path)
    a = p.parse_args()
    if a.action == "predict":
        predict(a.root, a.out, a.terrain, a.part, a.parts)
    elif a.action == "seal":
        save_once(a.out / "sha256.json", fingerprint(a.root, a.out))
    elif a.answer:
        grade(a.root, a.out, a.answer)
    else:
        p.error("判分需要 --answer")
