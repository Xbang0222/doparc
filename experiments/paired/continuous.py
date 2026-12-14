"""Prepare 20-minute continuous excerpts from additional public stations. No audio preselection."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import math
import threading
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.field.audio import RATE, extract, pcm_chunks
from experiments.field.catalog import slice_bytes
from experiments.regional.common import save_once, sha256
from experiments.regional.propeller import locate, nearby, read, records, stored
from experiments.regional.quartets import group_candidates

SECONDS = 1200


def proposals(group):
    per_file = defaultdict(list)
    for item in group:
        per_file[item["recording_id"]].append(item)
    for events in per_file.values():
        for a, b in itertools.combinations(sorted(events, key=lambda v: (v["delta"], v["pass_id"])), 2):
            if a["aircraft_hash"] == b["aircraft_hash"] or not 240 <= b["delta"] - a["delta"] <= 1020:
                continue
            d = [a["slant_distance_m"], b["slant_distance_m"]]
            yield (max(d), sum(d), b["delta"], a["pass_id"], b["pass_id"]), a, b


def interval(a, b, first):
    size = first["size"] if first["direct"] else first["uncompressed"]
    available = (size - 488) // (48000 * 2)
    if available < SECONDS or b["delta"] >= available:
        return None
    offset = min(max(0, math.floor((a["delta"] + b["delta"]) / 2 - SECONDS / 2)), available - SECONDS)
    if not offset <= a["delta"] < b["delta"] < offset + SECONDS:
        return None
    epoch = first["epoch"] - first["offset_s"] + offset
    return dict(first, offset_s=offset, epoch=epoch, duration_s=SECONDS)


def schedule(root, pilot, out):
    meta = root / "meta"
    recs = records(meta)
    old = [read(root / n / "selection.json") for n in (".", "props", "jets")]
    if list(map(len, old)) != [12, 11, 8]:
        raise ValueError("缺少应排除的站点")
    omit = sum(old, [])
    result = []
    cache = {}
    for kind in ("props", "jets"):
        sites, groups = group_candidates(meta, recs, read(pilot), omit=omit, jets=kind == "jets")
        todo = [(p, site, a, b) for site, group in groups.items() for p, a, b in proposals(group)]
        for _, key, a, b in sorted(todo, key=lambda t: (t[0], t[1])):
            site = sites[key]
            if nearby(site["point"], [q["point"] for q in result]):
                continue
            k = a["pass_id"]
            if k not in cache:
                cache[k] = locate(meta, recs[site["record"]], a)
            first = cache[k]
            if not first:
                continue
            w = interval(a, b, first)
            if w:
                result.append(dict(**site, source_class=kind, window=w))
                print(f"STEP 连续实录目录 · {kind} · 累计 {len(result)} 站", flush=True)
    if not result:
        raise ValueError("没有新的连续录音")
    path = out / "selection.json"
    save_once(path, result)
    print("STEP 连续实录清单已固定", len(result), sha256(path), flush=True)


def write_pcm(path, x):
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("PCM 音频异常")
    pcm = np.clip(np.rint(x * 32768.0), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with wave.open(str(temp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    if path.exists() and sha256(path) != sha256(temp):
        raise ValueError("不能覆盖不同波形")
    temp.replace(path)


def fetch(out, workers):
    point = out / "selection.json"
    records = read(point)
    seal = sha256(point)
    target = out / "blind"
    lock = threading.Lock()
    done = 0
    size = 0

    def progress():
        print(f"STEP 连续实录 · {done}/{len(records)} · 已读 {size / 2**20:.0f} MiB", flush=True)

    def get(*args):
        nonlocal size
        data = slice_bytes(*args)
        with lock:
            size += len(data)
            progress()
        return data

    def one(i):
        w = records[i]["window"]
        dest = target / f"audio_{i:02}.wav"
        mark = out / "private" / f"check_{i:02}.json"
        if not mark.is_file():
            asset = {k: w[k] for k in ("url", "size")}
            it = extract(pcm_chunks(asset, w, fetch=get), [w]) if w["method"] == 8 else stored(asset, w, [w], get=get)
            ((x, meta),) = it
            if x.shape != (SECONDS * RATE,) or meta["query_sha256"] != hashlib.sha256(x.tobytes()).hexdigest():
                raise ValueError("连续原声不完整")
            write_pcm(dest, x)
            save_once(mark, dict(source=seal, wave=sha256(dest), meta=meta))
        row = read(mark)
        if row["source"] != seal or row["wave"] != sha256(dest):
            raise ValueError("续传与之前的清单不符")
        return dict(file=dest.name, epoch=w["epoch"], wave=row["wave"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, i): i for i in range(len(records))}
        jobs = [None] * len(records)
        errors = []
        for f in as_completed(futures):
            i = futures[f]
            try:
                jobs[i] = f.result()
            except Exception as exc:
                print("STEP 连续录音需重试", i, type(exc).__name__, flush=True)
                errors.append(i)
                continue
            with lock:
                done += 1
                progress()
    if errors:
        raise ValueError("不能跳过失败的录音 " + str(errors))
    if len({r["wave"] for r in jobs}) != len(records):
        raise ValueError("连续录音重复")
    save_once(target / "input.json", jobs)
    print("STEP 连续原声已封存", sha256(target / "input.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["schedule", "fetch"])
    p.add_argument("root", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.action == "fetch":
        fetch(a.root, a.workers)
    elif a.previous and a.pilot:
        schedule(a.previous, a.pilot, a.root)
    else:
        p.error("需要 --previous --pilot")
