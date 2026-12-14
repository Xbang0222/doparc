"""固定新站点，分离四段实录预测输入与公开参考点。"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.field.catalog import metadata
from experiments.regional.common import save_once, sha256
from experiments.regional.propeller import PASS_SHA, RATE, fetch, locate, nearby, parse, read, records, utc

MAX_SITES = 12
SOURCE = "Eclipse Soundscapes (Zenodo)"


def priority_quartets(rows):
    ordered = sorted(rows, key=lambda r: (r["closest_approach_utc"], r["pass_id"]))
    for block in itertools.combinations(ordered, 4):
        if len({r["aircraft_hash"] for r in block}) < 4:
            continue
        times = tuple(utc(r["closest_approach_utc"]).timestamp() for r in block)
        if any(b - a < 240 for a, b in itertools.pairwise(times)):
            continue
        distance = [r["slant_distance_m"] for r in block]
        yield (
            (max(distance), sum(distance), max(r["delta"] for r in block), times, tuple(r["pass_id"] for r in block)),
            block,
        )


def group_candidates(meta, recs, pilot, *, omit=(), jets=False):
    if sha256(meta / "possible.json") != PASS_SHA or len(pilot) != 16:
        raise ValueError("需要同一近飞清单和此前 16 站的记录")
    old = [r for r in metadata(meta, "recordings.csv") if r["source"] == SOURCE]
    if len({r["source_url"] for r in old}) != 38 or len({r["site"] for r in pilot}) != 16:
        raise ValueError("旧站排除清单不完整")
    excluded_sites = [*pilot, *omit]
    known = {(float(r["public_latitude"]), float(r["public_longitude"])) for r in old} | {
        tuple(r["point"]) for r in excluded_sites
    }
    used = {r["source_url"].rstrip("/").split("/")[-1] for r in old} | {r["record"] for r in excluded_sites}
    excluded = {r["site"] for r in excluded_sites}
    models = ("L1J", "L2J", "L3J", "L4J") if jets else ("L1P", "L2P", "L1T", "L2T")
    speed = 180 if jets else 145
    sites = {}
    for rec in recs.values():
        s = parse(rec)
        if not s or s["site"] in excluded or s["record"] in used or nearby(s["point"], known):
            continue
        if s["site"] not in sites or s["created"] > sites[s["site"]]["created"]:
            sites[s["site"]] = s
    by_site = defaultdict(list)
    for r in read(meta / "possible.json"):
        key = str(int(r["recording_id"].split("_")[0][3:]))
        if (
            key in sites
            and r["ground_status"] is False
            and r["aircraft_category"] in models
            and (
                25 <= (r["ground_speed_m_s"] or 0) <= speed
                and 0 < r["slant_distance_m"] <= 2700
                and 100 <= r["delta"] <= 7200
                and 1 <= utc(r["closest_approach_utc"]).hour <= 21
            )
        ):
            by_site[key].append(r)
    return sites, by_site


def candidates(meta, recs, pilot):
    sites, by_site = group_candidates(meta, recs, pilot)
    return sorted(
        ((p, sites[site], quartet) for site, rows in by_site.items() for p, quartet in priority_quartets(rows)),
        key=lambda row: row[0],
    )


def schedule(root, pilot):
    meta = root / "meta"
    recs = records(meta)
    todo = candidates(meta, recs, read(pilot))
    print("STEP 新站四次经过 · 符合条件站点", len({r[1]["site"] for r in todo}), flush=True)
    chosen = []
    located = {}
    for _, site, block in todo:
        if nearby(site["point"], [r["point"] for r in chosen]):
            continue
        windows = []
        for row in block:
            k = row["pass_id"]
            if k not in located:
                located[k] = locate(meta, recs[site["record"]], row)
            if not located[k]:
                break
            windows.append(located[k])
        if len(windows) != 4:
            continue
        chosen.append(dict(**site, windows=windows))
        print(f"STEP 复核录音目录 · {len(chosen)}/{MAX_SITES} 站", flush=True)
        if len(chosen) == MAX_SITES:
            break
    if not chosen:
        raise ValueError("未找到可用站点")
    save_once(root / "selection.json", chosen)
    print("STEP 已固定录音 ·", len(chosen), "站 ·", 4 * len(chosen), "段", flush=True)
    unique = {}
    for site in chosen:
        for w in site["windows"]:
            k = (w["url"], w["base"])
            unique[k] = max(unique.get(k, 0), w["offset_s"] + 180 if w["method"] == 8 else 0)
    print("STEP 需要读取", len(unique), "个原始文件 · 压缩成员前缀累计秒数", round(sum(unique.values())), flush=True)


def prepare(root):
    output = root / "blind"
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    seen = set()
    for i, site in enumerate(read(root / "selection.json")):
        if len(site["windows"]) != 4:
            raise ValueError("每个站点必须包含四段")
        block = []
        for j, w in enumerate(site["windows"]):
            name = f"clip_{4 * i + j:02}.npz"
            with np.load(root / "clips" / name, allow_pickle=False) as z:
                x = z["x"]
                h = hashlib.sha256(x.tobytes()).hexdigest()
                if (
                    x.shape != (180 * RATE,)
                    or not np.isfinite(x).all()
                    or json.loads(str(z["info"]))["query_sha256"] != h
                ):
                    raise ValueError("原声片段不完整")
            wave = x[60 * RATE : 120 * RATE].astype("<f4")
            digest = hashlib.sha256(wave.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError("不同经过使用了同一段声音")
            seen.add(digest)
            file = output / name
            if not file.exists():
                with file.with_suffix(".partial").open("wb") as f:
                    np.savez(f, x=wave)
                file.with_suffix(".partial").replace(file)
            with np.load(file, allow_pickle=False) as z:
                if z.files != ["x"] or not np.array_equal(z["x"], wave):
                    raise ValueError("检索输入已有其他内容")
            block.append(dict(file=name, epoch=w["epoch"] + 60, wave=digest))
        rows.append(block)
    save_once(output / "jobs.json", rows)
    print("STEP 匿名输入就绪", len(rows), "站 ·", sha256(output / "jobs.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["schedule", "fetch", "prepare"])
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    if a.action == "schedule":
        if not a.pilot:
            p.error("需要 --pilot 16 站清单")
        schedule(a.root, a.pilot)
    elif a.action == "fetch":
        fetch(a.root, workers=a.workers, part=a.part, parts=a.parts)
    else:
        prepare(a.root)
