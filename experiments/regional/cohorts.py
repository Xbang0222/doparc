"""用已冻结的目录继续选取未使用的站点。分组定义见 SUBSETS.md。"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

from experiments.regional.common import save_once, sha256
from experiments.regional.propeller import locate, nearby, read, records
from experiments.regional.quartets import MAX_SITES, group_candidates, priority_quartets


def best_available(rows, check):
    """按最远斜距逐层放宽，有可用组合立即结束，避免枚举繁忙站点的全部组合。"""
    ready = []
    for distance, extra in itertools.groupby(
        sorted(rows, key=lambda r: r["slant_distance_m"]), key=lambda r: r["slant_distance_m"]
    ):
        ready.extend(extra)
        if len(ready) < 4:
            continue
        for priority, block in sorted(priority_quartets(ready), key=lambda item: item[0]):
            if priority[0] == distance and all(check(r) for r in block):
                return priority, block
    return None


def schedule(meta, dest, pilot, previous, *, jets=False):
    recs = records(meta)
    sites, groups = group_candidates(meta, recs, pilot, omit=previous, jets=jets)
    cache = {}
    todo = []
    for k, rows in sorted(groups.items()):
        if len(rows) < 4:
            continue
        site = sites[k]

        def check(r, site=site):
            pid = r["pass_id"]
            if pid not in cache:
                cache[pid] = locate(meta, recs[site["record"]], r)
            return bool(cache[pid])

        result = best_available(rows, check)
        if result:
            priority, block = result
            todo.append((priority, dict(**site, windows=[cache[r["pass_id"]] for r in block])))
            print(f"STEP 确认新站录音目录 · {dest.name} · {len(todo)} 站", flush=True)
    chosen = []
    for _, site in sorted(todo, key=lambda r: r[0]):
        if not nearby(site["point"], [s["point"] for s in chosen]):
            chosen.append(site)
        if len(chosen) == MAX_SITES:
            break
    if not chosen:
        raise ValueError("未找到符合条件的站点")
    target = dest / "selection.json"
    save_once(target, chosen)
    files = {(w["url"], w["base"]) for s in chosen for w in s["windows"]}
    print(f"STEP 固定独立资料 · {dest.name} · {len(chosen)} 站 · {len(files)} 文件 · {sha256(target)}", flush=True)
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    pilot = read(a.pilot)
    previous = read(root / "selection.json")
    if len(previous) != 12 or len({s["site"] for s in previous}) != 12:
        raise ValueError("缺少首轮十二站的排除表")
    props = schedule(root / "meta", root / "props", pilot, previous)
    schedule(root / "meta", root / "jets", pilot, previous + props, jets=True)
    print("STEP 新站目录已锁定", flush=True)


if __name__ == "__main__":
    main()
