"""Fetch full US50 UTC day indices. Defaults to the six Eclipse dates."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dopgeo.adsb import ExtractFilter
from dopgeo.archive import download_day, parts_for, tag_for
from dopgeo.index import US50, build_index

DAYS = tuple(f"2024-04-{x:02}" for x in range(5, 11))


def prepare(root, workers, days=DAYS):
    days = tuple(dict.fromkeys(days))
    if not days or workers < 1:
        raise ValueError("至少需要一个日期和一个工作进程")

    def fetch(day):
        if not (root / "archives" / (tag_for(day, "prod") + ".json")).exists():
            download_day(day, root / "archives", workers=2)
        return parts_for(day, root / "archives", require_manifest=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for day, files in zip(days, pool.map(fetch, days), strict=True):
            path = root / "days" / (day + ".parquet")
            if not path.with_suffix(".json").exists():
                print(f"STEP 全美航迹 {day}", flush=True)
                build_index(files, path, ExtractFilter(US50[0], extra_boxes=US50[1:]), workers=workers)
    print(f"STEP 已完成 {len(days)} 天全美索引")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--days", nargs="+", default=DAYS, help="UTC 日期 YYYY-MM-DD")
    args = p.parse_args()
    prepare(args.root, args.workers, args.days)
