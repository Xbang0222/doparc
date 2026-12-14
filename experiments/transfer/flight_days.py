"""Prepare a fixed Adelaide-area archive, the same for every microphone."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dopgeo.adsb import ExtractFilter
from dopgeo.archive import download_day, parts_for, tag_for
from dopgeo.index import build_index

DAYS = tuple(f"2023-05-{d:02}" for d in (3,9,10,20,21,23))
REGION = (-36.,-34.,137.5,140.)


def prepare(work, workers):
    root=work/"archives"
    with ThreadPoolExecutor(max_workers=3) as pool:
        def fetch(day):
            if (root/(tag_for(day,"prod")+".json")).is_file():
                return parts_for(day,root,require_manifest=True)
            return download_day(day,root)
        for date,paths in zip(DAYS,pool.map(fetch,DAYS),strict=True):
            print(f"STEP {date} · 已取得 {len(paths)} 份日归档",flush=True)
    for day in DAYS:
        target=work/"days"/(day+".parquet")
        if target.with_suffix(".json").exists():
            continue
        parts=parts_for(day,root,require_manifest=True)
        print(f"STEP 核对 {day} 航迹",flush=True)
        build_index(parts,target,ExtractFilter(bbox=REGION),workers=workers,allow_empty=True)
    print("STEP 澳洲航迹索引完成",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    prepare(args.work,args.workers)
