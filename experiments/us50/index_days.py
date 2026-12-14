"""Build each day from verified daily archives. Run from a clean output directory."""

import argparse
from pathlib import Path

from dopgeo.adsb import ExtractFilter, load_type_table
from dopgeo.archive import parts_for
from dopgeo.index import US50, build_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--days", nargs="+", default=["2026-05-"+d for d in ("17","09","12","13","14","16")])
    args = parser.parse_args()
    flt = ExtractFilter(bbox=US50[0], extra_boxes=US50[1:], max_alt_ft=25000.)
    for i, day in enumerate(args.days, 1):
        print(f"STEP {i}/{len(args.days)} 构建 {day} 航迹索引", flush=True)
        dest = args.out / (day + ".parquet")
        files = parts_for(day, args.archives, require_manifest=True)
        table = load_type_table(str(args.archives/"types.json"))
        build_index(files, dest, flt, workers=args.workers, types=table)


if __name__ == "__main__":
    main()
