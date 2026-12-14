"""Download and index historical trajectories."""

from __future__ import annotations

import glob
import os
import sys

from ..catalog import REGIONS


def cmd_download(a):
    from ..adsb import download_day

    paths = download_day(a.date, a.out, a.flavor, workers=a.workers)
    print("\n".join(paths))


def cmd_extract(a):
    from ..adsb import ExtractFilter, extract_traces, load_type_table
    from ..archive import parts_for

    parts = sorted(glob.glob(a.parts)) if a.parts else parts_for(a.date, a.raw, a.flavor)
    if not parts:
        sys.exit("找不到 tar 分片，请先运行 dopgeo download")
    table = {} if a.no_types else load_type_table(a.types)
    from ..index import US50, build_index

    use_us50 = a.region == "us50" and not a.bbox
    bbox = tuple(a.bbox) if a.bbox else US50[0] if use_us50 else REGIONS[a.region]
    out = a.out or f"data/adsb/{a.date}_{'custom' if a.bbox else a.region}.parquet"
    flt = ExtractFilter(bbox=bbox, max_alt_ft=a.max_alt_ft, extra_boxes=US50[1:] if use_us50 else ())
    if a.stream or use_us50:
        build_index(parts, out, flt, workers=a.workers, types=table)
        return
    pts = extract_traces(parts, out, flt, table, workers=a.workers)
    print(f"写出 {out}：{pts.icao.nunique():,} 架飞机，{len(pts):,} 个点")
    print(pts.groupby("engine").icao.nunique().rename("飞机数").to_string())


def register(sub):
    s = sub.add_parser("download", help="下载某天的 adsb.lol 历史数据")
    s.add_argument("--date", required=True, help="UTC 日期，如 2026-09-08")
    s.add_argument("--out", default="data/raw")
    s.add_argument("--flavor", default="prod", choices=["prod", "staging"])
    s.add_argument("--workers", type=int, default=3)
    s.set_defaults(fn=cmd_download)

    s = sub.add_parser("extract", help="按区域解包和索引低空轨迹")
    s.add_argument("--stream", action="store_true", help="有界队列分批写入，us50 默认启用")
    s.add_argument("--date", required=True)
    s.add_argument("--raw", default="data/raw")
    s.add_argument("--parts", help="自定义分片 glob，例如 'data/raw/*.tar.*'")
    s.add_argument("--flavor", default="prod")
    s.add_argument("--out")
    s.add_argument("--types", default="data/aircraft_types.json")
    s.add_argument("--no-types", action="store_true", help="离线建库，发动机类别记为未知")
    s.add_argument(
        "--region",
        default="conus",
        choices=[*REGIONS, "us50"],
        help="预设范围（默认美国本土）；输出文件名 data/adsb/<日期>_<范围>.parquet",
    )
    s.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"),
        help="自定义范围，优先于 --region（输出文件名用 _custom）",
    )
    s.add_argument("--max-alt-ft", type=float, default=25000)
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.set_defaults(fn=cmd_extract)
