"""Make a self-contained flight archive on explicit request, never on plain audio screening."""

from __future__ import annotations

import multiprocessing
from pathlib import Path

from filelock import FileLock

from .adsb import REGIONS, ExtractFilter, load_type_table
from .archive import download_day, parts_for, tag_for
from .index import US50, build_index
from .layout import repack, validate


def default_archive():
    return Path.home() / ".cache" / "dopgeo" / "us50"


def _parts(day, raw, workers):
    if (raw / (tag_for(day, "prod") + ".json")).is_file():
        return parts_for(day, raw, require_manifest=True)
    return download_day(day, raw, workers=min(3, workers))


def prepare_days(root, days, *, workers=4, progress=None, raw=None, source=None, region="us50"):
    """Reuse complete days, repack older archives or download and index verified parts.

    A process lock protects shared raw downloads and the final index. An existing
    partial day is an error, never permission to overwrite it. Source mode stays offline.
    """
    if isinstance(days, str):
        days = [days]
    days = list(dict.fromkeys(days))
    if not days or type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("请指定 UTC 日期和 1–64 个进程")
    for day in days:
        tag_for(day, "prod")
    if region not in ("us50", *REGIONS):
        raise ValueError("未知归档范围")
    if source and (raw or region != "us50"):
        raise ValueError("转换索引时沿用原范围，不要同时提供原始分片或另设区域")
    folder = Path(root)
    raw = Path(raw) if raw else folder / "raw"

    def message(text):
        if progress:
            progress(text.removeprefix("STEP "))

    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    flt = ExtractFilter(US50[0], extra_boxes=US50[1:]) if region == "us50" else ExtractFilter(REGIONS[region])
    for i, day in enumerate(days, 1):
        message(f"准备航迹 · {i}/{len(days)} · {day} UTC")
        dest = folder / (day + ".parquet")
        with FileLock(str(dest.with_suffix(".lock")), timeout=3600):
            pair = [dest, dest.with_name(day + "_aircraft.parquet")]
            if all(p.is_file() for p in pair) and dest.with_suffix(".json").is_file():
                if source:
                    raise FileExistsError("输出目录已有该日索引，请使用新目录")
                info = validate(dest)
                metadata = info.get("filter", {})
                options = [metadata.get("bbox"), *metadata.get("extra_boxes", [])]
                if (
                    options != [list(box) for box in (flt.bbox, *flt.extra_boxes)]
                    or metadata.get("max_alt_ft") != flt.max_alt_ft
                    or any(metadata.get(k) is not None for k in ("t_min", "t_max"))
                ):
                    raise ValueError("缓存的地区、高度或时间范围与本次建库不符，请使用独立目录")
                results[day] = "cached"
                message("已复用该日航迹")
                continue
            if any(p.exists() for p in [*pair, dest.with_suffix(".json")]):
                raise FileExistsError("发现不完整的日索引。为保护已有数据，请改用空目录或手动核对该日文件")
            if source:
                repack(Path(source) / dest.name, dest)
                results[day] = "repacked"
                message("已完成时间分块，原始索引保持不变")
                continue
            raw.mkdir(parents=True, exist_ok=True)
            message("检查原始分片，缺失时下载公开归档")
            with FileLock(str(raw / ".download.lock"), timeout=3600):
                parts = _parts(day, raw, workers)
                types = load_type_table(str(raw / "types.json"))
            message("解析轨迹并建立时间索引")
            build_index(
                parts,
                dest,
                flt,
                workers=workers,
                types=types,
                log=message,
                time_blocks=True,
                mp_context=multiprocessing.get_context("spawn"),
            )
            results[day] = "built"
    return results
