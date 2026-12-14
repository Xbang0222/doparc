"""ADS-B 航班数据：下载、解包、筛选。

ADS-B（广播式自动相关监视）：飞机每秒广播自己的位置、高度、速度。
全世界的业余爱好者用几十块钱的接收器收这些信号，汇总到公开网站。

本项目使用 adsb.lol 的公开历史数据（ODbL 开放许可）：
  https://github.com/adsblol/globe_history_2026/releases
每天一个 release，名字像 v2026.09.08-planes-readsb-prod-0，
内容是一个被切成 2 GB 分片的 tar 包（.tar.aa、.tar.ab ...），
里面 traces/xx/trace_full_<icao>.json 是每架飞机当天的完整轨迹（gzip 压缩的 JSON）。

轨迹点格式（readsb trace_full，每个点是一个数组）：
  [0] 相对当天 timestamp 的秒数
  [1] 纬度  [2] 经度
  [3] 气压高度（英尺）或字符串 "ground"（在地面）
  [4] 地速（节）  [5] 航迹角（度，正北为 0，顺时针）
  [6] 标志位：bit0=位置过期，bit1=新航段开始，bit3(=8)=[3] 是几何高度而非气压高度
  [7] 升降率（英尺/分钟）
  [8] 完整状态对象或 null
  [9] 数据来源（adsb_icao / mlat / tisb ...）
  [10] 几何高度（GNSS，英尺）  [11] 几何升降率  [12] 指示空速  [13] 坡度角
"""

from __future__ import annotations

import gzip
import io
import json
import multiprocessing as mp
import os
import sys
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .archive import assets
from .archive import download_day as download_day
from .catalog import CONUS_BBOX as CONUS_BBOX
from .catalog import REGIONS as REGIONS

try:
    import orjson as _json

    def _loads(b):
        return _json.loads(b)
except ImportError:  # 没装 orjson 就用标准库，慢一点
    def _loads(b):
        return json.loads(b)

TYPES_URL = "https://raw.githubusercontent.com/wiedehopf/tar1090-db/master/db/icao_aircraft_types2.js"


# ---------------------------------------------------------------------------
# 下载
# ---------------------------------------------------------------------------

def release_assets(date: str, flavor: str = "prod") -> list[tuple[str, str, int]]:
    """查询某天的 release 有哪些分片文件。date 形如 2026-09-08。"""
    return [(a.name,a.url,a.size) for a in assets(date,flavor)]


def load_type_table(cache_path: str) -> dict[str, tuple[str, str]]:
    """机型代码 → (描述, 类别码)。类别码如 L1P = 陆地飞机/单发/活塞。

    类别码第 1 位：L 陆地飞机、S 水上飞机、A 两栖、H 直升机、G 旋翼机
    第 2 位：发动机数量
    第 3 位：P 活塞、T 涡桨/涡轴、J 喷气、E 电动
    """
    if not os.path.exists(cache_path):
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with urllib.request.urlopen(TYPES_URL, timeout=30) as r:
            raw = r.read()
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
        with open(cache_path, "wb") as f:
            f.write(raw)
    with open(cache_path, "rb") as f:
        d = json.loads(f.read())
    return {k: (v[0], v[1]) for k, v in d.items() if isinstance(v, list) and len(v) >= 2}


def engine_class(type_code: str | None, table: dict) -> str:
    """返回发动机类别：'P' 活塞、'T' 涡桨/涡轴、'J' 喷气、'E' 电动、'?' 未知。

    视频里博主说：对照表有缺失，所以不是"只保留螺旋桨"，而是"只剔除已知的喷气机"。
    这里返回 '?' 的机型（查不到）会被保留下来，宁可多留也不错杀。
    """
    if not type_code or type_code not in table:
        return "?"
    desc = table[type_code][1]
    return desc[2] if len(desc) >= 3 else "?"


# ---------------------------------------------------------------------------
# 解包 + 筛选
# ---------------------------------------------------------------------------

class _ConcatReader(io.RawIOBase):
    """把多个分片文件当成一个连续的文件流来读（tar 被切成了 .aa .ab ...）。"""

    def __init__(self, paths):
        self.paths = list(paths)
        if not self.paths:
            raise ValueError("缺少航迹分片")
        self.i = 0
        self.f = open(self.paths[0], "rb")

    def readable(self):
        return True

    def close(self):
        if hasattr(self, "f"):
            self.f.close()
        super().close()

    def readinto(self, b):
        if not len(b) or self.i >= len(self.paths):
            return 0
        while True:
            n = self.f.readinto(b)
            if n:
                return n
            self.f.close()
            self.i += 1
            if self.i >= len(self.paths):
                return 0
            self.f = open(self.paths[self.i], "rb")


@dataclass
class ExtractFilter:
    bbox: tuple[float, float, float, float] = CONUS_BBOX
    max_alt_ft: float = 25000.0     # 只保留这个高度以下的点（太高的飞机听不到）
    t_min: float | None = None      # Unix 秒
    t_max: float | None = None
    extra_boxes: tuple[tuple[float, float, float, float], ...] = ()


_COLS = ["icao", "t", "lat", "lon", "alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg",
         "vrate_fpm", "new_leg"]


def _parse_one(args, *, strict=False):
    blob, flt = args
    try:
        try:
            blob = gzip.decompress(blob)
        except OSError:
            pass
        j = _loads(blob)
    except (OSError, EOFError, ValueError) as exc:
        if strict:
            raise ValueError("航迹 JSON 损坏，终止索引构建") from exc
        return None
    if not isinstance(j,dict) or not isinstance(j.get("trace"),list) or "timestamp" not in j:
        if strict:
            raise ValueError("缺少航迹数组或时间基准")
        return None
    base = float(j["timestamp"])
    if strict and not np.isfinite(base):
        raise ValueError("非有限航迹时间基准")
    lat0, lat1, lon0, lon1 = flt.bbox
    rows = []
    for p in j.get("trace", []):
        lat, lon = p[1], p[2]
        if lat is None or lon is None:
            continue
        if not (lat0 <= lat <= lat1 and lon0 <= lon <= lon1):
            if not flt.extra_boxes or not any(a <= lat <= b and c <= lon <= d for a, b, c, d in flt.extra_boxes):
                continue
        alt = p[3]
        if alt == "ground" or alt is None:
            continue
        t = base + p[0]
        if (flt.t_min is not None and t < flt.t_min) or (flt.t_max is not None and t > flt.t_max):
            continue
        flags = p[6] or 0
        alt_geom = p[10] if len(p) > 10 else None
        if flags & 8:  # [3] 本身就是几何高度
            alt_geom, alt_baro = alt, None
        else:
            alt_baro = alt
        ref_alt = alt_baro if alt_baro is not None else alt_geom
        if ref_alt is not None and ref_alt > flt.max_alt_ft:
            continue
        vr = p[11] if len(p) > 11 and p[11] is not None else p[7]
        rows.append((t, lat, lon,
                     np.nan if alt_baro is None else alt_baro,
                     np.nan if alt_geom is None else alt_geom,
                     np.nan if p[4] is None else p[4],
                     np.nan if p[5] is None else p[5],
                     np.nan if vr is None else vr,
                     bool(flags & 2)))
    if not rows:
        return None
    meta = {"icao": j.get("icao"), "type": j.get("t"), "reg": j.get("r"), "desc": j.get("desc")}
    return meta, rows


def extract_traces(tar_parts: list[str], out_parquet: str, flt: ExtractFilter,
                   type_table: dict, workers: int = 8, chunk: int = 256) -> pd.DataFrame:
    """流式读取 tar 分片，解析所有 trace_full_*.json，只保留筛选范围内的点，写成 parquet。

    整天全球数据约 10 万架飞机；用多进程并行解析，10 核机器上大约几分钟。
    """
    if min(workers, chunk) <= 0:
        raise ValueError("批大小与进程数必须为正数")
    frames, metas = [], []
    n_files = n_kept = 0

    def flush(batch, pool):
        nonlocal n_kept
        records = ((b, flt) for b in batch)
        results = map(_parse_one, records) if pool is None else pool.map(_parse_one, records, chunksize=16)
        for res in results:
            if res is None:
                continue
            meta, rows = res
            arr = np.array(rows, dtype=float)
            df = pd.DataFrame(arr, columns=_COLS[1:])
            df.insert(0, "icao", meta["icao"])
            frames.append(df)
            metas.append(meta)
            n_kept += 1

    reader = io.BufferedReader(_ConcatReader(tar_parts), buffer_size=8 << 20)
    executor = nullcontext() if workers == 1 else ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
    with reader, tarfile.open(fileobj=reader, mode="r|") as tf, executor as pool:
        batch = []
        for m in tf:
            if not m.isfile() or "/trace_full_" not in m.name:
                continue
            batch.append(tf.extractfile(m).read())
            n_files += 1
            if len(batch) >= chunk * workers:
                flush(batch, pool)
                batch = []
                print(f"\r已处理 {n_files} 个轨迹文件，保留 {n_kept} 架飞机", end="", file=sys.stderr)
        if batch:
            flush(batch, pool)
    print(f"\r已处理 {n_files} 个轨迹文件，保留 {n_kept} 架飞机", file=sys.stderr)

    pts = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=_COLS)
    pts["new_leg"] = pts["new_leg"].astype(bool)
    meta = pd.DataFrame(metas, columns=["icao", "type", "reg", "desc"]).drop_duplicates("icao")
    meta["engine"] = [engine_class(t, type_table) for t in meta["type"]]
    pts = pts.merge(meta[["icao", "type", "engine"]], on="icao", how="left")
    for c in ["lat", "lon", "t"]:
        pts[c] = pts[c].astype("float64")
    for c in ["alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg", "vrate_fpm"]:
        pts[c] = pts[c].astype("float32")
    pts = pts.sort_values(["icao", "t"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(out_parquet) or ".", exist_ok=True)
    pts.to_parquet(out_parquet, index=False)
    meta.to_parquet(out_parquet.replace(".parquet", "_aircraft.parquet"), index=False)
    return pts
