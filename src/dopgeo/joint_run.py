"""联合搜索适配层。TOML、ADS-B 仓库和文件输出与联合求解器分离。"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .audio import load_audio
from .backend import resolve
from .dem import DEM, FlatDEM
from .engine import Track
from .geo import from_local, to_local
from .joint import Observation, Settings, locate
from .pipeline import load_config
from .spectral import AudioEvent, locate_audio, prepare_audio
from .store import FlightStore
from .timestamps import utc_seconds as utc_seconds


def grid(lat, lon, half_m, step_m, dem, height):
    if not (-89 < lat < 89 and -180 <= lon <= 180 and 0 < step_m <= half_m <= 100_000):
        raise ValueError("检查局部网格中心、半宽（最多 100 km）和步长")
    n = int(half_m // step_m)
    if (2 * n + 1)**2 > 4_000_000:
        raise ValueError("局部网格超过 400 万点，请先粗搜再减小半宽")
    axis = np.arange(-n, n + 1) * step_m
    x, y = np.meshgrid(axis, axis)
    la, lo = from_local(x.ravel(), y.ravel(), lat, lon)
    if np.max(np.abs(lo)) > 180 or np.max(np.abs(la)) >= 90:
        raise ValueError("局部网格不能跨越日期变更线或极点")
    return np.c_[x.ravel(), y.ravel(), dem.elevation(la, lo) + height]


def _events(config, settings, lat, lon):
    mode = config["search"].get("mode", "trace")
    if mode not in ("trace", "spectrum"):
        raise ValueError("search.mode 只能为 trace 或 spectrum")
    inputs = []
    for entry in config["event"]:
        epoch = utc_seconds(entry.get("start_utc", config.get("time", {}).get("recording_start_utc")))
        if not isinstance(entry.get("icao", []), list):
            raise ValueError("icao 必须为数组")
        if mode == "spectrum":
            if len(entry.get("icao", [])) != 1:
                raise ValueError("频谱搜索每段需要一架候选飞机，请填写 icao 数组")
            left, right = entry["window"]
            if not 0 <= left < right:
                raise ValueError("录音窗口须为非负递增秒数")
            tr = None
        else:
            tr = pd.read_csv(entry["trace"], usecols=["t", "f"]).sort_values("t")
            if tr.empty:
                raise ValueError("描线为空")
            left, right = tr.t.min(), tr.t.max()
        a = epoch + left - settings.delay_max_s - settings.max_range_m / settings.c - 3
        b = epoch + right - settings.delay_min_s + 3
        inputs.append((entry, tr, a, b, epoch))
    if not inputs:
        raise ValueError("缺少事件")
    ad = config["adsb"]
    store = FlightStore(ad["parquet"], min(e[2] for e in inputs), max(e[3] for e in inputs),
                        bbox=ad.get("bbox"), geoid_offset_m=ad.get("geoid_offset_m", 0.0))
    events = []
    for entry, tr, a, b, epoch in inputs:
        tracks = {}
        allowed = set(entry.get("icao", []))
        for i, code in enumerate(store.icao):
            if allowed and code not in allowed:
                continue
            if store.engine[i] in config.get("search", {}).get("exclude_engines", ""):
                continue
            for j, leg in enumerate(store.segments(i, a, b, min_len_s=1.0)):
                x, y = to_local(leg.lat, leg.lon, lat, lon)
                tracks[(str(code), j)] = Track(leg.t, np.c_[x, y, leg.alt_m], np.c_[leg.ve, leg.vn, leg.vu])
        if mode == "spectrum":
            if len(tracks) != 1:
                raise ValueError(f"{entry['name']} 未找到唯一连续的候选航迹，请检查时间与航迹缺口")
            (aircraft, _), track = next(iter(tracks.items()))
            left, right = entry["window"]
            path = entry.get("audio", config.get("audio", {}).get("path"))
            if not path:
                raise ValueError("缺少 audio.path 或 event.audio")
            x, sr = load_audio(path, start=left, duration=right-left)
            events.append(prepare_audio(entry["name"], epoch+left, aircraft, track, x, sr, settings))
        else:
            events.append(Observation(entry["name"], epoch, tr.t.to_numpy(), tr.f.to_numpy(), tracks))
    return events


def solve_grid(events, xyz, origin, dem, height, cfg, be, refine_m=None):
    """粗网格判断远端歧义，细网格重新拟合。细网格范围不能用来证明没有其他解。"""
    solver = locate_audio if isinstance(events[0], AudioEvent) else locate
    info, loss, delay = solver(events, xyz, cfg, be)
    i = info["index"]
    boundary = np.abs(xyz[i, :2]).max() >= np.abs(xyz[:, :2]).max()
    point = xyz[i]
    if refine_m is not None:
        half, step = refine_m
        if not 0 < step <= half or half / step > 500:
            raise ValueError("细化半宽须介于 1 和 500 个步长之间")
        n = int(half // step)
        axis = np.arange(-n, n + 1) * step
        xx, yy = np.meshgrid(axis, axis)
        x, y = xx.ravel() + point[0], yy.ravel() + point[1]
        la, lo = from_local(x, y, *origin)
        fine = np.c_[x, y, dem.elevation(la, lo) + height]
        detail, _, _ = solver(events, fine, cfg, be)
        k = detail["index"]
        reasons = [r for r in detail["reasons"] if r != "spatially_ambiguous"]
        if "spatially_ambiguous" in info["reasons"]:
            reasons.append("spatially_ambiguous")
        boundary |= max(abs(fine[k, :2] - point[:2])) >= n * step
        detail.update(index=i, fine_index=k, coarse_loss=float(loss[i]), far_gap=info["far_gap"], reasons=reasons)
        info, point = detail, fine[k]
    if boundary:
        info["reasons"].append("grid_boundary")
    info["status"] = "inconclusive" if info["reasons"] else "candidate"
    la, lo = from_local(point[0], point[1], *origin)
    info["diagnostic_best"] = dict(lat=float(la), lon=float(lo))
    info["candidate"] = info["diagnostic_best"] if info["status"] == "candidate" else None
    return info, loss, delay


def run_joint(config_path, log=print):
    start = perf_counter()
    config = load_config(config_path)
    cfg = Settings(**config.get("joint", {}))
    s = config["search"]
    lat, lon = s["center"]
    be = resolve(s.get("backend"))
    log(f"联合计算后端 {be.describe()}")
    d = config.get("dem", {})
    dem = (FlatDEM(d["flat_m"]) if "flat_m" in d else
           DEM(d.get("cache", "data/dem_cache"), zoom=d.get("zoom", 10), fallback_m=None))
    height = s.get("obs_height_m", 2.0)
    xyz = grid(lat, lon, s["half_m"], s["grid_m"], dem, height)
    events = _events(config, cfg, lat, lon)
    log(f"{len(events)} 个事件，{len(xyz)} 个位置，{len(cfg.delays)} 档共同延迟")
    info, loss, delay = solve_grid(events, xyz, (lat, lon), dem, height, cfg, be, s.get("refine_m"))
    la, lo = from_local(xyz[:, 0], xyz[:, 1], lat, lon)
    info.update(backend=be.to_dict(), settings=asdict(cfg), search=s, seconds=perf_counter()-start, cells=len(xyz))
    out = Path(config["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(dict(lat=la, lon=lo, loss=loss, delay_s=delay))
    table.nsmallest(500, "loss").to_csv(out / "ranked.csv", index=False)
    (out / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False))
    log(f"{info['status']} · {info['supported_tracks']} 架通过留出检验 · {info['reasons']}")
    return info
