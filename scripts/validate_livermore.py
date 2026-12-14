"""Praveen Pathak, 2026, Zenodo 24075029 v2, CC BY 4.0。预测与判分分开运行。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree

import numpy as np
from scipy.interpolate import CubicSpline

from dopgeo.audio import compute_spectrogram, extract_ridge, load_audio
from dopgeo.backend import resolve
from dopgeo.dem import DEM
from dopgeo.engine import Track
from dopgeo.geo import haversine_m, to_local
from dopgeo.joint import Observation, Settings
from dopgeo.joint_run import grid, solve_grid, utc_seconds
from dopgeo.spectral import prepare_audio

RAW_MD5 = "3f41bfd6ebaaddb86bdc50ae306c4093"
KEY_MD5 = "33e249ce500f678d533150a65ec67118"
SETTINGS = Settings(delay_min_s=0, delay_max_s=0, step_s=0.125, c=340, max_range_m=25000,
                    tolerance=0.02, holdout=0.15, min_events=2, separation_m=1000, margin=0.05)


def check(path, digest):
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    if h.hexdigest() != digest:
        raise ValueError(f"数据摘要不符 {path}")


def read_track(wav):
    start = re.search(r"(\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d\.\d+Z)", wav.name)[1]
    epoch = datetime.strptime(start, "%Y-%m-%dT%H-%M-%S.%fZ").replace(tzinfo=timezone.utc).timestamp()
    xml = ElementTree.parse(next(wav.parent.glob("*.kml")))
    when = [utc_seconds(x.text) for x in xml.findall(".//{*}when")]
    coords = np.array([list(map(float, x.text.split())) for x in xml.findall(".//{*}coord")])
    if len(when) != len(coords):
        raise ValueError(wav.name)
    t, idx = np.unique(when, return_index=True)
    return epoch, wav, t, coords[idx]


def observation(entry, lat, lon, mode):
    epoch, wav, t, coords = entry
    if mode == "spectrum":
        x_audio, sr = load_audio(str(wav))
        ts = np.array([0, len(x_audio) / sr])
    elif mode == "wav":
        # 不读频率标注、人工锚点、结果表或地理标签。
        x, sr = load_audio(str(wav))
        spec = compute_spectrogram(x, sr, win_s=0.5, hop_s=0.125, fmin=60, fmax=1500)
        ts, f, _ = extract_ridge(spec, 1, spec.t[-1]-1, 60, 1500, max_slope_hz_s=32, smooth_penalty=0.8)
    else:
        with (wav.parent / "frequency_vs_time_used.csv").open() as handle:
            points = list(csv.DictReader(handle))
        ts = np.array([utc_seconds(r["time_utc"]) - epoch for r in points])
        f = np.array([float(r["frequency_hz"]) for r in points])
    if mode != "spectrum" and len(ts) < 8:
        raise ValueError(f"缺少有效的描线 {wav.name}")
    a = max(0, t.searchsorted(epoch+ts[0]-100)-2)
    b = min(len(t), t.searchsorted(epoch+ts[-1]+20)+2)
    t, coords = t[a:b], coords[a:b]
    # 把缺口外的采样剔除，不能因为预读窗口多取了几十秒就丢掉一段完整录音。
    # 若断点确实侵入了接收窗口，within_range 会按每个位置的实际传播时间拒绝外推。
    cuts = np.flatnonzero(np.diff(t) > 60) + 1
    parts = np.split(np.arange(len(t)), cuts)
    mid = epoch + (ts[0] + ts[-1]) / 2
    keep = min(parts, key=lambda ix: np.min(np.abs(t[ix] - mid)))
    t, coords = t[keep], coords[keep]
    x, y = to_local(coords[:, 1], coords[:, 0], lat, lon)
    # KML 只有位置。自然三次样条求导得到速度，时间轴仍为每秒一个点。
    spl = CubicSpline(t, np.c_[x, y, coords[:, 2]], bc_type="natural")
    tq = np.arange(np.ceil(max(epoch+ts[0]-90, t[0])), np.floor(min(t[-1], epoch+ts[-1]+5)) + 1)
    if len(tq) < 2:
        raise ValueError(f"{wav.name} 没有连续航迹")
    track = Track(tq, spl(tq), spl(tq, 1))
    name = wav.parent.name
    if mode == "spectrum":
        return prepare_audio(name, epoch, name.split("_")[0], track, x_audio, sr, SETTINGS)
    return Observation(name, epoch, ts, f, {name.split("_")[0]: track})


def solve(events, xyz, origin, terrain, be):
    info, _, _ = solve_grid(events, xyz, origin, terrain, 2, SETTINGS, be, (150, 10))
    return dict(cases=[e.name for e in events], **info["diagnostic_best"], loss=info["loss"],
                far_gap=info["far_gap"], reasons=info["reasons"], checks=info["checks"],
                coarse_loss=info["coarse_loss"])


def predict(root, out, backend, modes):
    start = perf_counter()
    check(root / "raw_flight_data.zip", RAW_MD5)
    entries = sorted(read_track(w) for w in root.glob("raw_flight_data/*/*/*.wav"))
    if len(entries) != 40:
        raise ValueError(f"需要 40 段录音，实际 {len(entries)}")
    # 搜索中心只由所有飞机在各段录音开始后 30 秒时的位置决定。
    mids = [[np.interp(epoch + 30, t, p[:, k]) for k in (1, 0)] for epoch, _, t, p in entries]
    origin = np.median(mids, axis=0)
    terrain = DEM(str(root / "terrain"), zoom=11, fallback_m=None)
    be = resolve(backend)
    print("STEP 准备搜索网格和地形", flush=True)
    xyz = grid(*origin, 12000, 100, terrain, 2)
    results = dict(dataset="10.5281/zenodo.24075029", source_md5=RAW_MD5, backend=be.to_dict(),
                   settings=asdict(SETTINGS), grid_cells=len(xyz), pairs=[])
    for mode in modes:
        print(f"STEP {mode} 提取 40 段独立录音", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            events = list(pool.map(lambda x, m=mode: observation(x, *origin, m), entries))
        for i in range(0, 40, 2):
            pair = events[i:i+2]
            result = solve(pair, xyz, origin, terrain, be)
            result.update(mode=mode, pair=i//2+1)
            results["pairs"].append(result)
            print(f"STEP {mode} {i//2+1}/20 · 已锁定 {len(results['pairs'])}/{20 * len(modes)} 组预测", flush=True)
    results["seconds"] = perf_counter() - start
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.json").open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
    print(f"STEP {len(results['pairs'])} 组预测已冻结，等待独立判分", flush=True)


def score(key, out):
    # 此处是唯一读录音点坐标的代码。跨点配对记为负例，不悄悄删掉。
    check(key, KEY_MD5)
    with key.open() as handle:
        truth = {r["case"]: (float(r["observer_lat"]), float(r["observer_lon"])) for r in csv.DictReader(handle)}
    content = (out / "predictions.json").read_bytes()
    results = json.loads(content)
    rows = []
    for pair in results["pairs"]:
        a, b = (truth[k] for k in pair["cases"])
        same = a == b
        error = float(haversine_m(*a, pair["lat"], pair["lon"])) if same else None
        rows.append(dict(mode=pair["mode"], pair=pair["pair"], cases=pair["cases"], same_site=same,
                         candidate=not pair["reasons"], reasons=pair["reasons"], error_m=error,
                         supported=sum(int(r["supported"]) for r in pair["checks"])))
    result = dict(dataset=results["dataset"], source_md5=RAW_MD5,
                  predictions_sha256=hashlib.sha256(content).hexdigest(),
                  sites=len(set(truth.values())), seconds=results["seconds"], metrics={}, rows=rows)
    for mode in sorted({r["mode"] for r in rows}):
        subset = [r for r in rows if r["mode"] == mode]
        same = [r for r in subset if r["same_site"]]
        accepted = [r for r in same if r["candidate"]]
        def metrics(group):
            err = [r["error_m"] for r in group]
            return dict(n=len(err), median_m=float(np.median(err)) if err else None,
                        p90_m=float(np.percentile(err, 90)) if err else None,
                        within_250m=sum(x <= 250 for x in err), within_1km=sum(x <= 1000 for x in err))
        result["metrics"][mode] = dict(all_same=metrics(same), accepted_same=metrics(accepted),
                                       mixed=len(subset)-len(same),
                                       accepted_mixed=sum(r["candidate"] for r in subset if not r["same_site"]))
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["predict", "score"])
    parser.add_argument("data", type=Path, help="predict 传解压目录，score 传答案 CSV")
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", default="gpu", choices=["cpu", "gpu", "auto"])
    parser.add_argument("--modes", nargs="+", choices=["spectrum", "wav", "csv"], default=["wav", "csv"])
    args = parser.parse_args()
    if args.command == "predict":
        predict(args.data, args.out, args.backend, args.modes)
    else:
        score(args.data, args.out)
