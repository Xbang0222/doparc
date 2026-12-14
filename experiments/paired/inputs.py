"""Anonymise the Pathak V2 WAVs and prepare controlled same-clock two-pass files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from dopgeo.audio import load_audio
from dopgeo.geo import from_local
from dopgeo.retrieval.terrain import Terrain
from experiments.paired.continuous import RATE, write_pcm
from experiments.regional.common import save_once, sha256
from experiments.us50.cache import date
from experiments.us50.prepare import KEY_MD5, RAW_MD5, check, epoch


def read(path):
    return json.loads(path.read_bytes())


def displaced(point, index):
    if not 1 <= index <= 40:
        raise ValueError("片段编号越界")
    h = hashlib.sha256(f"paired-v1/{index:02}".encode()).digest()
    angle = 2 * np.pi * int.from_bytes(h[:8], "big") / 2**64
    return [float(v) for v in from_local(1500 * np.cos(angle), 1500 * np.sin(angle), *point)]


def dem(path, center, terrain):
    """Resample the very same z10 ground used by dopgeo onto a 30-metre EPSG:5070 grid."""
    from pyproj import Transformer

    transform = Transformer.from_crs(4326, 5070, always_xy=True)
    east, north = transform.transform(center[1], center[0])
    step = 30
    side = 361
    x0 = (round(east / step) - side // 2) * step
    y0 = (round(north / step) + side // 2) * step
    x, y = np.meshgrid(x0 + step * np.arange(side), y0 - step * np.arange(side))
    lon, lat = transform.transform(x, y, direction="INVERSE")
    heights = np.rint(10 * terrain.elevation(lat, lon))
    if not np.isfinite(heights).all() or heights.min() < 0 or heights.max() >= 65535:
        raise ValueError("地形高程越界")
    payload = heights.astype("<u2").tobytes()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError("地形缓存已变化")
    if not path.exists():
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(payload)
        tmp.replace(path)
    header = path.with_suffix(".json")
    save_once(
        header,
        dict(
            format="dp-dem-u16-v1",
            crs="EPSG:5070",
            x0=x0,
            y0=y0,
            step_m=step,
            ncols=side,
            nrows=side,
            scale_m=0.1,
            offset_m=0,
            nodata=65535,
            sources=["Terrarium z10"],
        ),
    )
    return [sha256(path), sha256(header)]


def filenames(root):
    check(root / "work/raw_flight_data.zip", RAW_MD5)
    check(root / "key.csv", KEY_MD5)
    with (root / "key.csv").open(encoding="utf-8", newline="") as f:
        points = {r["case"]: (float(r["observer_lat"]), float(r["observer_lon"])) for r in csv.DictReader(f)}
    paths = sorted(root.glob("work/raw_flight_data/*/*/*.wav"), key=epoch)
    groups = read(root / "blinded/key/mapping.json")["pairs"]
    if (
        len(paths) != 40
        or len(points) != 40
        or [p.parent.name for p in paths] != [v for group in groups for v in group]
    ):
        raise ValueError("公开录音版本不符")
    return paths, [points[p.parent.name] for p in paths]


def mix(a, b, start, stop):
    delta = round((stop - start) * RATE)
    if delta < len(a) or delta + len(b) > 1500 * RATE or date(start) != date(stop + len(b) / RATE):
        return None
    x = np.zeros(delta + len(b), dtype="<f4")
    x[: len(a)] = a
    x[delta:] = b
    return x


def build(root, out):
    files, points = filenames(root)
    s = out / "single"
    p = out / "phone"
    for folder in (s, p):
        (folder / "blind").mkdir(exist_ok=True, parents=True)
    t = Terrain(str(root / "terrain"), 10)
    local = []
    collective = []
    mapping = []
    for i, (src, point) in enumerate(zip(files, points, strict=True)):
        target = s / "blind" / f"audio_{i:02}.wav"
        if not target.exists():
            shutil.copyfile(src, target)
        wave = sha256(target)
        if wave != sha256(src):
            raise ValueError("原始录音摘要不符")
        center = displaced(point, i + 1)
        hashes = dem(target.with_suffix(".u16"), center, t)
        local.append(dict(file=target.name, epoch=epoch(src), wave=wave, center=center, terrain=hashes))
        if i % 2 == 0 or point != points[i - 1]:
            continue
        a, b = files[i - 1 : i + 1]
        x = mix(load_audio(str(a))[0], load_audio(str(b))[0], epoch(a), epoch(b))
        if x is not None:
            dest = p / "blind" / f"audio_{len(collective):02}.wav"
            write_pcm(dest, x)
            mapping.append([i - 1, i])
            collective.append(dict(file=dest.name, epoch=epoch(a), wave=sha256(dest)))
    if not collective:
        raise ValueError("没有模拟合并组")
    save_once(p / "key.json", mapping)
    for folder, jobs in ((s, local), (p, collective)):
        path = folder / "blind" / "input.json"
        save_once(path, jobs)
        print("STEP 同输入就绪", folder.name, len(jobs), sha256(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.root, args.out)
