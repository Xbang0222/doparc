"""Match 10-minute forest extracts to the publisher's minute metadata, then screen once."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import soundfile as sf
from scipy.signal import resample_poly

from dopgeo.screening import SR, Detector
from experiments.field.catalog import REVISION, metadata
from experiments.regional.common import prepare, select, sha256

DAYS = ("2023-05-30", "2023-06-01", "2023-06-02", "2023-06-09", "2023-06-13", "2023-06-15", "2023-06-21", "2023-06-23")
FILES = {
    "recording_metadata.csv": "6d2a0f9efe964ffd3a492144bb9e9fb3",
    "DatasetACAD_Recordings.zip": "113d959eb38b6816147c192dc6ddf14c",
    "DatasetSIMR_Recordings.zip": "1f4da72e8ba4c89ba73c38d0da2ecca5",
}


def verify(path):
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            md5.update(chunk)
    if md5.hexdigest() != FILES[path.name]:
        raise ValueError("原始文件校验失败 " + path.name)


def recordings(root):
    path = root / "recording_metadata.csv"
    verify(path)
    with path.open(encoding="utf-8-sig") as stream:
        meta = {r["Recording_FileName"]: r for r in csv.DictReader(stream)}
    eligible = [r for r in metadata(root, "recordings.csv") if r["source"].startswith("Eastern North America forest")]
    c = Counter(r["utc_start"][:10] for r in eligible)
    if sorted(sorted(c, key=lambda d: (-c[d], d))[:8]) != list(DAYS):
        raise ValueError("预定的八个日期与目录不符")
    data = defaultdict(list)
    for r in eligible:
        if r["utc_start"][:10] not in DAYS:
            continue
        f = r["source_recording_id"]
        source = meta[f]
        if r["audio_licence"].lower() != "cc-by-4.0" or source["Dataset_ID"] not in ("DatasetACAD", "DatasetSIMR"):
            raise ValueError("录音许可或来源有变")
        stamp = source["Date"].replace("-", "") + source["Time"].zfill(4)
        t = datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=ZoneInfo("America/New_York"), second=30)
        if t.timestamp() != datetime.fromisoformat(r["utc_start"].replace("Z", "+00:00")).timestamp():
            raise ValueError("发布方时间与目录换算不一致")
        point = (float(r["public_latitude"]), float(r["public_longitude"]))
        data[point].append((t.timestamp(), r["recording_id"], f, source["Dataset_ID"], point))
    pairs = []
    for entries in data.values():
        rows = sorted(entries)
        pairs.extend(zip(rows[::2], rows[1::2], strict=False))
    pairs.sort(key=lambda p: (p[0][0], p[1][0], p[0][1], p[1][1]))
    if len(pairs) != 52 or sum(map(len, data.values())) != 118 or sum(len(v) >= 2 for v in data.values()) != 20:
        raise ValueError("配对数或站点数与协议不符")
    return pairs, eligible[0]["credit"]


@lru_cache(maxsize=2)
def archive(path):
    z = ZipFile(path)
    members = {
        Path(f.filename).name: f for f in z.infolist() if not f.is_dir() and not Path(f.filename).name.startswith(".")
    }
    return z, members


def crop(item):
    root, model, entry = item
    t, _, f, dataset, point = entry
    z, files = archive(root / (dataset + "_Recordings.zip"))
    content = z.read(files[f])
    x, sr = sf.read(io.BytesIO(content), dtype="float32")
    # Editors sometimes export an inclusive end sample. Use [0,600s).
    if len(x) not in (600 * sr, 600 * sr + 1) or x.ndim not in (1, 2):
        raise ValueError("源录音不是完整十分钟")
    excess = len(x) - 600 * sr
    x = x[: 600 * sr]
    if x.ndim == 2:
        x = x.mean(axis=1)
    divisor = math.gcd(sr, SR)
    x = resample_poly(x, SR // divisor, sr // divisor)
    window, meta = select(x, model)
    return (
        point,
        t + meta["start"] / SR,
        window,
        dict(meta, original_sha256=hashlib.sha256(content).hexdigest(), source_sr=sr, extra_endpoint_samples=excess),
    )


def build(root, model, workers):
    pairs, credit = recordings(root)
    print("STEP 已核实原始时钟与 52 对录音", flush=True)
    for name in FILES:
        if name.endswith(".zip"):
            verify(root / name)
            print("STEP 压缩包 MD5 通过", name, flush=True)
    detector = Detector.load(model)
    jobs = [(root, detector, e) for pair in pairs for e in pair]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(crop, jobs), 1):
            results.append(row)
            print(f"STEP 森林录音自动选段 {i}/{len(jobs)}", flush=True)
    prepare(
        root,
        list(zip(results[::2], results[1::2], strict=True)),
        credits=credit + " · CC BY 4.0 · 10.5281/zenodo.20038954",
        extra=dict(
            index_revision=REVISION,
            dates=DAYS,
            sites=20,
            total=118,
            unused=14,
            original_md5=FILES,
            detector_sha256=sha256(model),
            conversion="30 s excerpt, resampled to 8 kHz mono",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    if a.check_only:
        print("STEP 已核对公开时钟", len(recordings(a.root)[0]))
    else:
        build(a.root, a.model, a.workers)
