"""A separate, fixed field test on the Dalton public acoustic monitoring dataset.

Keep forecast inputs independent of station coordinates. The diagnostic schedule
conditions on proximity labels and is deliberately scored separately.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np

from dopgeo.audio import load_audio
from dopgeo.joint import Settings
from dopgeo.screening import SR, Detector
from dopgeo.spectral import audio_frames
from dopgeo.tones import survey
from experiments.regional.common import prepare, save_once, select, sha256

BASE = "https://arcticdata.io/data/10.18739/A27S7HV48/"
CREDIT = "Brinkman, Coban and Boelman · Arctic soundscapes · doi:10.18739/A27S7HV48 · CC0"
DAYS = tuple(f"2024-09-{i:02}" for i in range(2, 13))
ZONE = ZoneInfo("America/Anchorage")


def schedule(meta):
    entries = []
    with (meta / "arctic.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["region"], r["location"], r["year"]) != ("dalton", "01", "2024"):
                continue
            clock = datetime.fromisoformat(r["recording_datetime_local_start"])
            if (
                clock.tzinfo is not None
                or clock.replace(tzinfo=ZONE, fold=0).utcoffset() != clock.replace(tzinfo=ZONE, fold=1).utcoffset()
            ):
                raise ValueError("设备时钟不明确")
            utc = clock.replace(tzinfo=ZONE).astimezone(timezone.utc)
            d = utc.date().isoformat()
            if d not in DAYS:
                continue
            path = PurePosixPath(r["relative_filepath"].removeprefix("real/"))
            if path.is_absolute() or ".." in path.parts or path.name != r["filename"]:
                raise ValueError("原始路径错误")
            rid = f"ARCT_{r['region']}_{r['location']}_{path.stem}"
            entries.append(
                dict(
                    id=rid,
                    day=d,
                    epoch=utc.timestamp(),
                    url=BASE + quote(str(path)),
                    size=int(r["filesize_bytes"]),
                    duration=float(r["duration_s"]),
                )
            )
    entries.sort(key=lambda e: (e["epoch"], e["id"]))
    if len(entries) != 188 or len({e["epoch"] for e in entries}) != len(entries):
        raise ValueError("与预先核实的目录有出入")
    if any(a["epoch"] + a["duration"] > b["epoch"] + 0.1 for a, b in zip(entries, entries[1:])):
        raise ValueError("设备录音重合")
    return entries


def get_one(clips, entry):
    dest = clips / (entry["id"] + ".wav")
    total = entry["size"]
    if not 0 < total <= 64 << 20:
        raise ValueError("录音体积异常")
    if dest.exists():
        if dest.stat().st_size != total:
            raise ValueError("已存储文件大小有变")
        return sha256(dest)
    tmp = dest.with_suffix(".partial")
    for i in range(5):
        try:
            req = Request(entry["url"], headers={"Accept-Encoding": "identity"})
            with urlopen(req, timeout=75) as response:
                if response.status != 200 or urlsplit(response.url).scheme != "https":
                    raise ValueError("非完整媒体")
                data = response.read(total + 1)
            if len(data) != total or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
                raise ValueError("不是完整的 WAV 录音")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return hashlib.sha256(data).hexdigest()
        except (OSError, ValueError) as err:
            if i == 4:
                raise RuntimeError(f"录音未能下载 {entry['id']}") from err
            time.sleep(2**i)
    raise AssertionError


def fetch(meta, root, workers):
    entries = schedule(meta)
    clips = root / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    save_once(root / "original-entries.json", entries)
    done = {}
    bad = []
    size = 0
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(5, workers)) as pool:
        futures = {pool.submit(get_one, clips, e): e for e in entries}
        for job in as_completed(futures):
            e = futures[job]
            try:
                done[e["id"]] = job.result()
                size += e["size"]
            except RuntimeError:
                bad.append(e["id"])
            if len(done) % 4 == 0 or len(done) + len(bad) == len(entries):
                print(
                    f"STEP 阿拉斯加 · 已读取 {len(done)}/{len(entries)} · 失败 {len(bad)} · {size / 1e9:.2f} GB",
                    flush=True,
                )
    if bad:
        raise ValueError(f"{len(bad)} 个下载失败，保留原计划等待重试")
    save_once(root / "original-sha256.json", done)
    print(f"STEP 北极原始录音已核对 · 消耗 {time.monotonic() - t:.1f} 秒", flush=True)


META_SHA = "a773687af3b4a62e11fa2f66d9c5f9885353b727c889993b774f47f5a6bb5927"
SITES_SHA = "d1b437b187efc82893e4751971f03cf54f552578aa4237f7c5451bedf1fa4f88"
PASSES_SHA = "884f2f44a80aa32f5b18f34e94b25310b8835a1de0f5bf653ac4f2d5754481a0"


def read(path):
    return json.loads(path.read_bytes())


def stats(x):
    cfg = Settings(c=340, max_range_m=25000, delay_max_s=0)
    train, _ = audio_frames("screen", x, SR, cfg)
    _, info = survey(train, c=cfg.c)[0]
    return dict(
        curve_quality=info["curve_quality"],
        quality=info["quality"],
        detected=info["curve_quality"] >= 2,
        waveform_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
    )


def analyze_file(item):
    root, e, model, checksum = item
    path = root / "clips" / (e["id"] + ".wav")
    if sha256(path) != checksum:
        raise ValueError("原始录音发生变化")
    x, sr = load_audio(str(path))
    if abs(len(x) / sr - e["duration"]) > 0.02 or sr != SR:
        raise ValueError("录音时长或采样率不一致")
    _, a = select(x, Detector.load(model))
    stride = 30 * sr
    windows = [dict(start=i, **stats(x[i : i + stride])) for i in range(0, len(x) - stride + 1, stride)]
    best = min(windows, key=lambda w: (-w["curve_quality"], -w["quality"], w["start"]))
    return dict(classifier=a, curve=best, windows=len(windows))


def centre(e, nearby, length):
    closest = min(nearby, key=lambda p: (p["slant_distance_m"], p["closest_approach_utc"]))
    overhead = datetime.fromisoformat(closest["closest_approach_utc"].replace("Z", "+00:00"))
    arrival = overhead.timestamp() + closest["slant_distance_m"] / 340.0
    return int(np.clip(round((arrival - e["epoch"] - 15) * SR), 0, length - 30 * SR))


def selection(meta, root, model, workers):
    entries = schedule(meta)
    if sha256(meta / "arctic.csv") != META_SHA or read(root / "original-entries.json") != entries:
        raise ValueError("录音目录与下载清单不一致")
    checks = read(root / "original-sha256.json")
    if set(checks) != {e["id"] for e in entries}:
        raise ValueError("录音未收齐")
    dest = root / "blind-choices.json"
    if not dest.exists():
        choices = {}
        jobs = [(root, e, model, checks[e["id"]]) for e in entries]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (e, r) in enumerate(zip(entries, pool.map(analyze_file, jobs), strict=True), 1):
                choices[e["id"]] = r
                if i % 5 == 0 or i == len(entries):
                    print(f"STEP 北极纯音频选段 · {i}/{len(entries)}", flush=True)
        save_once(dest, dict(choices=choices, source=sha256(root / "original-sha256.json"), model=sha256(model)))
    doc = read(dest)
    if doc["source"] != sha256(root / "original-sha256.json") or doc["model"] != sha256(model):
        raise ValueError("缓存输入或检测器版本变化")
    choices = doc["choices"]
    days = defaultdict(list)
    for e in entries:
        days[e["day"]].append(e)

    def make(e, method, nearby=None):
        x, sr = load_audio(str(root / "clips" / (e["id"] + ".wav")))
        if method == "assisted":
            offset = centre(e, nearby, len(x))
            info = dict(start=offset, **stats(x[offset : offset + 30 * sr]))
        else:
            info = choices[e["id"]][method]
            offset = info["start"]
        data = x[offset : offset + 30 * sr]
        if len(data) != 30 * sr or hashlib.sha256(data.tobytes()).hexdigest() != info["waveform_sha256"]:
            raise ValueError("窗口内容不一致")
        return "fixed", e["epoch"] + offset / sr, data, dict(info, original_sha256=checks[e["id"]])

    def rank(e, method):
        w = choices[e["id"]][method]
        return (
            (-w["consecutive"], -w["peak"], e["epoch"])
            if method == "classifier"
            else (-w["curve_quality"], -w["quality"], e["epoch"] + w["start"] / SR)
        )

    pairs = []
    for method in ("classifier", "curve"):
        for d in DAYS:
            selected = sorted(days[d], key=lambda e: rank(e, method))[:2]
            pairs.append([make(e, method) for e in sorted(selected, key=lambda r: r["epoch"])])
    save_once(root / "daily-selection.json", [[x[3]["waveform_sha256"] for x in pair] for pair in pairs])
    # Only the following diagnostic comparison may access the external pass catalogue.
    passes = load_passes(meta)
    paired = []
    count = 0
    for d in DAYS:
        subset = [e for e in days[d] if e["id"] in passes]
        count += len(subset)
        paired.extend([subset[i : i + 2] for i in range(0, len(subset) - 1, 2)])
    if count != 123 or len(paired) != 59:
        raise ValueError("辅助对照目录与预登记数量不一致")
    for method in ("curve", "assisted"):
        for i, pair in enumerate(paired, 1):
            pairs.append([make(e, method, passes[e["id"]]) for e in pair])
            if i % 10 == 0:
                print(f"STEP 北极选段对照 · {method} · {i}/59", flush=True)
    prepare(
        root,
        pairs,
        credits=CREDIT,
        defer_reference=True,
        extra=dict(
            catalogue_sha256=META_SHA,
            detector=sha256(model),
            utc_days=DAYS,
            total=len(entries),
            stations=1,
            clock="local civil time inferred, DST and synchronization unconfirmed",
            selected_without_reference=sha256(dest),
            waves=sha256(root / "original-sha256.json"),
            candidate_files=count,
            conditional_pairs=len(paired),
            passes=PASSES_SHA,
            conditional_source="nyu-kr/aircraftwitness v2-20261105T1126 · proximity only",
        ),
    )


def load_passes(meta):
    import gzip
    import tarfile
    from collections import defaultdict

    archive = meta / "aircraftwitness-v2-20261105T1126-passes.tar"
    if sha256(archive) != PASSES_SHA:
        raise ValueError("公开目录摘要不符")
    results = defaultdict(list)
    with tarfile.open(archive, "r") as f:
        for member in f:
            if (
                not member.isfile()
                or not member.name.endswith(".passes.jsonl.gz")
                or member.name.split("/")[-1][:10] not in DAYS + ("2024-09-13",)
            ):
                continue
            for line in gzip.decompress(f.extractfile(member).read()).splitlines():
                if b"ARCT_dalton_01_" in line:
                    row = json.loads(line)
                    if row["source"] == "arctic-soundscapes":
                        results[row["recording_id"]].append(row)
    return results


def unlock(meta, root, *, name="arctic"):
    from experiments.regional.grade_external import fingerprint

    if fingerprint(root, name) != read(root / "predictions/sha256.json"):
        raise ValueError("尚未封存")
    if sha256(meta / "arctic_sites.csv") != SITES_SHA:
        raise ValueError("点位表摘要不符")
    with (meta / "arctic_sites.csv").open() as f:
        sites = [
            (float(r["latitude_dd"]), float(r["longitude_dd"]))
            for r in csv.DictReader(f)
            if (r["region"], r["location"]) == ("dalton", "01")
        ]
    if len(sites) != 1:
        raise ValueError("站点不唯一")
    save_once(root / "key/reference.json", sites * len(read(root / "input/queries.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "select", "unlock"))
    parser.add_argument("meta", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    if a.action == "fetch":
        fetch(a.meta, a.root, a.workers)
    elif a.action == "select":
        selection(a.meta, a.root, a.model, a.workers)
    else:
        unlock(a.meta, a.root)
