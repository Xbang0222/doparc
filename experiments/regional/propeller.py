"""Prospective conditional pairs at public acoustic monitors, kept separate from ambient tests."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import itertools
import json
import re
import struct
import tarfile
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

from dopgeo.geo import haversine_m
from experiments.field.audio import RATE, extract, layout, pcm_chunks
from experiments.field.catalog import REVISION, metadata, slice_bytes
from experiments.regional.arctic import stats
from experiments.regional.common import prepare, save_once, sha256

PASS_SHA = "7f4b4fa1adf0fea7b8a31dfd9bc2a5dcc8d075ecfc7f75b37b525ef788daa257"
V2_SHA = "eff6e1794dd9972600b5df906140f7547e56ebf952ddad4f3761f225c14bde0a"
TARGET = 16
LENGTH = 180


def read(p):
    return json.loads(p.read_bytes())


def make_passes(meta, labels, pointer):
    """Rebuild only the five required dates. Check every compressed payload before use."""
    if sha256(pointer) != V2_SHA:
        raise ValueError("非约定的过飞目录")
    v = read(pointer)
    selected = []
    with tarfile.open(labels) as tf:
        for day in range(5, 10):
            name = f"labels/2024-04-0{day}.passes.jsonl.gz"
            z = tf.extractfile(name).read()
            if hashlib.sha256(z).hexdigest() != v["files"][name]["sha256"]:
                raise ValueError("过飞记录摘要不一致")
            for line in gzip.decompress(z).splitlines():
                if b"eclipse-soundscapes" not in line:
                    continue
                r = json.loads(line)
                if r["source"] != "eclipse-soundscapes" or r["slant_distance_m"] > 2700:
                    continue
                stamp = r["recording_id"].split("_", 1)[1]
                start = datetime.strptime(stamp, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
                r["delta"] = (utc(r["closest_approach_utc"]) - start).total_seconds()
                selected.append(r)
    data = json.dumps(selected).encode()
    if hashlib.sha256(data).hexdigest() != PASS_SHA:
        raise ValueError("重建的过飞表与固定版本不同")
    (meta / "possible.json").write_bytes(data)


def records(meta):
    """Cache the public metadata only. Keep all unredacted descriptive fields outside Git."""
    output = meta / "records.json"
    if output.exists():
        return read(output)
    pages = {}
    page = 1
    while True:
        path = meta / f"e{page:02}.json"
        if not path.exists():
            url = f"https://zenodo.org/api/records?communities=eclipsesoundscapes&size=25&page={page}&sort=oldest"
            time.sleep(3)
            request = Request(url, headers={"Accept": "application/json", "Accept-Encoding": "identity"})
            with urlopen(request, timeout=60) as response:
                data = response.read()
            json.loads(data)
            path.write_bytes(data)
        info = read(path)["hits"]
        if not info["hits"]:
            break
        pages.update({str(r["id"]): r for r in info["hits"]})
        if page * 25 >= info["total"]:
            if len(pages) != info["total"]:
                raise ValueError("分页期间站点目录有变化，不能混用")
            break
        page += 1
    save_once(output, pages)
    return pages


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def parse(rec):
    md = rec["metadata"]
    m = re.search(r"ESID\s*#?\s*(\d+)", md["title"], re.I)
    if not m or "Solar Eclipse" not in md["title"] or md.get("license", {}).get("id") != "cc-by-4.0":
        return None
    text = html.unescape(re.sub(r"<[^>]+>", " ", md["description"])).replace("\xa0", " ")
    la = re.search(r"Latitude:\s*(-?\d+(?:\.\d+)?)", text)
    lo = re.search(r"Longitude:\s*(-?\d+(?:\.\d+)?)", text)
    setting = re.search(
        r"Time & Date Settings:\s*(.+?)\s*(?:\(More information|Data Collector Start|Included Data)", text, re.S
    )
    if not la or not lo or not setting or "chime" not in setting.group(1).lower():
        return None
    point = (float(la[1]), float(lo[1]))
    if not 23 <= point[0] <= 50.5 or not -126 <= point[1] <= -65.5:
        return None
    return dict(
        site=str(int(m[1])),
        point=point,
        record=str(rec["id"]),
        created=rec["created"],
        doi=rec["doi"],
        credit="; ".join(c["name"] for c in md["creators"]),
    )


def eligible(row):
    return (
        row["ground_status"] is False
        and row["aircraft_category"] in ("L1P", "L2P", "L1T", "L2T")
        and 25 <= (row["ground_speed_m_s"] or 0) <= 145
        and 0 < row["slant_distance_m"] <= 1500
        and 100 <= row["delta"] <= 7200
        and 1 <= utc(row["closest_approach_utc"]).hour <= 21
    )


def combinations(rows):
    for a, b in itertools.combinations(sorted(rows, key=lambda r: (r["closest_approach_utc"], r["pass_id"])), 2):
        if a["aircraft_hash"] == b["aircraft_hash"]:
            continue
        ta, tb = [utc(r["closest_approach_utc"]) for r in (a, b)]
        if ta.date() != tb.date() or (tb - ta).total_seconds() < 240:
            continue
        d = [r["slant_distance_m"] for r in (a, b)]
        yield (
            (max(d), sum(d), max(a["delta"], b["delta"]), ta.timestamp(), tb.timestamp(), a["pass_id"], b["pass_id"]),
            (a, b),
        )


def nearby(point, points):
    return any(float(haversine_m(*point, *p)) < 2000 for p in points)


def candidates(meta, recs):
    if sha256(meta / "possible.json") != PASS_SHA:
        raise ValueError("过飞记录版本不同")
    old = [r for r in metadata(meta, "recordings.csv") if r["source"] == "Eclipse Soundscapes (Zenodo)"]
    used = {r["source_url"].rstrip("/").split("/")[-1] for r in old}
    known = {(float(r["public_latitude"]), float(r["public_longitude"])) for r in old}
    sites = {}
    for item in recs.values():
        s = parse(item)
        if not s or s["record"] in used or nearby(s["point"], known):
            continue
        if s["site"] not in sites or s["created"] > sites[s["site"]]["created"]:
            sites[s["site"]] = s
    by_site = defaultdict(list)
    for r in read(meta / "possible.json"):
        site = str(int(r["recording_id"].split("_")[0][3:]))
        if site in sites and eligible(r):
            by_site[site].append(r)
    todo = []
    for s, rows in by_site.items():
        for key, pair in combinations(rows):
            todo.append((key, sites[s], pair))
    return sorted(todo, key=lambda x: x[0])


def address(f):
    size = int(f["size"])
    url = f["links"]["self"]
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc != "zenodo.org" or not parts.path.startswith("/api/records/"):
        raise ValueError("非预期文件地址")
    return dict(size=size, url=url.replace("/api/", "/").replace("/content", "?download=1"))


def members(f, meta):
    asset = address(f)
    size = asset["size"]
    pos = max(0, size - (2 << 20))
    tail = meta / ("tail-" + hashlib.sha256(asset["url"].encode()).hexdigest())
    if not tail.exists():
        tail.write_bytes(slice_bytes(asset["url"], size, pos, size))
    if tail.stat().st_size != size - pos:
        raise ValueError("目录缓存截断")
    with tempfile.TemporaryFile() as fp:
        fp.seek(pos)
        fp.write(tail.read_bytes())
        fp.seek(0)
        with ZipFile(fp) as z:
            return {Path(m.filename).name.upper(): m for m in z.infolist() if not m.is_dir()}


def locate(meta, rec, r):
    stamp = r["recording_id"].split("_", 1)[1]
    variants = (stamp + ".WAV", stamp + "T.WAV")
    offset = round((r["delta"] + r["slant_distance_m"] / 340 - LENGTH / 2) * RATE) / RATE
    start = utc(r["closest_approach_utc"]).timestamp() - r["delta"]
    day = stamp[:8]

    def priority(f):
        digits = "".join(re.findall(r"\d", f["key"]))
        return (day not in digits, f["key"])

    for f in sorted(rec["files"], key=priority):
        if f["key"].upper() in variants:
            asset = address(f)
            return dict(
                **asset,
                member=f["key"],
                method=0,
                base=0,
                direct=True,
                offset_s=offset,
                duration_s=LENGTH,
                epoch=start + offset,
                slant=r["slant_distance_m"],
            )
        if not f["key"].lower().endswith(".zip") or f["size"] < 1000000:
            continue
        items = members(f, meta)
        info = next((items[v] for v in variants if v in items), None)
        if info is None or info.compress_type not in (0, 8):
            continue
        # A conservative length check before any samples are scored. Recheck in RIFF.
        if info.file_size < 488 + (offset + LENGTH) * 2 * 48000:
            continue
        return dict(
            **address(f),
            member=info.filename,
            base=info.header_offset,
            method=info.compress_type,
            uncompressed=info.file_size,
            compressed=info.compress_size,
            direct=False,
            offset_s=offset,
            duration_s=LENGTH,
            epoch=start + offset,
            slant=r["slant_distance_m"],
        )
    return None


def schedule(root):
    meta = root / "meta"
    recs = records(meta)
    todo = candidates(meta, recs)
    print(f"STEP 新录音候选 · {len(todo)} 对 · {len({v[1]['site'] for v in todo})} 台设备", flush=True)
    chosen = []
    located = {}
    for _, site, pair in todo:
        if nearby(site["point"], [r["point"] for r in chosen]):
            continue
        windows = []
        for r in pair:
            if r["pass_id"] not in located:
                located[r["pass_id"]] = locate(meta, recs[site["record"]], r)
            if not located[r["pass_id"]]:
                break
            windows.append(located[r["pass_id"]])
        if len(windows) != 2:
            continue
        chosen.append(dict(**site, windows=windows))
        print(f"STEP 新录音可用 · {len(chosen)}/{TARGET}", flush=True)
        if len(chosen) == TARGET:
            break
    if not chosen:
        raise ValueError("无可用站点")
    save_once(root / "selection.json", chosen)
    print(f"STEP 目录已冻结 · {len(chosen)} 个站点", flush=True)


def stored(asset, first, windows, *, get=None):
    """Read only the PCM ranges of an uncompressed member. No writes to ZIP member paths."""
    get = get or slice_bytes
    pos = first["base"]
    size = asset["size"]
    url = asset["url"]
    if not first["direct"]:
        local = get(url, size, pos, min(size, pos + 131100))
        if local[:4] != b"PK\x03\x04":
            raise ValueError("无法读取 ZIP 成员")
        flags, method = struct.unpack_from("<HH", local, 6)
        n, extra = struct.unpack_from("<HH", local, 26)
        if flags & 1 or method or local[30 : 30 + n].decode("utf-8" if flags & 2048 else "cp437") != first["member"]:
            raise ValueError("未压缩成员名或方法不正确")
        pos += 30 + n + extra
    prefix = get(url, size, pos, pos + 65536)
    rate, channels, spans = layout(prefix, windows)
    for (a, b), window in zip(spans, windows, strict=True):
        if b - a > 256 << 20 or (not first["direct"] and b > first["uncompressed"]):
            raise ValueError("窗口超过成员大小")
        body = b"".join(get(url, size, pos + x, pos + min(b, x + (32 << 20))) for x in range(a, b, 32 << 20))
        # Build a minimal PCM container for the same resampler, not an exported recording.
        import io
        import wave

        source = io.BytesIO()
        with wave.open(source, "wb") as wav:
            wav.setnchannels(channels)
            wav.setframerate(rate)
            wav.setsampwidth(2)
            wav.writeframes(body)
        yield from extract(iter([source.getvalue()]), [dict(offset_s=0, duration_s=window["duration_s"])])


def packet(root, group, *, get=None):
    windows = [entry for _, entry in group]
    first = windows[0]
    asset = {k: first[k] for k in ("size", "url")}
    if first["method"] == 8:
        samples = extract(pcm_chunks(asset, first, fetch=get), windows)
    else:
        samples = stored(asset, first, windows, get=get)
    for (number, _), (x, info) in zip(group, samples, strict=True):
        dest = root / "clips" / f"clip_{number:02}.npz"
        if len(x) != LENGTH * RATE or not np.isfinite(x).all():
            raise ValueError("输出窗口无效")
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, x=x, info=json.dumps(info, sort_keys=True))
        tmp.replace(dest)
    return len(group)


def fetch(root, workers=5, part=0, parts=1):
    chosen = read(root / "selection.json")
    (root / "clips").mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    if not 0 <= part < parts:
        raise ValueError("分片范围有误")
    done = 0
    failed = []
    used = {}
    for w in (w for site in chosen for w in site["windows"]):
        marker = (w["url"], w["base"])
        used.setdefault(marker, len(used) % parts)
    total = 0
    for i, entry in enumerate(w for site in chosen for w in site["windows"]):
        if used[entry["url"], entry["base"]] != part:
            continue
        total += 1
        dest = root / "clips" / f"clip_{i:02}.npz"
        if dest.exists():
            with np.load(dest, allow_pickle=False) as z:
                if hashlib.sha256(z["x"].tobytes()).hexdigest() != json.loads(str(z["info"]))["query_sha256"]:
                    raise ValueError("缓存内容发生变化")
            done += 1
            continue
        groups[entry["url"], entry["base"]].append((i, entry))
    start = time.monotonic()
    received = 0
    lock = Lock()

    def report():
        elapsed = time.monotonic() - start
        print(
            f"STEP 近飞窗口 · {done}/{total} · 已读 {received / 2**20:.1f} MiB · 失败 {len(failed)} · {elapsed:.1f} s",
            flush=True,
        )

    def get(*args):
        nonlocal received
        payload = slice_bytes(*args)
        with lock:
            received += len(payload)
            report()
        return payload

    report()
    ordered = sorted(groups.values(), key=lambda g: -max(w["offset_s"] for _, w in g))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(packet, root, g, get=get): [i for i, _ in g] for g in ordered}
        for job in as_completed(jobs):
            try:
                count = job.result()
                with lock:
                    done += count
            except Exception as ex:
                with lock:
                    failed.extend(jobs[job])
                print("STEP 读取失败", jobs[job], type(ex).__name__, flush=True)
            with lock:
                report()
    if failed:
        raise RuntimeError("核对缺失窗口后重试 " + str(sorted(failed)))
    print("STEP 近距离录音齐备", flush=True)


def select_windows(x):
    if x.shape != (180 * RATE,):
        raise ValueError("需要完整三分钟片段")
    views = [(off, stats(x[off * RATE : (off + 60) * RATE])) for off in range(0, 121, 15)]
    middle = views[4]
    best = min(views, key=lambda v: (-v[1]["curve_quality"], -v[1]["quality"], v[0]))
    return middle, best


def select_one(job):
    path, site, w = job
    with np.load(path, allow_pickle=False) as z:
        x = z["x"]
        info = json.loads(str(z["info"]))
    if hashlib.sha256(x.tobytes()).hexdigest() != info["query_sha256"]:
        raise ValueError("音频校验失败")
    point = tuple(site["point"])
    rows = []
    for offset, meta in select_windows(x):
        snippet = x[offset * RATE : (offset + 60) * RATE].copy()
        rows.append((point, w["epoch"] + offset, snippet, dict(meta, start_s=offset, original=info["query_sha256"])))
    return rows


def select_all(root, workers):
    from concurrent.futures import ProcessPoolExecutor

    chosen = read(root / "selection.json")
    if len(chosen) != TARGET:
        raise ValueError("站点数与预期不符，需单列缺失项")
    jobs = [
        (root / "clips" / f"clip_{i * 2 + j:02}.npz", site, w)
        for i, site in enumerate(chosen)
        for j, w in enumerate(site["windows"])
    ]
    waves = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(select_one, jobs), 1):
            waves.append(row)
            print(f"STEP 远近过飞选段 · {i}/{len(jobs)}", flush=True)
    sets = [[waves[i][m], waves[i + 1][m]] for m in (0, 1) for i in range(0, len(waves), 2)]
    credits = sorted([dict(doi=r["doi"], creators=r["credit"]) for r in chosen], key=lambda r: r["doi"])
    prepare(
        root,
        sets,
        seconds=60,
        credits="Eclipse Soundscapes · CC BY 4.0 · resampled excerpts for research",
        extra=dict(
            index_revision=REVISION,
            source_credits=credits,
            selection_sha256=sha256(root / "selection.json"),
            sites=len(chosen),
            conditional=True,
            labels="proximity only",
            sampling="60 s of 180 s at 8 kHz",
            files=len({(w["url"], w["member"]) for r in chosen for w in r["windows"]}),
            reused=sum(a[0][3]["waveform_sha256"] == a[1][3]["waveform_sha256"] for a in waves),
            proximity_sha256=PASS_SHA,
            near_km=1.5,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("passes", "schedule", "fetch", "select"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--pointer", type=Path)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    a = parser.parse_args()
    (a.root / "meta").mkdir(exist_ok=True, parents=True)
    if a.action == "passes":
        if not (a.labels and a.pointer):
            parser.error("缺少过飞目录及摘要")
        make_passes(a.root / "meta", a.labels, a.pointer)
    elif a.action == "schedule":
        schedule(a.root)
    elif a.action == "fetch":
        fetch(a.root, a.workers, a.part, a.parts)
    else:
        select_all(a.root, a.workers)
