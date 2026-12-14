"""Read Vireo's ZIP64 central directory, verify member CRCs and check AudioMoth clocks."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import struct
import wave
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly

from experiments.field.catalog import slice_bytes

SIZE = 27837466359
BASE = "https://zenodo.org/records/21246876/files/"
URL = BASE + "Vireo%20Initiative.zip?download=1"
DATES = ("20260406", "20260512", "20260609")
README_MD5 = "1ca658a21a80d0aa982f612c53810100"


def members(root, dates=DATES):
    path = root / "central.zip"
    if not path.exists():
        lo = SIZE - (2 << 20)
        buf = slice_bytes(URL, SIZE, lo, SIZE)
        with path.open("wb") as out:
            out.seek(lo)
            out.write(buf)
    if path.stat().st_size != SIZE:
        raise ValueError("ZIP64 长度不匹配")
    with ZipFile(path) as z:
        groups = []
        for f in z.infolist():
            name = Path(f.filename)
            if not re.fullmatch(r"[0-9]{8}_[0-9]{6}\.WAV", name.name, re.I) or name.stem[:8] not in dates:
                continue
            if f.compress_type != 8 or f.file_size > 4 << 20 or f.compress_size > 4 << 20:
                raise ValueError("非预期成员格式")
            groups.append(f)
    if (dates == DATES and len(groups) != 845) or not groups:
        raise ValueError("部署日文件数不一致")
    return sorted(groups, key=lambda f: f.header_offset)


def blocks(files):
    batch = []
    for f in files:
        if batch and (
            f.header_offset + f.compress_size + 2048 - batch[0].header_offset > 48 << 20
            or f.header_offset - batch[-1].header_offset - batch[-1].compress_size > 8192
        ):
            yield batch
            batch = []
        batch.append(f)
    if batch:
        yield batch


def decode(info, data, base):
    start = info.header_offset - base
    if data[start : start + 4] != b"PK\003\004":
        raise ValueError("ZIP 本地文件头异常")
    n, m = struct.unpack_from("<HH", data, start + 26)
    offset = start + 30 + n + m
    packed = data[offset : offset + info.compress_size]
    decoder = zlib.decompressobj(-15)
    raw = decoder.decompress(packed, info.file_size + 1)
    if not decoder.eof or len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
        raise ValueError("录音片段长度或 CRC 不符")
    stamp = re.search(rb"Recorded at (\d\d:\d\d:\d\d) (\d\d/\d\d/\d{4}) \(UTC\)", raw[:760])
    if not stamp:
        return "missing_clock", None
    t = datetime.strptime(" ".join(v.decode() for v in stamp.groups()), "%H:%M:%S %d/%m/%Y")
    if t.strftime("%Y%m%d_%H%M%S") != Path(info.filename).stem:
        return "different_clock", None
    with wave.open(io.BytesIO(raw)) as w:
        if (w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()) != (1440000, 48000, 1, 2):
            return "incomplete", None
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    return "complete", resample_poly(x, 1, 6).astype(np.float32)


def _cached(dest, row):
    if row.get("status") != "complete":
        return row.get("status") in {"different_clock", "incomplete", "missing_clock"}
    if not isinstance(row.get("offset"), int) or not isinstance(row.get("sha256"), str):
        return False
    path = dest / f"{row['offset']}.npy"
    try:
        x = np.load(path, allow_pickle=False, mmap_mode="r")
        return x.dtype == np.float32 and x.shape == (240000,) and hashlib.sha256(x).hexdigest() == row["sha256"]
    except (ValueError, OSError, EOFError):
        return False


def fetch(root, dates=DATES, *, workers=3):
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "README.md").exists():
        (root / "README.md").write_bytes(slice_bytes(BASE + "README.md?download=1", 2589, 0, 2589))
    if hashlib.md5((root / "README.md").read_bytes(), usedforsecurity=False).hexdigest() != README_MD5:
        raise ValueError("站点说明摘要不符")
    dest = root / "clips"
    dest.mkdir(exist_ok=True)
    catalog = members(root, dates)
    todo = list(blocks(catalog))

    def request(bundle):
        first = bundle[0].header_offset
        path = dest / f"{first}.json"
        if path.exists():
            try:
                saved = json.loads(path.read_bytes())
                keys = [(r["offset"], r["crc"]) for r in saved]
            except (ValueError, KeyError, TypeError):
                saved = None
            if saved is not None:
                if keys != [(r.header_offset, r.CRC) for r in bundle]:
                    raise ValueError("复用的 ZIP 窗口与本次任务不一致")
                if all(_cached(dest, r) for r in saved):
                    return saved, 0
        end = bundle[-1].header_offset + bundle[-1].compress_size + 2048
        data = slice_bytes(URL, SIZE, first, end)
        rows = []
        for f in bundle:
            status, x = decode(f, data, first)
            row = dict(member=f.filename, offset=f.header_offset, status=status, crc=f.CRC)
            if x is not None:
                row["sha256"] = hashlib.sha256(x.tobytes()).hexdigest()
                audio = dest / f"{f.header_offset}.npy"
                with audio.with_suffix(".tmp").open("wb") as stream:
                    np.save(stream, x)
                audio.with_suffix(".tmp").replace(audio)
            rows.append(row)
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(rows))
        tmp.replace(path)
        return rows, len(data)

    # Report work as soon as it completes. A slow range must not hide progress on others.
    started = monotonic()
    received = done = reused = 0
    ordered = [None] * len(todo)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        requests = {pool.submit(request, bundle): i for i, bundle in enumerate(todo)}
        for i, future in enumerate(as_completed(requests), 1):
            batch, size = future.result()
            ordered[requests[future]] = batch
            received += size
            done += len(batch)
            if not size:
                reused += len(batch)
            mbps = received * 8.0e-6 / max(0.001, monotonic() - started)
            print(
                f"STEP Vireo · 分块 {i}/{len(todo)} · 已读取 {done}/{len(catalog)} · 复用 {reused} · {mbps:.1f} Mbps",
                flush=True,
            )
    results = [row for batch in ordered for row in batch]
    temp = root / "inventory.partial"
    temp.write_text(json.dumps(results, indent=2))
    temp.replace(root / "inventory.json")
    print("STEP Vireo 校验完成", dict(Counter(r["status"] for r in results)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    fetch(p.parse_args().root)
