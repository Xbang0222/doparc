"""Range-decode the exact Eclipse Soundscapes windows, not the entire recording archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import struct
import wave
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from experiments.field.catalog import slice_bytes

RATE = 8000


def heading(blob, first):
    if len(blob) < 30 or blob[:4] != b"PK\x03\x04":
        raise ValueError("ZIP 成员头部错误")
    flags, method = struct.unpack_from("<HH", blob, 6)
    fname, extra = struct.unpack_from("<HH", blob, 26)
    encoding = "utf-8" if flags & 0x800 else "cp437"
    if (
        flags & 1
        or method != 8
        or method != first["method"]
        or blob[30 : 30 + fname].decode(encoding) != first["member"]
    ):
        raise ValueError("ZIP 文件名或压缩方式不符")
    return 30 + fname + extra


def layout(prefix, windows):
    """Locate PCM via the RIFF parser, allowing per-recorder metadata chunks."""
    source = io.BytesIO(prefix)
    with wave.open(source, "rb") as f:
        channels = f.getnchannels()
        rate = f.getframerate()
        if f.getsampwidth() != 2 or not 1 <= channels <= 2 or not 8000 <= rate <= 192000:
            raise ValueError("需要单声道或双声道 16 bit PCM")
        stride = 2 * channels
        if len(f.readframes(1)) != stride:
            raise ValueError("缺少波形帧")
        header = source.tell() - stride
        spans = []
        for w in windows:
            start = round(w["offset_s"] * rate)
            n = round(w["duration_s"] * rate)
            if start < 0 or start + n > f.getnframes():
                raise ValueError("目录给出的时间窗超出源文件长度")
            spans.append((header + start * stride, header + (start + n) * stride))
    return rate, channels, spans


def pcm_chunks(asset, first, *, fetch=None):
    """Stream one bounded deflate prefix. No central-directory paths are extracted."""
    url, size = asset["url"], asset["size"]
    if not re.fullmatch(r"https://zenodo.org/records/[0-9]+/files/[^/]+\.zip\?download=1", url, re.I):
        raise ValueError("非预期的录音来源")
    pos = first["base"]
    stop = min(size, pos + first["compressed"] + 131100)
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    while pos < stop:
        chunk = (10 if pos == first["base"] and first["offset_s"] == 0 else 48) << 20
        end = min(pos + chunk, stop)
        raw = (fetch or slice_bytes)(url, size, pos, end)
        if pos == first["base"]:
            skip = heading(raw, first)
            stop = pos + skip + first["compressed"]
            raw = raw[skip : skip + first["compressed"]]
        pos = end
        while raw:
            pcm = decoder.decompress(raw, 4 << 20)
            raw = decoder.unconsumed_tail
            if pcm:
                yield pcm
            if decoder.eof:
                return


def extract(chunks, windows):
    """Keep only the requested seconds, even when samples straddle chunk boundaries."""
    seen = 0
    buffers = [bytearray() for _ in windows]
    head = bytearray()
    spans = None
    for chunk in chunks:
        if spans is None:
            head.extend(chunk)
            if len(head) < 65536:
                continue
            rate, channels, spans = layout(head, windows)
            chunk = head
        for (lo, hi), data in zip(spans, buffers, strict=True):
            a, b = max(seen, lo), min(seen + len(chunk), hi)
            if a < b:
                data.extend(chunk[a - seen : b - seen])
        seen += len(chunk)
        if seen >= max(end for _, end in spans):
            break
    if not spans or any(len(b) != hi - lo for (lo, hi), b in zip(spans, buffers, strict=True)):
        raise ValueError("未取得完整窗口")
    for data, w in zip(buffers, windows, strict=True):
        wave16 = np.frombuffer(data, dtype="<i2").reshape(-1, channels)
        x = wave16.mean(axis=1) / 32768.0
        g = math.gcd(rate, RATE)
        samples = resample_poly(x, RATE // g, rate // g).astype(np.float32)
        if len(samples) != round(w["duration_s"] * RATE):
            raise ValueError("重采样时长不符")
        yield (
            samples,
            dict(
                rate=rate,
                channels=channels,
                pcm_sha256=hashlib.sha256(data).hexdigest(),
                query_sha256=hashlib.sha256(samples.astype("<f4", copy=False).tobytes()).hexdigest(),
            ),
        )


def one(root, asset, windows):
    for w in windows:
        if not re.fullmatch(r"ES\d+_\d{8}_\d{6}", w["record"]):
            raise ValueError("录音编号无效")
    paths = [root / (w["record"] + ".npz") for w in windows]
    if all(path.exists() for path in paths):
        return len(paths)
    samples = extract(pcm_chunks(asset, windows[0]), windows)
    for path, (x, meta) in zip(paths, samples, strict=True):
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez(f, x=x, sr=RATE, **meta)
        temp.replace(path)
    return len(paths)


def fetch(root, workers):
    out = root / "clips"
    out.mkdir(exist_ok=True)
    groups = []
    for asset in json.loads((root / "inventory.json").read_text()):
        tasks = defaultdict(list)
        for w in asset["windows"]:
            tasks[w["member"]].append(w)
        groups.extend((asset, windows) for windows in tasks.values())
    done = 0
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(one, out, asset, windows): windows for asset, windows in groups}
        for task in as_completed(pending):
            try:
                done += task.result()
            except Exception as e:
                failures.extend(w["record"] for w in pending[task])
                print("STEP 下载异常", type(e).__name__, str(e)[:120], flush=True)
            print(f"STEP 日食 · 已解码 {done}/187 · 失败 {len(failures)}", flush=True)
    (root / "missing.json").write_text(json.dumps(failures))
    if failures:
        raise RuntimeError(f"{len(failures)} 个片段待复查")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    fetch(args.root, args.workers)
