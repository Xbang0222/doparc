"""Download the audio and labels for the noncommercial AeroSonicDB 1.1.1 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = "https://zenodo.org/records/8371595/files/"
DIGESTS = {
    "locations.json": "60aaeb4acc49f2c870000b8ec59535ca",
    "sample_meta.csv": "aabd99b1b2efe0895e212232bca07e46",
    "environment_class_mappings.csv": "5c157f23259686a6218f922dae8759eb",
    "audio.zip": "77605a8ef12a38a289b63ae3457d326e",
    "env_audio.zip": "8c042dc817f459e80ac2491ffc8dd1cd",
}


def md5(file):
    digest = hashlib.md5(usedforsecurity=False)
    with file.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            digest.update(b)
    return digest.hexdigest()


def download(out, name, workers=4, *, base=BASE, digests=DIGESTS, label="澳洲录音"):
    if name not in digests or Path(name).name != name or not 1 <= workers <= 12:
        raise ValueError("无效的公开文件或并发数")
    dest = out / name
    if dest.is_file() and md5(dest) == digests[name]:
        return
    url = base + name + "?download=1"
    with urlopen(Request(url, method="HEAD"), timeout=45) as r:
        total = int(r.headers["Content-Length"])
    chunk = 64 << 20
    parts = [(a, min(a + chunk, total), out / f".{name}.{a}") for a in range(0, total, chunk)]
    if dest.exists() and 0 < dest.stat().st_size < chunk and not parts[0][2].exists():
        dest.replace(parts[0][2])

    def fetch(item):
        a, b, path = item
        for attempt in range(5):
            start = a + (path.stat().st_size if path.exists() else 0)
            if start == b:
                return
            if start > b:
                raise ValueError(f"断点超出分片大小 {path}")
            try:
                req = Request(url, headers={"Range": f"bytes={start}-{b - 1}"})
                with urlopen(req, timeout=90) as src:
                    if src.status != 206 or src.headers.get("Content-Range") != f"bytes {start}-{b - 1}/{total}":
                        raise ValueError("来源未按指定范围返回文件")
                    with path.open("ab") as f:
                        shutil.copyfileobj(src, f, 1 << 20)
                if path.stat().st_size == b - a:
                    return
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(int(exc.headers.get("Retry-After", 60)))
            except (TimeoutError, ConnectionError, IncompleteRead):
                time.sleep(2**attempt)
        raise OSError(f"下载不完整 {path}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, future in enumerate(as_completed([pool.submit(fetch, part) for part in parts]), 1):
            future.result()
            print(f"STEP {label} · {name} · {i}/{len(parts)} 分片", flush=True)
    tmp = out / ("." + name + ".partial")
    with tmp.open("wb") as f:
        for _, _, part in parts:
            with part.open("rb") as src:
                shutil.copyfileobj(src, f, 4 << 20)
    if tmp.stat().st_size != total or md5(tmp) != digests[name]:
        raise ValueError(f"未通过发布方文件校验 {name}")
    tmp.replace(dest)
    for _, _, part in parts:
        part.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--flight-only", action="store_true", help="只取航班归属实验所需的公开参考点、标签与录音")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = (
        ("sample_meta.csv", "locations.json", "audio.zip")
        if args.flight_only
        else tuple(n for n in DIGESTS if n != "locations.json")
    )
    for filename in names:
        download(args.out, filename)
    print("STEP 澳洲录音与标签均已校验")
