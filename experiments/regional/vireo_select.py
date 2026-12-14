"""Compare fixed hours with acoustic selection on the same 18 stationary recorders."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from dopgeo.screening import Detector
from experiments.regional.common import prepare, select, sha256
from experiments.regional.vireo_fetch import DATES, README_MD5

CREDIT = "Magaranth Rajkumar · Vireo Initiative · 10.5281/zenodo.21246876 · CC BY 4.0 · decoded at 8 kHz, mono"


def reference(root):
    path = root / "README.md"
    if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != README_MD5:
        raise ValueError("站点说明版本变化")
    points = {}
    for line in path.read_text().split("Site Details", 1)[1].splitlines():
        if line.strip() in ("Blackwell", "Greene Valley", "Whalon Lake"):
            area = line.strip().split()[0]
        match = re.fullmatch(r"([1-6]):\s*(-?[\d.]+),\s*(-?[\d.]+)", line.strip())
        if match:
            i, lat, lon = match.groups()
            points[area, i] = (float(lat), float(lon))
    if len(points) != 18:
        raise ValueError("参考点不完整")
    return points


def build(root, model):
    refs = reference(root)
    detector = Detector.load(model)
    records = json.loads((root / "inventory.json").read_bytes())
    if len(records) != 845 or len({r["offset"] for r in records}) != 845:
        raise ValueError("目录不完整")

    def one(row):
        f = Path(row["member"])
        key = (f.parts[-3].split()[0], f.parent.name[-1])
        time = datetime.strptime(f.stem, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
        x = np.load(root / "clips" / (str(row["offset"]) + ".npy"), allow_pickle=False)
        if hashlib.sha256(x.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError("解码音频已改变")
        y, meta = select(x, detector)
        return key, (refs[key], time.timestamp(), y, meta)

    complete = [r for r in records if r["status"] == "complete"]
    groups = defaultdict(list)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, (key, audio) in enumerate(pool.map(one, complete), 1):
            groups[key].append(audio)
            if i % 50 == 0:
                print(f"STEP 保护区录音自动检出 {i}/{len(complete)}", flush=True)
    if len(groups) != 18:
        raise ValueError("至少一个设备缺失")
    fixed, screened = [], []
    for _, waves in sorted(groups.items()):
        midnight = int(waves[0][1]) // 86400 * 86400
        if len(set(r[1] for r in waves)) != len(waves) or any(r[1] // 86400 != midnight // 86400 for r in waves):
            raise ValueError("时间重叠或日期不符")
        fixed.append([min(waves, key=lambda r, h=h: (abs(r[1] - midnight - h * 3600), r[1])) for h in (16, 19)])
        best = sorted(waves, key=lambda r: (-r[3]["consecutive"], -r[3]["peak"], r[1]))[:2]
        screened.append(sorted(best, key=lambda r: r[1]))
    repeated = sum(len({r[1] for r in a} & {r[1] for r in b}) for a, b in zip(fixed, screened, strict=True))
    prepare(
        root,
        fixed + screened,
        credits=CREDIT,
        extra=dict(
            inventory=len(records),
            complete=len(complete),
            skipped={
                reason: sum(r["status"] == reason for r in records) for reason in sorted({r["status"] for r in records})
            },
            dates=DATES,
            fixed=18,
            screened=18,
            shared_windows=repeated,
            detector_sha256=sha256(model),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    args = p.parse_args()
    build(args.root, args.model)
