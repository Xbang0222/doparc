"""Create disjoint, anonymized prediction inputs. No KML or answer file required."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from dopgeo.audio import load_audio
from dopgeo.joint_run import utc_seconds

RAW_MD5 = "3f41bfd6ebaaddb86bdc50ae306c4093"
KEY_MD5 = "33e249ce500f678d533150a65ec67118"


def check(path, expected):
    import hashlib

    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024**2), b""):
            h.update(part)
    if h.hexdigest() != expected:
        raise ValueError(f"文件摘要不符 {path}")


def epoch(path):
    stamp = re.search(r"\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d\.\d+Z", path.name)
    if not stamp:
        raise ValueError("录音名缺少 UTC 时间")
    return datetime.strptime(stamp[0], "%Y-%m-%dT%H-%M-%S.%fZ").replace(tzinfo=timezone.utc).timestamp()


def day_at(t):
    return datetime.fromtimestamp(t, timezone.utc).date().isoformat()


def prepare(root, out):
    check(root / "raw_flight_data.zip", RAW_MD5)
    items = sorted(root.glob("raw_flight_data/*/*/*.wav"), key=epoch)
    if len(items) != 40 or len({epoch(p) for p in items}) != len(items):
        raise ValueError("需要 40 个独立录音时刻")
    for mode in ("utc", "date", "key"):
        (out/mode).mkdir(parents=True, exist_ok=False)
    dates = Counter(day_at(epoch(p)) for p in items)
    day = min(dates, key=lambda d: (-dates[d], d))
    pairs = []
    mapping = []
    selected = None
    for i in range(0, len(items), 2):
        group = items[i:i+2]
        t = [epoch(p) for p in group]
        seq = i//2 + 1
        pair = []
        for j, path in enumerate(group):
            x, sr = load_audio(str(path))
            name = f"event_{i+j+1:02}"
            np.savez(out/"utc"/(name+".npz"), x=x, sr=sr)
            pair.append(dict(name=name, epoch=t[j]))
        pairs.append(pair)
        mapping.append([p.parent.name for p in group])
        if selected is None and all(day_at(v) == day for v in t):
            selected = seq
            for j, path in enumerate(group):
                with (path.parent/"frequency_vs_time_used.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                x = [utc_seconds(row["time_utc"])-t[j] for row in rows]
                f = [float(row["frequency_hz"]) for row in rows]
                np.savez(out/"date"/f"trace{j}.npz", t=np.round(x, 6), f=f)
            (out/"date"/"query.json").write_text(json.dumps(dict(day=day, delta_s=round(t[1]-t[0], 6))))
    if selected is None:
        raise ValueError("无法选择日期测试样本")
    (out/"key"/"mapping.json").write_text(json.dumps(dict(pairs=mapping, date_pair=selected)))
    (out/"utc"/"queries.json").write_text(json.dumps(pairs, indent=2))
    print("STEP 匿名化完成 · 20 组原声 · 日期测试 1 组", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.out)
