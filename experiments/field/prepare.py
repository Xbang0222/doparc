"""Split public responses from the anonymous predictor before any acoustic scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.field.catalog import DIGESTS, REVISION, metadata


def pairs(root):
    sources = defaultdict(list)
    for row in metadata(root, "recordings.csv"):
        if row["source"] == "Eclipse Soundscapes (Zenodo)":
            sources[row["source_url"]].append(row)
    result = []
    for rows in sources.values():
        items = sorted(rows, key=lambda r: (r["utc_start"], r["recording_id"]))
        for a, b in zip(items[::2], items[1::2], strict=False):
            result.append((a, b))
    result.sort(key=lambda pair: tuple(r["utc_start"] for r in pair) + tuple(r["recording_id"] for r in pair))
    if len(result) != 82 or len(sources) != 38:
        raise ValueError("样本总量不符")
    return result


def schedule(root):
    times = []
    key = []
    for i, (a, b) in enumerate(pairs(root), 1):
        point = [float(a["public_latitude"]), float(a["public_longitude"])]
        if point != [float(b["public_latitude"]), float(b["public_longitude"])]:
            raise ValueError("一个来源记录中出现多个参考点")
        key.append(dict(pair=i, site=a["source_url"], reference=point, records=[x["recording_id"] for x in (a, b)]))
        queries = []
        for j, item in enumerate([a, b]):
            utc = datetime.fromisoformat(item["utc_start"].replace("Z", "+00:00"))
            if utc.utcoffset() is None:
                raise ValueError("录音时钟缺少时区")
            queries.append(
                dict(name=f"event_{2 * i - 1 + j:03}", epoch=utc.timestamp(), duration_s=float(item["duration_s"]))
            )
        if queries[0]["epoch"] + queries[0]["duration_s"] > queries[1]["epoch"]:
            raise ValueError("配对的时间窗重叠")
        times.append(queries)
    (root / "key").mkdir(exist_ok=True)
    (root / "input").mkdir(exist_ok=True)
    for path, data in ((root / "input/queries.json", times), (root / "key/reference.json", key)):
        payload = json.dumps(data, indent=2, allow_nan=False)
        if path.exists() and path.read_text() != payload:
            raise ValueError("拒绝覆盖已有的其他配对")
        path.write_text(payload)
    return times, key


def audio(root):
    queries, key = schedule(root)
    provenance = []
    missing = []
    for n, (p, entry) in enumerate(zip(queries, key, strict=True), 1):
        for event, name in zip(p, entry["records"], strict=True):
            path = root / "clips" / (name + ".npz")
            if not path.is_file():
                missing.append(n)
                continue
            with np.load(path, allow_pickle=False) as raw:
                x = raw["x"]
                sr = int(raw["sr"])
                digest = hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest()
                if (
                    len(x) != sr * event["duration_s"]
                    or digest != str(raw["query_sha256"])
                    or sr != 8000
                    or not np.isfinite(x).all()
                ):
                    raise ValueError("匿名化之前的波形校验失败")
                provenance.append(dict(name=event["name"], pcm_sha256=str(raw["pcm_sha256"]), query_sha256=digest))
                np.savez(root / "input" / (event["name"] + ".npz"), x=x, sr=sr)
    if missing:
        raise ValueError("存在未取得的录音，请复查原始下载。受影响的固定配对 " + str(sorted(set(missing))))
    credits = {
        r["source_url"]: r["credit"]
        for r in metadata(root, "recordings.csv")
        if r["source"] == "Eclipse Soundscapes (Zenodo)"
    }
    doc = dict(
        source="Eclipse Soundscapes",
        license="CC BY 4.0",
        metadata=REVISION,
        sha256=DIGESTS,
        transformation="Clipped, downmixed and resampled to 8000 Hz",
        credits=credits,
        windows=provenance,
    )
    (root / "sources.json").write_text(json.dumps(doc, indent=2))
    print(f"STEP 已脱敏 {len(provenance)} 个录音窗口")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("schedule", "audio"))
    p.add_argument("root", type=Path)
    a = p.parse_args()
    if a.action == "schedule":
        schedule(a.root)
    else:
        audio(a.root)
