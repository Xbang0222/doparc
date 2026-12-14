"""用未参与训练的 ESC-50 检查五秒筛选器，分类与定位分开报告。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from dopgeo.screening import Detector
from experiments.transfer.screen import stats, windows

REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ROOT = f"ESC-50-{REVISION}"
MODEL = "41998cda23c42bba91158a83c1af2e97b1652518df79256e573f3efc4b9e5cb9"
META = "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def publish(path, data):
    payload = json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode()
    if path.exists() and payload != path.read_bytes():
        raise ValueError("封存内容有变，需另开目录")
    if not path.exists():
        temp = path.with_suffix(".partial")
        temp.write_bytes(payload)
        temp.replace(path)
    return digest(payload)


@lru_cache(maxsize=1)
def archive(path):
    return ZipFile(path)


def extract(job):
    source, key = job
    blob = archive(source).read(key)
    x, rate = sf.read(io.BytesIO(blob), dtype="float32")
    if x.ndim != 1 or rate != 44100 or len(x) != rate * 5 or not np.isfinite(x).all():
        raise ValueError("独立录音的格式和发布说明不符")
    ((v, _),) = windows(x, rate, 0, 5)
    return digest(blob), v


def predict(source, model, dest, workers):
    if digest(model.read_bytes()) != MODEL:
        raise ValueError("必须使用预先指定的筛选器")
    clf = Detector.load(model)
    with ZipFile(source) as z:
        members = sorted(s for s in z.namelist() if s.startswith(f"{ROOT}/audio/") and s.endswith(".wav"))
    if len(members) != 2000 or len(set(members)) != 2000:
        raise ValueError("录音数量或目录不符")
    raw = hashlib.sha256()
    values = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (checksum, vector) in enumerate(pool.map(extract, ((source, s) for s in members), chunksize=10), 1):
            raw.update(bytes.fromhex(checksum))
            values.append(vector)
            if i % 100 == 0:
                print(f"STEP 环境声筛选 · {i}/{len(members)}", flush=True)
    scores = clf.score(np.stack(values))
    if scores.shape != (len(members),) or not np.isfinite(scores).all():
        raise ValueError("评分器返回异常")
    result = dict(audio_sha256=raw.hexdigest(), revision=REVISION, model_sha256=MODEL, scores=scores.tolist())
    publish(dest / "scores.json", result)
    return members


def compare(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != labels.shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("预测与主标签不匹配")
    wing = labels == "airplane"
    rotor = labels == "helicopter"
    return dict(fixed=stats(wing[~rotor], scores[~rotor]), aircraft=stats(wing | rotor, scores))


def score(source, members, dest):
    packet = dest / "scores.json"
    sealed = json.loads(packet.read_bytes())
    scores = sealed.pop("scores")
    with ZipFile(source) as z:
        meta = z.read(f"{ROOT}/meta/esc50.csv")
    if digest(meta) != META or sealed["revision"] != REVISION or sealed["model_sha256"] != MODEL:
        raise ValueError("复核来源不符")
    rows = list(csv.DictReader(io.StringIO(meta.decode("utf-8"))))
    rows.sort(key=lambda e: e["filename"])
    if [f"{ROOT}/audio/" + r["filename"] for r in rows] != members or len(rows) != 2000:
        raise ValueError("标签与实际文件不匹配")
    keys = Counter((r["category"], int(r["fold"])) for r in rows)
    if len(keys) != 250 or set(keys.values()) != {8} or {k[1] for k in keys} != set(range(1, 6)):
        raise ValueError("各折数量不一致")
    sources = defaultdict(set)
    for r in rows:
        sources[r["src_file"]].add(r["fold"])
    categories = sorted({r["category"] for r in rows})
    if len(categories) != 50:
        raise ValueError("类别不全")
    counts = {}
    for label in categories:
        subsets = [(row, v) for row, v in zip(rows, scores, strict=True) if row["category"] == label]
        per_fold = [sum(v >= 0.5 for row, v in subsets if int(row["fold"]) == k) for k in range(1, 6)]
        counts[label] = dict(
            n=len(subsets), sources=len({r["src_file"] for r, _ in subsets}), positive=sum(per_fold), per_fold=per_fold
        )
    out = dict(
        schema="dopgeo.esc/1",
        source="Karol J. Piczak, ESC-50 (2015), Freesound, CC BY-NC 3.0",
        metadata_sha256=META,
        seal_sha256=digest(packet.read_bytes()),
        **sealed,
        threshold=0.5,
        clips=len(rows),
        sources=len(sources),
        cross_fold_sources=sum(len(f) > 1 for f in sources.values()),
        classes=counts,
        **compare([r["category"] for r in rows], scores),
    )
    publish(dest / "metrics.json", out)
    print("STEP 飞机类别", out["fixed"])
    print("STEP 含直升机", out["aircraft"])
    print(
        "STEP 触发", [(k, counts[k]["positive"]) for k in sorted(categories, key=lambda k: -counts[k]["positive"])[:12]]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    names = predict(args.source, args.model, args.dest, args.workers)
    score(args.source, names, args.dest)
