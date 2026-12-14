"""在未改变航迹和定位方法的情况下，比较七窗规则及四种分类器。"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.regional.arctic import stats
from experiments.regional.common import prepare, save_once, sha256
from experiments.regional.grade_external import SUBSETS

RATE = 8000
GRID = tuple(range(0, 121, 15))


def read(path):
    return json.loads(path.read_bytes())


def choose_curve(views, starts):
    return min(starts, key=lambda s: (-views[s]["curve_quality"], -views[s]["quality"], s))


def choose_scores(scores):
    if scores.shape != (36,) or not np.isfinite(scores).all() or np.min(scores) < 0 or np.max(scores) > 1:
        raise ValueError("每段需要 36 个有效概率")

    def order(start):
        values = scores[start // 5 + 2 : start // 5 + 10]
        peak = np.max(np.minimum(values[:-1], values[1:]))
        return -float(peak), -float(np.mean(values)), start

    return min(GRID, key=order)


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def clip(job):
    raw, idx, meta = job
    with np.load(raw / "clips" / f"clip_{idx:02}.npz", allow_pickle=False) as z:
        x = z["x"]
    if x.shape != (RATE * 180,) or digest(x) != meta["original"]:
        raise ValueError("母录音有变")
    views = {s: stats(x[s * RATE : (s + 60) * RATE]) for s in GRID}
    selected = choose_curve(views, GRID)
    if meta["start_s"] != selected or meta["waveform_sha256"] != views[selected]["waveform_sha256"]:
        raise ValueError("未能重现实验的九窗选段")
    return views


def build(raw, root, features, run, workers):
    from dopgeo.screening import features as spectrum
    from experiments.transfer.transfer_eval import load, predict, restore, seal

    data = load(features, "cue")
    if data["count"].shape != (32,) or not np.all(data["count"] == 36):
        raise ValueError("32 段原声需逐窗覆盖")
    root.mkdir(exist_ok=True, parents=True)
    source = read(raw / "source.json")
    original = [r for pair in source["windows"][16:] for r in pair]
    if len(original) != 32:
        raise ValueError("清单缺失")
    models = restore(run)
    ids, scores = seal(root / "clip-scores.json", predict(data, models))
    choices = {k: [] for k in SUBSETS["reselect"]}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = pool.map(clip, [(raw, j, meta) for j, meta in enumerate(original)])
        views = []
        for j, row in enumerate(items):
            views.append(row)
            choices["seven"].append(choose_curve(row, GRID[1:-1]))
            for k, v in scores.items():
                choices[k].append(choose_scores(v[36 * j : 36 * (j + 1)]))
            print(f"STEP 近飞窗口复查 · {j + 1}/32", flush=True)
    # 先固定选择，再读取时钟与参考点。波形位置对应也重新检查。
    save_once(root / "chosen.json", choices)
    stations = read(raw / "selection.json")
    pairs = []
    for method, offsets in choices.items():
        records = []
        for j, s in enumerate(offsets):
            with np.load(raw / "clips" / f"clip_{j:02}.npz", allow_pickle=False) as z:
                x = z["x"]
            if method == "seven":
                check = np.stack([spectrum(w)[0] for w in x.reshape(36, -1)])
                np.testing.assert_allclose(check, data["spectrum"][36 * j : 36 * (j + 1)], atol=1e-7, rtol=1e-7)
            v = x[s * RATE : (s + 60) * RATE].copy()
            info = views[j][s]
            if digest(v) != info["waveform_sha256"]:
                raise ValueError("选段波形有变")
            site = stations[j // 2]
            records.append(
                (
                    tuple(site["point"]),
                    site["windows"][j % 2]["epoch"] + s,
                    v,
                    dict(info, start_s=s, original=digest(x)),
                )
            )
        pairs.extend([records[j : j + 2] for j in range(0, len(records), 2)])
    extra = dict(
        parent=sha256(raw / "source.json"),
        model=sha256(run / "models.json"),
        scores=ids,
        choices=sha256(root / "chosen.json"),
        features=sha256(features / "cue.npz"),
        conditional=True,
        sites=16,
        verified_nine=len(views),
        same_as_nine={
            k: sum(t == r["start_s"] for t, r in zip(times, original, strict=True)) for k, times in choices.items()
        },
    )
    prepare(root, pairs, credits=source["credits"], extra=extra, seconds=60)
    selected = read(root / "source.json")
    spans = [
        dict(start=t["start_s"], full=t["original"], wave=t["waveform_sha256"])
        for pair in selected["windows"]
        for t in pair
    ]
    save_once(root / "spans.json", dict(queries=selected["inputs_sha256"], spans=spans))
    print("STEP 原始选段完整复现", extra["same_as_nine"])


def unpack(root, packet):
    """复用检索机已有的无标签原声，按摘要重建，避免重复复制 160 段波形。"""
    doc = read(root / "spans.json")
    if doc["queries"] != sha256(root / "input/queries.json") or len(doc["spans"]) != 160:
        raise ValueError("索引摘要或数量异常")
    for i, r in enumerate(doc["spans"]):
        k = i % 32
        with np.load(packet / f"event_{k + 1:03}.npz", allow_pickle=False) as z:
            x = z["x"]
            if int(z["sr"]) != RATE or digest(x) != r["full"]:
                raise ValueError("重建原声不同")
        s = r["start"]
        v = x[s * RATE : (s + 60) * RATE].copy()
        if s not in GRID or digest(v) != r["wave"]:
            raise ValueError("重建选段不同")
        out = root / "input" / f"event_{i + 1:03}.npz"
        if out.exists():
            with np.load(out, allow_pickle=False) as z:
                if int(z["sr"]) != RATE or digest(z["x"]) != r["wave"]:
                    raise ValueError("旧选段不同")
        else:
            with out.with_suffix(".partial").open("wb") as f:
                np.savez(f, x=v, sr=RATE)
            out.with_suffix(".partial").replace(out)
    print("STEP 160 段选区哈希和时钟校验通过", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "unpack"))
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--run", type=Path)
    p.add_argument("--features", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.action == "build":
        build(a.source, a.root, a.features, a.run, a.workers)
    else:
        unpack(a.root, a.source)
