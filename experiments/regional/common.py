"""Output isolation for public ambient audio. No station name goes into the retrieval input."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from dopgeo.retrieval.selection import choose, probabilities
from dopgeo.screening import SR


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_once(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError("不覆盖已封存的不同版本 " + path.name)
    if not path.exists():
        temp = path.with_suffix(".partial")
        temp.write_bytes(payload)
        temp.replace(path)


def select(x, detector):
    selection = choose(probabilities(x, detector), len(x))
    if selection.stop - selection.start != 30 * SR:
        raise ValueError("没有完整 30 秒音频")
    cropped = np.ascontiguousarray(x[selection.start : selection.stop], dtype="<f4")
    return cropped, dict(
        **asdict(selection), detected=selection.detected, waveform_sha256=hashlib.sha256(cropped.tobytes()).hexdigest()
    )


def prepare(root, pairs, *, credits, extra, defer_reference=False, seconds=30):
    """Each input tuple contains the reference, sample-start time, waveform and diagnostic."""
    if type(seconds) is not int or not 10 <= seconds <= 300:
        raise ValueError("录音窗口应为 10 至 300 之间的整秒")
    out = root / "input"
    out.mkdir(exist_ok=True, parents=True)
    schedule = []
    refs = []
    evidence = []
    for i, pair in enumerate(pairs, 1):
        if len(pair) != 2 or pair[0][0] != pair[1][0]:
            raise ValueError("配对的公开参考点不相同")
        entries = []
        rows = []
        for j, (_, epoch, x, meta) in enumerate(pair):
            name = f"event_{2 * i - 1 + j:03}"
            if x.shape != (SR * seconds,) or not np.isfinite(x).all() or not np.isfinite(epoch):
                raise ValueError("录音或时间异常")
            path = out / (name + ".npz")
            if path.exists():
                with np.load(path, allow_pickle=False) as data:
                    if int(data["sr"]) != SR or not np.array_equal(data["x"], x):
                        raise ValueError("输入波形已改变")
            else:
                with path.with_suffix(".partial").open("wb") as f:
                    np.savez(f, x=x, sr=SR)
                path.with_suffix(".partial").replace(path)
            entries.append(dict(name=name, epoch=epoch, duration_s=float(seconds)))
            rows.append(dict(name=name, **meta))
        if abs(entries[0]["epoch"] - entries[1]["epoch"]) < seconds:
            raise ValueError("两段录音时间重叠")
        schedule.append(entries)
        evidence.append(rows)
        refs.append(pair[0][0])
    if not defer_reference:
        save_once(root / "key/reference.json", refs)
    save_once(out / "queries.json", schedule)
    save_once(
        root / "source.json",
        dict(credits=credits, extra=extra, windows=evidence, inputs_sha256=sha256(out / "queries.json")),
    )
    n = sum(all(e["detected"] for e in a) for a in evidence)
    print(f"STEP 固定 {len(pairs)} 对 · 两段均达到本方案初筛条件 {n}", flush=True)
