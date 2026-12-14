"""Alternate isolated cached queries. Never expose the evaluation key to this runner."""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

from experiments.paired.matched import fingerprint, one, read, tasks, verify
from experiments.regional.common import save_once, sha256
from experiments.us50.cache import date

ENGINES = ("dopplerprint", "dopgeo")


def schedule(root, dataset):
    pairs = []
    for a, b in zip(*(tasks(root, dataset, e) for e in ENGINES), strict=True):
        if a[0] != b[0] or a[3] != b[3] or any(a[1][k] != b[1][k] for k in ("index", "input", "mode")):
            raise ValueError("录音、任务或时钟不一致")
        if dataset == "single" and (date(a[3]) != "2026-05-17" or a[1]["mode"] != "utc"):
            continue
        pairs.append((a, b))
    if len(pairs) != {"single": 18, "phone": 20}[dataset]:
        raise ValueError("计时样本数量有变")
    for i, pair in enumerate(pairs):
        k = i // 2 + i % 2 if dataset == "phone" else i
        yield from (pair if k % 2 else pair[::-1])


def query(root, dataset, record):
    row, stamp, _, epoch = record
    path = root / "paired" / dataset / "blind" / row["file"]
    with tempfile.TemporaryDirectory() as t:
        start = time.perf_counter()
        result = one(stamp["engine"], path, row, epoch, root, root / "days", Path(t))
        seconds = time.perf_counter() - start
    verify(result)
    if stamp["engine"] == "dopgeo":
        import cupy

        cupy.get_default_memory_pool().free_all_blocks()
    return dict(signature=stamp, result=result, seconds=seconds)


def timed(root, dataset):
    plan = list(schedule(root, dataset))
    target = root / "paired" / dataset
    for row in plan[:2]:
        print("STEP 计时预热", dataset, row[1]["engine"], flush=True)
        query(root, dataset, row)
    files = {e: {} for e in ENGINES}
    for i, trial in enumerate(plan, 1):
        _, stamp, path, _ = trial
        engine = stamp["engine"]
        if not path.is_file():
            result = query(root, dataset, trial)
            save_once(path, dict(**result, order=i))
        report = read(path)
        if report["signature"] != stamp or report.get("order") != i or not 0 < report["seconds"] < float("inf"):
            raise ValueError("续跑程序、顺序或计时条件不符")
        verify(report["result"])
        files[engine][path.name] = sha256(path)
        print(f"STEP 同机查询 · {dataset} · {engine} · {i}/{len(plan)} · {report['seconds']:.2f} s", flush=True)
    for engine in ENGINES:
        seal = dict(manifest=stamp["input"], files=files[engine], engine=engine, dataset=dataset)
        if dataset == "phone" and seal != fingerprint(root, dataset, engine):
            raise ValueError("计时任务不完整")
        save_once(target / engine / "seal.json", seal)
    print("STEP 同机查询封存完成", dataset, len(plan), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dataset", choices=["phone", "single"])
    args = p.parse_args()
    timed(args.root, args.dataset)
