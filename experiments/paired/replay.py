"""Replay sealed trials through the current application. Never change the original predictions."""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

from experiments.paired.matched import SETS, one, read, tasks, verify
from experiments.paired.provenance import compatible
from experiments.regional.common import save_once, sha256
from experiments.us50.cache import date


def frozen(root, dataset, day_only):
    """Check input, code and every file signature before starting a replay."""
    if day_only and dataset != "single":
        raise ValueError("单日计时只适用于单段对照")
    seal = read(root / "paired" / dataset / "dopgeo" / "seal.json")
    outputs = []
    hashes = {}
    versions = set()
    for row, signature, path, epoch in tasks(root, dataset, "dopgeo"):
        if day_only and (signature["mode"] != "utc" or date(epoch) != "2026-05-17"):
            continue
        baseline = read(path)
        stamp = baseline["signature"]
        if not compatible(stamp, signature) or not 0 < baseline["seconds"] < float("inf"):
            raise ValueError("基准实验签名与当前输入不符")
        versions.add((stamp["code"], stamp.get("adapter"), stamp.get("runtime")))
        verify(baseline["result"])
        outputs.append((row, epoch, baseline))
        hashes[path.name] = sha256(path)
    n = 18 if day_only else (80 if dataset == "single" else 20)
    if (
        len(outputs) != n
        or len(versions) != 1
        or seal != dict(dataset=dataset, engine="dopgeo", manifest=outputs[0][2]["signature"]["input"], files=hashes)
    ):
        raise ValueError("原始封存不完整或版本混用")
    return outputs


def compare(root, dataset, archive, out, *, day_only=False, reference=None):
    records = frozen(root, dataset, day_only)
    previous = read(reference) if reference else [b["seconds"] for _, _, b in records]
    if len(previous) != len(records) or not all(0 < s < float("inf") for s in previous):
        raise ValueError("对照耗时记录不匹配")

    def check(trial):
        row, epoch, baseline = trial
        with tempfile.TemporaryDirectory() as tmp:
            start = time.perf_counter()
            result = one(
                "dopgeo", root / "paired" / dataset / "blind" / row["file"], row, epoch, root, archive, Path(tmp)
            )
            cost = time.perf_counter() - start
        verify(result)
        if result != baseline["result"]:
            keys = sorted(
                k for k in result.keys() | baseline["result"].keys() if result.get(k) != baseline["result"].get(k)
            )
            raise ValueError("重放不一致，字段为 " + ", ".join(keys))
        if day_only:
            import cupy

            cupy.get_default_memory_pool().free_all_blocks()
        return cost

    times = []
    print("STEP 重放预热", dataset, flush=True)
    check(records[0])
    for i, rec in enumerate(records, 1):
        cost = check(rec)
        times.append(cost)
        print(f"STEP 正式入口回放 · {dataset} · {i}/{len(records)} · {cost:.2f} 秒", flush=True)

    def summary(rows):
        return dict(rows=rows, median=statistics.median(rows), total=sum(rows))

    save_once(
        out,
        dict(
            schema="dopgeo.replay/1",
            dataset=dataset,
            day_only=day_only,
            exact=len(times),
            before=summary(previous),
            after=summary(times),
            serial_reference=bool(reference),
        ),
    )
    print("STEP 全部输出一致", len(times), round(statistics.median(times), 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dataset", choices=SETS)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--day-only", action="store_true")
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    compare(a.root, a.dataset, a.archive, a.out, day_only=a.day_only, reference=a.reference)
