"""Check every compact bank against the original untrimmed national day, prior to scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from dopgeo.retrieval.tracks import time_slice
from dopgeo.store import FlightStore
from experiments.field.window_index import day


def compare(job):
    root, date, windows = job
    full, trim = [FlightStore(root / folder / (date + ".parquet")) for folder in ("days", "compact")]
    result = []
    scalar_s = batched_s = 0.0
    for epoch, seconds in sorted(windows):
        before = perf_counter()
        original = time_slice(full, epoch, seconds, batched=False)
        split = perf_counter()
        reduced = time_slice(trim, epoch, seconds, batched=True)
        scalar_s += split - before
        batched_s += perf_counter() - split
        for name, value in vars(original).items():
            candidate = getattr(reduced, name)
            if not np.array_equal(value, candidate):
                raise ValueError(
                    f"时间窗压缩或批量插值改变了 {date} 的 {name}, {np.shape(value)} vs {np.shape(candidate)}"
                )
        result.append((len(original), len(original.table)))
    return dict(
        windows=len(result),
        segments=sum(n for n, _ in result),
        samples=sum(m for _, m in result),
        scalar_s=scalar_s,
        batched_s=batched_s,
    )


def verify(root, workers):
    queries = json.loads((root / "input/queries.json").read_bytes())
    jobs = {}
    for pair in queries:
        shift = next(s for s in (3600, -3600) if all(day(e["epoch"]) == day(e["epoch"] + s) for e in pair))
        for delta in (0, shift):
            for item in pair:
                t = item["epoch"] + delta
                jobs.setdefault(day(t), []).append((t, item["duration_s"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = []
        for i, r in enumerate(pool.map(compare, [(root, k, v) for k, v in sorted(jobs.items())]), 1):
            print(f"STEP 原始库与传输库完全一致 {i}/{len(jobs)} · {r['windows']} 个窗口", flush=True)
            values.append(r)
    result = {k: sum(v[k] for v in values) for k in ("windows", "segments", "samples")}

    def size(folder):
        return sum(p.stat().st_size for p in (root / folder).glob("*.parquet"))

    result.update(
        full_bytes=size("days"),
        window_bytes=size("compact"),
        exact=True,
        queries_sha256=hashlib.sha256((root / "input/queries.json").read_bytes()).hexdigest(),
    )
    result.update(workers=workers, worker_seconds={k: sum(v[k] for v in values) for k in ("scalar_s", "batched_s")})
    (root / "transfer-batched.json").write_text(json.dumps(result, indent=2))
    print("STEP 传输前后复核完成", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    verify(a.root, a.workers)
