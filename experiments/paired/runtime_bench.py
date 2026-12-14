"""Paired wall-clock comparison of two source trees on real media. No flight labels or search."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from experiments.regional.common import save_once
from experiments.us50.prepare import RAW_MD5, check, epoch


def invoke(src: Path, mode: str, args: list[str], folder: Path):
    env = dict(os.environ, PYTHONPATH=str(src.resolve() / "src"), DOPGEO_NATIVE=mode, DOPGEO_BACKEND="cpu")
    start = perf_counter()
    subprocess.run(
        [sys.executable, "-m", "dopgeo", *args],
        cwd=folder,
        env=env,
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=900,
    )
    return perf_counter() - start


def run(reference, candidate, inputs, out, workers, chunk, mode):
    check(inputs / "raw_flight_data.zip", RAW_MD5)
    paths = sorted(inputs.resolve().glob("raw_flight_data/*/*/*.wav"), key=epoch)
    if len(paths) != 40 or len({epoch(p) for p in paths}) != 40:
        raise ValueError("需要原始的 40 个独立录音")
    runs = [("baseline", reference, "off"), ("candidate", candidate, mode)]
    rows = []
    for i, pos in enumerate(range(0, 40, chunk)):
        files = paths[pos : pos + chunk]
        row = {"files": len(files)}
        checks = set()
        for name, tree, engine in runs[::-1] if i % 2 else runs:
            with tempfile.TemporaryDirectory() as folder:
                where = Path(folder)
                args = ["analyze", *map(str, files), "--workers", str(workers), "--recover-short", "--out", "out"]
                row[name] = invoke(tree, engine, args, where)
                data = (where / "out/analysis.json").read_bytes()
                checks.add(hashlib.sha256(data).digest())
                row["windows"] = len(json.loads(data)["windows"])
        if len(checks) != 1:
            raise RuntimeError(f"第 {i + 1} 组的分析报告与基线不一致")
        rows.append(row)
        duration = f"{row['baseline']:.2f} / {row['candidate']:.2f} s"
        print(f"STEP 完成 {i + 1}/{40 // chunk} 组 · 报告一致 · {duration}", flush=True)
    summary = {
        "schema": "dopgeo.runtime/1",
        "source": "Pathak v2 WAV, chronological, no clock or trajectories",
        "files": len(paths),
        "workers": workers,
        "native": mode,
        "python": platform.python_version(),
        "identical_reports": len(rows),
        "unit": "seconds",
        "rows": rows,
        "total": {k: sum(row[k] for row in rows) for k, _, _ in runs},
        "median": {k: statistics.median(row[k] for row in rows) for k, _, _ in runs},
    }
    save_once(out, summary)
    print("STEP 完成", summary["total"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, help="基线源码根目录")
    p.add_argument("candidate", type=Path, help="更新版源码根目录")
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 65))
    p.add_argument("--chunk", type=int, choices=(1, 2, 4, 5, 8, 10, 20, 40), default=4)
    p.add_argument("--mode", choices=("on", "off"), default="on")
    a = p.parse_args()
    run(a.reference, a.candidate, a.inputs, a.out, a.workers, a.chunk, a.mode)
