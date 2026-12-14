"""Compare one versus multiple CPU processes on a complete audio-only analysis, including startup."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

from dopgeo.api import analyze
from experiments.paired.matched import inputs
from experiments.regional.common import save_once, sha256


def evaluate(folder, row, n):
    with tempfile.TemporaryDirectory() as work:
        begin = perf_counter()
        data = analyze(folder / row["file"], work, workers=n, backend="cpu", recover_short=True)
        elapsed = perf_counter() - begin
        return dict(
            seconds=elapsed,
            selected=data["selected"],
            windows=len(data["windows"]),
            digest=sha256(Path(work) / "analysis.json"),
        )


def run(root, dataset, out, workers):
    folder = root / "paired" / dataset / "blind"
    jobs = list(inputs(folder, dataset))
    rows = []
    for i, row in enumerate(jobs, 1):
        keys = (1, workers) if i % 2 else (workers, 1)
        results = {}
        for k in keys:
            result = evaluate(folder, row, k)
            print(f"STEP 解码选段对照 · {dataset} · {i}/{len(jobs)} · {k} 进程 {result['seconds']:.2f} 秒", flush=True)
            results[k] = result
        if results[1]["digest"] != results[workers]["digest"]:
            raise ValueError("更换并行度后报告内容变化")
        rows.append(
            dict(
                windows=results[1]["windows"],
                selected=results[1]["selected"],
                serial=results[1]["seconds"],
                parallel=results[workers]["seconds"],
            )
        )
    summary = dict(
        schema="dopgeo.scan-timing/1",
        dataset=dataset,
        workers=workers,
        identical=len(jobs),
        serial=sum(v["serial"] for v in rows),
        parallel=sum(v["parallel"] for v in rows),
        rows=rows,
    )
    save_once(out, summary)
    print("STEP 选段对照完成", json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dataset", choices=["phone", "field"])
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(2, 65))
    a = p.parse_args()
    run(a.root, a.dataset, a.out, a.workers)
