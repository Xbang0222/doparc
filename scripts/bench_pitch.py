"""Measure the complete CUDA pitch reduction on seeded data, with and without per-warp reduction."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from dopgeo.retrieval.cuda import tone_energy, tone_peaks


def run(points, frames, repeats):
    import cupy as cp

    rng = np.random.default_rng(613)
    power = cp.asarray(rng.uniform(0, 20, (frames, 2637)).astype("f"))
    data = dict(P=power, F=power.shape[1], fmin=25.390625, df=8000 / 8192)
    frequency = cp.arange(80.0, 1251.0)
    ratio = cp.asarray(rng.uniform(0.65, 1.45, (points, frames)))

    def score(fused):
        if fused:
            return tone_peaks(ratio, data, frequency)
        matrix = tone_energy(ratio, data, frequency)
        idx = matrix.argmax(1)
        return matrix[cp.arange(points), idx], idx

    # The small reference arrays are also the warmup.
    reference = score(False)
    results = {"matrix": [], "warp": []}
    for i in range(repeats + 1):
        for name in list(results)[::-1] if i % 2 else results:
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            pair = score(name == "warp")
            end.record()
            end.synchronize()
            if i:
                results[name].append(cp.cuda.get_elapsed_time(start, end))
            for x, y in zip(pair, reference, strict=True):
                cp.testing.assert_array_equal(x, y)
    return dict(
        points=points,
        frames=frames,
        pitches=len(frequency),
        trials_ms=results,
        median_ms={name: statistics.median(values) for name, values in results.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--points", type=int, default=32768)
    p.add_argument("--repeats", type=int, default=7)
    a = p.parse_args()
    if not 1 <= a.points <= 131072 or not 1 <= a.repeats <= 100:
        p.error("points or repeats out of range")
    import cupy as cp

    device = cp.cuda.runtime.getDeviceProperties(0)["name"]
    rows = []
    for frames in (81, 240, 480):
        row = run(a.points, frames, a.repeats)
        rows.append(row)
        print("STEP", frames, row["median_ms"], flush=True)
    payload = dict(
        schema="dopgeo.pitch-bench/1",
        gpu=device.decode() if isinstance(device, bytes) else device,
        cupy=cp.__version__,
        identical=True,
        rows=rows,
    )
    with a.out.open("x") as f:
        json.dump(payload, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
