"""Time the two optional CPU kernels through their real Python call sites, excluding imports."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dopgeo.acceleration import native
from dopgeo.spectral import _sample_power
from dopgeo.tones import _path


def paired(module, symbol, evaluate, repeats):
    """Check the actual dispatch and exact outputs before timing alternating runs."""
    with patch.dict(os.environ, DOPGEO_NATIVE="off"):
        reference = evaluate()
    with patch.dict(os.environ, DOPGEO_NATIVE="on"):
        # Do not include the call counter in any timing.
        with patch.object(module, symbol, wraps=getattr(module, symbol)) as probe:
            np.testing.assert_array_equal(evaluate(), reference)
            calls = probe.call_count
        if not calls:
            raise RuntimeError(f"{symbol} did not use the native kernel")
    samples = {"off": [], "on": []}
    for pair in range(repeats):
        for mode in (("off", "on") if pair % 2 == 0 else ("on", "off")):
            with patch.dict(os.environ, DOPGEO_NATIVE=mode):
                start = perf_counter_ns()
                result = evaluate()
                elapsed = perf_counter_ns() - start
            np.testing.assert_array_equal(result, reference)
            samples[mode].append(elapsed / 1e6)
            del result
    return {
        "kernel": symbol,
        "native_calls_per_input": calls,
        "trials_ms": samples,
        "median_ms": {mode: statistics.median(values) for mode, values in samples.items()},
    }


def run(repeats=10):
    with patch.dict(os.environ, DOPGEO_NATIVE="on"):
        module = native()
    rng = np.random.default_rng(613)
    weights = rng.normal(size=(2048, 240)).astype("f")
    spec = SimpleNamespace(P=rng.uniform(0, 25, (2637, 128)).astype("f"), t=np.arange(128), f0=25.0, df=8000 / 8192)
    ratios = rng.uniform(0.65, 1.45, (256, 128))
    frequencies = np.linspace(80, 1250, 96)
    return {
        "schema": "dopgeo.native-benchmark/1",
        "inputs": "seed 613, synthetic. Pitch: 2048 bins x 240 frames. Lookup: 256 points x 96 tones x 128 frames.",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "rust_extension": module.__version__,
        "machine": platform.machine(),
        "kernels": [
            paired(module, "ridge_path", lambda: _path(weights), repeats),
            paired(module, "gather", lambda: _sample_power(ratios, spec, frequencies), repeats),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if not 2 <= args.repeats <= 100 or args.repeats % 2:
        parser.error("--repeats must be even and between 2 and 100 for balanced ordering")
    if args.out.exists():
        parser.error("choose a new output path")
    data = run(args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    for row in data["kernels"]:
        times = row["median_ms"]
        print(f"{row['kernel']} · NumPy {times['off']:.3f} ms · Rust {times['on']:.3f} ms · identical outputs")


if __name__ == "__main__":
    main()
