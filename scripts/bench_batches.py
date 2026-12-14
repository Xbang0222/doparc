"""同一段真实录音比较 CUDA 批次，交错计时。只需原始数据，不读取答案表。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dopgeo.backend import batch_size
from dopgeo.gpu_engine import spectral_peaks

if __package__:
    from .validate_livermore import SETTINGS, observation, read_track
else:
    from validate_livermore import SETTINGS, observation, read_track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    import cupy as cp

    entry = read_track(sorted(args.root.glob("raw_flight_data/*/*/*.wav"))[0])
    epoch, _, t, pos = entry
    origin = [np.interp(epoch+30, t, pos[:, k]) for k in (1, 0)]
    event = observation(entry, *origin, "spectrum")
    a = np.arange(-12000, 12001, 100)
    x, y = np.meshgrid(a, a)
    obs = np.c_[x.ravel(), y.ravel(), np.full(x.size, 100.)]
    freq = np.arange(80., 1251.)
    pool = cp.get_default_memory_pool()
    estimates = 128 + 8 * len(event.train.t) + 4 * len(freq)
    chunks = [4096, 16384, len(obs)]
    results = {n: [] for n in chunks}
    memory = {}
    reference = None
    for repeat in range(4):
        for n in np.roll(chunks, repeat):
            n = int(n)
            size = batch_size(estimates, n)
            pool.free_all_blocks()
            cp.cuda.Stream.null.synchronize()
            start = perf_counter()
            parts = [spectral_peaks(event.track, obs[i:i+size], epoch, SETTINGS.c, event.train, freq)
                     for i in range(0, len(obs), size)]
            scores, indices = map(np.concatenate, zip(*parts))
            cp.cuda.Stream.null.synchronize()
            seconds = perf_counter() - start
            memory[n] = pool.total_bytes()
            if reference is None:
                reference = scores, indices
            np.testing.assert_array_equal(reference[1], indices)
            np.testing.assert_allclose(reference[0], scores, rtol=1e-6)
            if repeat:
                results[n].append(seconds)
            print(f"STEP 批次对照 {repeat * 3 + list(np.roll(chunks, repeat)).index(n) + 1}/12  ·  {n} 点",
                  flush=True)
    report = dict(case=event.name, cells=len(obs), frequencies=len(freq), frames=len(event.train.t),
                  pool_bytes=memory, seconds=results, median_s={n: float(np.median(t)) for n, t in results.items()})
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
