"""Check CUDA's pitch reduction independently of the end-to-end search."""

import numpy as np
import pytest

from dopgeo.retrieval.cuda import tone_energy, tone_peaks

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("pitches", [1, 31, 32, 33, 127, 128, 129, 1171])
def test_first_pitch_matches_full_matrix_across_warp_boundaries(pitches):
    import cupy as cp

    rng = np.random.default_rng(71)
    frames = 43
    first, step = 25.0, 8000.0 / 8192
    freq = np.arange(80.0, 80.0 + pitches)
    ratios = rng.uniform(0.77, 1.25, (31, frames))
    ratios[0] = 100.0  # every bin is outside the spectrum
    ratios[1] = (first + step * (61.5 + np.arange(frames))) / freq[-1]
    ratios[2] = np.nextafter(ratios[1], np.inf)
    ratios[3] = np.nextafter(ratios[1], -np.inf)
    ratios = cp.asarray(ratios)
    for power in (rng.uniform(0, 20, (frames, 2200)).astype("f"), np.ones((frames, 2200), dtype="f")):
        data = dict(P=cp.asarray(power), F=power.shape[1], fmin=first, df=step)
        matrix = tone_energy(ratios, data, cp.asarray(freq))
        value, winner = tone_peaks(ratios, data, cp.asarray(freq))
        cp.testing.assert_array_equal(winner, matrix.argmax(axis=1))
        cp.testing.assert_array_equal(value, matrix.max(axis=1))
        assert int(winner[0]) == 0


def test_raw_kernel_checks_shape_and_handles_noncontiguous_views():
    import cupy as cp

    ratio = cp.ones((3, 10), dtype=cp.float32)[:, ::2]
    power = cp.arange(5 * 32, dtype=cp.float64).reshape(5, 32)[:, ::2]
    data = dict(P=power, F=16, fmin=1.0, df=1.0)
    pitches = cp.arange(1, 17, dtype=cp.int32)[::2]
    score, index = tone_peaks(ratio, data, pitches)
    cp.testing.assert_array_equal(score, cp.full(3, 92))
    cp.testing.assert_array_equal(index, cp.full(3, 7))
    for r, d, p in (
        (ratio[0], data, pitches),
        (ratio[:, :-1], data, pitches),
        (ratio, data, pitches[:0]),
        (ratio, data, pitches[:, None]),
        (ratio, dict(data, df=0), pitches),
        (ratio, dict(data, F=20), pitches),
    ):
        with pytest.raises(ValueError):
            tone_energy(r, d, p)
