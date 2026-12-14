"""Bounded spawn worker pool for long-recording audio screening."""

from __future__ import annotations

import pytest

from dopgeo import scan_pool


def _square_pair(idx, value):
    return idx, value * value


def _boom(idx, fail_at):
    if idx == fail_at:
        raise RuntimeError(f"failed at {idx}")
    return idx


def test_capacity_validation_and_bounds():
    for bad in (0, -1, 65, True, False, 1.5, "2"):
        with pytest.raises(ValueError, match="并行进程数"):
            scan_pool.capacity(bad, 8)
    assert scan_pool.capacity(1, 10) == 1
    assert scan_pool.capacity(4, 3) == 1
    assert scan_pool.capacity(4, 0) == 1
    got = scan_pool.capacity(64, 4)
    assert 1 <= got <= 4


def test_run_serial_and_spawn_parallel_match():
    jobs = [(i, i + 3) for i in range(6)]
    serial = list(scan_pool.run(_square_pair, jobs, workers=1))
    parallel = sorted(scan_pool.run(_square_pair, jobs, workers=2))
    assert serial == parallel == [(i, (i + 3) ** 2) for i in range(6)]


def test_run_propagates_worker_exception():
    jobs = [(i, 2) for i in range(5)]
    with pytest.raises(RuntimeError, match="failed at 2"):
        list(scan_pool.run(_boom, jobs, workers=2))
