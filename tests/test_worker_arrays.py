"""Protocol tests for the short, bounded queue used by CPU preparation."""

from concurrent.futures import Future

import pytest

from dopgeo.worker_arrays import ordered_map


class Queue:
    def __init__(self):
        self.jobs = []

    def submit(self, fn, value):
        future = Future()
        if not self.jobs:
            future.set_result(fn(value))
        self.jobs.append(future)
        return future


def test_early_stop_cancels_only_pending_jobs():
    pool = Queue()
    seq = ordered_map(pool, abs, range(-10, 0), limit=4)
    assert next(seq) == 10 and len(pool.jobs) == 4
    seq.close()
    assert pool.jobs[0].done() and not pool.jobs[0].cancelled()
    assert all(job.cancelled() for job in pool.jobs[1:])


@pytest.mark.parametrize("limit", [-1, 0, True])
def test_invalid_limit_never_starts_work(limit):
    pool = Queue()
    with pytest.raises(ValueError, match="在途"):
        list(ordered_map(pool, abs, [1], limit=limit))
    assert not pool.jobs
