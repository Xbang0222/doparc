"""Bounded CPU work for long recordings. No fork of a CUDA context or an app server."""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path


def capacity(requested, count):
    # Avoid process startup costs on a short recording. A notebook, daemon worker
    # or stdin driver may not have an importable main module under spawn.
    import __main__

    if type(requested) is not int or not 1 <= requested <= 64:
        raise ValueError("并行进程数应为 1–64")
    if (
        requested == 1
        or count < 4
        or mp.current_process().daemon
        or not Path(getattr(__main__, "__file__", "") or "").is_file()
    ):
        return 1
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(requested, available, count))


def run(fn, jobs, workers):
    """Stream results in completion order. Keep a bounded number of in-flight spectral matrices."""
    if workers == 1:
        for job in jobs:
            yield fn(*job)
        return
    todo = iter(jobs)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        active = set()

        def submit():
            job = next(todo, None)
            if job is not None:
                active.add(pool.submit(fn, *job))

        for _ in range(workers + 1):
            submit()
        try:
            while active:
                ready, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in ready:
                    active.remove(future)
                    yield future.result()
                    submit()
        finally:
            for task in active:
                task.cancel()
