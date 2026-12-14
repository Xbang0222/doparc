"""Read-only numeric columns and bounded tasks for spawned CPU workers."""

from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

MIN_BYTES = 1 << 20


@dataclass(frozen=True)
class _Column:
    path: Path


def stage_columns(obj, folder, *, threshold=MIN_BYTES):
    """Copy a flat attribute container, replacing large numeric arrays with temporary files.

    The caller owns a private directory for the lifetime of its pool. Labels of
    object dtype and small arrays travel in the worker initializer as usual.
    """
    staged = copy(obj)
    for key, column in vars(obj).items():
        if not isinstance(column, np.ndarray) or column.dtype.hasobject or column.nbytes < threshold:
            continue
        with NamedTemporaryFile(dir=folder, suffix=".npy", delete=False) as f:
            np.save(f, column, allow_pickle=False)
        setattr(staged, key, _Column(Path(f.name)))
    return staged


def open_columns(staged):
    """Attach read-only mappings in the worker. No external pickle files are loaded."""
    result = copy(staged)
    for key, column in vars(staged).items():
        if isinstance(column, _Column):
            setattr(result, key, np.load(column.path, mmap_mode="r", allow_pickle=False))
    return result


def ordered_map(pool, fn, jobs, *, limit):
    """Keep at most limit submitted jobs, stream results in deterministic input order."""
    if type(limit) is not int or limit < 1:
        raise ValueError("在途任务数必须是正整数")
    pending = deque()
    try:
        for job in jobs:
            pending.append(pool.submit(fn, job))
            if len(pending) >= limit:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()
