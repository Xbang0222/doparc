"""Bounded-memory ADS-B ingestion. Keep the original FlightStore schema."""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import tarfile
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .adsb import _COLS, _ConcatReader, _parse_one, engine_class
from .layout import LAYOUT, TimeBlocks

# Include the outer Aleutians on both sides of 180° and the northwestern Hawaiian islands.
US50 = (
    (23.0, 50.5, -126.0, -65.5),
    (50.0, 73.0, -180.0, -128.0),
    (50.0, 56.0, 170.0, 180.0),
    (18.0, 30.0, -180.0, -153.5),
)


def _pack(blobs, flt):
    """Move contiguous arrays across processes instead of millions of Python tuples."""
    meta, arrays = [], []
    for blob in blobs:
        entry = _parse_one((blob, flt), strict=True)
        if entry is not None:
            info, rows = entry
            if not info["icao"]:
                raise ValueError("航迹缺少 ICAO 标识")
            meta.append((info, len(rows)))
            arrays.append(np.asarray(rows, dtype=np.float64))
    return len(blobs), meta, np.vstack(arrays) if arrays else None


def _batches(files, batch_size):
    batch = []
    with io.BufferedReader(_ConcatReader(files), buffer_size=8 << 20) as reader:
        with tarfile.open(fileobj=reader, mode="r|", bufsize=64 << 10) as archive:
            for entry in archive:
                if not entry.isfile() or not Path(entry.name).name.startswith("trace_full_"):
                    continue
                with archive.extractfile(entry) as handle:
                    batch.append(handle.read())
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
    if batch:
        yield batch


def _parse_batches(files, workers, batch_size, flt, *, mp_context=None):
    if min(batch_size, workers) <= 0:
        raise ValueError("批大小与进程数必须为正数")
    if workers == 1:
        for batch in _batches(files, batch_size):
            yield _pack(batch, flt)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_context or mp.get_context("spawn")) as pool:
        pending = deque()
        for batch in _batches(files, batch_size):
            pending.append(pool.submit(_pack, batch, flt))
            if len(pending) >= workers * 3:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def build_index(
    files,
    path,
    flt,
    *,
    workers=4,
    batch_size=96,
    types=None,
    log=print,
    allow_empty=False,
    time_blocks=False,
    mp_context=None,
):
    """Stream a single UTC day to disk. A manifest is the commit marker for both Parquet files."""
    path = Path(path)
    if path.suffix != ".parquet" or not files:
        raise ValueError("需要 tar 分片与 .parquet 输出路径")
    for a, b, c, d in (flt.bbox, *flt.extra_boxes):
        if not (-90 <= a < b <= 90 and -180 <= c < d <= 180):
            raise ValueError("纬度或经度边界无效")
    if not np.isfinite(flt.max_alt_ft) or flt.max_alt_ft <= 0:
        raise ValueError("高度上限应为有限正数")
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = path.with_suffix(".json")
    types = types or {}
    start = perf_counter()
    meta = []
    count = total = report = 0
    with TemporaryDirectory(dir=path.parent) as tmp:
        data = Path(tmp) / path.name
        table = data.with_name(path.stem + "_aircraft.parquet")
        schema = pa.schema(
            list(zip(_COLS, [pa.string()] + [pa.float64()] * 3 + [pa.float32()] * 5 + [pa.bool_()], strict=True))
        )
        with pq.ParquetWriter(data, schema, compression="zstd", compression_level=1, use_dictionary=["icao"]) as writer:
            buffer = TimeBlocks(writer) if time_blocks else None
            for n, group, rows in _parse_batches(files, workers, batch_size, flt, mp_context=mp_context):
                count += n
                if rows is not None:
                    meta.extend(m for m, _ in group)
                    ids = np.repeat(np.array([m["icao"] for m, _ in group], dtype=object), [size for _, size in group])
                    cols = [pa.array(ids)] + [
                        pa.array(x, type=field.type) for x, field in zip(rows.T[:-1], list(schema)[1:-1], strict=True)
                    ]
                    cols.append(pa.array(rows[:, -1].astype(bool)))
                    data_batch = pa.Table.from_arrays(cols, schema=schema)
                    if buffer is not None:
                        buffer.write(data_batch)
                    else:
                        writer.write_table(data_batch)
                    total += len(rows)
                if count - report >= 5000:
                    log(f"STEP {path.stem} · 已读 {count:,} 份轨迹 · 保留 {total:,} 点")
                    report = count
            if buffer is not None:
                buffer.flush()
        if count == 0:
            raise ValueError("归档中没有可读的 trace_full 航迹文件")
        if not meta and not allow_empty:
            raise ValueError("范围内没有航迹，请检查日期、时间范围与归档")
        df = pd.DataFrame(meta, columns=["icao", "type", "reg", "desc"]).drop_duplicates("icao")
        df["engine"] = [engine_class(t, types) for t in df["type"]]
        df.to_parquet(table, index=False)
        info = dict(
            version=1,
            sources=[Path(p).name for p in files],
            filter=asdict(flt),
            files=count,
            aircraft=len(df),
            points=total,
            seconds=perf_counter() - start,
        )
        if time_blocks:
            info["layout"] = LAYOUT
        marker = Path(tmp) / manifest.name
        marker.write_text(json.dumps(info, indent=2, allow_nan=False))
        manifest.unlink(missing_ok=True)
        data.replace(path)
        table.replace(path.with_name(table.name))
        marker.replace(manifest)
    log(f"STEP {path.stem} · 完成 {len(df):,} 架 · {total:,} 点 · {info['seconds']:.1f} 秒")
    return info
