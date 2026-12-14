"""Cluster nearby timestamps on disk without pruning or rounding any observation.

The original ingester follows aircraft order, which forces short audio queries to scan
most row groups. Sort bounded batches by minute and retain original order within each
minute. A track with equal timestamps therefore keeps the same discontinuity flags.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .adsb import _COLS
from .archive import sha256

LAYOUT = "minute-blocks-v1"
BLOCK_ROWS = 2**21
GROUP_ROWS = 2**15


class TimeBlocks:
    """Only buffers the current block. The caller owns the transaction and writer."""

    def __init__(self, writer, *, block_rows=BLOCK_ROWS, group_rows=GROUP_ROWS):
        if not 1 <= group_rows <= block_rows:
            raise ValueError("时间分块的行数设置无效")
        self.writer = writer
        self.block_rows = block_rows
        self.group_rows = group_rows
        self.tables = []
        self.n = 0

    def write(self, table):
        while len(table):
            size = min(self.block_rows - self.n, len(table))
            self.tables.append(table.slice(0, size))
            table = table.slice(size)
            self.n += size
            if self.n == self.block_rows:
                self.flush()

    def flush(self):
        if not self.tables:
            return
        table = pa.concat_tables(self.tables)
        times = table.column("t").to_numpy()
        if not np.isfinite(times).all():
            raise ValueError("航迹含无效时刻")
        order = np.argsort(np.floor(times / 60).astype("int64"), kind="stable")
        self.writer.write_table(table.take(order), row_group_size=self.group_rows)
        self.tables.clear()
        self.n = 0


def validate(path):
    """Check count and schema against the final day marker, without reading any samples."""
    src = Path(path)
    meta = src.with_name(src.stem + "_aircraft.parquet")
    info = json.loads(src.with_suffix(".json").read_bytes())
    if not isinstance(info, dict) or info.get("version") != 1:
        raise ValueError("无法识别日索引清单版本")
    with pq.ParquetFile(src) as raw:
        if raw.metadata.num_rows != info.get("points") or raw.schema_arrow.names != _COLS:
            raise ValueError("原始索引的记录数或列名与清单不符")
    with pq.ParquetFile(meta) as aircraft:
        if aircraft.metadata.num_rows != info.get("aircraft") or "icao" not in aircraft.schema_arrow.names:
            raise ValueError("原始飞机表与清单不符")
    return info


def repack(source, dest):
    """Write an independent complete index and publish its manifest last. Never overwrite a day."""
    src, dst = Path(source), Path(dest)
    if src.suffix != ".parquet" or dst.name != src.name:
        raise ValueError("原有和新建日索引应使用相同的日期文件名")
    meta = src.with_name(src.stem + "_aircraft.parquet")
    marker = src.with_suffix(".json")
    started = perf_counter()
    original_digest = sha256(marker)
    info = validate(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if any((dst.parent / p.name).exists() for p in (src, meta, marker)):
        raise FileExistsError("输出目录已有该日数据，请用新的目录保留原索引")
    with TemporaryDirectory(dir=dst.parent) as folder:
        tmp = Path(folder) / dst.name
        with (
            pq.ParquetFile(src) as raw,
            pq.ParquetWriter(
                tmp, raw.schema_arrow, compression="zstd", compression_level=1, use_dictionary=["icao"]
            ) as writer,
        ):
            buf = TimeBlocks(writer)
            for batch in raw.iter_batches(batch_size=262144):
                buf.write(pa.Table.from_batches([batch]))
            buf.flush()
        if pq.ParquetFile(tmp).metadata.num_rows != info["points"]:
            raise ValueError("转换过程中记录数发生变化")
        shutil.copyfile(meta, tmp.with_name(meta.name))
        if sha256(marker) != original_digest:
            raise ValueError("转换期间源索引发生变化")
        info.update(layout=LAYOUT, previous_manifest=original_digest, repack_seconds=perf_counter() - started)
        tmp.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False))
        validate(tmp)
        created = []
        try:
            for p in (src, meta, marker):
                target = dst.parent / p.name
                target.hardlink_to(tmp.parent / p.name)
                created.append(target)
        except OSError:
            # Only remove a link still pointing to a file in this invocation's staging area.
            for target in reversed(created):
                if target.exists() and target.samefile(tmp.parent / target.name):
                    target.unlink()
            raise
    return info
