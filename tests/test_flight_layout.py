"""Ordering, integrity, explicit opt-in and all-or-nothing publication of new UTC indices."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dopgeo import preparation
from dopgeo.api import prepare_days
from dopgeo.cli import main
from dopgeo.layout import LAYOUT, TimeBlocks, repack, validate
from dopgeo.store import FlightStore
from test_adsb import POINTS, TABLE, _tar_parts, _trace_json

DAY = "2026-05-17"


def build(tmp_path, monkeypatch):
    row = _trace_json("aa00ff", "C172", POINTS)
    parts = _tar_parts(tmp_path, {"traces/ff/trace_full_aa00ff.json": json.dumps(row).encode()})
    dest = tmp_path / "days"
    monkeypatch.setattr(preparation, "_parts", lambda day, raw, workers: parts)
    monkeypatch.setattr(preparation, "load_type_table", lambda _: TABLE)
    status = prepare_days(dest, [DAY, DAY], workers=1)
    assert status == {DAY: "built"}
    return dest / (DAY + ".parquet")


def test_blocks_keep_duplicate_order_and_every_observation(tmp_path):
    target = tmp_path / "points.parquet"
    data = pa.table(dict(t=[125.0, 2.0, 2.0, 80.0, 67.0, 4.0, 185.0, 79.0, 126.0], seq=list(range(9))))
    with pq.ParquetWriter(target, data.schema) as writer:
        layout = TimeBlocks(writer, block_rows=6, group_rows=3)
        layout.write(data.slice(0, 2))
        layout.write(data.slice(2))
        layout.flush()
        layout.flush()
    assert pq.read_table(target).column("seq").to_pylist() == [1, 2, 5, 3, 4, 0, 7, 8, 6]
    assert pq.ParquetFile(target).num_row_groups == 3
    with pytest.raises(ValueError):
        TimeBlocks(None, block_rows=2, group_rows=3)
    with pytest.raises(ValueError, match="时刻"):
        TimeBlocks(None, block_rows=1, group_rows=1).write(pa.table(dict(t=[float("inf")])))


def test_one_command_ingest_reuse_and_repack(tmp_path, monkeypatch):
    first = build(tmp_path, monkeypatch)
    assert validate(first)["layout"] == LAYOUT
    monkeypatch.setattr(preparation, "_parts", lambda *_: pytest.fail("重复下载"))
    assert prepare_days(first.parent, DAY) == {DAY: "cached"}
    with pytest.raises(ValueError, match="范围"):
        prepare_days(first.parent, DAY, region="japan")
    dest = tmp_path / "new"
    before = {p.name: p.read_bytes() for p in first.parent.glob(DAY + "*") if p.suffix != ".lock"}
    main(["prepare", DAY, "--from-index", str(first.parent), "--archive", str(dest)])
    new = dest / first.name
    assert validate(new)["previous_manifest"]
    for key, raw in before.items():
        assert (first.parent / key).read_bytes() == raw
    a, b = FlightStore(first), FlightStore(new)
    for col in ("icao", "t", "lat", "lon"):
        np.testing.assert_array_equal(getattr(a, col), getattr(b, col))
    with pytest.raises(FileExistsError):
        prepare_days(dest, DAY, source=first.parent)
    with pytest.raises(FileExistsError):
        repack(first, new)
    with pytest.raises(ValueError, match="日期"):
        repack(first, dest / "bad.parquet")
    info = validate(first)
    info["points"] += 1
    first.with_suffix(".json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="清单"):
        prepare_days(first.parent, DAY)


def test_corrupt_source_and_interrupted_publish_never_replace_an_output(tmp_path, monkeypatch):
    first = build(tmp_path, monkeypatch)
    dest = tmp_path / "retry" / first.name
    original = Path.hardlink_to

    def partial(self, source):
        if "aircraft" in self.name:
            self.write_text("concurrent writer")
            raise FileExistsError("conflict")
        original(self, source)

    monkeypatch.setattr(Path, "hardlink_to", partial)
    with pytest.raises(FileExistsError):
        repack(first, dest)
    assert not dest.exists() and not dest.with_suffix(".json").exists()
    assert dest.with_name(DAY + "_aircraft.parquet").read_text() == "concurrent writer"
    with pytest.raises(FileExistsError):
        prepare_days(dest.parent, DAY)


def test_incomplete_input_refused_before_fetch(tmp_path):
    for days in ([], ["wrong-date"], ["2026-01-01", "2026-02-29"]):
        with pytest.raises(ValueError):
            prepare_days(tmp_path, days)
    (tmp_path / (DAY + ".parquet")).touch()
    with pytest.raises(FileExistsError):
        prepare_days(tmp_path, DAY)
    for kwargs in (dict(source="old", raw="raw"), dict(region="bad"), dict(workers=0)):
        with pytest.raises(ValueError):
            prepare_days(tmp_path, DAY, **kwargs)
