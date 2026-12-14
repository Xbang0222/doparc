"""adsb：机型 → 发动机类别、readsb trace_full 解析、分片 tar 拼接读取、extract_traces → FlightStore。

全部离线：用小的合成 trace_full JSON 打成 tar 包再切成分片，模拟 adsb.lol 的每日 release。
"""

import gzip
import io
import json
import tarfile

import numpy as np
import pandas as pd
import pytest

from dopgeo.adsb import (
    CONUS_BBOX,
    ExtractFilter,
    _ConcatReader,
    _parse_one,
    engine_class,
    extract_traces,
    load_type_table,
)
from dopgeo.geo import FPM, FT, KT
from dopgeo.store import FlightStore

BASE = 1_788_000_000.0
TABLE = {
    "C172": ("CESSNA 172", "L1P"),
    "B738": ("BOEING 737-800", "L2J"),
    "C208": ("CESSNA 208", "L1T"),
    "XX": ("?", "L"),
}


def test_engine_class():
    assert engine_class("C172", TABLE) == "P"
    assert engine_class("C208", TABLE) == "T"
    assert engine_class("B738", TABLE) == "J"
    assert engine_class("XX", TABLE) == "?"  # 类别码不完整
    assert engine_class("ZZZZ", TABLE) == "?"  # 查不到 → 未知（保留，不错杀）
    assert engine_class(None, TABLE) == "?"


def test_load_type_table_from_cache(tmp_path):
    p = tmp_path / "types.json"
    p.write_text(json.dumps({"C172": ["CESSNA 172", "L1P", "x"], "BAD": "not-a-list", "SHORT": ["only"]}))
    t = load_type_table(str(p))
    assert t == {"C172": ("CESSNA 172", "L1P")}


def _trace_json(icao, typ, points, timestamp=BASE):
    return {"icao": icao, "timestamp": timestamp, "t": typ, "r": "N" + icao[:3], "desc": typ, "trace": points}


# 每个点：[dt, lat, lon, alt, gs_kt, track, flags, vrate, state, source, alt_geom, geom_rate]
POINTS = [
    [0.0, 40.80, -73.40, 1500, 100.0, 90.0, 0, 64, None, "adsb_icao", 1550, 70],  # 正常点
    [5.0, 40.80, -73.39, "ground", 5.0, 90.0, 0, 0, None, "adsb_icao", None, None],  # 在地面 → 丢弃
    [10.0, 60.00, -73.39, 1500, 100.0, 90.0, 0, 0, None, "adsb_icao", 1550, 0],  # 出了范围 → 丢弃
    [15.0, 40.80, -73.38, 30000, 300.0, 90.0, 0, 0, None, "adsb_icao", 30100, 0],  # 太高 → 丢弃
    [20.0, 40.80, -73.37, 1600, 100.0, 90.0, 8, None, None, "adsb_icao"],  # 标志位 8：[3] 是几何高度
    [25.0, 40.80, -73.36, 1700, None, None, 2, -128, None, "mlat", 1750, None],  # 新航段；缺地速/航迹角
]


@pytest.mark.parametrize("compress", [True, False])
def test_parse_one(compress):
    blob = json.dumps(_trace_json("a1b2c3", "C172", POINTS)).encode()
    if compress:
        blob = gzip.compress(blob)
    meta, rows = _parse_one((blob, ExtractFilter(bbox=CONUS_BBOX, max_alt_ft=25000)))
    assert meta == {"icao": "a1b2c3", "type": "C172", "reg": "Na1b", "desc": "C172"}
    df = pd.DataFrame(rows, columns=["t", "lat", "lon", "baro", "geom", "gs", "trk", "vr", "new_leg"])
    assert df.t.tolist() == [BASE, BASE + 20, BASE + 25]
    r0, r1, r2 = df.to_dict("records")
    assert (r0["baro"], r0["geom"], r0["gs"], r0["trk"], r0["vr"], r0["new_leg"]) == (
        1500,
        1550,
        100.0,
        90.0,
        70,
        False,
    )
    assert np.isnan(r1["baro"]) and r1["geom"] == 1600  # [3] 是几何高度
    assert np.isnan(r1["vr"])  # 两个升降率都没有
    assert np.isnan(r2["gs"]) and np.isnan(r2["trk"])
    assert r2["vr"] == -128  # 几何升降率缺失时用气压升降率
    assert r2["new_leg"] is True


def test_parse_one_time_filter_and_garbage():
    blob = json.dumps(_trace_json("a1b2c3", "C172", POINTS)).encode()
    _, rows = _parse_one((blob, ExtractFilter(t_min=BASE + 10, t_max=BASE + 22)))
    assert [r[0] for r in rows] == [BASE + 20]
    assert _parse_one((blob, ExtractFilter(t_min=BASE + 1000))) is None  # 没有点留下
    assert _parse_one((b"\x00not json", ExtractFilter())) is None


def test_concat_reader_joins_parts(tmp_path):
    data = bytes(range(256)) * 50
    parts = []
    for i, (a, b) in enumerate([(0, 1000), (1000, 1001), (1001, len(data))]):
        p = tmp_path / f"x.tar.a{chr(97 + i)}"
        p.write_bytes(data[a:b])
        parts.append(str(p))
    r = io.BufferedReader(_ConcatReader(parts), buffer_size=64)
    assert r.read() == data


def _tar_parts(tmp_path, files: dict[str, bytes], n_parts=3):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    raw = buf.getvalue()
    cuts = np.linspace(0, len(raw), n_parts + 1).astype(int)
    paths = []
    for i in range(n_parts):
        p = tmp_path / f"v2026.09.08-planes-readsb-prod-0.tar.a{chr(97 + i)}"
        p.write_bytes(raw[cuts[i] : cuts[i + 1]])
        paths.append(str(p))
    return paths


@pytest.mark.parametrize("workers", [1, 2])
def test_extract_traces_to_flight_store(tmp_path, workers):
    """分片 tar → extract_traces → parquet → FlightStore，整条数据准备链路。"""
    t = np.arange(0.0, 120.0, 4.0)
    straight = [
        [float(dt), 40.8, -73.40 + 0.001 * k, 2000, 120.0, 90.0, 0, 0, None, "adsb_icao", 2050, 0]
        for k, dt in enumerate(t)
    ]
    jet = [[float(dt), 40.7, -73.30, 9000, 300.0, 270.0, 0, 0, None, "adsb_icao", 9100, 0] for dt in t]
    files = {
        "traces/c3/trace_full_a1b2c3.json": gzip.compress(json.dumps(_trace_json("a1b2c3", "C172", POINTS)).encode()),
        "traces/f6/trace_full_d4e5f6.json": json.dumps(_trace_json("d4e5f6", "C208", straight)).encode(),
        "traces/38/trace_full_0abc38.json": gzip.compress(json.dumps(_trace_json("0abc38", "B738", jet)).encode()),
        "traces/99/trace_full_999999.json": gzip.compress(
            json.dumps(_trace_json("999999", "C172", POINTS[1:4])).encode()
        ),
        "README.txt": b"not a trace",
    }
    parts = _tar_parts(tmp_path, files)
    out = str(tmp_path / "adsb" / "day_conus.parquet")
    pts = extract_traces(parts, out, ExtractFilter(bbox=CONUS_BBOX, max_alt_ft=25000), TABLE, workers=workers, chunk=1)

    assert set(pts.icao) == {"a1b2c3", "d4e5f6", "0abc38"}  # 999999 的点全被过滤掉
    assert len(pts) == 3 + len(t) + len(t)
    assert pts.dtypes["alt_baro_ft"] == np.float32 and pts.dtypes["t"] == np.float64
    assert pts.new_leg.dtype == bool
    meta = pd.read_parquet(out.replace(".parquet", "_aircraft.parquet"))
    assert dict(zip(meta.icao, meta.engine)) == {"a1b2c3": "P", "d4e5f6": "T", "0abc38": "J"}

    store = FlightStore(out)
    assert len(store) == 3
    a = int(np.flatnonzero(store.icao == "d4e5f6")[0])
    sl = slice(store.start[a], store.end[a])
    np.testing.assert_allclose(store.t[sl], BASE + t)
    np.testing.assert_allclose(store.alt_m[sl], 2050 * FT, atol=1e-3)  # 优先几何高度
    np.testing.assert_allclose(store.gs[sl], 120.0 * KT, atol=1e-4)
    b = int(np.flatnonzero(store.icao == "a1b2c3")[0])
    np.testing.assert_allclose(store.vr[store.start[b] : store.end[b]], np.array([70, np.nan, -128]) * FPM, atol=1e-6)
    assert store.engine[int(np.flatnonzero(store.icao == "0abc38")[0])] == "J"


def test_extract_empty_region_keeps_metadata_schema(tmp_path):
    raw = json.dumps(_trace_json("999999", "C172", POINTS[1:4])).encode()
    parts = _tar_parts(tmp_path, {"traces/99/trace_full_999999.json": raw})
    out = str(tmp_path / "empty.parquet")
    for workers, chunk in [(1, 0), (0, 1)]:
        with pytest.raises(ValueError, match="正数"):
            extract_traces(parts, out, ExtractFilter(bbox=CONUS_BBOX), TABLE, workers=workers, chunk=chunk)
    pts = extract_traces(parts, out, ExtractFilter(bbox=CONUS_BBOX, max_alt_ft=25000), TABLE, workers=1)
    assert pts.empty and "icao" in pts
    meta = pd.read_parquet(tmp_path / "empty_aircraft.parquet")
    assert meta.empty and "engine" in meta
