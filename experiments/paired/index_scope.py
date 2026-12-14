"""Control for retained rows and compression before interpreting a build-time difference.

Independent archive days. One process at a time, rotating the order on every day.
The external store also builds auxiliary tables. This is not a language benchmark.
"""

from __future__ import annotations

import argparse
import json
import platform
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import orjson
import pyarrow
import pyarrow.parquet as pq

from dopgeo import adsb
from dopgeo.adsb import ExtractFilter, load_type_table
from dopgeo.archive import parts_for
from dopgeo.index import US50, build_index
from experiments.paired.index_pair import external
from experiments.regional.common import save_once, sha256

ARMS = ("us50", "world", "world_z6", "dopplerprint")
DAYS = tuple(f"2024-09-{i:02}" for i in range(1, 5))


def internal(files, target, workers, types, arm):
    if arm not in ARMS[:-1]:
        raise ValueError("未指定内部配置")
    scope = (
        ExtractFilter(US50[0], extra_boxes=US50[1:])
        if arm == "us50"
        else ExtractFilter((-90, 90, -180, 180), max_alt_ft=1e9)
    )
    # An experiment-local substitution changes only the level. The production writer stays untouched.
    writer = pq.ParquetWriter

    def open_output(*args, **kwargs):
        if kwargs["compression"] != "zstd" or kwargs["compression_level"] != 1:
            raise ValueError("原版写入设置改变")
        if arm == "world_z6":
            kwargs["compression_level"] = 6
        return writer(*args, **kwargs)

    with patch.object(pq, "ParquetWriter", open_output):
        start = perf_counter()
        stats = build_index(files, target, scope, workers=workers, types=types, log=lambda msg: None)
        seconds = perf_counter() - start
    return dict(
        seconds=seconds,
        size=sum(p.stat().st_size for p in target.parent.glob(target.stem + "*")),
        points=stats["points"],
    )


def compare(root, workers):
    if adsb._json is not orjson or workers < 1:
        raise ValueError("此复测需要 orjson 和独立 CPU")
    meta = dict(
        orjson=orjson.__version__,
        python=platform.python_version(),
        arrow=pyarrow.__version__,
        workers=workers,
        binary=sha256(root / "dpv1"),
        types=sha256(root / "archives/types.json"),
    )
    archive = root / "archives"
    types = load_type_table(str(archive / "types.json"))
    journal = root / "rounds"
    results = []
    for i, day in enumerate(DAYS):
        files = parts_for(day, archive, require_manifest=True)
        source = sha256(archive / (files[0].name.split(".tar")[0] + ".json"))
        for arm in ARMS[i:] + ARMS[:i]:
            path = journal / (day + "-" + arm + ".json")
            args = dict(day=day, source=source, arm=arm, **meta)
            if not path.exists():
                print(f"STEP 范围复测 · {len(results)}/16 · {arm} · {day}", flush=True)
                case = (
                    partial(external, root, files, day, workers)
                    if arm == "dopplerprint"
                    else partial(internal, files, root / arm / (day + ".parquet"), workers, types, arm)
                )
                result = case()
                save_once(path, dict(args=args, **result))
            row = json.loads(path.read_bytes())
            if row["args"] != args:
                raise ValueError("输入或环境不符")
            results.append(row)
            print(
                f"STEP 范围复测 · {len(results)}/16 · {arm} · {row['points']:,} 点 · {row['seconds']:.2f} 秒",
                flush=True,
            )
        subset = {r["args"]["arm"]: r for r in results[-4:]}
        if (
            subset["world"]["points"] != subset["world_z6"]["points"]
            or subset["us50"]["points"] > subset["world"]["points"]
        ):
            raise ValueError("保留点数与筛选条件不符")
    totals = {
        arm: {key: sum(r[key] for r in results if r["args"]["arm"] == arm) for key in ("points", "size", "seconds")}
        for arm in ARMS
    }
    save_once(root / "scope.json", dict(schema="dopgeo.index-scope/1", runs=results, totals=totals))
    print("STEP 范围复测完成", totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    compare(args.root, args.workers)
