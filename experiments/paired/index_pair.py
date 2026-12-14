"""Time both native index formats from identical verified archives. Never compare row counts as schemas."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from time import perf_counter

from dopgeo.adsb import ExtractFilter, load_type_table
from dopgeo.archive import parts_for
from dopgeo.index import US50, build_index
from experiments.regional.common import save_once, sha256

DAYS = ("2026-05-17", "2026-05-16", "2026-05-14")


def convert_types(root):
    path = root / "archives/types.json"
    table = json.loads(path.read_bytes())
    dest = root / "dpdata/typedb"
    dest.mkdir(exist_ok=True, parents=True)
    content = {k: {"desc": v[1]} for k, v in table.items() if len(v) > 1}
    target = dest / "icao_aircraft_types.json"
    if target.exists() and json.loads(target.read_bytes()) != content:
        raise ValueError("机型表冲突")
    if not target.exists():
        save_once(target, content)
    return dest


def external(root, files, day, workers):
    types = convert_types(root)
    target = root / "dpdata/adsb/store"
    t = perf_counter()
    result = subprocess.run(
        [str(root / "dpv1"), "ingest", str(files[0]), "--out", str(target), "--typedb", str(types)],
        capture_output=True,
        text=True,
        check=True,
        env=dict(os.environ, RAYON_NUM_THREADS=str(workers)),
    )
    elapsed = perf_counter() - t
    msg = result.stdout
    pts = re.search(r"(\d+) points \((\d+) in\)", msg)
    if not pts or "parse errors 0" not in msg or "truncated false" not in msg or day not in msg:
        raise ValueError("外部索引没有完整读完")
    out = target / ("date=" + day)
    if not (out / "manifest.json").exists():
        raise ValueError("外部索引没有提交清单")
    return dict(seconds=elapsed, size=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()), points=int(pts[1]))


def internal(root, files, day, workers):
    output = root / "days" / (day + ".parquet")
    flt = ExtractFilter(bbox=US50[0], extra_boxes=US50[1:], max_alt_ft=25000.0)
    types = load_type_table(str(root / "archives/types.json"))
    t = perf_counter()
    s = build_index(files, output, flt, workers=workers, types=types)
    elapsed = perf_counter() - t
    return dict(seconds=elapsed, size=sum(p.stat().st_size for p in output.parent.glob(day + "*")), points=s["points"])


def compare(root, workers):
    journal = root / "bench-index"
    results = []
    for i, day in enumerate(DAYS):
        files = parts_for(day, root / "archives", require_manifest=True)
        digest = sha256(files[0].parent / (files[0].name.split(".tar")[0] + ".json"))
        order = [("dopgeo", internal), ("dopplerprint", external)]
        for engine, job in order[::-1] if i % 2 == 0 else order:
            path = journal / (day + "-" + engine + ".json")
            if not path.exists():
                print(f"STEP 同机建库 · {len(results)}/6 · {engine} · {day}", flush=True)
                row = job(root, files, day, workers)
                save_once(path, dict(day=day, engine=engine, source=digest, workers=workers, **row))
            row = json.loads(path.read_bytes())
            if row["source"] != digest or row["workers"] != workers:
                raise ValueError("计时环境有变化")
            results.append(row)
            print(f"STEP 同机建库 · {len(results)}/6 · {engine} · {row['seconds']:.1f} s", flush=True)
    save_once(journal / "index.json", dict(schema="dopgeo.index-comparison/1", runs=results))
    print("STEP 两种索引完成", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    compare(a.root, a.workers)
