"""Explain possible spatial coverage after sealing. Does not rank or label audibility."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from dopgeo.geo import haversine_m
from dopgeo.joint import within_range
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from experiments.field.catalog import SOURCE
from experiments.field.grade import digest, evaluate
from experiments.field.prepare import pairs

PASSES_SHA256 = "13753887f5547e9252b1735cfedfb3600645926e4da32262c461df5f196febe3"


def external(root, *, source="Eclipse Soundscapes (Zenodo)"):
    path = root / "passes.jsonl"
    if not path.is_file():
        with urlopen(SOURCE + path.name, timeout=60) as response:
            path.write_bytes(response.read())
    if digest(path) != PASSES_SHA256:
        raise ValueError("公开过飞清单版本不一致")
    records = defaultdict(list)
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if (source is not None and row["source"] != source) or row.get("ground_status") is not False:
                continue
            epoch = datetime.fromisoformat(row["closest_approach_utc"].replace("Z", "+00:00")).timestamp()
            records[row["recording_id"]].append((epoch, row["slant_distance_m"], row["aircraft_hash"]))
    return records


def geometric(bank, lat, lon, height):
    """Probe true point directly, not the neighbouring grid. No inference about sound."""
    mids = haversine_m(bank.lat, bank.lon, lat, lon)
    selected = set()
    first = bank.epoch + 0.25
    last = first + np.floor((bank.duration - 0.5) / 0.25) * 0.25
    for i in np.flatnonzero(mids <= 15000):
        xyz = bank.xyz(i, lat, lon, height)
        if within_range(bank.track(i), xyz, np.array([first]), np.array([last]), 340.0, 25000.0)[0, 0]:
            selected.add(bank.code[i])
    return selected


def category(left, right):
    if not left or not right:
        return "one_window" if left or right else "neither"
    return "distinct" if len(left | right) > 1 else "same_aircraft_only"


def summarize(rows, field):
    out = {}
    for label in ("distinct", "same_aircraft_only", "one_window", "neither"):
        group = [r for r in rows if r[field] == label]
        out[label] = dict(pairs=len(group), near=sum(r["near"] for r in group))
    return out


def audit(root):
    out = root / "predictions"
    metrics = json.loads((out / "metrics.json").read_bytes())
    if evaluate(out, root) != metrics or digest(root / "input/queries.json") != metrics["input_sha256"]:
        raise ValueError("原始结果或输入发生改变")
    entries = json.loads((out / "queries.json").read_bytes())
    published = external(root)
    terrain = Terrain(str(root / "terrain"), 10)
    rows = []
    for i, (pair, queries) in enumerate(zip(pairs(root), entries, strict=True), 1):
        lat, lon = float(pair[0]["public_latitude"]), float(pair[0]["public_longitude"])
        height = float(terrain.elevation(lat, lon)[0]) + 2.0
        groups = defaultdict(list)
        for record, q in zip(pair, queries, strict=True):
            bank = Bank.load(root / "banks/utc" / (q["name"] + ".npz"))
            if bank.epoch != q["epoch"] or bank.duration != q["duration_s"]:
                raise ValueError("缓存与固定时钟不同")
            groups["reference_probe"].append(geometric(bank, lat, lon, height))
            for distance in (3000, 6000, 10000):
                observed = {
                    code
                    for t, slant, code in published[record["recording_id"]]
                    if q["epoch"] <= t < q["epoch"] + q["duration_s"] and slant <= distance
                }
                groups[f"observed_{distance}m"].append(observed)
        error = metrics["utc"]["rows"][i - 1]["error_m"]
        rows.append(
            dict(pair=i, near=error is not None and error <= 1000, **{k: category(*v) for k, v in groups.items()})
        )
        if i % 10 == 0:
            print(f"STEP 事后航迹覆盖复核 {i}/{len(entries)}", flush=True)
    data = dict(
        seal_sha256=metrics["seal_sha256"],
        published_passes_sha256=PASSES_SHA256,
        posthoc=True,
        uses_reference=True,
        estimates_audibility=False,
        reference_probe="V1 start and end coverage and 25 km range at exact point, "
                        "midpoints within 15 km by great-circle distance. Not an exact grid recall bound.",
        observed="AircraftWitness observed closest sample inside the recording, unshifted clock, "
                 "ground_status=false, slant range cutoff. Missing observations count as no published pass.",
        summary={name: summarize(rows, name) for name in groups},
        rows=rows,
    )
    print(json.dumps(data["summary"], indent=2))
    with (out / "coverage.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
