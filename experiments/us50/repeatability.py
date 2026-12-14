"""Freeze repeated-location predictions before computing distances."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from dopgeo.geo import haversine_m
from dopgeo.retrieval.consensus import intersect_rankings
from experiments.us50.prepare import KEY_MD5, check
from experiments.us50.score import scan


def read(path):
    return json.loads(path.read_bytes())


def predict(frozen):
    if scan(frozen) != read(frozen/"sha256.json"):
        raise ValueError("原始预测已变更")
    results = {}
    for mode in ("utc", "control"):
        rows = []
        for n in range(1, 21, 2):
            ranks = [read(frozen/mode/f"{i:02}.json")["prediction"]["ranked"] for i in (n,n+1)]
            rows.append(dict(pairs=[n, n+1], **intersect_rankings(*ranks)))
        results[mode] = rows
    return results


def score(work, seal):
    path = work/"intersections.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != seal:
        raise ValueError("预测已变更")
    predictions = read(path)
    mapping = read(work/"blinded/key/mapping.json")["pairs"]
    check(work/"key.csv", KEY_MD5)
    with (work/"key.csv").open() as handle:
        truth = {row["case"]: (float(row["observer_lat"]), float(row["observer_lon"]))
                 for row in csv.DictReader(handle)}
    results = {"prediction_sha256": seal}
    for mode, rows in predictions.items():
        for row in rows:
            coords = {truth[name] for index in row["pairs"] for name in mapping[index-1]}
            point = row.pop("midpoint")
            same_site = len(coords)==1
            error = float(haversine_m(*next(iter(coords)), *point)) if same_site and point else None
            row.update(same_site=same_site, error_m=error, unique=bool(point))
        same = [r for r in rows if r["same_site"]]
        summary = dict(total=len(rows), same=len(same), unique=sum(r["unique"] for r in same),
                       ambiguous=sum(r["ambiguous"] for r in same),
                       mixed_unique=sum(r["unique"] for r in rows if not r["same_site"]),
                       within_1km=sum(r["error_m"] is not None and r["error_m"]<=1000 for r in same))
        results[mode] = {"summary":summary, "rows":rows}
        print(mode, summary)
    return results


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    root=parser.parse_args().work
    pred = root/"intersections.json"
    with pred.open("x") as stream:
        json.dump(predict(root/"frozen"), stream, indent=2, allow_nan=False)
    digest = hashlib.sha256(pred.read_bytes()).hexdigest()
    (root/"intersections.sha256").write_text(digest)
    with (root/"repeatability.json").open("x") as stream:
        json.dump(score(root,digest),stream,indent=2,allow_nan=False)
    print("STEP 多次观测的交会检查已完成")
