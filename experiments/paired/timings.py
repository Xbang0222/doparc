"""Read isolated L4 timings. Keep early exits distinct from completed searches."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import median

from dopgeo.geo import haversine_m
from experiments.paired.duel import ENGINES, schedule
from experiments.paired.grade import sealed
from experiments.paired.matched import read, verify
from experiments.paired.provenance import compatible
from experiments.regional.common import save_once, sha256


def compare(raw, original):
    fields = ("status", "events", "used", "tracks", "passed", "reported")
    same = all(raw[k] == original[k] for k in fields)
    x, y = raw["point"], original["point"]
    if (x is None) != (y is None):
        return False, None
    return same, float(haversine_m(*x, *y)) if x is not None else None


def collect(root, dataset):
    grouped = {e: [] for e in ENGINES}
    directory = root / "paired" / dataset
    timing = directory / ("timing" if dataset == "single" else ".")
    checks = {e: read(timing / e / "seal.json") for e in ENGINES}
    files = {e: {} for e in ENGINES}
    originals = {e: sealed(root, dataset, e)[1] for e in ENGINES}
    rows = []
    for order, (_, expected, path, _) in enumerate(schedule(root, dataset), 1):
        engine = expected["engine"]
        dest = timing / engine / path.name
        data = read(dest)
        t = data["seconds"]
        if not compatible(data["signature"], expected) or not math.isfinite(t) or t <= 0 or order != data["order"]:
            raise ValueError("查询顺序、版本或时间不符")
        files[engine][path.name] = sha256(dest)
        ref = originals[engine][expected["mode"]][expected["index"]]
        r = data["result"]
        verify(r)
        same, gap = compare(r, ref)
        row = dict(
            group=expected["index"] + 1,
            mode=expected["mode"],
            seconds=t,
            events=r["events"],
            positioned=r["point"] is not None,
            status=r["status"],
            order=order,
            engine=engine,
        )
        if dataset == "single":
            row.update(same_decision=same, difference_m=gap)
        grouped[engine].append(row)
        rows.append(row)
    for engine in ENGINES:
        if checks[engine] != dict(engine=engine, files=files[engine], dataset=dataset, manifest=expected["input"]):
            raise ValueError("计时清单不完整")
    summary = {}
    for engine, group in grouped.items():
        s = [r["seconds"] for r in group]
        both = [
            a["seconds"]
            for a, b in zip(group, grouped[next(e for e in ENGINES if e != engine)], strict=True)
            if a["positioned"] and b["positioned"]
        ]
        summary[engine] = dict(
            n=len(s),
            seconds=sum(s),
            median_s=median(s),
            no_events=sum(r["events"] == 0 for r in group),
            positioned=sum(r["positioned"] for r in group),
            both=len(both),
            both_median_s=median(both) if both else None,
        )
        if dataset == "single":
            summary[engine].update(
                equal_decisions=sum(r["same_decision"] for r in group),
                max_m=max((r["difference_m"] for r in group if r["difference_m"] is not None), default=None),
            )
        print("STEP 同机计时复核", dataset, engine, summary[engine], flush=True)
    return dict(summary=summary, rows=rows, manifest=expected["input"], files=files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    save_once(
        a.out,
        dict(
            schema="dopgeo.timings/1",
            device="L4",
            workers=10,
            results={k: collect(a.root, k) for k in ("single", "phone")},
        ),
    )
