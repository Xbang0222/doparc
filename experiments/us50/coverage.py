"""Post-score decomposition of true track exclusions. Read-only. Does not produce search inputs."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from dopgeo.retrieval.tracks import Bank, time_slice
from dopgeo.store import FlightStore
from experiments.us50.cache import date
from experiments.us50.prepare import KEY_MD5, check
from experiments.us50.score import scan


def inspect_event(root, code, name):
    bank = Bank.load(root / "banks" / "utc" / (name+".npz"))
    day = date(bank.epoch)
    meta = pd.read_parquet(root / "days" / (day+"_aircraft.parquet"), columns=["icao", "reg"])
    ids = meta.loc[meta.reg == code, "icao"].tolist()
    if not ids:
        return {"status": "registration_not_in_daily_index"}
    if np.isin(bank.code, ids).any():
        return {"status": "included"}
    begin, end = bank.epoch, bank.epoch + bank.duration
    store = FlightStore(root/"days"/(day+".parquet"), begin-90, end+5)
    aircraft = np.flatnonzero(np.isin(store.icao, ids))
    if not len(aircraft):
        return {"status": "no_data_near_window"}
    # Re-run exactly the forward filter with just the speed condition relaxed.
    # Keep the same input window, gaps, emission range and subsonic bounds.
    relaxed = time_slice(store, begin, bank.duration, speeds=(0,339.9))
    if np.isin(relaxed.code, ids).any():
        return {"status": "speed_filter"}
    segs = [leg for ac in aircraft for leg in store.segments(ac, begin-25000/340-2, end+2, min_len_s=1)]
    if not segs:
        return {"status": "no_continuous_segment"}
    eligible = [s for s in segs if s.t[0]<=begin+.5 and s.t[-1]>=end-25000/340-.5]
    if eligible:
        return {"status": "invalid_or_supersonic_segment"}
    return dict(status="window_not_covered", segments=len(segs),
                max_contiguous_s=int(max(np.ptp(s.t) for s in segs)))


def inspect(root):
    if scan(root/"frozen") != json.loads((root/"frozen/sha256.json").read_bytes()):
        raise ValueError("需要先核对首轮封存文件")
    check(root/"key.csv", KEY_MD5)
    mapping = json.loads((root / "blinded/key/mapping.json").read_bytes())
    rows = []
    for i, pair in enumerate(mapping["pairs"], 1):
        for j, label in enumerate(pair):
            name = f"event_{2*i-1+j:02}"
            rows.append(dict(pair=i, segment=j+1, **inspect_event(root, label.split("_")[0], name)))
    return dict(rows=rows, counts=dict(Counter(r["status"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    report = inspect(args.work)
    (args.work/"coverage.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("STEP 航迹漏检审计完成", report["counts"])
    for row in report["rows"]:
        if row["status"]!="included":
            print(row)
