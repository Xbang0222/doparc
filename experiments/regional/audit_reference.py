"""Post hoc only. Is there a matching line on a recorded nearby flight at the reference?

The anonymous ranker is never given this file or the reference. Do not interpret
a match here as aircraft identity, probability of audibility or a new blind hit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dopgeo.backend import CPU
from dopgeo.geo import haversine_m
from dopgeo.joint import Settings
from dopgeo.retrieval.search import SearchPlan, check_power, evaluate
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from dopgeo.spectral import AudioEvent, audio_frames
from experiments.regional.common import save_once, sha256
from experiments.regional.grade_external import SUBSETS, fingerprint


def measure(bank, frames, point, cfg, plan):
    ids = np.flatnonzero(haversine_m(bank.lat, bank.lon, *point[:2]) <= plan.grid.radius)
    if not len(ids):
        return []
    xyz = bank.xyz(ids, *point)
    power, pitch = evaluate(bank, frames, ids, xyz, cfg, plan, CPU)
    results = []
    for i in np.flatnonzero(np.isfinite(power)):
        j = ids[i]
        tr = bank.track(j)
        code = str(bank.code[j])
        e = AudioEvent("audit", bank.epoch, code, tr, *frames)
        check = check_power(e, xyz[i : i + 1], pitch[i], power[i], cfg, plan)
        distance = np.linalg.norm(tr.P - xyz[i], axis=1)
        arrival = tr.t + distance / cfg.c - bank.epoch
        mask = (arrival >= 0) & (arrival < bank.duration)
        minimum = float(distance[mask].min()) if mask.any() else None
        results.append(dict(code=code, power=float(power[i]), supported=check["supported"], minimum=minimum))
    return results


def pair_check(items, winner):
    pairs = [(a, b) for a in items[0] for b in items[1] if a["code"] != b["code"]]
    field = dict(
        geometric=bool(pairs),
        near_3km=False,
        near_6km=False,
        any_supported=False,
        best_supported=False,
        reference_minus_winner=None,
    )
    if pairs:

        def value(pair):
            return float(np.log1p([r["power"] for r in pair]).mean())

        def supported(pair):
            return all(r["supported"] for r in pair)

        top = max(pairs, key=value)
        field.update(
            best_supported=supported(top),
            any_supported=any(supported(p) for p in pairs),
            reference_minus_winner=value(top) - winner if winner is not None else None,
        )
        for km in (3, 6):
            field[f"near_{km}km"] = any(
                all(r["minimum"] is not None and r["minimum"] <= km * 1000 for r in p) for p in pairs
            )
    return field


def run(root, dataset, tiles):
    fixed = root / "predictions"
    seal = fixed / "sha256.json"
    if fingerprint(root, dataset) != json.loads(seal.read_bytes()):
        raise ValueError("封存摘要不一致")
    grade = json.loads((fixed / "metrics.json").read_bytes())
    if grade["seal_sha256"] != sha256(seal):
        raise ValueError("不是同一轮评测")
    refs = np.array(json.loads((root / "key/reference.json").read_bytes()))
    z = Terrain(str(tiles), 10).elevation(*refs.T) + 2.0
    queries = json.loads((root / "input/queries.json").read_bytes())
    plan = SearchPlan()
    cfg = Settings(delay_max_s=0, c=340, max_range_m=25000)
    result = dict(
        posthoc=True,
        uses_reference=True,
        tracks_labelled=False,
        seal_sha256=sha256(seal),
        minimum="Minimum slant range among 1 Hz samples arriving inside clip at exact reference.",
        reference="Only V1-eligible tracks. Best pair by training power. No location change or clock fitting.",
        subsets={},
    )
    for subset, (a, b) in SUBSETS[dataset].items():
        both = {}
        for mode in ("utc", "control"):
            rows = []
            for i in range(a, b + 1):
                raw = json.loads((fixed / mode / f"{i:02}.json").read_bytes())["prediction"]
                power = raw["ranked"][0]["score"] if raw["ranked"] else None
                items = []
                for clip in queries[i - 1]:
                    file = clip["name"] + ".npz"
                    bank = Bank.load(root / "banks" / mode / file)
                    with np.load(root / "input" / file) as w:
                        frames = audio_frames("audit", w["x"], int(w["sr"]), cfg)
                    items.append(measure(bank, frames, (*refs[i - 1], z[i - 1]), cfg, plan))
                r = pair_check(items, power)
                g = grade["subsets"][subset][mode]["rows"][i - a]
                if r["geometric"] != g["geometric_distinct"]:
                    raise ValueError("参考点航迹数量不一致")
                rows.append(dict(pair=i, **r))
                if i % 5 == 0:
                    print(f"STEP 参考位置查因 {mode} · {i}/{b}", flush=True)
            stats = {
                k: sum(r[k] for r in rows)
                for k in ("geometric", "near_3km", "near_6km", "best_supported", "any_supported")
            }
            stats.update(
                n=len(rows),
                higher_at_reference=sum(
                    r["reference_minus_winner"] is not None and r["reference_minus_winner"] > 0 for r in rows
                ),
            )
            print("STEP", subset, mode, stats, flush=True)
            both[mode] = dict(rows=rows, summary=stats)
        result["subsets"][subset] = both
    save_once(fixed / "reference-check.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=SUBSETS)
    p.add_argument("root", type=Path)
    p.add_argument("terrain", type=Path)
    a = p.parse_args()
    run(a.root, a.dataset, a.terrain)
