"""Seal a multi-source run before scoring; never export reference or guessed coordinates."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from dopgeo.geo import haversine_m
from dopgeo.joint import Settings
from dopgeo.retrieval.profiles import profile
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from experiments.regional.common import save_once, sha256

SUBSETS = {
    "newfield": {"center": (1, 16), "curve": (17, 32)},
    "reselect": {k: (16 * i + 1, 16 * i + 16) for i, k in enumerate(("seven", "A", "B", "C", "D"))},
    "arctic90": {"curve": (1, 11), "assisted": (12, 70)},
    "parks": {"classifier": (1, 12), "curve": (13, 24)},
    "arctic": {"classifier": (1, 11), "curve": (12, 22), "conditional": (23, 81), "assisted": (82, 140)},
    "replication": {"classifier": (1, 36), "curve": (37, 72), "extra": (73, 108)},
    "lines": {"leading": (1, 18), "secondary": (19, 36)},
    "vireo": {"fixed": (1, 18), "screened": (19, 36)},
    "forest": {"forest": (1, 52)},
    "xc": {"conditional": (1, 4), "additional": (5, 5)},
}


def fingerprint(root, name, method="v1"):
    source = json.loads((root / "source.json").read_bytes())
    queries = root / "input/queries.json"
    pairs = json.loads(queries.read_bytes())
    expected = max(last for _, last in SUBSETS[name].values())
    if len(pairs) != expected or sha256(queries) != source["inputs_sha256"]:
        raise ValueError("输入时间窗与来源不一致")
    entries = {}
    config = json.loads(json.dumps(asdict(profile(method))))
    for i, (pair, clips) in enumerate(zip(pairs, source["windows"], strict=True), 1):
        if len(pair) != 2:
            raise ValueError("缺少配对")
        for j, (entry, clip) in enumerate(zip(pair, clips, strict=True)):
            if entry["name"] != f"event_{2 * i - 1 + j:03}" or clip["name"] != entry["name"]:
                raise ValueError("录音序号不一致")
            with np.load(root / "input" / (entry["name"] + ".npz"), allow_pickle=False) as z:
                seconds = {"arctic90": 90, "newfield": 60, "reselect": 60}.get(name, 30)
                if (
                    int(z["sr"]) != 8000
                    or entry["duration_s"] != seconds
                    or z["x"].shape != (seconds * 8000,)
                    or hashlib.sha256(z["x"].tobytes()).hexdigest() != clip["waveform_sha256"]
                ):
                    raise ValueError("波形与来源不同")
        for mode in ("utc", "control"):
            key = f"{mode}/{i:02}.json"
            path = root / "predictions" / key
            obj = json.loads(path.read_bytes())
            if (
                obj["mode"] != mode
                or obj["pair"] != i
                or obj["profile"] != method
                or obj["plan"] != config
                or obj["cfg"] != asdict(Settings(c=340, delay_max_s=0, max_range_m=25000))
                or obj["prediction"]["status"] not in ("inconclusive", "candidate")
            ):
                raise ValueError("预测与固定条件不符")
            entries[key] = sha256(path)
    seal = dict(dataset=name, entries=entries, source_sha256=sha256(root / "source.json"))
    if method != "v1":
        seal["profile"] = method
    return seal


def summarize(rows):
    valid = [r["error_m"] for r in rows if r["error_m"] is not None]
    return dict(
        planned=len(rows),
        valid=len(valid),
        detected_both=sum(r["detected"] == 2 for r in rows),
        supported_both=sum(r["supported"] == 2 for r in rows),
        geometric_distinct=sum(r["geometric_distinct"] for r in rows),
        accepted=sum(r["accepted"] for r in rows),
        accepted_far=sum(r["accepted"] and (r["error_m"] is None or r["error_m"] > 1000) for r in rows),
        within_250m=sum(x <= 250 for x in valid),
        within_1km=sum(x <= 1000 for x in valid),
        top20_within_1km=sum(r["best_20_m"] is not None and r["best_20_m"] <= 1000 for r in rows),
        median_m=float(np.median(valid)) if valid else None,
    )


def score(root, name, terrain, method="v1"):
    from experiments.field.audit_field import geometric

    output = root / "predictions"
    seal = output / "sha256.json"
    if fingerprint(root, name, method) != json.loads(seal.read_bytes()):
        raise ValueError("判分前输入或预测发生改变")
    refs = json.loads((root / "key/reference.json").read_bytes())
    source = json.loads((root / "source.json").read_bytes())
    queries = json.loads((root / "input/queries.json").read_bytes())
    if len(refs) != len(queries):
        raise ValueError("缺少参考点")
    result = dict(dataset=name, seal_sha256=sha256(seal), tracks_labeled=False, subsets={})
    if method != "v1":
        result["profile"] = method
    heights = terrain.elevation(*np.asarray(refs).T) + 2.0
    for subset, (start, stop) in SUBSETS[name].items():
        both = {}
        for mode in ("utc", "control"):
            rows = []
            for i in range(start, stop + 1):
                pt = refs[i - 1]
                pred = json.loads((output / mode / f"{i:02}.json").read_bytes())["prediction"]
                d = [float(haversine_m(*pt, v["lat"], v["lon"])) for v in pred["ranked"]]
                ids = []
                shifts = []
                for e in queries[i - 1]:
                    bank = Bank.load(root / "banks" / mode / (e["name"] + ".npz"))
                    shifts.append(bank.epoch - e["epoch"])
                    ids.append(geometric(bank, *pt, heights[i - 1]))
                if (
                    len(set(shifts)) != 1
                    or abs(shifts[0]) != (3600 if mode == "control" else 0)
                    or (
                        name in ("replication", "arctic", "parks", "arctic90", "newfield", "reselect")
                        and mode == "control"
                        and shifts[0] != 3600
                    )
                ):
                    raise ValueError("对照航迹库时钟不正确")
                rows.append(
                    dict(
                        pair=i,
                        same_site=True,
                        accepted=pred["status"] == "candidate",
                        reasons=pred["reasons"],
                        error_m=d[0] if d else None,
                        best_20_m=min(d, default=None),
                        detected=sum(e["detected"] for e in source["windows"][i - 1]),
                        supported=sum(c["supported"] for c in pred["checks"]),
                        geometric_windows=sum(bool(v) for v in ids),
                        geometric_distinct=all(ids) and len(ids[0] | ids[1]) > 1,
                    )
                )
            both[mode] = dict(rows=rows, summary=summarize(rows))
            print(subset, mode, both[mode]["summary"], flush=True)
        result["subsets"][subset] = both
    save_once(output / "metrics.json", result)
    print(f"STEP {name} 封存判分完成")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("seal", "score"))
    p.add_argument("name", choices=tuple(SUBSETS))
    p.add_argument("root", type=Path)
    p.add_argument("--terrain", type=Path)
    p.add_argument("--profile", choices=("v1", "dense", "motion", "carrier-path"), default="v1")
    a = p.parse_args()
    if a.action == "seal":
        save_once(a.root / "predictions/sha256.json", fingerprint(a.root, a.name, a.profile))
        print("STEP 预测完整，已封存")
    elif a.terrain:
        score(a.root, a.name, Terrain(str(a.terrain), 10), a.profile)
    else:
        p.error("需要 --terrain")
