"""Locate loss of labeled flight pairs in a sealed, hierarchical search replay.

Counts are nested except ties and score comparisons. A "survivor" only preserves
the two identities; it need not be in the right part of the world.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def check_replay(first, other):
    """Compare every original observation, including nulls and missing results."""
    for key in ("dataset", "seed", "nulls", "diagnostic", "simulated_waveforms", "clips", "summary"):
        if first[key] != other[key]:
            raise ValueError(f"复跑不一致 {key}")
    for a, b in zip(first["groups"], other["groups"], strict=True):
        for key in ("pair", "paired", "same"):
            if a[key] != b[key]:
                raise ValueError(f"配对改变 {key}")
        if a["tests"].keys() != b["tests"].keys():
            raise ValueError("缺失一项对照")
        for mode, initial in a["tests"].items():
            actual = b["tests"][mode]
            if any(k not in actual or actual[k] != v for k, v in initial.items()):
                raise ValueError(f"复跑判定不同 {a['pair']} {mode}")


def joint(row):
    return row["matched"] == 2 and row["error_m"] is not None and row["error_m"] <= 1000


def classify(row):
    if joint(row):
        return "recovered" if row["accepted"] else "hit_but_withheld"
    if not row["stages"] or not row["stages"][0]["correct"]:
        return "not_in_coarse_grid"
    for i, s in enumerate(row["stages"]):
        if not s["correct"]:
            return f"absent_after_refinement_{i}"
        if not s["correct_survives"]:
            return f"pruned_{i}"
    return "winner_other_flights" if row["matched"] < 2 else "winner_wrong_place"


def summarize(rows, reference):
    h = [r for r in rows if joint(r)]
    missed = [r for r in rows if not joint(r)]
    labels = [classify(r) for r in rows]

    def rank(r):
        return r["reference_score"] - r["train_max"]

    return dict(
        n=len(rows),
        joint=len(h),
        accepted=sum(r["accepted"] for r in h),
        candidates=sum(bool(r["stages"] and r["stages"][0]["correct"]) for r in rows),
        survive=[sum(len(r["stages"]) > i and r["stages"][i]["correct_survives"] for r in rows) for i in range(3)],
        any_tie=sum(any(s["tied_best"] > 1 for s in r["stages"]) for r in rows),
        final_seeds_tie=sum(bool(r["stages"] and r["stages"][-1]["tied_best"] > 1) for r in rows),
        missed=len(missed),
        reference_stronger_in_misses=sum(r["train_max"] is not None and rank(r) > 1e-5 for r in missed),
        tied_with_reference_in_misses=sum(r["train_max"] is not None and abs(rank(r)) <= 1e-5 for r in missed),
        rejection_reasons=dict(Counter(reason for r in h for reason in r["reasons"])),
        breakdown=dict(sorted(Counter(labels).items())),
        groups={str(r["pair"]): why for r, why in zip(rows, labels, strict=True)},
        gained=[a["pair"] for a, b in zip(rows, reference, strict=True) if joint(a) and not joint(b)],
        lost=[a["pair"] for a, b in zip(rows, reference, strict=True) if not joint(a) and joint(b)],
    )


def build(folder):
    first = read(folder / "initial.json")
    base = read(folder / "brightness.json")
    check_replay(first, base)
    variants = {}
    inputs = {"initial": hashlib.sha256((folder / "initial.json").read_bytes()).hexdigest()}
    for name in ("brightness", "softcap", "partials", "uncapped", "adaptive"):
        path = folder / (name + ".json")
        if not path.exists():
            continue
        data = read(path)
        if name != data["transform"] or data["seed"] != base["seed"] or data["dataset"] != base["dataset"]:
            raise ValueError("变换或数据源不一致")
        inputs[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        groups = [g for g in data["groups"] if g["paired"]]
        ref = [g for g in base["groups"] if g["paired"]]
        if [g["pair"] for g in groups] != [g["pair"] for g in ref]:
            raise ValueError("变换改变了配对条件")
        table = {}
        for mode, expected in data["summary"]["modes"].items():
            s = summarize([g["tests"][mode] for g in groups], [g["tests"][mode] for g in ref])
            if (s["joint"], s["n"]) != (expected["joint"], expected["pairs"]):
                raise ValueError("汇总分母或判定不匹配")
            table[mode] = s
            if mode in ("real", "clean", "drift"):
                print(
                    "STEP",
                    name,
                    mode,
                    "survive",
                    s["survive"],
                    "ties",
                    s["any_tie"],
                    "stronger",
                    s["reference_stronger_in_misses"],
                    "equal",
                    s["tied_with_reference_in_misses"],
                    s["breakdown"],
                    "gain",
                    s["gained"],
                    "loss",
                    s["lost"],
                    flush=True,
                )
        variants[name] = table
    return dict(schema="dopgeo.retention/1", replay_identical=True, inputs=inputs, variants=variants)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    a.output.write_text(
        json.dumps(build(a.folder), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
