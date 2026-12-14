"""Grade the conditional 16-site clock search after all 32 answers are sealed."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from dopgeo.geo import haversine_m
from dopgeo.joint import Settings
from dopgeo.retrieval.clock import ClockPlan
from dopgeo.retrieval.search import SearchPlan
from experiments.regional.common import save_once, sha256
from experiments.regional.grade_external import fingerprint

CLOCK = ClockPlan(-30, 30)
N = 16


def read(path):
    return json.loads(path.read_bytes())


def check_trials(trials, zero_score, selected):
    """Verify the lag grid, winner and zero-lag result against the independent original run."""
    initial = CLOCK.initial()
    first = trials[: len(initial)]
    if [t["lag_s"] for t in first] != initial or any(t["phase"] != "coarse" for t in first):
        raise ValueError("粗搜索时钟不一致")
    if any(t["score"] is not None and not math.isfinite(t["score"]) for t in trials):
        raise ValueError("时钟得分异常")
    second = trials[len(initial) :]
    refine = CLOCK.refine({t["lag_s"]: t["score"] for t in first})
    if [t["lag_s"] for t in second] != refine or any(t["phase"] != "fine" for t in second):
        raise ValueError("细搜索时钟不一致")
    scores = {t["lag_s"]: t["score"] for t in trials}
    best = min((k for k, v in scores.items() if v is not None), key=lambda k: (-scores[k], k), default=None)
    if selected != best:
        raise ValueError("采用的延迟与训练分不一致")
    value = scores[0]
    if value is None or zero_score is None:
        if value != zero_score:
            raise ValueError("零偏移候选有无不一致")
        return 0
    error = abs(value - zero_score)
    if error > 1e-6:
        raise ValueError(f"零偏移与原排名相差 {error:.8g}")
    return error


def seal(root, dest):
    baseline = root / "predictions"
    if fingerprint(root, "newfield") != read(baseline / "sha256.json"):
        raise ValueError("固定时钟基线已经变化")
    expected_plan = json.loads(json.dumps(asdict(SearchPlan())))
    cfg = asdict(Settings(c=340, max_range_m=25000, delay_max_s=0))
    records = {}
    for clock in ("utc", "control"):
        for i in range(1, N + 1):
            file = f"{clock}/{i:02}.json"
            v = read(dest / file)
            pred = v["prediction"]
            if (
                v["pair"] != i
                or v["mode"] != clock
                or v["profile"] != "clock30"
                or v["clock"] != asdict(CLOCK)
                or v["plan"] != expected_plan
                or v["cfg"] != cfg
                or pred["status"] not in ("candidate", "inconclusive")
            ):
                raise ValueError("算法、时钟或编号不一致")
            old = read(baseline / file)["prediction"]["ranked"]
            zero = old[0]["score"] if old else None
            err = check_trials(pred["clock_trials"], zero, pred["ranked_lag_s"])
            records[file] = dict(sha256=sha256(dest / file), zero_abs_error=err)
    save_once(dest / "sha256.json", dict(entries=records, baseline=sha256(baseline / "sha256.json")))


def score(root, dest):
    seal(root, dest)
    refs = read(root / "key/reference.json")
    base = read(root / "predictions/metrics.json")["subsets"]["center"]
    info = dict(
        schema="dopgeo.regional-clock/1",
        dataset="newfield",
        exploratory=True,
        profile="clock30",
        clock=asdict(CLOCK),
        ground_truth_lag=False,
        seal=sha256(dest / "sha256.json"),
        results={},
    )
    for mode in ("utc", "control"):
        rows = []
        for i in range(1, N + 1):
            record = read(dest / mode / f"{i:02}.json")["prediction"]
            other = base[mode]["rows"][i - 1]
            if other["pair"] != i:
                raise ValueError("基准序号错位")
            d = [float(haversine_m(*refs[i - 1], x["lat"], x["lon"])) for x in record["ranked"]]
            rows.append(
                dict(
                    pair=i,
                    error_m=d[0] if d else None,
                    best20_m=min(d, default=None),
                    within_1km=bool(d and d[0] <= 1000),
                    baseline=other["error_m"] is not None and other["error_m"] <= 1000,
                    checks=sum(x["supported"] for x in record["checks"]),
                    reasons=record["reasons"],
                    accepted=record["status"] == "candidate",
                    ranked_lag_s=record["ranked_lag_s"],
                    lag_s=record["lag_s"],
                    trials=len(record["clock_trials"]),
                )
            )
        s = dict(
            n=len(rows),
            trials=sum(r["trials"] for r in rows),
            valid=sum(r["error_m"] is not None for r in rows),
            baseline=sum(r["baseline"] for r in rows),
            within_1km=sum(r["within_1km"] for r in rows),
            within_250m=sum(r["error_m"] is not None and r["error_m"] <= 250 for r in rows),
            gained=sum(not r["baseline"] and r["within_1km"] for r in rows),
            lost=sum(r["baseline"] and not r["within_1km"] for r in rows),
            any20=sum(r["best20_m"] is not None and r["best20_m"] <= 1000 for r in rows),
            accepted=sum(r["accepted"] for r in rows),
            supported_both=sum(r["checks"] == 2 for r in rows),
            ambiguous=sum(r["lag_s"] is None for r in rows),
            wrong_pass=sum(r["accepted"] and (mode != "utc" or not r["within_1km"]) for r in rows),
        )
        info["results"][mode] = dict(summary=s, rows=rows)
        print("STEP 共同时钟", mode, s, flush=True)
    save_once(dest / "metrics.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["seal", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    (seal if a.action == "seal" else score)(a.root, a.dest)
