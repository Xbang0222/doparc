"""Grade the fixed calendar-day extension without disclosing aircraft IDs, epochs or coordinates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.us50.date_series import digest, read, seal
from experiments.us50.prepare import day_at
from experiments.us50.score import aggregate, make_grader


def joint_hit(row):
    return bool(row["same_site"] and row["matched"] == 2 and row["error_m"] is not None
                and row["error_m"] <= 1000 and row["time_error_s"] is not None and row["time_error_s"] <= 30)


def expected_queries(queries):
    # Regenerate job membership independently of the execution log.
    days = sorted({day_at(item["epoch"]) for pair in queries for item in pair})
    for n, (first, second) in enumerate(queries, 1):
        day = day_at(first["epoch"])
        if day != day_at(second["epoch"]):
            continue
        delta = round(second["epoch"] - first["epoch"], 6)
        other = days[(days.index(day) + 1) % len(days)]
        yield f"date/{n:02}", {"day": day, "delta_s": delta}
        yield f"shift/{n:02}", {"day": other, "delta_s": delta}


def summarize(rows):
    summary = aggregate(rows)
    valid = [r["time_error_s"] for r in rows if r["time_error_s"] is not None and r["same_site"]]
    summary.update(
        joint_hits=sum(r["joint_hit"] for r in rows),
        accepted_joint_hits=sum(r["joint_hit"] and r["accepted"] for r in rows),
        within_30s=sum(v <= 30 for v in valid),
        median_time_error_s=float(np.median(valid)) if valid else None,
        p90_time_error_s=float(np.percentile(valid, 90)) if valid else None,
        reused=sum(r["reused"] for r in rows),
    )
    return summary


def evaluate(inputs, out, blind, truth, days):
    manifest = out / "sha256.json"
    hashes = read(manifest)
    if not hashes or hashes != seal(inputs, out):
        raise ValueError("封存后预测内容有变动")
    one, queries, mapping, sites = make_grader(blind, truth, days)
    expected = dict(expected_queries(queries))
    listing = read(inputs / "jobs.json")
    if listing["jobs"] != list(expected) or set(hashes) != set(expected):
        raise ValueError("日期任务缺失、重复或与原始 UTC 配对不符")
    skipped = [n for n in range(1, len(queries)+1) if f"date/{n:02}" not in hashes]
    if listing["cross_day"] != skipped:
        raise ValueError("跨日排除列表不符")
    rows = {"date": [], "shift": []}
    for name, query in expected.items():
        if read(inputs / name / "query.json") != query:
            raise ValueError(f"配对的日期或间隔不符 {name}")
        mode, key = name.split("/")
        n = int(key)
        folder = out / name
        pred = read(folder / "prediction.json")["prediction"]
        row = one(pred, n, wrong_day=mode == "shift")
        epoch = queries[n-1][0]["epoch"]
        stages = pred["stats"]
        funnel = read(folder / "seeds.json")
        if stages[0]["groups"] != funnel.get("shortlist", 0):
            raise ValueError("首级未覆盖所有时空候选")
        reused = (folder / "from_v1").exists()
        if reused and (mode != "date" or n != mapping["date_pair"]):
            raise ValueError("意外复用了非首轮日期样本")
        row.update(
            time_error_s=abs(pred["ranked"][0]["epoch"]-epoch) if pred["ranked"] else None,
            stats=stages, funnel=funnel, cells=stages[0]["valid"],
            comparisons=sum(s["points"] for s in stages),
            elapsed_s=funnel["seconds"] + sum(s["seconds"] for s in stages), reused=reused,
        )
        row["joint_hit"] = joint_hit(row)
        rows[mode].append(row)
    result = dict(dataset="10.5281/zenodo.24075029", sites=sites, cross_day=skipped,
                  seal_sha256=digest(manifest))
    for mode, selected in rows.items():
        result[mode] = dict(rows=selected, summary=summarize(selected))
    result["date"]["new_only"] = summarize([r for r in rows["date"] if not r["reused"]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "out", "blind", "truth", "days"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    result = evaluate(a.inputs, a.out, a.blind, a.truth, a.days)
    with (a.out / "metrics.json").open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    for mode in ("date", "shift"):
        print(mode, result[mode]["summary"])


if __name__ == "__main__":
    main()
