"""Paired summaries use every planned query, including abstentions and wrong clocks."""

from __future__ import annotations

from collections import Counter
from statistics import median

ENGINES = ("dopplerprint", "dopgeo")
MODES = ("utc", "control")
THRESHOLDS = (100, 250, 500, 1000)


def close(row, meters):
    return row["error_m"] is not None and row["error_m"] <= meters


def success(row, dataset):
    return close(row, 500) if dataset == "single" else row["passed"] and close(row, 1000)


def totals(rows, dataset, mode):
    if not rows or mode not in MODES or dataset not in ("single", "phone", "field"):
        raise ValueError("未知任务或空表")
    if [r["group"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("配对编号非连续")
    distances = [r["error_m"] for r in rows if r["error_m"] is not None]
    if any(not 0 <= d <= 21_000_000 for d in distances) or any(
        r["error_m"] is None and (r["passed"] or r["reported"]) for r in rows
    ):
        raise ValueError("无效距离或空结果被当作定位")
    limit = 500 if dataset == "single" else 1000
    hit = sum(close(r, limit) for r in rows)
    eligible = sum(r["passed"] for r in rows)
    wrong = sum(r["passed"] and (mode == "control" or not close(r, limit)) for r in rows)
    out = dict(
        n=len(rows),
        detected=sum(r["events"] > 0 for r in rows),
        at_least_two=sum(r["events"] >= 2 for r in rows),
        selected_two=sum(r["used"] >= 2 for r in rows),
        positioned=len(distances),
        reported=sum(r["reported"] for r in rows),
        median_m=median(distances) if distances else None,
        passed=eligible,
        accepted_hit=eligible - wrong,
        wrong_pass=wrong,
        declined_hit=sum(not r["passed"] and close(r, limit) for r in rows),
        visible_hit=sum(close(r, limit) and r["reported"] for r in rows),
        primary=(hit if dataset == "single" else eligible - wrong) if mode == "utc" else 0,
        states=dict(Counter(r["status"] for r in rows)),
    )
    out.update({"within_" + str(m) + "m": sum(close(r, m) for r in rows) for m in THRESHOLDS})
    if dataset != "field":
        out.update(
            correct_tracks=sum(r["exact"] for r in rows),
            contains_tracks=sum(r["contains"] for r in rows),
            extra_tracks=sum(r["tracks"] > r["expected"] for r in rows),
            correct_and_close=sum(r["exact"] and close(r, limit) for r in rows),
            passed_and_exact=sum(r["passed"] and r["exact"] and close(r, limit) for r in rows),
        )
    return out


def contrast(results, dataset):
    a, b = [results[e]["rows"] for e in ENGINES]
    tally = {"both": 0, "neither": 0, **dict.fromkeys(ENGINES, 0)}
    for left, right in zip(a, b, strict=True):
        if left["group"] != right["group"]:
            raise ValueError("不是同一道题")
        x = success(left, dataset)
        y = success(right, dataset)
        tally[("both" if x else "neither") if x == y else ENGINES[int(y)]] += 1
    return tally
