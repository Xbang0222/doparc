"""Link independent four-passage cohorts, subset tests, and post-hoc checks to their frozen parents."""

from __future__ import annotations

from .evidence_summary import checksum, load, quartets


def hits(rows):
    return {r["group"] for r in rows if r["error_m"] is not None and r["error_m"] <= 1000}


def diagnosis(folder, mode):
    doc = load(folder / "diagnosis.json")
    if not (
        doc["parent"] == checksum(folder / "metrics.json")
        and doc["posthoc"]
        and doc["uses_reference"]
        and doc["schema"] == "dopgeo.reference-grid/1"
        and doc["radius_m"] == 1000
    ):
        raise ValueError("参考点事后复核与原实验不一致")
    reasons = ("hit", "local_wins", "local_not_higher", "no_assignment", "missing_rank", "unsearched")
    for trial in ("utc", "control"):
        table = doc["results"][trial][mode]
        stats = table["summary"]
        rows = table["rows"]
        if (
            len(rows) != stats["n"]
            or len({row["group"] for row in rows}) != len(rows)
            or sum(stats[r] for r in reasons) != stats["n"]
            or any(sum(r["reason"] == k for r in rows) != stats[k] for k in reasons)
        ):
            raise ValueError("参考点复核原因没有覆盖每个站点")
    return doc["results"]["utc"][mode]["summary"]


def cohort(folder):
    info = quartets(folder)
    parent = folder / "metrics.json"
    doc = load(parent)
    sub = load(folder / "subset-metrics.json")
    n = info["n"]
    if (
        sub["parent"] != checksum(parent)
        or sub["n"] != n
        or sub["seal_sha256"] != checksum(folder / "subsets.json")
        or load(folder / "subsets.json")["base"] != doc["seal_sha256"]
    ):
        raise ValueError("过飞组合没有对应相同的实验")
    for trial in ("utc", "control"):
        for key, method in sub["results"][trial]["methods"].items():
            rows = method["rows"]
            if (
                len(rows) != n
                or [r["group"] for r in rows] != list(range(1, n + 1))
                or len(hits(rows)) != method["summary"]["within_1km"]
                or (key in doc["results"][trial] and rows != doc["results"][trial][key]["rows"])
            ):
                raise ValueError("组合排名与同一组录音不符")
        for key, values in doc["audit"][trial]["summary"].items():
            if sum(row[key] for row in doc["audit"][trial]["rows"]) != values["events"]:
                raise ValueError("附近航迹复核数量不一致")
    utc = sub["results"]["utc"]
    stats = diagnosis(folder, "all")
    if stats["n"] != n or stats["hit"] != info["results"]["utc"]["all"]["within_1km"]:
        raise ValueError("事后复核改变了第一名命中数")
    return dict(
        n=n,
        diagnosis=stats,
        near=info["results"]["utc"]["audit"]["near"]["events"],
        supported=info["results"]["utc"]["audit"]["near_supported"]["events"],
        hits={m: v["summary"]["within_1km"] for m, v in utc["methods"].items()},
        wrong=info["results"]["control"]["all"]["accepted"],
        oracle=utc["oracle"],
    )


def collect(root):
    pilot = root / "regional" / "quartets"
    groups = {key: cohort(root / "regional" / key) for key in ("quartets", "props", "jets")}
    file = pilot / "clock" / "metrics.json"
    clock = load(file)
    baseline = load(pilot / "metrics.json")
    if (
        clock["parent"] != checksum(pilot / "metrics.json")
        or clock["seal_sha256"] != checksum(file.with_name("sha256.json"))
        or not clock["exploratory"]
        or clock["ground_truth_lag"]
        or (clock["clock"]["low"], clock["clock"]["high"]) != (-30, 30)
    ):
        raise ValueError("扩展时钟实验依据不符")
    for trial in ("utc", "control"):
        data = clock["results"][trial]
        rows = data["rows"]
        before = hits(baseline["results"][trial]["all"]["rows"])
        after = hits(rows)
        if (
            [r["group"] for r in rows] != list(range(1, groups["quartets"]["n"] + 1))
            or data["summary"]["within_1km"] != len(after)
            or data["change"]
            != dict(gained=len(after - before), lost=len(before - after), retained=len(after & before))
        ):
            raise ValueError("扩展时钟使用了不同的站点")
    return dict(
        groups=groups,
        clock=clock["results"]["utc"]["summary"],
        phone=diagnosis(root / "media" / "recovered", "recovered"),
    )
