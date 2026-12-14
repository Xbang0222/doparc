"""Grade only sealed, anonymous predictions. Public rows never contain recordings, times or positions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from dopgeo.geo import haversine_m
from experiments.paired.matched import ENGINES, MODES, SETS, inputs, read, tasks, verify
from experiments.paired.provenance import compatible
from experiments.paired.scorecard import contrast, totals
from experiments.regional.common import save_once, sha256
from experiments.us50.cache import date
from experiments.us50.ingest import reference


def sealed(root, dataset, engine):
    folder = root / "paired" / dataset / engine
    check = read(folder / "seal.json")
    files = {}
    version = None
    predictions = {mode: [] for mode in MODES}
    for _, expected, path, _ in tasks(root, dataset, engine):
        data = read(path)
        signature = data["signature"]
        if not compatible(signature, expected) or not 0 < data["seconds"] < float("inf"):
            raise ValueError("代码、输入摘要、时钟或运行耗时与计划不符")
        detail = {k: v for k, v in signature.items() if k not in ("index", "mode")}
        if version is not None and detail != version:
            raise ValueError("不能混用不同版本")
        version = detail
        trial = data["result"]
        verify(trial)
        predictions[signature["mode"]].append(trial)
        files[path.name] = sha256(path)
    if not version or check != dict(dataset=dataset, engine=engine, manifest=version["input"], files=files):
        raise ValueError("封存后的结果已改变")
    return dict(version=version, files=files), predictions


def labels(root, dataset, rows, answer):
    if dataset == "field":
        if not answer:
            raise ValueError("连续实录需要独立答案")
        sites = read(answer)
        if len(sites) != 10 or len({s["site"] for s in sites}) != len(sites):
            raise ValueError("必须为十个独立站点")
        for s, row in zip(sites, rows, strict=True):
            if s["window"]["duration_s"] != 1200 or s["window"]["epoch"] != row["epoch"]:
                raise ValueError("连续实录起点与目录不一致")
        meta = dict(
            source="Eclipse Soundscapes",
            license="CC BY 4.0",
            selection=sha256(answer),
            counts=dict(Counter(s["source_class"] for s in sites)),
            credits=sorted([dict(doi=s["doi"], creators=s["credit"]) for s in sites], key=lambda q: q["doi"]),
        )
        return meta, [(s["point"], None, None) for s in sites]
    names, q, truth, lookup = reference(root)
    pairs = read(root / "paired" / "phone" / "key.json") if dataset == "phone" else [[i] for i in range(40)]
    if dataset == "phone" and (
        len(pairs) != 10
        or any(a % 2 or b != a + 1 or not 0 <= a < b < 40 for a, b in pairs)
        or len({a for a, b in pairs}) != 10
    ):
        raise ValueError("重复或不完整的手机录音")
    result = []
    for row, ids in zip(rows, pairs, strict=True):
        if q[ids[0]]["epoch"] != row["epoch"] or len({date(q[i]["epoch"]) for i in ids}) != 1:
            raise ValueError("手机录音时钟不一致")
        points = {truth[names[i]] for i in ids}
        if len(points) != 1:
            raise ValueError("合并的两段不在同一站")
        result.append((points.pop(), [names[i].split("_")[0].upper() for i in ids], lookup[date(row["epoch"])]))
    return dict(
        source="Pathak V2",
        doi="10.5281/zenodo.24075029",
        simulated=dataset == "phone",
        sites=len({p for p, _, _ in result}),
    ), result


def individual(i, trial, label):
    target, expected, flights = label
    point = trial["point"]
    row = dict(
        group=i + 1,
        status=trial["status"],
        events=trial["events"],
        used=trial["used"],
        tracks=len(trial["tracks"]),
        passed=trial["passed"],
        reported=trial["reported"],
        error_m=None if point is None else float(haversine_m(*target, *point)),
    )
    if expected is not None:
        answer = Counter(expected)
        guess = Counter(str(flights.get(ac, "")).upper() for ac in trial["tracks"])
        row.update(expected=len(expected), exact=guess == answer, contains=answer <= guess)
    if "checks" in trial:
        row["checks"] = trial["checks"]
    if "unexplained" in trial:
        row["unexplained"] = trial["unexplained"]
    return row


def grade(root, dataset, out, answer=None):
    engines = ENGINES if dataset == "single" else ENGINES[:2]
    journal = {}
    predictions = {}
    for engine in engines:
        journal[engine], predictions[engine] = sealed(root, dataset, engine)
    save_once(out / "sha256.json", journal)
    jobs = list(inputs(root / "paired" / dataset / "blind", dataset))
    description, keys = labels(root, dataset, jobs, answer)
    results = {}
    for mode in MODES:
        results[mode] = {}
        for engine in engines:
            data = predictions[engine][mode]
            rows = [individual(i, r, label) for i, (r, label) in enumerate(zip(data, keys, strict=True))]
            summary = totals(rows, dataset, mode)
            results[mode][engine] = dict(summary=summary, rows=rows)
            print("STEP 同题复核", dataset, mode, engine, summary, flush=True)
    outcome = contrast(results["utc"], dataset)
    print("STEP 逐条比较", dataset, outcome, flush=True)
    save_once(
        out / "metrics.json",
        dict(
            schema="dopgeo.paired/1",
            dataset=dataset,
            n=len(keys),
            source=description,
            seal_sha256=sha256(out / "sha256.json"),
            paired=outcome,
            results=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dataset", choices=SETS)
    p.add_argument("out", type=Path)
    p.add_argument("--answer", type=Path)
    a = p.parse_args()
    grade(a.root, a.dataset, a.out, a.answer)
