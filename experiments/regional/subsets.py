"""四段组合的互相验证。选择规则不使用首尾复核标签、地面真值或机型。"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

from dopgeo.geo import haversine_m
from experiments.regional.common import save_once, sha256
from experiments.regional.quartet_search import (
    MODES,
    grade,
    hit,
    jobs,
    key,
    manifest,
    metrics,
    predict,
    read,
    selections,
    summary,
)

BASE = ("original", "recovered", "all")
TWO = "strongest_two"
THREE = "strongest_three"
VOTE = "agreement"
ARMS = (*BASE, TWO, THREE, VOTE)
TRIPLES = tuple(list(t) for t in combinations(range(4), 3))


def options(scores):
    keep = selections(scores)
    order = sorted(range(4), key=lambda i: (-scores[i][1], -scores[i][0], i))
    return dict(keep, strongest_two=sorted(order[:2]), strongest_three=sorted(order[:3]))


def variants(scores):
    masks = (*options(scores).values(), *TRIPLES)
    return list({key(p): p for p in masks if len(p) >= 2}.values())


def classify(picks, pred):
    """由训练区锁定的首位及其航迹分配。忽略复核分数和通过标志。"""
    if not pred["ranked"]:
        return None
    best = pred["ranked"][0]
    tracks = {p: item["track"] for p, item in zip(picks, pred["checks"], strict=True)}
    if len(set(tracks.values())) != len(picks):
        raise ValueError("复用了同一架飞机")
    return (best["lat"], best["lon"]), tracks, best["score"]


def agrees(left, right):
    if left is None or right is None:
        return False
    pos, a, _ = left
    loc, b, _ = right
    shared = a.keys() & b.keys()
    return len(shared) >= 2 and all(a[i] == b[i] for i in shared) and haversine_m(*pos, *loc) <= 1000


def choose(predictions):
    masks = [list(range(4)), *TRIPLES]
    candidates = [classify(p, predictions[key(p)]) for p in masks]
    counts = [sum(bool(agrees(a, b)) for j, b in enumerate(candidates) if i != j) for i, a in enumerate(candidates)]
    if max(counts) == 0:
        return masks[0], 0
    winner = min(
        (i for i, n in enumerate(counts) if n), key=lambda i: (-counts[i], -len(masks[i]), -candidates[i][2], masks[i])
    )
    return masks[winner], counts[winner]


def rows_for(dest, mode):
    scores = read(dest / "screen.json")["scores"]
    preds = {key(p): read(dest / f"{mode}-{key(p)}.json")["result"] for p in variants(scores)}
    chosen, neighbors = choose(preds)
    return dict(masks=dict(options(scores), agreement=chosen), neighbors=neighbors), preds


def sealed(folder, out):
    base = manifest(folder, out)
    if base != read(out / "sha256.json"):
        raise ValueError("原四段文件已变化")
    state = manifest(folder, out, expand=variants)
    if not base["files"].items() <= state["files"].items():
        raise ValueError("没有保留原始方法")
    choices = {}
    for i, _ in enumerate(jobs(folder)):
        for mode in MODES:
            choice, _ = rows_for(out / f"{i:02}", mode)
            choices[f"{i:02}/{mode}"] = choice
    return dict(schema="dopgeo.subsets/1", base=sha256(out / "sha256.json"), manifest=state, choices=choices)


def seal(folder, out):
    save_once(out / "sha256.json", manifest(folder, out))
    save_once(out / "subsets.json", sealed(folder, out))
    print("STEP 多段选择已封存", sha256(out / "subsets.json"), flush=True)


def change(original, candidate):
    pairs = list(zip(original, candidate, strict=True))
    return dict(
        gained=sum(not hit(a) and hit(b) for a, b in pairs),
        lost=sum(hit(a) and not hit(b) for a, b in pairs),
        retained=sum(hit(a) and hit(b) for a, b in pairs),
    )


def evaluate_subsets(root, out, terrain, answer):
    """仅以下步骤可读答案。原协议下的选择另存并逐站核对。"""
    folder = root / "blind"
    stamp = out / "subsets.json"
    if read(stamp) != sealed(folder, out):
        raise ValueError("封存以后发生变化")
    path = out / "metrics.json"
    if not path.is_file():
        grade(folder, root / "days", terrain, out, answer)
    base = read(path)
    if base["selection"] != sha256(answer) or base["seal_sha256"] != sha256(out / "sha256.json"):
        raise ValueError("原始判分与分组不符")
    sites = read(answer)
    extra = len(read(stamp)["manifest"]["files"]) - len(sites) - base["searches"]
    metrics_out = dict(
        schema="dopgeo.subset-metrics/1",
        parent=sha256(path),
        seal_sha256=sha256(stamp),
        extra_searches=extra,
        n=len(sites),
        results={},
    )
    for mode in MODES:
        scores = {arm: [] for arm in ARMS}
        upper = []
        for i, site in enumerate(sites):
            choice, preds = rows_for(out / f"{i:02}", mode)
            point = site["point"]
            for arm in ARMS:
                picks = choice["masks"][arm]
                row = metrics(preds.get(key(picks)), picks, point, i + 1)
                if arm == VOTE:
                    row["neighbors"] = choice["neighbors"]
                    row["accepted"] = row["accepted"] and row["neighbors"] > 0
                if arm in BASE and row != base["results"][mode][arm]["rows"][i]:
                    raise ValueError("未重现先前的数字")
                scores[arm].append(row)
            upper.append(sum(hit(metrics(preds[key(p)], p, point, i + 1)) for p in TRIPLES))
        results = {}
        for label, rows in scores.items():
            totals = summary(rows, mode)
            results[label] = dict(rows=rows, summary=totals, vs_all=change(scores["all"], rows))
            print("STEP 组合效果", mode, label, totals, results[label]["vs_all"], flush=True)
        result = dict(
            methods=results,
            triples_with_hit=upper,
            oracle=sum(x > 0 for x in upper),
            agreement=sum(r["neighbors"] > 0 for r in scores[VOTE]),
            chose_three=sum(r["selected"] == 3 for r in scores[VOTE]),
        )
        metrics_out["results"][mode] = result
        print("STEP 三段理想选择与实际更换", mode, result["oracle"], result["chose_three"], flush=True)
    save_once(out / "subset-metrics.json", metrics_out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["predict", "seal", "grade"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--terrain", type=Path, required=True)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--answer", type=Path)
    a = p.parse_args()
    if a.action == "predict":
        predict(a.root / "blind", a.root / "days", a.terrain, a.out, a.part, a.parts, expand=variants)
    elif a.action == "seal":
        seal(a.root / "blind", a.out)
    elif a.answer:
        evaluate_subsets(a.root, a.out, a.terrain, a.answer)
    else:
        p.error("判分需要 --answer")
