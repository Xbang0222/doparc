"""预先指定 85% 召回目标，按上传者分开选择阈值和估计效果。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.transfer.esc50 import publish
from experiments.transfer.screen import stats
from experiments.transfer.transfer_eval import MODES, load, permitted, phone_hits, predict, restore, seal, sha


def highest(scores, fraction=0.85):
    scores = np.asarray(scores)
    if (
        scores.ndim != 1
        or not scores.size
        or not 0 < fraction <= 1
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("需要非空的校准正例概率")
    needed = math.ceil(len(scores) * fraction)
    return float(np.partition(scores, len(scores) - needed)[len(scores) - needed])


def groups(data):
    use = data["count"] > 0
    if not set(data["count"]) <= {0, 1}:
        raise ValueError("一条来源不能跨多个窗口")
    ids = data["group"][use]
    cal = data["calibration"][use]
    if cal.dtype != bool or set(ids[cal]) & set(ids[~cal]):
        raise ValueError("校准与复核来源重叠")
    labels = data["label"][use] > 0
    if any(set(labels[part]) != {False, True} for part in (cal, ~cal)):
        raise ValueError("每组必须同时有正负例")
    return labels, cal, ids


def run(root, out):
    data = load(root, "fresh")
    models = restore(out)
    parent = json.loads((out / "transfer.json").read_bytes())
    scores_sha, scores = seal(out / "fresh-predictions.json", predict(data, models))
    y, cal, groups_id = groups(data)
    thresholds = {k: 0.5 if k == "A" else highest(v[cal & y]) for k, v in scores.items()}
    frozen = publish(out / "cuts.json", dict(thresholds=thresholds, scores=scores_sha, target=0.85))
    # 复核旧实验也只用此前封存的分数，避免因重新拟合或标时改变而出现假改善。
    old = {}
    values = {}
    for name in ("phone", "stream"):
        source = out / (name + ".json")
        if sha(source) != parent["seals"][name] or sha(root / (name + ".npz")) != parent["features"][name]:
            raise ValueError("跨来源核对样本有变化")
        old[name] = load(root, name)
        values[name] = {k: np.asarray(v) for k, v in json.loads(source.read_bytes()).items()}
    labels = old["stream"]["label"]
    valid = labels != -1
    results = {}
    for key in MODES:
        t = thresholds[key]
        v = scores[key]
        row = dict(
            threshold=t,
            calibration=stats(y[cal], v[cal], threshold=t),
            fixed=stats(y[~cal], v[~cal]),
            adjusted=stats(y[~cal], v[~cal], threshold=t),
            phone=phone_hits(values["phone"][key], old["phone"]["count"], threshold=t),
            stream=stats(labels[valid], values["stream"][key][valid], threshold=t),
        )
        if key != "A":
            a = results["A"]
            row["checks"] = dict(
                **permitted(a["adjusted"], row["adjusted"], a, row),
                continuous_fp=row["stream"]["fp"] <= a["stream"]["fp"] * 2,
            )
            row["eligible"] = all(row["checks"].values())
        results[key] = row
        print("STEP 留出比较", key, round(t, 5), row["adjusted"], row["stream"]["fp"], row.get("checks"), flush=True)
    use = data["count"] > 0
    excluded = dict(
        overlap=int(data["overlap"]),
        license=int(data["restricted"]),
        previous=int(data["previous"]),
        missing=int(data["missing"]),
        short=int(sum(~use)),
    )
    if sum(excluded.values()) + int(sum(use)) != int(data["pool"]):
        raise ValueError("重叠或丢失记录")

    def partition(mask):
        return dict(
            n=int(mask.sum()),
            positive=int(y[mask].sum()),
            groups=len(set(groups_id[mask])),
            positive_groups=len(set(groups_id[mask & y])),
        )

    report = dict(
        schema="dopgeo.source-held/1",
        source="FSD50K development split, post hoc grouped calibration",
        feature_sha256=sha(root / "fresh.npz"),
        heads=parent["heads"],
        input_selection=data["selection"].item(),
        pool=int(data["pool"]),
        excluded=excluded,
        calibration=partition(cal),
        holdout=partition(~cal),
        target=0.85,
        licenses={k.item(): int(sum(data["license"][use] == k)) for k in np.unique(data["license"][use])},
        overlap_groups=0,
        predictions_sha256=scores_sha,
        thresholds_sha256=frozen,
        results=results,
    )
    publish(out / "held.json", report)
    print("STEP 分组完成", report["excluded"], report["calibration"], report["holdout"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.features, a.output)
