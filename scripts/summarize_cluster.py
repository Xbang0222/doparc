"""Verify private distributed predictions and export a reproducible, coordinate-free summary."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .dispatch_colab import signature
else:
    from dispatch_colab import signature


def load(path):
    return json.loads(path.read_bytes())


def verify(root, reference, inputs, *, manifests_only=False):
    folder = root / "predictions" if (root / "end-to-end.json").exists() else root
    identity = load(folder / "batch.json")
    spec = identity["spec"]
    if identity["inputs"] != inputs or spec["profile"] != "v1" or spec["modes"] != ["utc", "control"]:
        raise ValueError("输入或方法不一致")
    timing = load(folder / "timing.json")
    required = {f"{mode}/{i:02}.json" for i in range(spec["first"], spec["last"] + 1) for mode in spec["modes"]}
    events = timing["events"]
    digests = load(folder / "signatures.json")
    if (
        set(digests) != required
        or timing["done"] != len(required)
        or timing["total"] != len(required)
        or len(events) != len(required)
        or timing["state"] != "complete"
        or timing["reused"]
        or sum(n["complete"] for n in timing["nodes"].values()) != len(required)
    ):
        raise ValueError("性能测试必须从空预测目录完成全部任务")
    for event in events:
        key = f"{event['mode']}/{event['pair']:02}.json"
        if key not in required or event["worker"] not in timing["nodes"]:
            raise ValueError("缺失、重复或未登记的工作进程")
        required.remove(key)
        if not event["digest"] == digests[key] == reference.get(key):
            raise ValueError("结果摘要与基线有差异")
        # Use only after the coordinator has verified and sealed every raw prediction.
        if manifests_only:
            continue
        path = folder / key
        if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text():
            raise ValueError("单项校验不通过")
        row = load(path)
        if (
            row["pair"] != event["pair"]
            or row["mode"] != event["mode"]
            or row["profile"] != spec["profile"]
            or signature(row) != event["digest"]
        ):
            raise ValueError("结果与基线有差异")
    data = dict(
        verification="sealed_digests" if manifests_only else "raw_predictions",
        code=identity["code"],
        n=len(digests),
        all_equal=True,
        requeued=timing["retries"],
        cached=sum(e["recovered"] for e in events),
        controller_s=timing["elapsed_s"],
        devices=[
            dict(name=n["device"], jobs=n["complete"], offline=n["offline"], lanes=n.get("lanes", 1))
            for n in timing["nodes"].values()
        ],
    )
    if (root / "end-to-end.json").exists():
        cold = load(root / "end-to-end.json")
        if (
            not cold["reference_equal"]
            or cold["jobs"] != data["n"]
            or cold["nodes"] != timing["nodes"]
            or abs(sum(cold["stages_s"].values()) - cold["elapsed_s"]) > 1e-5
        ):
            raise ValueError("分段和总时间或工作量不一致")
        data.update({k: cold[k] for k in ("stages_s", "elapsed_s", "bytes_per_copy")})
    return data


def run(path, output):
    baseline = path / "solo1"
    reference = load(baseline / "signatures.json")
    inputs = load(baseline / "batch.json")["inputs"]
    runs = {}
    for d in sorted(path.iterdir()):
        if d.is_dir() and ((d / "batch.json").exists() or (d / "end-to-end.json").exists()):
            runs[d.name] = verify(d, reference, inputs)
            print(d.name, runs[d.name]["n"], "已核对 · 重排", runs[d.name]["requeued"], flush=True)
    result = dict(
        input_sha256=inputs,
        reference=reference,
        runs=runs,
        samples="52 forest pairs, same raw inputs and controls throughout. Disconnect replays are subsets.",
        warm="Pre-staged compact indices. Includes remote startup, input validation, retrieval and merging.",
        cold="Starts with provisioned runtimes, full daily indices, selected excerpts and cached terrain. "
             "Adds time selection, packet transfer, unpacking and verification. "
             "Excludes provisioning, original downloads, daily indexing and grading.",
        design="Single runs, wall clock. Shared caches and variable network conditions, "
               "not controlled confidence intervals.",
    )
    with output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.out)
