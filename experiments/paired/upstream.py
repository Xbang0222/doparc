"""Audit the pinned author's two evaluation modes against the release, never export identifying labels."""

from __future__ import annotations

import argparse
import re
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median

from experiments.paired.matched import REFERENCE, read
from experiments.regional.common import save_once, sha256
from experiments.us50.cache import date
from experiments.us50.ingest import reference

try:
    import tomllib
except ImportError:
    import tomli as tomllib


def fnv(source):
    h = 0xCBF29CE484222325
    for x in source:
        h = ((h ^ x) * 0x100000001B3) & ((1 << 64) - 1)
    return f"fnv64:{h:016x}"


def aircraft(ids):
    keys = []
    for v in ids:
        if not v:
            continue
        m = re.fullmatch(r"\d{4}-\d{2}-\d{2}/(~?[a-f0-9]{6})-\d+", v)
        if not m:
            raise ValueError("外部标识规则改变")
        keys.append(m[1])
    return keys


def aggregate(rows):
    errors = sorted(r["error_m"] for r in rows if r["error_m"] is not None)
    return dict(
        n=len(rows),
        returned=len(errors),
        median_m=median(errors) if errors else None,
        upper_median_m=errors[len(errors) // 2] if errors else None,
        correct=sum(r["exact"] for r in rows),
        contains=sum(r["contains"] for r in rows),
        within_100m=sum(e <= 100 for e in errors),
        within_250m=sum(e <= 250 for e in errors),
        within_500m=sum(e <= 500 for e in errors),
        within_1km=sum(e <= 1000 for e in errors),
        official_correct=sum(r["official"] is True for r in rows),
        official_known=sum(r["official"] is not None for r in rows),
        gpu=sum(r["gpu"] for r in rows),
    )


def collect(root, origin, out):
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=origin, text=True).strip()
    if git != REFERENCE:
        raise ValueError("代码版本与原计划不同")
    cases = origin / "data/cases"
    hold = tomllib.loads((origin / "experiments/split.toml").read_text())["test"]
    names, q, _, lookup = reference(root)
    base = root / "upstreamEval"
    data = dict(oracle=[], discovered=[])
    count = Counter()
    source = origin / "experiments/livermore_all40_discovered.toml"
    config = tomllib.loads(source.read_text())
    actual = tomllib.loads((root / "trialDP.toml").read_text())
    for key in ("store_dir", "data_dir"):
        del config["eval"][key], actual["eval"][key]
    if actual != config:
        raise ValueError("原实验的非路径配置发生变化")
    if len(names) != 40 or len(list(base.glob("livermore_*.json"))) != 40:
        raise ValueError("原实验缺少结果")
    for i, name in enumerate(names):
        ident = "livermore_" + name
        folder = cases / ident
        key = folder / "truth.json"
        if ident in hold and fnv(key.read_bytes()) != hold[ident]:
            raise ValueError("保留集文件发生变化")
        count["held"] += int(ident in hold)
        if sha256(folder / "audio/audio.wav") != sha256(root / "paired/single/blind" / f"audio_{i:02}.wav"):
            raise ValueError("两个版本没有使用同一原声")
        count["identical_wav"] += 1
        f = ident + ".json"
        front = read(base / "discovery" / f)
        if front["id"] != ident or front["n_truth"] != 1:
            raise ValueError("自动提取表与清单不一致")
        count["recalled"] += int(front["recalled"] > 0)
        target = name.split("_")[0]
        table = lookup[date(q[i]["epoch"])]
        if sum(r == target for r in table.values()) != 1:
            raise ValueError("真实飞机在同日表中的映射不唯一")
        for method in data:
            r = read((base / "oracle" if method == "oracle" else base) / f)
            if r["id"] != ident or r["status"] != "ok":
                raise ValueError("原版评测跳过了样本")
            ids = aircraft(r["best"]["track_ids"]) if r["best"] else []
            guess = [table.get(ac) for ac in ids]
            exact = guess == [target]
            if method == "oracle" and exact != r["flights_correct"]:
                raise ValueError("身份交叉核验未通过")
            data[method].append(
                dict(
                    exact=exact,
                    contains=target in guess,
                    error_m=r["error_m"],
                    official=r["flights_correct"],
                    gpu=r["device"].startswith("cuda"),
                    held=ident in hold,
                )
            )
    if count["held"] != 12:
        raise ValueError("保留集划分改变")
    results = {}
    for k, rows in data.items():
        results[k] = dict(
            all=aggregate(rows),
            dev=aggregate([r for r in rows if not r["held"]]),
            test=aggregate([r for r in rows if r["held"]]),
        )
        print("STEP 原版对照", k, results[k]["all"], flush=True)
    save_once(
        out,
        dict(
            schema="dopgeo.upstream/1",
            revision=git,
            config=sha256(source),
            binary=sha256(root / "dpv1"),
            origin="10.5281/zenodo.23424278",
            counts=dict(count),
            results=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("origin", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    collect(a.root, a.origin, a.out)
