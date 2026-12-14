"""Rebuild the report from paired rows, with explicit denominators and timed-task identities."""

from __future__ import annotations

import json
import math
from statistics import median

from experiments.evidence_summary import checksum
from experiments.paired.scorecard import ENGINES, MODES, contrast, totals


def read(path):
    return json.loads(path.read_bytes())


def benchmark(root, name, n):
    folder = root / name
    doc = read(folder / "metrics.json")
    records = read(folder / "sha256.json")
    if (
        doc["dataset"] != name
        or doc["n"] != n
        or doc["schema"] != "dopgeo.paired/1"
        or doc["seal_sha256"] != checksum(folder / "sha256.json")
    ):
        raise ValueError("对照组题库或封存已变动")
    arms = set(ENGINES) | ({"carrier-path"} if name == "single" else set())
    inputs = set()
    for engine in arms:
        seal = records[engine]
        version = seal["version"]
        inputs.add(version["input"])
        if (
            version["dataset"] != name
            or version["engine"] != engine
            or set(seal["files"]) != {f"{mode}-{i:02}.json" for i in range(n) for mode in MODES}
        ):
            raise ValueError("两套程序必须完成相同的原时和错时任务")
    if len(inputs) != 1:
        raise ValueError("不能将不同输入的数据并排计分")
    result = dict(n=n, paired=contrast(doc["results"]["utc"], name))
    if result["paired"] != doc["paired"] or sum(result["paired"].values()) != n:
        raise ValueError("配对表无法复现逐条得分")
    for mode in MODES:
        arm = doc["results"][mode]
        if set(arm) != arms:
            raise ValueError("缺少原定实验分支")
        result[mode] = {}
        for engine in sorted(arms):
            group = arm[engine]
            scores = totals(group["rows"], name, mode)
            if scores["n"] != n or scores != group["summary"]:
                raise ValueError("逐条记录和汇总不一致")
            result[mode][engine] = scores
    return result


def timed(data, n, name):
    if (
        data["schema"] != "dopgeo.replay/1"
        or data["dataset"] != name
        or data["exact"] != n
        or data["day_only"] != (n == 18)
    ):
        raise ValueError("重放数据规模不正确")
    stats = {}
    for key in ("before", "after"):
        values = data[key]
        t = values["rows"]
        if (
            len(t) != n
            or not all(math.isfinite(v) and v > 0 for v in t)
            or not math.isclose(sum(t), values["total"], rel_tol=1e-12)
            or median(t) != values["median"]
        ):
            raise ValueError("重放时长不能复算")
        stats[key] = dict(total=values["total"], median=values["median"])
    return dict(n=n, **stats)


def speeds(root):
    folder = root / "replay"
    stats = {}
    for n, case in ((18, "single"), (80, "single"), (20, "phone")):
        report = read(folder / f"check{n}.json")
        stats[case + str(n)] = timed(report, n, case)
        if n == 80 and not report["serial_reference"]:
            raise ValueError("请单独计时原单段流程")
    stats["field20"] = timed(read(folder / "check-field.json"), 20, "field")
    scan = read(folder / "scan-phone.json")
    scan_rows = scan["rows"]
    if (
        scan["schema"] != "dopgeo.scan-timing/1"
        or scan["dataset"] != "phone"
        or scan["workers"] != 4
        or scan["identical"] != len(scan_rows)
        or len(scan_rows) != 10
        or not math.isclose(sum(r["serial"] for r in scan_rows), scan["serial"], rel_tol=1e-12)
        or not math.isclose(sum(r["parallel"] for r in scan_rows), scan["parallel"], rel_tol=1e-12)
    ):
        raise ValueError("并行选段计时无法复算")
    stats["scan_phone"] = dict(
        n=len(scan_rows), workers=scan["workers"], serial=scan["serial"], parallel=scan["parallel"]
    )
    timing = read(root / "timing.json")
    if timing["device"] != "L4":
        raise ValueError("计时设备已变更")
    for case, n in (("single", 18), ("phone", 20)):
        doc = timing["results"][case]
        rows = doc["rows"]
        if len(rows) != 2 * n:
            raise ValueError("缺少同机测量")
        for e in ENGINES:
            selected = [r for r in rows if r["engine"] == e]
            checks = doc["summary"][e]
            if (
                len(selected) != n
                or median(r["seconds"] for r in selected) != checks["median_s"]
                or not math.isclose(sum(r["seconds"] for r in selected), checks["seconds"])
            ):
                raise ValueError("同机用时不符")
            if case == "single" and (checks["equal_decisions"] != n or checks["max_m"] != 0):
                raise ValueError("同机重放有偏差")
    original = timing["results"]["single"]["summary"]
    if original["dopgeo"]["median_s"] != stats["single18"]["before"]["median"]:
        raise ValueError("重放前使用了不同的数据")
    stats["external"] = original["dopplerprint"]
    moved = read(folder / "l4-packed-speed.json")
    if moved["same"] != 18 or moved["median"]["packed"] != median(row["packed"] for row in moved["rows"]):
        raise ValueError("索引转换前后数量或计时改变")
    stats["packed"] = moved["median"]["packed"]
    return stats


def indexing(root):
    trials = read(root / "scope.json")
    rows = trials["runs"]
    arms = ("us50", "world", "world_z6", "dopplerprint")
    days = {row["args"]["day"] for row in rows}
    if len(rows) != 16 or len(days) != 4 or set(trials["totals"]) != set(arms):
        raise ValueError("建库实验的配对不完整")
    for day in days:
        group = [r["args"] for r in rows if r["args"]["day"] == day]
        if (
            {r["arm"] for r in group} != set(arms)
            or {r["workers"] for r in group} != {7}
            or len({r["source"] for r in group}) != 1
        ):
            raise ValueError("建库实验换了输入或进程数")
    for arm in arms:
        for key in ("seconds", "size", "points"):
            if not math.isclose(sum(r[key] for r in rows if r["args"]["arm"] == arm), trials["totals"][arm][key]):
                raise ValueError("无法复算四日建库实验")
    direct = read(root / "replay/l4-direct.json")
    base = [r for r in read(root / "index.json")["runs"] if r["engine"] == "dopgeo"]
    if len(base) != 3 or {r["day"]: r["points"] for r in base} != {r["day"]: r["points"] for r in direct}:
        raise ValueError("按分钟建库前后记录数不一致")
    return dict(
        totals=trials["totals"],
        direct_s=sum(r["build_s"] for r in direct),
        direct_bytes=sum(r["size"] for r in direct),
        old_s=sum(r["seconds"] for r in base),
        old_bytes=sum(r["size"] for r in base),
    )


def collect(root):
    data = {name: benchmark(root, name, n) for name, n in (("single", 40), ("phone", 10), ("field", 10))}
    terrain = read(root / "terrain-extra.json")
    for name in ("phone", "field"):
        d = terrain["results"][name]
        if d["parent"] != checksum(root / name / "metrics.json"):
            raise ValueError("地形追加实验与原始数据不匹配")
        data[name]["height"] = {k: totals(d["results"][k]["rows"], name, k) for k in MODES}
    up = read(root / "upstream.json")
    ref = read(root / "single" / "sha256.json")["dopplerprint"]["version"]
    if up["counts"]["identical_wav"] != 40 or any(up[k] != ref[k] for k in ("revision", "binary")):
        raise ValueError("原作者版本或录音不一致")
    data["original"] = {k: r["all"] for k, r in up["results"].items()}
    return dict(**data, performance=speeds(root), index=indexing(root))
