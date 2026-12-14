"""Assemble the small, offline replication dashboard from non-identifying metrics only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from experiments import cohort_summary
from experiments import evidence_summary as recording_studies
from experiments.paired import summary as comparison


def read(path):
    return json.loads(path.read_bytes())


def summarize(label, notes, utc, control, *, expected=None):
    """Keep every same-site case, including missing rankings. Use all trials for gate counts."""
    if not utc or len(utc) != len(control):
        raise ValueError("错时对照和正常试验数量不符")
    for a, b in zip(utc, control, strict=True):
        if any(a.get(k) != b.get(k) for k in ("pair", "group", "same_site")):
            raise ValueError("对照和原时钟没有一一配对")
        for record in (a, b):
            if record["error_m"] is not None and not 0 <= record["error_m"] <= 21000000:
                raise ValueError("球面距离数值异常")
    rows = [r for r in utc if r.get("same_site", True)]
    hits = [r for r in rows if r["error_m"] is not None and r["error_m"] <= 1000]
    strict = [r for r in hits if expected is None or r.get("matched") == expected]
    return dict(
        label=label,
        note=notes,
        n=len(rows),
        total=len(utc),
        hit=len(hits),
        close=sum(r["error_m"] <= 250 for r in hits),
        assigned=None if expected is None else len(strict),
        missing=sum(r["error_m"] is None for r in rows),
        accepted=sum(r["accepted"] for r in utc),
        wrong=sum(r["accepted"] for r in control),
        passed_hit=sum(r["accepted"] for r in strict),
        other=sum(r["accepted"] and r not in strict for r in utc),
    )


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def held_summary(path, models):
    """Only compare the same four frozen predictors on disjoint uploader groups."""
    if not path.exists():
        return None
    source = read(path)
    groups = source["calibration"], source["holdout"]
    if (
        source["heads"] != models["heads"]
        or source["schema"] != "dopgeo.source-held/1"
        or source["target"] != 0.85
        or source["overlap_groups"] != 0
        or set(source["results"]) != set(models["results"])
        or sum(source["excluded"].values()) + sum(p["n"] for p in groups) != source["pool"]
        or sum(source["licenses"].values()) != sum(p["n"] for p in groups)
    ):
        raise ValueError("分组复核的模型、来源或录音数量不符")
    for name, entry in source["results"].items():
        if name == "A":
            if entry["fixed"] != entry["adjusted"] or entry["threshold"] != 0.5:
                raise ValueError("分组复核的基线发生变化")
        elif entry["eligible"] != all(entry["checks"].values()) or entry["calibration"]["recall"] < source["target"]:
            raise ValueError("分组复核没有遵守指定条件")
        for key, group in (("calibration", groups[0]), ("fixed", groups[1]), ("adjusted", groups[1])):
            row = entry[key]
            if (
                row["n"] != group["n"]
                or row["tp"] + row["fn"] != group["positive"]
                or row["tn"] + row["fp"] != group["n"] - group["positive"]
                or not 0 <= entry["threshold"] <= 1
            ):
                raise ValueError("分组复核的分母不符")
    return source


def voice_screen(root):
    esc = read(root / "esc50/metrics.json")
    models = read(root / "classifiers/transfer.json")
    ext = read(root / "classifiers/external.json")
    lines = []
    labels = {"A": "原频谱", "B": "频谱加背景", "C": "预训练特征", "D": "两类特征合用"}
    if (
        models["heads"] != ext["heads"]
        or esc["model_sha256"] != models["baseline"]
        or set(ext["results"]) != set(models["results"])
        or set(ext["results"]) != set(labels)
        or sum(ext["excluded"].values()) + ext["n"] != ext["pool"]
        or ext["n"] != sum(ext["licenses"].values())
        or any(s["threshold"] != 0.5 for s in (models, esc, ext))
    ):
        raise ValueError("外部判分来源或分母不符")
    for key, label in labels.items():
        v = models["results"][key]
        other = ext["results"][key]
        data = dict(
            esc=v["esc"]["fixed"],
            clips=v["clips"],
            stream=v["stream"],
            external=other["aircraft"],
            fixed=other["fixed"],
        )
        for task, row in data.items():
            required = dict(
                esc=1960, clips=416, stream=3801, external=ext["n"], fixed=ext["results"]["A"]["fixed"]["n"]
            )
            if (
                sum(row[k] for k in ("tp", "fp", "tn", "fn")) != row["n"]
                or row["n"] != required[task]
                or abs(row["tp"] / (row["tp"] + row["fn"]) - row["recall"]) > 1e-9
            ):
                raise ValueError("筛查计数不一致")
        if key == "A" and any(data["esc"][k] != esc["fixed"][k] for k in ("tp", "tn", "fp", "fn")):
            raise ValueError("未重现原始 ESC-50")
        if key != "A" and other["eligible"] != all(other["checks"].values()):
            raise ValueError("门槛与结果不一致")
        lines.append(
            dict(
                method=key,
                label=label,
                phone=v["phone"],
                **data,
                eligible=other.get("eligible"),
                checks=other.get("checks"),
            )
        )
    buckets = esc["classes"]
    if (
        len(buckets) != 50
        or sum(v["n"] for v in buckets.values()) != esc["clips"]
        or sum(v["positive"] for k, v in buckets.items() if k not in ("airplane", "helicopter")) != esc["fixed"]["fp"]
    ):
        raise ValueError("主类别分母不符")
    examples = {
        "airplane": "飞机",
        "helicopter": "直升机",
        "thunderstorm": "雷雨",
        "wind": "风声",
        "train": "火车",
        "sea_waves": "海浪",
        "rain": "雨声",
        "engine": "发动机",
        "chirping_birds": "鸟叫",
    }
    return dict(
        rows=lines,
        examples=[dict(label=label, **buckets[k]) for k, label in examples.items()],
        pool=ext["pool"],
        sources=esc["sources"],
        excluded=ext["excluded"],
        n=ext["n"],
        primary=ext["primary"],
        held=held_summary(root / "classifiers/held.json", models),
    )


def paired_summary(root, sites):
    doc = read(root / "paired/metrics.json")
    if doc["seal"] != checksum(root / "paired/seal.json") or doc["sites"] != sites or not doc["simulated"]:
        raise ValueError("配对发声来源不符")
    tags = dict(
        original="居中原声",
        clean="纯合成音",
        phase="仅打乱相位",
        minus5="打乱后加入 −5 dB",
        minus15="打乱后加入 −15 dB",
        mix="原声加入 −15 dB",
        drift="打乱后加变频 −15 dB",
    )
    if doc["conditions"] != list(tags):
        raise ValueError("配对条件不完整")
    pairs = []
    for key, label in tags.items():
        entry = dict(label=label)
        for method, short in (("v1", "base"), ("carrier-path", "carrier")):
            item = doc["results"][method]
            a, b = [item[t][key] for t in ("utc", "control")]
            for part in (a, b):
                if (
                    part["summary"]["n"] != sites
                    or len(part["rows"]) != sites
                    or any(
                        sum(bool(v[tag]) for v in part["rows"]) != x
                        for tag, x in part["summary"].items()
                        if tag != "n" and x is not None
                    )
                ):
                    raise ValueError("换声计数不匹配")
            entry[short] = dict(**a["summary"], wrong_clock=b["summary"]["wrong_pass"])
        pairs.append(entry)
    sens = read(root / "sensitivity.json")
    if (
        not sens["known_locations"]
        or not sens["simulated"]
        or sens["parent_sha256"] != checksum(root / "templates.json")
        or sens["replayed"] != sites
        or len(sens["methods"]) != 8
    ):
        raise ValueError("模拟灵敏度条件不对应")
    return dict(
        rows=pairs,
        coverage=doc["min_signal_coverage"],
        sensitivity=[{k: v for k, v in item.items() if k != "rows"} for item in sens["methods"]],
    )


def reselection(folder, old):
    run = read(folder / "metrics.json")
    src = read(folder / "source.json")
    audit = read(folder / "reference-check.json")
    seals = read(folder / "sha256.json")
    if (
        src["extra"]["parent"] != checksum(old / "source.json")
        or src["extra"]["verified_nine"] != 32
        or run["seal_sha256"] != checksum(folder / "sha256.json")
        or audit["seal_sha256"] != run["seal_sha256"]
        or seals["source_sha256"] != checksum(folder / "source.json")
        or src["extra"]["model"] != read(folder.parents[1] / "transfer/classifiers/transfer.json")["heads"]
    ):
        raise ValueError("重选原声和判分结果不一致")
    rows = []
    for key, label in (
        ("seven", "曲线 · 七窗"),
        ("A", "A · 原频谱"),
        ("B", "B · 加背景"),
        ("C", "C · 预训练特征"),
        ("D", "D · 特征合用"),
    ):
        v = run["subsets"][key]
        check = audit["subsets"][key]
        r = summarize(label, "", v["utc"]["rows"], v["control"]["rows"])
        if (
            r["n"] != 16
            or r["hit"] != v["utc"]["summary"]["within_1km"]
            or r["wrong"] != v["control"]["summary"]["accepted"]
        ):
            raise ValueError("重选站点数不符")
        rows.append(
            dict(
                **r,
                same=src["extra"]["same_as_nine"][key],
                support=check["utc"]["summary"]["any_supported"],
                false_support=check["control"]["summary"]["any_supported"],
            )
        )
    return rows


def path_summary(root):
    """Verify all replay arms against their frozen packet and aggregate without coordinates."""
    doc = read(root / "path/metrics.json")
    tags = {
        f"{m}/{w}"
        for m in ("power", "carrier", "ideal", "carrier-fine", "ideal-fine")
        for w in ("original", "knots", "dense")
        if not (m.startswith("ideal") and w == "original")
    }
    if (
        doc["schema"] != "dopgeo.path-replay/1"
        or doc["seals"] != checksum(root / "path/checksums.json")
        or doc["parent"] != read(root / "paired/metrics.json")["seal"]
        or doc["prior_matches"] != 120
    ):
        raise ValueError("声程试验来源或重放数量不符")
    result = {}
    simulated_ids = None
    for clock in ("utc", "control"):
        series = doc["results"][clock]
        if set(series) != tags:
            raise ValueError("声程试验缺少对照")
        result[clock] = {}
        for tag, pack in series.items():
            rows = pack["rows"]
            raw = tag.endswith("/original")
            labelled = clock == "utc" and not raw
            ids = [r["site"] for r in rows]
            if raw and ids != list(range(1, 17)):
                raise ValueError("近飞实录的分母不完整")
            if not raw:
                if simulated_ids is None:
                    simulated_ids = ids
                if ids != simulated_ids or len(set(ids)) != 14 or not set(ids) <= set(range(1, 17)):
                    raise ValueError("模拟试验站点不一致")
            for r in rows:
                near = r["error_m"] is not None and 0 <= r["error_m"] <= 1000
                if (
                    near != r["near"]
                    or (r["both"] is not None) != labelled
                    or r["joint"] != ((near and r["both"]) if labelled else None)
                    or r["wrong_pass"] != (r["accepted"] and not (clock == "utc" and near and (raw or r["both"])))
                ):
                    raise ValueError("声程对照的单组判分异常")
            summary = dict(n=len(rows))
            for key in ("near", "both", "joint", "accepted", "wrong_pass"):
                summary[key] = None if rows[0][key] is None else sum(r[key] for r in rows)
            if labelled:
                summary.update(
                    kept=[sum(r["kept"][i] for r in rows) for i in range(3)],
                    lost_with_both=sum(r["both"] and not r["near"] for r in rows),
                    tied=sum(r["tied"] for r in rows),
                )
            if summary != pack["summary"]:
                raise ValueError("声程检索的逐级计数不一致")
            result[clock][tag] = summary
    return result


def endpoint_summary(root):
    """A stricter diagnostic may only remove acceptances on the same frozen guesses."""
    doc = read(root / "endpoints/metrics.json")
    previous = read(root / "path/metrics.json")
    mobile = root.parents[1] / "us50"
    phones = {
        "phone-" + m: read(mobile / sub / "metrics.json") for m, sub in (("v1", ""), ("carrier-fine", "carrier-fine"))
    }
    for tag, d in phones.items():
        method = tag.removeprefix("phone-")
        if doc["phone"][method] != d["seal_sha256"] or d["seal_sha256"] != checksum(
            mobile / ("" if method == "v1" else method) / "sha256.json"
        ):
            raise ValueError("手机录音对照与原始排名不符")
    keys = {"original", "knots", "dense", "phase", "minus5", "minus15", "mix", "drift", *phones}
    if (
        doc["schema"] != "dopgeo.endpoint-audit/1"
        or doc["parent"] != previous["packet"]
        or doc["primary_hz"] != 2
        or doc["seals"] != checksum(root / "endpoints/checksums.json")
        or set(doc["rows"]) != {"utc", "control"}
    ):
        raise ValueError("首尾复核与声程试验不匹配")
    for clock, items in doc["rows"].items():
        if set(items) != keys or set(doc["summary"][clock]) != keys:
            raise ValueError("首尾试验缺少对照")
        for key, rows in items.items():
            expected = previous["results"][clock]["carrier-fine/" + ("original" if key == "original" else "dense")][
                "rows"
            ]
            ids = [r["pair"] for r in phones[key][clock]["rows"]] if key in phones else [r["site"] for r in expected]
            if [r["number"] for r in rows] != ids:
                raise ValueError("首尾复核没有使用同一批输入")
            for i, r in enumerate(rows):
                g = r["acceptance"]
                if (
                    set(g) != {"legacy", "1", "2", "4"}
                    or not g["1"] <= g["2"] <= g["4"] <= g["legacy"]
                    or ((clock == "control" or key == "phase") and r["correct"])
                ):
                    raise ValueError("首尾复核改变了原判分或放行顺序")
                if key in phones:
                    src = phones[key][clock]["rows"][i]
                    hit = (
                        src["same_site"]
                        and src["error_m"] is not None
                        and src["error_m"] <= 1000
                        and src["matched"] == 2
                    )
                elif key in ("original", "knots", "dense"):
                    src = previous["results"][clock]["carrier-fine/" + key]["rows"][i]
                    hit = src["near" if key == "original" else "joint"]
                else:
                    continue
                if r["correct"] != (clock == "utc" and hit) or g["legacy"] != src["accepted"]:
                    raise ValueError("首尾复核原始排名不一致")
            gates = {}
            for rule in ("legacy", "1", "2", "4"):
                accepted = [r for r in rows if r["acceptance"][rule]]
                correct = sum(r["correct"] for r in accepted)
                gates[rule] = dict(accepted=len(accepted), correct=correct, wrong=len(accepted) - correct)
            if doc["summary"][clock][key] != dict(n=len(rows), hit=sum(r["correct"] for r in rows), gates=gates):
                raise ValueError("首尾规则的逐项统计不符")
    return doc["summary"]


def close_passes(root):
    """Protect paired denominators, provenance and the split between audit and retrieval."""
    source = read(root / "source.json")
    base = read(root / "metrics.json")
    audit = read(root / "reference-check.json")
    curves = read(root / "templates.json")
    if (
        source["extra"]["sites"] != 16
        or not source["extra"]["conditional"]
        or curves["seal"] != base["seal_sha256"]
        or audit["seal_sha256"] != curves["seal"]
    ):
        raise ValueError("近飞复核来源或基线不一致")
    site_stats = []
    results = []
    for key, label in (
        ("", "原始评分"),
        ("dense", "750 米初筛"),
        ("motion", "按位置算传播时间"),
        ("carrier-path", "连续主音与传播时间"),
    ):
        doc = read(root / key / "metrics.json")
        if doc.get("profile", "") != key:
            raise ValueError("近飞方法不符")
        pair = {}
        for title, start in (("center", 1), ("curve", 17)):
            data = doc["subsets"][title]
            a, b = data["utc"], data["control"]
            if [x["pair"] for x in a["rows"]] != list(range(start, start + 16)):
                raise ValueError("站点次序不一致")
            row = summarize(label, "", a["rows"], b["rows"])
            if row["hit"] != a["summary"]["within_1km"] or row["wrong"] != b["summary"]["accepted"]:
                raise ValueError("近飞命中或误放汇总不一致")
            pair[title] = row
            if not key:
                ref = audit["subsets"][title]["utc"]["summary"]
                site_stats.append(
                    dict(
                        detected=a["summary"]["detected_both"],
                        near=ref["near_3km"],
                        supported=ref["any_supported"],
                        wrong=audit["subsets"][title]["control"]["summary"]["any_supported"],
                        guessed=a["summary"]["supported_both"],
                        unique=[
                            i for i, r in enumerate(a["rows"], 1) if r["error_m"] is not None and r["error_m"] <= 1000
                        ],
                    )
                )
        results.append(dict(label=label, **pair))
    by_site = []
    for i in range(16):
        state = dict(site=i + 1)
        for subset, off in (("center", 0), ("curve", 16)):
            row = base["subsets"][subset]["utc"]["rows"][i]
            chk = audit["subsets"][subset]["utc"]["rows"][i]
            if row["pair"] != chk["pair"] or row["pair"] != i + 1 + off:
                raise ValueError("单站诊断错位")
            state[subset] = dict(
                error=row["error_m"],
                supported=chk["any_supported"],
                near=chk["near_3km"],
                detected=row["detected"],
                accepted=row["accepted"],
            )
        by_site.append(state)
    useful = {}
    for motion in ("reported", "arrival"):
        used = curves["results"]
        useful[motion] = {
            wave: {mode: used[wave][motion][mode]["summary"] for mode in ("fixed", "shared", "transfer")}
            for wave in ("real", "phase", "injected")
        }
    out = dict(
        methods=results,
        windows=site_stats,
        sites=by_site,
        swaps=useful,
        eligible=curves["eligible"],
        recordings=source["extra"]["files"],
        reused=source["extra"]["reused"],
    )
    out["paired"] = paired_summary(root, out["eligible"])
    out["paths"] = path_summary(root)
    out["endpoints"] = endpoint_summary(root)
    out["reselect"] = reselection(root.parent / "reselect", root)
    if (root / "clock30/metrics.json").exists():
        final = read(root / "clock30/metrics.json")
        if final["ground_truth_lag"] or final["results"]["utc"]["summary"]["baseline"] != results[0]["center"]["hit"]:
            raise ValueError("时钟对照和基线不符")
        out["clock"] = {k: v["summary"] for k, v in final["results"].items()}
        for i, v in enumerate(final["results"]["utc"]["rows"]):
            if v["pair"] != i + 1:
                raise ValueError("时钟条件对应错误")
            by_site[i]["clock"] = v["error_m"]
    return out


def regional_effects(folder):
    """Use only the exact same public acoustic packet for all paired geographic controls."""
    first = read(folder / "metrics.json")
    second = read(folder / "trace-metrics.json")
    nation = read(folder / "area-nation.json")
    local = read(folder / "area-local.json")
    if not all(d["packet"] == first["packet_sha256"] for d in (second, nation, local)):
        raise ValueError("声学条件不一致")
    output = []
    for label, wide, small in (
        ("频谱 · 上报速度", first["results"]["brightness"], local["results"]["power-reported"]),
        ("频谱 · 位置变化", nation["results"]["power-arrival"], local["results"]["power-arrival"]),
        ("主音 · 位置变化", second["results"]["arrival"], local["results"]["line-arrival"]),
    ):
        for scope, run in (("全美", wide), ("20 公里", small)):
            summary = [
                run["utc"][v]["summary"]
                for v in ("clean", "snr_minus5", "snr_minus15", "snr_minus30", "drift", "original")
            ]
            if any(r["n"] != 12 for r in summary):
                raise ValueError("公园实验分母异常")
            output.append(
                dict(
                    label=label,
                    area=scope,
                    clean=summary[0]["joint"],
                    both=summary[0]["both"],
                    accepted=summary[0]["accepted"],
                    minus5=summary[1]["joint"],
                    minus15=summary[2]["joint"],
                    minus30=summary[3]["joint"],
                    drift=summary[4]["joint"],
                    real=summary[5]["near"],
                    wrong=sum(row["summary"]["wrong_pass"] for row in run["control"].values()),
                )
            )
    return output


def aggregate(root):
    def suite(name):
        return read(root / name / "metrics.json")

    def regional(name, subset):
        return suite("regional/" + name)["subsets"][subset]

    def row(name, hint, data, expected=None):
        return summarize(name, hint, data["utc"]["rows"], data["control"]["rows"], expected=expected)

    phone = suite("us50")
    block = suite("four/sequential")
    field = suite("field")
    results = [
        row("手机实录 · 两段", "40 段，两个地点。20 组中 1 组异址。", phone, 2),
        row("手机四段 · 相邻", "同一批原声，按时间相邻的两对合为一组。10 组中 1 组异址。", block, 4),
        row(
            "手机四段 · 隔十对",
            "将前 10 对与后 10 对按顺序各取一对。10 组中 2 组异址。重用同一批原声。",
            suite("four/independent"),
            4,
        ),
        row("日食声景", "187 段录音，29 个可配对的公开参考点。", field),
        row("东北部森林", "四个公园，自动截取 30 秒。", regional("forest", "forest")),
        row("自然保护地 · 首批", "按附近有航迹筛选，录音标时仅到分钟。", regional("xc", "conditional")),
        row("芝加哥 · 最初选段", "首批 18 台设备，用声音分类器选段。", regional("vireo", "screened")),
        row("芝加哥 · 改用曲线", "同批 18 台设备，按多普勒形状筛选。", regional("lines", "leading")),
    ]
    for case, source in zip(results[1:3], (block, suite("four/independent")), strict=True):
        expected = source["utc"]["summary"]
        for metric, key in (("n", "same"), ("total", "planned"), ("hit", "within_1km"), ("assigned", "joint_1km")):
            if case[metric] != expected[key]:
                raise ValueError("四段同址分母或判分与原始记录不符")
    months = ("april", "may", "june")
    for n in (2, 4):
        sources = [regional(m, "curve") if n == 2 else suite("four/" + m) for m in months]
        joined = {k: dict(rows=[r for s in sources for r in s[k]["rows"]]) for k in ("utc", "control")}
        results.append(
            row(
                "芝加哥复测 · " + ("两段" if n == 2 else "四段"),
                "3 个保护区各 6 天、每天各 6 台设备，共 108 站点日。重复设备的结果有关联。",
                joined,
            )
        )

    for folder, names in [
        ("parks", [("classifier", "公园录音 · 分类器"), ("curve", "公园录音 · 曲线")]),
        ("newfield", [("center", "近距螺旋桨 · 居中"), ("curve", "近距螺旋桨 · 自动")]),
        (
            "arctic",
            [
                ("classifier", "阿拉斯加 · 分类器"),
                ("curve", "阿拉斯加 · 曲线"),
                ("conditional", "近飞文件 · 自动截取"),
                ("assisted", "近飞文件 · 辅助截取"),
            ],
        ),
        ("arctic90", [("curve", "阿拉斯加 · 90 秒"), ("assisted", "辅助截取 · 90 秒")]),
    ]:
        if not (root / "regional" / folder / "metrics.json").exists():
            continue
        for subset, label in names:
            hint = "12 个新地点，按附近有航迹筛选。两种方法使用相同文件。"
            if folder == "newfield":
                hint = "公开站点中预选的不同飞机接近记录。两种方法均事先知道大致经过时刻，不能计为纯盲测。"
            if folder.startswith("arctic"):
                hint = "一台设备，11 天。设备当地时钟及夏令时设置不确定。"
                if subset in ("conditional", "assisted"):
                    hint = "59 对有附近航迹的文件。辅助截取使用参考点派生的过飞时刻，不能计入纯盲测。"
            if folder == "arctic90":
                hint += " 与 30 秒对照取自相同文件，保持事件和日期，仅扩展上下文。"
            results.append(row(label, hint, regional(folder, subset)))

    ref = []
    for month, label in zip(months, ("4 月", "5 月", "6 月"), strict=True):
        checks = read(root / "regional" / month / "reference-check.json")["subsets"]["curve"]
        original, shifted = (checks[k]["summary"] for k in ("utc", "control"))
        ref.append(
            dict(
                label=label,
                cases=original["n"],
                geometric=original["geometric"],
                near=original["near_3km"],
                near6=original["near_6km"],
                support=original["any_supported"],
                wrong=shifted["any_supported"],
                higher=original["higher_at_reference"],
            )
        )
    modes = dict(
        real="原始手机录音",
        clean="理想合成音",
        snr_minus5="合成音 · −5 dB",
        snr_minus15="合成音 · −15 dB",
        snr_minus30="合成音 · −30 dB",
        drift="转速变化 · −15 dB",
        reversed="倒放录音",
        random_phase="随机化相位",
    )
    calibration = []
    retention = read(root / "calibration" / "retention.json")
    if not retention["replay_identical"]:
        raise ValueError("诊断和主实验不一致")
    for key, name in (
        ("brightness", "原始评分"),
        ("uncapped", "去除末级限幅"),
        ("softcap", "柔性限幅"),
        ("partials", "柔性限幅 + 谐波"),
        ("adaptive", "按饱和程度切换"),
    ):
        path = root / "calibration" / (key + ".json")
        if not path.exists():
            continue
        summary = read(path)["summary"]
        item = dict(label=name, details=[], null=summary["null_supported"], null_n=summary["null_trials"])
        item["stages"] = {
            slug: {
                k: retention["variants"][key][slug][k]
                for k in ("n", "survive", "joint", "accepted", "any_tie", "candidates")
            }
            for slug in ("real", "clean", "drift")
        }
        for slug, title in modes.items():
            s = summary["modes"][slug]
            item["details"].append(dict(label=title, **s))
        calibration.append(item)
    stress = suite("stress")["summary"]
    noise = [
        dict(
            label=title,
            hit=stress[key]["joint_1km"],
            n=stress[key]["same_site"],
            passed=stress[key]["passed"],
            wrong=stress[key]["wrong_pass"],
        )
        for key, title in [
            ("clean", "原声"),
            ("aac_video", "AAC 24k"),
            ("opus12", "Opus 12k"),
            ("telephone", "电话频段"),
            ("speech", "叠加人声"),
            ("overlap", "叠加另一架飞机"),
            ("pink0", "粉噪声 0 dB"),
            ("pink_minus10", "粉噪声 −10 dB"),
        ]
    ]
    delay = suite("clock/phone")
    clock = [
        dict(label=title, **delay[mode]["summary"])
        for mode, title in [("shared", "共同延迟"), ("jump", "第二段延迟跳变"), ("wrong", "再错时一小时")]
    ]
    perf = read(root / "performance/cluster/replay.json")["runs"]
    speed = []
    for key, label in (
        ("coldsolo1", "A100 · 单路"),
        ("coldteam1", "双机 · 单路"),
        ("coldsolo4", "A100 · 四路"),
        ("coldteam4", "双机 · 多路"),
    ):
        p = perf[key]
        if p["n"] != 104 or not p["all_equal"]:
            raise ValueError("计时条件或输出不一致")
        speed.append(dict(label=label, elapsed=p["elapsed_s"], stages=p["stages_s"]))
    stations = []
    for n in (2, 4, 6):
        s = [suite("stations/" + month)["subsets"][str(n)]["utc"]["summary"] for month in months]
        stations.append(dict(n=n, hits=sum(r["within_1km"] for r in s), total=sum(r["planned"] for r in s)))
    media = recording_studies.media_summary(root / "media")
    matched = comparison.collect(root / "paired")
    cohorts = cohort_summary.collect(root)
    quartets = recording_studies.quartets(root / "regional/quartets")
    for key, title in (("props", "螺旋桨"), ("jets", "喷气机")):
        current = suite("regional/" + key)["results"]
        results.append(
            row(
                "追加站点 · " + title,
                "独立的四段组合，全部保留。机型来自附近航迹，未经声音身份认证。",
                {trial: data["all"] for trial, data in current.items()},
            )
        )
    for kind, title in (("phone", "手机拼接"), ("field", "连续声景")):
        raw = suite("paired/" + kind)["results"]

        table = {
            trial: dict(rows=[dict(r, accepted=r["passed"]) for r in detail["dopgeo"]["rows"]])
            for trial, detail in raw.items()
        }

        results.append(
            row(
                "同题 · " + title + " · dopgeo",
                "十份文件，逐一给出录制起点，不提供区域。手机组是实录加静音拼接，连续组保留原本声景。",
                table,
            )
        )
    if quartets:
        stages = suite("regional/quartets")["results"]
        for kind, title in (("original", "默认选段"), ("recovered", "短窗补查"), ("all", "全用四段")):
            results.append(
                row(
                    "近飞四段 · " + title,
                    "全新站点，共用同一批原声。有附近过飞时刻提示，缺少声音身份标签。",
                    {k: d[kind] for k, d in stages.items()},
                )
            )
    phone_profiles = []
    for key, label in (
        ("", "原始评分"),
        ("dense", "750 米网格"),
        ("fine", "500 米网格"),
        ("assisted", "发布方描线"),
        ("autotrace", "原自动描线"),
        ("carrier", "主音 · 报告速度"),
        ("carrier-path", "主音 · 位置变化"),
        ("carrier-fine", "主音 · 500 米搜索"),
        ("broad", "放宽速度"),
        ("coherent", "连续音调加权"),
        ("harmonic", "谐波加权"),
        ("adaptive", "动态切换"),
        ("uncapped", "取消末级限幅"),
    ):
        path = root / "us50" / key / "metrics.json"
        if path.exists():
            stats = row(label, "同一批手机实录", read(path), 2)
            phone_profiles.append(stats)
    cuts = [
        row(seconds + " 秒", "同一批手机实录", suite("stress/short/" + seconds), 2) for seconds in ("10", "20", "30")
    ]
    negatives = [
        dict(label=title, **stress[k]) for k, title in (("speech_only", "只有人声"), ("pink_only", "只有粉噪声"))
    ]
    park = root / "calibration" / "park"
    pilot = read(park / "metrics.json")
    additional = park / "trace-metrics.json"
    transformed = read(additional) if additional.exists() else None
    if transformed and transformed["packet"] != pilot["packet_sha256"]:
        raise ValueError("音频条件不一致")
    mixture = []
    for key, label in (
        ("brightness", "原始评分"),
        ("adaptive", "动态切换"),
        ("reported", "主音 · 报告速度"),
        ("arrival", "主音 · 位置变化"),
    ):
        table = pilot if key in pilot["results"] else transformed
        if not table:
            continue
        arms = table["results"][key]
        details = []
        for code, title in (
            ("original", "原始环境声"),
            ("clean", "只有合成音"),
            ("snr_minus5", "混入 −5 dB"),
            ("snr_minus15", "混入 −15 dB"),
            ("snr_minus30", "混入 −30 dB"),
            ("drift", "转速变化 · −15 dB"),
            ("phase", "相位打乱"),
        ):
            detail = arms["utc"][code]["summary"]
            details.append(
                dict(
                    label=title,
                    **detail,
                    wrong=arms["control"][code]["summary"]["wrong_pass"],
                    supported=pilot["local"][key][code]["supported"] if table is pilot else None,
                )
            )
        mixture.append(dict(label=label, details=details))
    audits = []
    for folder, subset, label in (
        ("parks", "classifier", "公园 · 分类器"),
        ("parks", "curve", "公园 · 曲线"),
        ("arctic", "curve", "阿拉斯加 · 30 秒"),
        ("arctic90", "curve", "阿拉斯加 · 90 秒"),
        ("arctic", "conditional", "近飞文件 · 自动"),
        ("arctic", "assisted", "辅助截取 · 30 秒"),
        ("arctic90", "assisted", "辅助截取 · 90 秒"),
        ("newfield", "center", "近距螺旋桨 · 居中"),
        ("newfield", "curve", "近距螺旋桨 · 自动"),
    ):
        p = root / "regional" / folder / "reference-check.json"
        if not p.exists():
            continue
        chk = read(p)["subsets"][subset]
        orig = chk["utc"]["summary"]
        audits.append(dict(label=label, **orig, wrong=chk["control"]["summary"]["any_supported"]))
    return dict(
        schema="dopgeo.overview/6",
        matched=matched,
        cohorts=cohorts,
        passages=recording_studies.paired_selection(root / "transfer"),
        datasec=recording_studies.extra_sounds(root / "transfer/datasec/metrics.json"),
        coverage=recording_studies.coverage_summary(root),
        quartets=quartets,
        detection=voice_screen(root / "transfer"),
        network=read(root / "performance/cluster/telemetry.json"),
        close=close_passes(root / "regional/newfield"),
        area=regional_effects(park),
        acoustic=[
            read(root / "transfer/aerosonic/clips.json")["test"]["spectrum"],
            read(root / "transfer/aerosonic/stream.json")["overall"]["spectrum"],
        ],
        profiles=phone_profiles,
        cuts=cuts,
        negatives=negatives,
        mixture=mixture,
        audits=audits,
        real=results,
        ref=ref,
        noise=noise,
        clock=clock,
        calibration=calibration,
        speed=speed,
        stations=stations,
        media=media["before"],
        imports=media,
    )


def render(root, dest):
    data = aggregate(root)
    dest.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (dest / "index.html").write_text(template.replace("/*DATA*/", payload.replace("<", r"\u003c")), encoding="utf-8")
    (dest / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (dest / "field.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data["real"][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data["real"])
    print(f"STEP 汇总完成 · {len(data['real'])} 个实录对照条目", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    render(args.root, args.dest)
