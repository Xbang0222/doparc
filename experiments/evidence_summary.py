"""Cross-check denominators before publishing the paired recording studies."""

from __future__ import annotations

import hashlib
import json


def load(path):
    return json.loads(path.read_bytes())


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_selection(root):
    detector = load(root / "esc50/metrics.json")["model_sha256"]
    output = {}
    for tag, count in (("phone", 40), ("clips", 416), ("stream", 6)):
        base, new = (load(root / k / (tag + ".json")) for k in ("passages", "recovered"))
        if (
            new["parent"] != base["seal"]["predictions"]
            or new["source"] != base["source"]
            or new["seal"].get("recover_short") is not True
            or base["seal"].get("recover_short")
        ):
            raise ValueError("补查没有使用对应的首次预测")
        for arm in (base, new):
            if (
                arm["input_count"] != count
                or arm["seal"]["group"] != tag
                or arm["seal"]["detector"] != detector
                or arm["minimum_curve"] != 2
                or arm["minimum_classifier"] != 0.5
            ):
                raise ValueError("选段对照更改了样本数、模型或阈值")
        output[tag] = {"before": base["results"], "after": new["results"]}
    for arm in ("before", "after"):
        phone = output["phone"][arm]
        clips = output["clips"][arm]
        if phone["n"] != 40 or clips["negative"]["10"]["n"] != 317:
            raise ValueError("选段对照分母不符")
        for length in ("10", "30", "60", "reverse"):
            values = [clips[engine][length] for engine in ("Piston", "Turbofan", "Turboprop")]
            positive = clips["positive"][length]
            if positive["n"] != 99 or any(sum(row[k] for row in values) != v for k, v in positive.items()):
                raise ValueError("机型分项与计数不符")
        for length in ("30", "90"):
            row = output["stream"][arm][length]
            groups = ["positive", "negative", "unclear"]
            if (
                sum(row[g]["n"] for g in groups) * int(length) != 21600
                or len(row["hours"]) != 6
                or sum(row[g]["selected"] for g in groups) != row["recommended"]
                or sum(h["positive"] >= 2 for h in row["hours"]) != row["two_or_more"]
                or any(sum(h[g] for h in row["hours"]) != row[g]["selected"] for g in groups)
                or any(sum(h[g] for g in groups) != h["recommended"] or h["recommended"] > 4 for h in row["hours"])
            ):
                raise ValueError("六小时录音的推荐数量不一致")
    stream = output["stream"]
    if stream["before"]["30"] != stream["after"]["30"]:
        raise ValueError("补查不能改变独立的 30 秒对照")
    for tag in ("positive", "Piston", "Turboprop", "Turbofan", "negative"):
        for seconds in ("10", "30"):
            if output["clips"]["before"][tag].get(seconds) != output["clips"]["after"][tag].get(seconds):
                raise ValueError("补查不应影响不足 40 秒的录音")
    return output


def media_summary(root):
    variants = {}
    for key, path in (("before", root), ("after", root / "recovered"), ("live", root / "live")):
        if key == "live" and not path.exists():
            continue
        data = load(path / "metrics.json")
        if data["seal_sha256"] != checksum(path / "sha256.json"):
            raise ValueError("媒体判分与封存不符")
        if key != "before":
            previous = root if key == "after" else root / "recovered"
            if data["parent"] != checksum(previous / "metrics.json"):
                raise ValueError("媒体复测的基准发生变化")
        variants[key] = {}
        for name, entry in data["results"].items():
            rows = entry["rows"]
            counts = entry["summary"]
            hits = [r for r in rows if r["same_site"] and r["error_m"] is not None and r["error_m"] <= 1000]
            joint = [r for r in hits if r["matched"] == r["selected"]]
            full = sum(r["selected"] == 4 for r in joint)
            expected = dict(
                planned=len(rows),
                same=sum(r["same_site"] for r in rows),
                selected=sum(r["selected"] for r in rows),
                searched=sum(r["searched"] for r in rows),
                within_1km=len(hits),
                within_250m=sum(r["error_m"] <= 250 for r in hits),
                joint=len(joint),
                accepted=sum(r["accepted"] for r in rows),
                wrong_pass=sum(r["accepted"] and (name.endswith("control") or r not in joint) for r in rows),
            )
            if (
                len(rows) != 10
                or expected["same"] != 9
                or [r["group"] for r in rows] != list(range(1, 11))
                or any(counts[k] != v for k, v in expected.items())
                or any(r["public_candidate"] for r in rows)
            ):
                raise ValueError("四段导入的同址、排名或拒答数量不符")
            if key == "live":
                for field, label in (("ranked_error_s", "ranked_joint"), ("clock_error_s", "released_joint")):
                    if sum(r[field] is not None and abs(r[field]) <= 2 for r in joint) != counts[label]:
                        raise ValueError("延迟联合命中数不符")
            variants[key][name] = dict(**counts, all_four=full)
    for k in ("wav", "aac"):
        for arm in variants.values():
            if k + "_utc" in arm and arm[k + "_utc"]["selected"] != arm[k + "_control"]["selected"]:
                raise ValueError("移动时钟不应改变选段")
    return variants


def coverage_summary(root):
    facts = load(root / "field/coverage.json")
    first = load(root / "field/metrics.json")
    forest = load(root / "regional/forest/coverage.json")
    second = load(root / "regional/forest/metrics.json")
    if (
        facts["seal_sha256"] != first["seal_sha256"]
        or forest["sealed_sha256"] != second["seal_sha256"]
        or any(not r["uses_reference"] or r["estimates_audibility"] for r in (facts, forest))
    ):
        raise ValueError("查验航迹覆盖时引用了错误的样本")
    info = facts["summary"]
    total = first["planned"]
    if sum(v["pairs"] for v in info["reference_probe"].values()) != total:
        raise ValueError("日食站分母有误")
    pairs = forest["total_records"] // 2
    ranges = forest["by_distance_m"]["15000"]
    if any(sum(rows.values()) != pairs for rows in ranges.values()):
        raise ValueError("森林录音对数不符")
    return dict(
        total=total,
        eligible=info["reference_probe"]["distinct"]["pairs"],
        one=info["reference_probe"]["one_window"]["pairs"],
        neither=info["reference_probe"]["neither"]["pairs"],
        nearby=info["observed_3000m"]["distinct"]["pairs"],
        supported=first["utc"]["summary"]["supported_both"],
        wrong=first["control"]["summary"]["supported_both"],
        forest=forest["total_records"],
        recorded=forest["records_with_published_airborne_observation"],
        padded_empty=ranges["cut_with_clock_padding"]["neither"],
    )


def extra_sounds(path):
    if not path.exists():
        return None
    table = load(path)
    parts = table["results"]
    for name in ("fixed", "jet", "propeller", "helicopter", "other", "train", "voice", "vehicle"):
        row = parts[name]
        if row["files"] != row["short"] + row["eligible"]["n"] or row["long"]["n"] > row["eligible"]["n"]:
            raise ValueError("等长比较的分母不符")
        for group in ("eligible", "long"):
            scores = row[group]
            if not 0 <= scores["original"] <= scores["recovered"] <= scores["n"] or scores["center"] > scores["n"]:
                raise ValueError("补查数量异常")
    if (
        sum(parts[k]["files"] for k in ("fixed", "helicopter", "other")) != table["total"]
        or parts["jet"]["files"] + parts["propeller"]["files"] != parts["fixed"]["files"]
        or table["total"] != 4292
        or table["schema"] != "dopgeo.datasec/1"
    ):
        raise ValueError("DataSEC 录音数不符")
    return dict(results=parts, duplicates=table["duplicates"], total=table["total"])


def quartets(root):
    if not root.exists():
        return None
    source = load(root / "metrics.json")
    n = source["sites"]
    if (
        source["seal_sha256"] != checksum(root / "sha256.json")
        or source["clips"] != 4 * n
        or source["searches"] != len(load(root / "sha256.json")["files"]) - n
    ):
        raise ValueError("四段新站封存数量不符")
    aggregate = {}
    for mode in ("utc", "control"):
        cases = source["results"][mode]
        info = source["audit"][mode]
        aggregate[mode] = {}
        for arm in ("original", "recovered", "all"):
            rows = cases[arm]["rows"]
            summary = cases[arm]["summary"]
            if (
                [r["group"] for r in rows] != list(range(1, n + 1))
                or summary["n"] != n
                or sum(r["selected"] for r in rows) != summary["selected"]
                or sum(r["searched"] for r in rows) != summary["searched"]
                or sum(r["accepted"] for r in rows) != summary["accepted"]
                or sum(r["error_m"] is not None and r["error_m"] <= 1000 for r in rows) != summary["within_1km"]
            ):
                raise ValueError("新站位置计数不符")
            aggregate[mode][arm] = summary
        for i in range(n):
            ordered = [cases[k]["rows"][i]["selected"] for k in ("original", "recovered", "all")]
            if ordered != sorted(ordered) or ordered[-1] != 4:
                raise ValueError("新站补查丢失原候选")
        for key, v in info["summary"].items():
            if len(info["rows"]) != n or sum(r[key] >= 2 for r in info["rows"]) != v["at_least_two"]:
                raise ValueError("新站航迹事后复核数量不符")
        aggregate[mode]["audit"] = info["summary"]
    return dict(
        results=aggregate,
        n=n,
        files=source["files"],
        searches=source["searches"],
        transitions=source["transitions"]["utc"],
    )
