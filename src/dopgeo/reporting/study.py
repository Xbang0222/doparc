"""Portable study format and renderer. No absolute source paths in the output."""

from __future__ import annotations

import base64
import binascii
import csv
import json
import math
from importlib.resources import files
from pathlib import Path

SCHEMA = "dopgeo.study/1"
COLUMNS = (
    "suite",
    "kind",
    "profile",
    "pair",
    "same_site",
    "error_m",
    "time_error_s",
    "matched",
    "tracks_correct",
    "joint_hit",
    "reused",
    "accepted",
    "supported",
    "far_gap",
    "reasons",
)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _chart(item):
    if item is None:
        return
    if (
        not isinstance(item, dict)
        or not all(_finite(item.get(k)) for k in ("t0", "t1", "f0", "f1"))
        or item["t1"] <= item["t0"]
        or item["f1"] <= item["f0"]
    ):
        raise ValueError("证据图坐标范围异常")
    for key in ("train", "held"):
        span = item.get(key)
        if (
            not isinstance(span, list)
            or len(span) != 2
            or not all(_finite(t) for t in span)
            or not item["t0"] <= span[0] <= span[1] <= item["t1"]
        ):
            raise ValueError("验证区标注无效")
    model = item.get("model_hz")
    if not isinstance(model, list) or len(model) < 2 or not all(_finite(v) for v in model):
        raise ValueError("预测曲线无效")
    if "pixels" in item:
        w, h = item.get("width"), item.get("height")
        if type(w) is not int or type(h) is not int or w != len(model) or not 2 <= w <= 4096 or not 1 <= h <= 4096:
            raise ValueError("频谱图尺寸与拟合曲线不符")
        try:
            pixels = base64.b64decode(item["pixels"], validate=True)
        except (ValueError, TypeError, binascii.Error) as exc:
            raise ValueError("频谱图编码损坏") from exc
        if len(pixels) != (w * h + 1) // 2:
            raise ValueError("频谱图大小与内容不符")
    else:
        for key in ("t", "measured_hz"):
            values = item.get(key)
            if not isinstance(values, list) or len(values) != len(model) or not all(_finite(t) for t in values):
                raise ValueError("原始描线与预测长度不符")
        if any(b <= a for a, b in zip(item["t"], item["t"][1:], strict=False)):
            raise ValueError("描线时间未递增")


def validate(study):
    if (
        not isinstance(study, dict)
        or study.get("schema") != SCHEMA
        or not isinstance(study.get("groups"), list)
        or not study["groups"]
    ):
        raise ValueError("无效的实验格式或实验列表为空")
    if not all(isinstance(v, str) for v in study.get("sources", [])):
        raise ValueError("来源说明须为字符串")
    seen = set()
    identities = {}
    for group in study["groups"]:
        if not isinstance(group, dict):
            raise ValueError("实验记录类型错误")
        key = tuple(group.get(k) for k in ("suite", "kind", "profile"))
        if not all(isinstance(v, str) and v.strip() for v in key) or key in seen:
            raise ValueError("实验编号、输入与模型组合无效或重复")
        seen.add(key)
        if not all(isinstance(group.get(k), str) for k in ("name", "note")) or not isinstance(
            group.get("params"), dict
        ):
            raise ValueError("缺少实验名称、说明或参数")
        fingerprint = group["params"].get("input_sha256")
        if fingerprint:
            if not isinstance(fingerprint, str) or identities.setdefault(key[:2], fingerprint) != fingerprint:
                raise ValueError("同一组实验的输入摘要不同，无法按样本对比")
        cases = group.get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError("样本列表为空")
        ids = set()
        for row in cases:
            if (
                not isinstance(row, dict)
                or type(row.get("pair")) is not int
                or row["pair"] < 1
                or row["pair"] in ids
                or not isinstance(row.get("accepted"), bool)
                or not isinstance(row.get("checks"), list)
                or not isinstance(row.get("charts"), list)
                or len(row["checks"]) != len(row["charts"])
                or len(row["checks"]) > 2
                or not isinstance(row.get("reasons"), list)
                or not all(isinstance(v, str) for v in row["reasons"])
                or not isinstance(row.get("stats"), (dict, list))
                or not isinstance(row.get("rivals"), list)
            ):
                raise ValueError("样本编号、结论或证据数量异常")
            ids.add(row["pair"])
            if any(
                not isinstance(ch, dict) or not isinstance(ch.get("supported"), bool) or not _finite(ch.get("hz"))
                for ch in row["checks"]
            ):
                raise ValueError("候选检验记录无效")
            if row.get("supported") != sum(c["supported"] for c in row["checks"]):
                raise ValueError("支持的航迹数与证据不符")
            for k in ("error_m", "time_error_s", "best_20_m"):
                v = row.get(k)
                if v is not None and (not _finite(v) or v < 0):
                    raise ValueError("误差必须为有限非负数")
            for item in row["charts"]:
                _chart(item)
    return study


def combine(paths):
    groups = []
    sources = []
    for path in paths:
        doc = validate(json.loads(Path(path).read_text(encoding="utf-8")))
        groups.extend(doc["groups"])
        sources.extend(doc.get("sources", []))
    return validate(dict(schema=SCHEMA, groups=groups, sources=list(dict.fromkeys(sources))))


def render(study):
    """Use non-executable JSON; protect the closing script tag even in user labels."""
    payload = json.dumps(validate(study), allow_nan=False, separators=(",", ":"), ensure_ascii=False)
    payload = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")

    def read(name):
        return files(__package__).joinpath(name).read_text(encoding="utf-8")

    page = read("study.html")
    for name in ("study.css", "charts.js", "study.js"):
        page = page.replace("/*" + name + "*/", read(name))
    return page.replace("/*data*/", payload)


def cell(value):
    if isinstance(value, list):
        value = "|".join(value)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_report(out, study, *, include_json=True):
    """One standalone HTML, one tidy table and an optional reusable JSON document."""
    out = Path(out)
    html = render(study)
    out.mkdir(exist_ok=True, parents=True)
    (out / "index.html").write_text(html, encoding="utf-8")
    if include_json:
        (out / "study.json").write_text(
            json.dumps(study, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8"
        )
    with (out / "cases.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(COLUMNS)
        for group in study["groups"]:
            for row in group["cases"]:
                writer.writerow(cell(group.get(k, row.get(k))) for k in COLUMNS)
    return out / "index.html"
