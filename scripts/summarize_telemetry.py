"""导出同一段时间的资源占用与测速中位数。去掉实例名称、任务、路径和站点。"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean, median


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.utcoffset() is None:
        raise ValueError("时间需要时区")
    return dt.timestamp()


def stats(rows):
    if len(rows) < 2:
        raise ValueError("采样不足")
    span = rows[-1]["timestamp"] - rows[0]["timestamp"]
    gaps = [b["timestamp"] - a["timestamp"] for a, b in zip(rows, rows[1:], strict=False)]
    if not all(math.isfinite(gap) and gap > 0 for gap in gaps):
        raise ValueError("采样时间未递增")

    def valid(key):
        return [r[key] for r in rows if r[key] is not None and math.isfinite(r[key])]

    gpu = valid("gpu")
    return dict(
        samples=len(rows),
        duration_s=round(span, 1),
        longest_gap_s=round(max(gaps), 1),
        mean_cpu_pct=round(mean(valid("cpu")), 1),
        max_ram_gib=max(valid("ram")),
        median_gpu_pct=median(gpu) if gpu else None,
        gpu_samples=len(gpu),
        gpu_at_least_80_pct=round(100 * sum(x >= 80 for x in gpu) / len(gpu), 1) if gpu else None,
        max_vram_gib=round(max(valid("vram")) / 1024, 2) if gpu else None,
        peak_receive_mbps=max(valid("down"), default=None),
        peak_send_mbps=max(valid("up"), default=None),
    )


def read(folder, start, stop):
    with (folder / "samples.jsonl").open() as f:
        history = [json.loads(row) for row in f]
    prior = [r for r in history if r["timestamp"] < stop]
    active = [r for r in prior if r["timestamp"] >= start]
    if not active or active[0]["timestamp"] - start > 6 or stop - active[-1]["timestamp"] > 6:
        raise ValueError("指定时段无完整记录")
    sample = active[0]
    if any(row["cores"] != sample["cores"] or row["memory"] != sample["memory"] for row in prior):
        raise ValueError("实例规格发生变化，需分开统计")
    speed = json.loads((folder / "live.json").read_bytes())["speed"]
    if not all(math.isfinite(speed[k]) and speed[k] > 0 for k in ("down", "up")):
        raise ValueError("缺少有效的双向测速")
    return dict(
        cores=sample["cores"],
        ram_gib=sample["memory"],
        gpu=None if sample["device"] == "N/A" else sample["device"],
        vram_gib=round(sample["capacity"] / 1024, 2),
        download_mbps=speed["down"],
        upload_mbps=speed["up"],
        history=stats(prior),
        interval=stats(active),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--start", required=True)
    p.add_argument("--stop", required=True)
    a = p.parse_args()
    t0, t1 = map(timestamp, (a.start, a.stop))
    if t0 >= t1 or len(set(x.resolve() for x in a.folders)) != len(a.folders):
        raise ValueError("时间顺序错误或重复统计同一台机器")
    result = dict(
        schema="dopgeo.telemetry-summary/1",
        start=a.start,
        stop=a.stop,
        nodes=[read(folder, t0, t1) for folder in a.folders],
    )
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    with a.dest.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
    for node in result["nodes"]:
        print("STEP", node["gpu"], node["download_mbps"], node["upload_mbps"], node["interval"])
