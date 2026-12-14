"""防护评测（docs/07 的 C8）：把博主录音做各种处理，再从头描线、拟合、纽约周边搜索，看还能不能定位。

每种处理一个目录 runs/robust/<名字>/：
  audio.wav            处理后的录音
  event{1,2}.csv/json  在处理后录音上重新描线、拟合（描线参数和 docs/03 第 3 步完全相同）
  config.toml          纽约周边配置（configs/ref_pair_nyc.toml），只换录音和描线
  summary.json …       search-pair 的输出
最后汇总成 runs/robust/results.csv 和 results.md（和未处理录音的结果比）。

用法（在服务器上，仓库根目录）：
  python3 scripts/robustness.py --out runs/robust                    # 全部处理
  python3 scripts/robustness.py --out runs/robust --only mp3_32k,pink_m10
  python3 scripts/robustness.py --out runs/robust --collect          # 只汇总（多台机器各跑一部分后）
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from dopgeo.bench import load_toml, toml_dumps


def reference(path):
    """Read the comparison key locally, outside the published code and reports."""
    with open(path, encoding="utf-8") as fp:
        data = json.load(fp)
    fields = ("icao1", "icao2", "best_lat", "best_lon")
    if not isinstance(data, dict) or not all(data.get(k) is not None for k in fields):
        raise ValueError("参考搜索没有完整的双机候选")
    if any(not isinstance(data[k], str) or not data[k] for k in fields[:2]) or data["icao1"] == data["icao2"]:
        raise ValueError("需要两个不同的参考航迹标识")
    if any(type(data[k]) not in (float, int) or not abs(data[k]) <= m for k, m in zip(fields[2:], (90, 180))):
        raise ValueError("参考坐标超出范围")
    return {k: data[k] for k in fields}


# 和 docs/03 第 3 步完全相同的描线参数（时间：录音秒；频率：Hz）
TRACES = {
    "event1": dict(t0=2089, t1=2180, fmin=90, fmax=182, anchors=[(2090, 176), (2178, 97)]),
    "event2": dict(t0=3042, t1=3108, fmin=100, fmax=180, anchors=[(3043, 172), (3105, 108)]),
}

# 名字 → 处理操作（见 dopgeo.degrade）。分组：噪声 / 有损压缩 / 限带宽 / 变调变速
CASES = {
    "clean": [],
    "white_p10": ["noise:white:10"], "white_0": ["noise:white:0"], "white_m10": ["noise:white:-10"],
    "white_m20": ["noise:white:-20"],
    "pink_0": ["noise:pink:0"], "pink_m10": ["noise:pink:-10"], "pink_m20": ["noise:pink:-20"],
    "brown_0": ["noise:brown:0"], "brown_m10": ["noise:brown:-10"], "brown_m20": ["noise:brown:-20"],
    "mp3_32k": ["codec:mp3:32k"], "mp3_16k": ["codec:mp3:16k"], "mp3_8k": ["codec:mp3:8k"],
    "opus_16k": ["codec:opus:16k"], "opus_6k": ["codec:opus:6k"], "aac_24k": ["codec:aac:24k"],
    "phone_300_3400": ["band:300:3400"], "highpass_200": ["band:200:"],
    "pitch_1.03": ["pitch:1.03"], "speed_1.02": ["speed:1.02"], "speed_1.005": ["speed:1.005"],
}


def _factors(ops):
    """处理后时间轴和频率轴的变化：变速 → 时间 ÷k、频率 ×k；变调 → 频率 ×k。分析者会在新录音里重新找到曲线。"""
    tk = fk = 1.0
    for op in ops:
        kind, *a = op.split(":")
        if kind == "speed":
            tk /= float(a[0])
            fk *= float(a[0])
        elif kind == "pitch":
            fk *= float(a[0])
    return tk, fk


def _run(cmd, log):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    with open(log, "a") as f:
        f.write(f"$ {' '.join(map(str, cmd))}\n{r.stdout}{r.stderr}[exit {r.returncode}, {time.time() - t0:.0f}s]\n\n")
    return r.returncode == 0


def _haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371000.0 * math.asin(math.sqrt(a))


def _trace_err(path, ref_path, tk, fk):
    """处理后描线 vs 原始描线：把时间、频率换回原录音的刻度后，在共同时间上比较。"""
    try:
        a, b = pd.read_csv(path), pd.read_csv(ref_path)
    except (OSError, pd.errors.EmptyDataError):
        return np.nan, np.nan
    ta, fa = a.iloc[:, 0].to_numpy() / tk, a.iloc[:, 1].to_numpy() / fk
    tb, fb = b.iloc[:, 0].to_numpy(), b.iloc[:, 1].to_numpy()
    m = (ta >= tb.min()) & (ta <= tb.max())
    if m.sum() < 5:
        return np.nan, 0.0
    d = fa[m] - np.interp(ta[m], tb, fb)
    return float(np.sqrt(np.mean(d ** 2))), float(np.mean(np.abs(d) <= 2.0))


def run_case(name, ops, out_root, template, workers, ref):
    d = os.path.join(out_root, name)
    os.makedirs(d, exist_ok=True)
    log = os.path.join(d, "run.log")
    py = [sys.executable, "-m", "dopgeo"]
    tk, fk = _factors(ops)
    row = {"case": name, "ops": " ".join(ops) or "-"}
    t_start = time.time()
    wav = os.path.join(d, "audio.wav")
    if not _run([*py, "degrade", template["audio"]["path"], wav, *sum((["--op", o] for o in ops), []),
                 "--seed", "0"], log):
        return {**row, "status": "degrade_failed"}
    cfg = json.loads(json.dumps(template))          # 深拷贝
    cfg["audio"]["path"] = wav
    cfg["search"]["workers"] = workers
    cfg["output"]["dir"] = d
    for ev in cfg["event"]:
        tr = TRACES[ev["name"]]
        csv = os.path.join(d, f"{ev['name']}.csv")
        cmd = [*py, "trace", wav, "--t0", f"{tr['t0'] * tk:.3f}", "--t1", f"{tr['t1'] * tk:.3f}",
               "--fmin", f"{tr['fmin'] * fk:.3f}", "--fmax", f"{tr['fmax'] * fk:.3f}", "--out", csv,
               "--c", str(cfg["search"]["c"])]
        for t, f in tr["anchors"]:
            cmd += ["--anchor", f"{t * tk:.3f},{f * fk:.3f}"]
        if not _run(cmd, log):
            return {**row, "status": f"trace_failed_{ev['name']}"}
        _run([*py, "fit", csv, "--c", str(cfg["search"]["c"])], log)
        rms, frac = _trace_err(csv, os.path.join("runs", "ref_pair", f"{ev['name']}.csv"), tk, fk)
        row[f"{ev['name']}_trace_rms_hz"] = rms
        row[f"{ev['name']}_trace_within_2hz"] = frac
        fit_path = os.path.join(d, f"{ev['name']}_fit.json")
        if os.path.exists(fit_path):
            fit = json.load(open(fit_path))
            row[f"{ev['name']}_fit_v"], row[f"{ev['name']}_fit_d"] = fit["v"], fit["d"]
        ev["trace"] = csv
        ev["t_cpa"] = ev["t_cpa"] * tk
        ev["window"] = [w * tk for w in ev["window"]]
        ev["f0"] = ev["f0"] * fk
        ev["band"] = [b * fk for b in ev["band"]]
    cfg_path = os.path.join(d, "config.toml")
    with open(cfg_path, "w") as f:
        f.write(f"# 防护评测 {name}：{' → '.join(ops) or '不处理'}（scripts/robustness.py 生成）\n")
        f.write(toml_dumps(cfg))
    ok = _run([*py, "search-pair", cfg_path], log)
    row["seconds"] = round(time.time() - t_start)
    s_path = os.path.join(d, "summary.json")
    if not ok or not os.path.exists(s_path):
        return {**row, "status": "search_failed"}
    s = json.load(open(s_path))
    if "best_lat" not in s:
        return {**row, "status": "no_candidates"}
    pair_ok = {s.get("icao1"), s.get("icao2")} == {ref["icao1"], ref["icao2"]}
    err = _haversine_m(s["best_lat"], s["best_lon"], ref["best_lat"], ref["best_lon"])
    return {**row, "status": "ok", "top1_pair_ok": pair_ok, "err_m": round(err), "rms_hz": s.get("rms_hz"),
            "runner_up_ratio": s.get("runner_up_ratio")}


def collect(out_root):
    rows = []
    for name in CASES:
        p = os.path.join(out_root, name, "result.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_root, "results.csv"), index=False)
    cols = [c for c in ["case", "ops", "status", "top1_pair_ok", "err_m", "rms_hz", "runner_up_ratio",
                        "event1_trace_rms_hz", "event2_trace_rms_hz", "event1_trace_within_2hz",
                        "event2_trace_within_2hz", "seconds"] if c in df]
    with open(os.path.join(out_root, "results.md"), "w") as f:
        f.write("# 防护评测结果（纽约周边搜索，参考答案 = 全美高精度第一名）\n\n")
        try:
            f.write(df[cols].to_markdown(index=False, floatfmt=".3g") if len(df) else "（没有结果）")
        except ImportError:                      # 没装 tabulate
            f.write("```\n" + df[cols].to_string(index=False) + "\n```")
        f.write("\n")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/robust")
    ap.add_argument("--template", default="configs/ref_pair_nyc.toml")
    ap.add_argument("--reference", default="runs/ref_pair_hq/summary.json", help="私有双事件搜索的 summary.json")
    ap.add_argument("--only", help="逗号分隔的处理名字（默认全部）")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--collect", action="store_true", help="只汇总已有结果")
    a = ap.parse_args()
    if not a.collect:
        names = a.only.split(",") if a.only else list(CASES)
        unknown = [n for n in names if n not in CASES]
        if unknown:
            raise SystemExit(f"不认识的处理：{unknown}；可选 {list(CASES)}")
        template = load_toml(a.template)
        try:
            ref = reference(a.reference)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"请先准备基线，或用 --reference 指定双事件结果。{exc}") from exc
        for n in names:
            r = run_case(n, CASES[n], a.out, template, a.workers, ref)
            with open(os.path.join(a.out, n, "result.json"), "w") as f:
                json.dump(r, f, ensure_ascii=False, indent=2, default=str)
            print(json.dumps(r, ensure_ascii=False, default=str), flush=True)
    print(collect(a.out).to_string(index=False))


if __name__ == "__main__":
    main()
