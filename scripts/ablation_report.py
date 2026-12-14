"""消融对比：同一批合成题，矩形漏斗（box，视频里的做法）vs 山谷漏斗（band）。

每道题两种漏斗都跑过（scripts/bench_run.sh），这里逐题配对比较：
  - 准确：Top-1 飞机对是否找对、定位误差、真值在 95% 区域里吗
  - 漏斗：拟合范围是否包含真值（"理论上搜得到"）
  - 代价：布点数、最终候选点数（和机器无关），用时（同一台机器上才可比，见 seconds_<版本>.txt）

用法（仓库根目录，几套题一起汇总）：
  python3 scripts/ablation_report.py bench/s21 bench/s22 bench/s23 bench/s24 --out runs/ablation
输出 <out>/ablation.csv（每题每版本一行）和 <out>/ablation.md（汇总 + 配对表）。
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from dopgeo.bench import _fmt, aggregate, score_case, wilson

RUN_NAME = {"bbox": "box", "band": "band"}      # truth.json 里的版本名 → bench_run.sh 的版本名
OUT_NAME = {"bbox": "out", "band": "out_band"}


def _seconds(case_dir: str, var: str) -> tuple[float | None, str | None]:
    p = os.path.join(case_dir, f"seconds_{RUN_NAME.get(var, var)}.txt")
    if not os.path.exists(p):
        return None, None
    parts = open(p).read().split()
    return float(parts[0]), (parts[1] if len(parts) > 1 else None)


def collect(bench_dirs: list[str]) -> pd.DataFrame:
    rows = []
    for bd in bench_dirs:
        for name in sorted(os.listdir(bd)):
            case_dir = os.path.join(bd, name)
            tp = os.path.join(case_dir, "truth.json")
            if not os.path.isfile(tp):
                continue
            truth = json.load(open(tp))
            for var, cfg_name in truth.get("variants", {"bbox": "config.toml"}).items():
                r = score_case(case_dir, truth, var, cfg_name)
                r["set"] = os.path.basename(os.path.normpath(bd))
                r["case_id"] = f"{r['set']}/{name}"
                sp = os.path.join(case_dir, OUT_NAME.get(var, f"out_{var}"), "summary.json")
                if os.path.exists(sp):
                    fn = json.load(open(sp)).get("funnel", {})
                    r["placed"], r["candidates"] = fn.get("placed"), fn.get("unique_candidates")
                    r["pair_groups"] = fn.get("pair_groups")
                r["seconds"], r["host"] = _seconds(case_dir, var)
                tp_ = os.path.join(case_dir, f"timeout_{RUN_NAME.get(var, var)}.txt")
                if r["status"] == "missing" and os.path.exists(tp_):
                    # 超过时间预算（scripts/bench_run.sh 的 TIMEOUT）：算"跑了但没找到"
                    parts = open(tp_).read().split()
                    r.update(status="timeout", top1=False, seconds=float(parts[0]),
                             host=parts[1] if len(parts) > 1 else None)
                elif r["status"] == "missing" and r["seconds"] is not None:
                    r.update(status="no_candidates", top1=False)   # 正常跑完但没有候选点通过过滤（不写 summary）
                rows.append(r)
    return pd.DataFrame(rows)


def _b(v) -> bool:
    return isinstance(v, (bool, np.bool_)) and bool(v)


def paired(df: pd.DataFrame, a: str = "bbox", b: str = "band") -> dict:
    """逐题配对（两种都跑完的题）。"""
    A = df[df.variant == a].set_index("case_id")
    B = df[df.variant == b].set_index("case_id")
    both = A.index.intersection(B.index)
    both = [c for c in both if A.at[c, "status"] != "missing" and B.at[c, "status"] != "missing"]
    t_a = np.array([_b(A.at[c, "top1"]) for c in both], dtype=bool)
    t_b = np.array([_b(B.at[c, "top1"]) for c in both], dtype=bool)
    out = {"n": len(both), "both": int((t_a & t_b).sum()), "only_" + a: int((t_a & ~t_b).sum()),
           "only_" + b: int((~t_a & t_b).sum()), "neither": int((~t_a & ~t_b).sum())}
    f_a = np.array([_b(A.at[c, "funnel_ok"]) for c in both], dtype=bool)
    f_b = np.array([_b(B.at[c, "funnel_ok"]) for c in both], dtype=bool)
    out["funnel_ok_" + a], out["funnel_ok_" + b] = int(f_a.sum()), int(f_b.sum())
    out["timeout_" + a] = int(sum(A.at[c, "status"] == "timeout" for c in both))
    out["timeout_" + b] = int(sum(B.at[c, "status"] == "timeout" for c in both))
    fin = [c for c in both if A.at[c, "status"] != "timeout" and B.at[c, "status"] != "timeout"]
    out["finished_both"] = len(fin)
    out["finished_both_top1"] = {a: int(sum(_b(A.at[c, "top1"]) for c in fin)),
                                 b: int(sum(_b(B.at[c, "top1"]) for c in fin))}
    ok = [c for c, x, y in zip(both, t_a, t_b) if x and y]
    if ok:
        ea = pd.to_numeric(A.loc[ok, "err_m"], errors="coerce")
        eb = pd.to_numeric(B.loc[ok, "err_m"], errors="coerce")
        out["err_median_both_correct"] = {a: float(ea.median()), b: float(eb.median())}
        out["same_answer_within_50m"] = int((np.abs(ea.values - eb.values) <= 50).sum())
    for col in ("placed", "candidates"):
        if col in A and col in B:
            ra = pd.to_numeric(A.loc[both, col], errors="coerce")
            rb = pd.to_numeric(B.loc[both, col], errors="coerce")
            ratio = (rb / ra).replace([np.inf, -np.inf], np.nan).dropna()
            out[f"{col}_ratio_{b}_over_{a}_median"] = float(ratio.median()) if len(ratio) else None
            out[f"{col}_median"] = {a: float(ra.median()), b: float(rb.median())}
    same = [c for c in both if A.at[c, "host"] is not None and A.at[c, "host"] == B.at[c, "host"]]
    if same:
        sa = pd.to_numeric(A.loc[same, "seconds"], errors="coerce")
        sb = pd.to_numeric(B.loc[same, "seconds"], errors="coerce")
        out["seconds_same_host_n"] = len(same)
        out["seconds_same_host_median"] = {a: float(sa.median()), b: float(sb.median())}
        out["seconds_ratio_same_host_median"] = float((sb / sa).median())
    return out


def report_md(df: pd.DataFrame, agg: dict, pr: dict) -> str:
    L = ["# 消融：矩形漏斗（box，视频做法）vs 山谷漏斗（band）", "",
         f"题目：{', '.join(sorted(df['set'].unique()))}，共 {df['case_id'].nunique()} 道；"
         f"两种漏斗都跑完的 {pr['n']} 道。", "",
         "## 汇总", "", "| 指标 | 矩形 box | 山谷 band |", "|---|---|---|"]
    a, b = agg.get("bbox", {}), agg.get("band", {})

    def row(label, fa, fb):
        L.append(f"| {label} | {fa} | {fb} |")

    def top1(x):
        if not x:
            return "—"
        lo, hi = x["top1_ci95"]
        return f"{x['top1']}/{x['n_ran']} = {_fmt(x['top1_rate'] * 100)}%（{_fmt(lo * 100)}–{_fmt(hi * 100)}%）"

    row("Top-1 正确（Wilson 95%）", top1(a), top1(b))
    row("超时（超过时间预算）", f"{pr.get('timeout_bbox', 0)}/{pr['n']}", f"{pr.get('timeout_band', 0)}/{pr['n']}")
    row("拟合范围包含真值的题", f"{a.get('funnel_ok_cases', '—')}/{a.get('n_cases', '—')}",
        f"{b.get('funnel_ok_cases', '—')}/{b.get('n_cases', '—')}")
    row("误差中位数 / 90 分位（m，全部）", f"{_fmt(a.get('err_median_m'), 0)} / {_fmt(a.get('err_p90_m'), 0)}",
        f"{_fmt(b.get('err_median_m'), 0)} / {_fmt(b.get('err_p90_m'), 0)}")
    row("误差中位数（m，Top-1 正确的）", _fmt(a.get("err_median_m_top1"), 0), _fmt(b.get("err_median_m_top1"), 0))
    if "ci_coverage_top1" in a or "ci_coverage_top1" in b:
        row("95% 区域覆盖率（Top-1 正确的）",
            f"{_fmt((a.get('ci_coverage_top1') or np.nan) * 100)}%（n={a.get('ci_coverage_top1_n', 0)}）",
            f"{_fmt((b.get('ci_coverage_top1') or np.nan) * 100)}%（n={b.get('ci_coverage_top1_n', 0)}）")
    if "placed_median" in pr:
        row("布点数 中位数", f"{pr['placed_median']['bbox']:,.0f}", f"{pr['placed_median']['band']:,.0f}")
    if "candidates_median" in pr:
        row("最终候选点 中位数", f"{pr['candidates_median']['bbox']:,.0f}", f"{pr['candidates_median']['band']:,.0f}")
    if "seconds_same_host_median" in pr:
        s = pr["seconds_same_host_median"]
        row(f"用时中位数（同一台机器跑的 {pr['seconds_same_host_n']} 道）", f"{s['bbox']:.0f} s", f"{s['band']:.0f} s")
    L += ["", "## 逐题配对（两种都跑完的题）", "",
          "| 两种都对 | 只有矩形对 | 只有山谷对 | 都不对 |", "|---|---|---|---|",
          f"| {pr['both']} | {pr['only_bbox']} | {pr['only_band']} | {pr['neither']} |", ""]
    fb = pr.get("finished_both_top1")
    if fb is not None:
        L.append(f"两种都在时间预算内跑完的 {pr['finished_both']} 道里："
                 f"矩形对 {fb['bbox']} 道，山谷对 {fb['band']} 道。")
    k, n = pr["only_band"], pr["only_band"] + pr["only_bbox"]
    if n:
        lo, hi = wilson(k, n)
        L.append(f"结论不一致的 {n} 道题里，山谷对的占 {k}/{n}（Wilson 95%：{lo * 100:.0f}–{hi * 100:.0f}%）。")
    if "placed_ratio_band_over_bbox_median" in pr and pr["placed_ratio_band_over_bbox_median"]:
        L.append(f"山谷 / 矩形 的布点数之比（逐题，中位数）：{pr['placed_ratio_band_over_bbox_median']:.3f}。")
    if "seconds_ratio_same_host_median" in pr:
        L.append(f"山谷 / 矩形 的用时之比（同一台机器，逐题中位数）：{pr['seconds_ratio_same_host_median']:.2f}。")
    if "same_answer_within_50m" in pr:
        L.append(f"两种都对的题里，两个答案相差 ≤ 50 m 的：{pr['same_answer_within_50m']}/{pr['both']}。")
    L += ["", "## 每道题", "",
          "| 题 | 拟合范围含真值（矩形/山谷） | Top-1（矩形/山谷） | 误差 m（矩形/山谷） "
          "| 布点（矩形/山谷） | 用时 s（矩形/山谷） |",
          "|---|---|---|---|---|---|"]
    for cid, g in df.groupby("case_id", sort=True):
        r = {v: g[g.variant == v].iloc[0].to_dict() for v in ("bbox", "band") if (g.variant == v).any()}

        def two(col, nd=0, r=r):
            return " / ".join(_fmt(r.get(v, {}).get(col), nd) if r.get(v) else "—" for v in ("bbox", "band"))

        L.append(f"| {cid} | {two('funnel_ok')} | {two('top1')} | {two('err_m')} | {two('placed')} "
                 f"| {two('seconds')} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench_dirs", nargs="+")
    ap.add_argument("--out", default="runs/ablation")
    a = ap.parse_args()
    df = collect(a.bench_dirs)
    agg = {var: aggregate(g) for var, g in df.groupby("variant", sort=False)}
    pr = paired(df)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "ablation.csv"), index=False)
    with open(os.path.join(a.out, "ablation.json"), "w") as fh:
        json.dump({"aggregate": agg, "paired": pr}, fh, ensure_ascii=False, indent=2, default=float)
    md = report_md(df, agg, pr)
    with open(os.path.join(a.out, "ablation.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
