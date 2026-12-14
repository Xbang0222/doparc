"""多个事件 + 已知录音时间：合并几次 search-single 的候选点，找同时能解释所有曲线的位置。

单条曲线（尤其是只听到一半的曲线）加上已知时间，只能说明"在某架飞机航迹两侧的一条带子上"；
几条曲线各自的带子相交，才是一个点。做法：

  - 每条曲线单独跑一次 search-single（配置里 [search] single_keep_coarse = true，
    没进精细打分的候选点也带着粗打分误差写进 candidates.parquet）；
  - 候选点都吸附在全球统一网格上（geo.snap_to_grid），同一格在不同事件里就是同一个位置，可以直接对齐；
  - 每个事件、每一格：取所有飞机里描线误差最小的那架（这一格"最能解释这条曲线"的飞机）。

**排序用似然**（主指标 dll，越小越好）。每条描线的噪声 σ_e 未知时，高斯似然对 σ 取最优后
−2 ln L = n_e · ln(rms²) + 常数，所以一格的总分

    dll = Σ_e n_e · ln(rms_e² / best_e²)        （best_e = 该事件全美最小误差；每项 ≥ 0）

n_e 是描线的**有效**点数：描线点每 0.125 s 一个但彼此高度相关（1 s FFT 窗），按"覆盖了多少个整秒"算
（search-single 写在 summary.json 的 trace_seconds）。某事件在这一格没有候选、或误差超过最佳的 2 倍，
按 2 倍计（n_e · ln 4）——这样一条其实不是飞机的线（汽车、空调）对所有格子的贡献差不多，不会把结果拉走。

5.99 仅借用 χ² 两个自由度的参考阈值。截断损失、航班选择和各自优化的时钟会破坏分布假设。
这个旧命令用于探索候选，不能凭格子集中宣称成功；有原始描线时用 search-joint 做共同延迟核验。

另外给出旧的计数指标作参考：误差 ≤ 最佳 + max(tol × 最佳, floor_hz)（山谷同款门槛）就算"能解释"，n_ok 是能解释几条。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .geo import snap_to_grid

RATIO_CAP = 2.0       # 误差超过最佳的这么多倍（或没有候选）一律按这么多倍计
CHI2_2DOF_95 = 5.99


def load_event(run_dir: str, grid_m: float) -> pd.DataFrame:
    """读一次 search-single 的 candidates.parquet，返回每格误差最小的那架飞机：row col lat lon r icao type。"""
    c = pd.read_parquet(os.path.join(run_dir, "candidates.parquet"))
    if "rms" not in c and "rms_coarse" not in c:
        raise ValueError(f"{run_dir} 的候选点没有描线误差（rms）：合并需要事件配置里写 trace = 描线 CSV")
    # 口径要一致：粗打分（1 s 一个描线点、δ 步长 1 s）所有点都有，优先用它；只有点数少、全部精细打分的飞机才用 rms。
    # （不能取两者较小值：粗打分用的描线点少，有时反而更小，会偏向"恰好进了精细打分"的格子）
    r = c["rms_coarse"] if "rms_coarse" in c else c["rms"]
    if "rms" in c and "rms_coarse" in c:
        r = r.fillna(c["rms"])
    r = r.to_numpy(float)
    row, col, la, lo = snap_to_grid(c["lat"].to_numpy(float), c["lon"].to_numpy(float), grid_m)
    df = pd.DataFrame({"row": row, "col": col, "lat": la, "lon": lo, "r": r,
                       "icao": c["icao"].astype(str).to_numpy(), "type": c["type"].astype(str).to_numpy()})
    df = df[np.isfinite(df["r"]) & (df["r"] >= 0)]
    if df.empty:
        raise ValueError(f"{run_dir} 没有有效的描线误差")
    return df.sort_values("r", kind="stable").drop_duplicates(["row", "col"]).reset_index(drop=True)


def _n_eff(run_dir: str) -> int | None:
    p = os.path.join(run_dir, "summary.json")
    if os.path.exists(p):
        v = json.load(open(p)).get("trace_seconds")
        return int(v) if v else None
    return None


def combine_single(run_dirs: list[str], out_dir: str, names: list[str] | None = None, grid_m: float = 200.0,
                   neff: list[int] | None = None, tol: float = 1.0, floor_hz: float = 1.0, top: int = 500,
                   log=print) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    names = names or [os.path.basename(os.path.normpath(d)) for d in run_dirs]
    if not run_dirs or len(names) != len(run_dirs) or grid_m <= 0:
        raise ValueError("至少需要一组候选，名称数量须匹配，网格间距须为正")
    log("此命令允许各事件独立选择时钟，仅供探索。共用时钟和留出检验请用 search-joint。")
    if len(set(names)) != len(names):
        raise ValueError(f"事件名重复：{names}")
    neff = list(neff) if neff else [_n_eff(d) for d in run_dirs]
    if len(neff) != len(run_dirs) or any(n is None or n < 1 for n in neff):
        raise ValueError("不知道每条描线的有效点数：用新版 search-single 重跑（summary.json 里有 trace_seconds），"
                         "或者用 --neff 按顺序给出（描线覆盖的整秒数）")
    frames, info, caps = [], {}, {}
    for name, d, n in zip(names, run_dirs, neff):
        e = load_event(d, grid_m)
        best = float(e["r"].min())
        thr = best + max(tol * best, floor_hz)
        caps[name] = n * np.log(RATIO_CAP ** 2)
        ratio = np.clip(e["r"].to_numpy() / max(best, 1e-12), 1.0, RATIO_CAP)
        frames.append(e.assign(ev=name, ll=n * np.log(ratio ** 2), ok=e["r"] <= thr))
        info[name] = {"run": d, "n_eff": int(n), "best_rms": best, "thr_rms": thr, "cells": int(len(e)),
                      "cells_ok": int((e["r"] <= thr).sum()), "best_icao": str(e["icao"].iloc[0]),
                      # 这条曲线单独能把范围缩到多小：误差离最佳不到 χ²(1) 95% 的格子数
                      "cells_within_95": int((n * np.log(ratio ** 2) <= 3.84).sum())}
        log(f"{name}：n_eff={n}，{len(e):,} 格有候选；最佳误差 {best:.2f} Hz（{e['icao'].iloc[0]}）；"
            f"单条参考阈值内 {info[name]['cells_within_95']:,} 格")
    long = pd.concat(frames, ignore_index=True)
    key = ["row", "col"]
    pos = long.groupby(key)[["lat", "lon"]].first()
    piv = {k: long.pivot(index=key, columns="ev", values=k).reindex(columns=names) for k in ("r", "ll", "ok", "icao")}
    J = pos.copy()
    J["dll"] = sum(piv["ll"][n].fillna(caps[n]) for n in names)
    ok = piv["ok"].eq(True)  # 缺失候选也视作未通过，不依赖 pandas 的隐式类型转换
    J["n_ok"] = ok.sum(axis=1).astype(int)
    eo = pd.Series("", index=ok.index)
    for n in names:                       # 按列拼字符串（逐行 apply 在几百万格上很慢）
        eo = eo + np.where(ok[n].to_numpy(), n + "+", "")
    J["events_ok"] = eo.str.rstrip("+")
    for n in names:
        J[f"rms_{n}"] = piv["r"][n]
        J[f"icao_{n}"] = piv["icao"][n]
    J = J.sort_values(["dll", "n_ok"], ascending=[True, False], kind="stable").reset_index()
    J["dll"] -= J["dll"].iloc[0]          # 相对最佳格子
    J.head(top).to_csv(os.path.join(out_dir, "combined.csv"), index=False)

    w = J.iloc[0]
    region = J[J["dll"] <= CHI2_2DOF_95]
    summary = {
        "status": "exploratory", "shared_clock": False, "calibrated": False,
        "best_lat": float(w["lat"]), "best_lon": float(w["lon"]),
        "per_event": {n: {"rms": None if pd.isna(w[f"rms_{n}"]) else float(w[f"rms_{n}"]),
                          "icao": None if pd.isna(w[f"icao_{n}"]) else str(w[f"icao_{n}"])} for n in names},
        "n_ok": int(w["n_ok"]), "events_ok": str(w["events_ok"]),
        "region95_cells": int(len(region)), "region95_extent_km": _extent_km(region),
        "region95_flight_sets": _flight_sets(region, names),
        "runner_up_far": _runner_up_far(J, w, 5.0),
        "cells_by_n_ok": {int(k): int(v) for k, v in J["n_ok"].value_counts().sort_index(ascending=False).items()},
        "events": info, "grid_m": grid_m, "tol": tol, "floor_hz": floor_hz,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(f"\n🎯 最佳格子：{w['lat']:.5f}, {w['lon']:.5f}  " +
        "  ".join(f"{n}={w[f'rms_{n}']:.2f}Hz({w[f'icao_{n}']})" for n in names if not pd.isna(w[f"rms_{n}"])))
    log(f"参考区域（dll ≤ {CHI2_2DOF_95}）：{len(region):,} 格，范围约 {summary['region95_extent_km']:.1f} km，"
        f"涉及 {summary['region95_flight_sets']} 种不同的飞机组合")
    far = summary["runner_up_far"]
    if far:
        log(f"离最佳格子 5 km 以外的最好格子：dll = {far['dll']:.2f}（{far['lat']:.4f}, {far['lon']:.4f}，"
            f"相距 {far['dist_km']:.0f} km）")
    _plot(J, out_dir)
    from .report import write_map
    pts = [{"lat": float(r.lat), "lon": float(r.lon), "score": float(r.dll), "rank": i + 1,
            "icao": f"dll={r.dll:.2f}"} for i, r in enumerate(J.head(20).itertuples())]
    heat = [[float(r.lat), float(r.lon), float(-r.dll)] for r in J.head(3000).itertuples()]
    write_map(os.path.join(out_dir, "map.html"), pts, heat)
    return summary


def _extent_km(df: pd.DataFrame) -> float:
    if len(df) < 2:
        return 0.0
    lat0 = float(df["lat"].mean())
    dy = (df["lat"].max() - df["lat"].min()) * 111.2
    dx = (df["lon"].max() - df["lon"].min()) * 111.2 * np.cos(np.radians(lat0))
    return float(np.hypot(dx, dy))


def _flight_sets(df: pd.DataFrame, names: list[str]) -> int:
    cols = [f"icao_{n}" for n in names]
    return int(len(df[cols].astype(str).drop_duplicates()))


def _runner_up_far(J: pd.DataFrame, w, km: float) -> dict | None:
    """离最佳格子 km 以外的最好格子（看"第二个答案"差多少）。"""
    from .geo import haversine_m

    d = haversine_m(float(w["lat"]), float(w["lon"]), J["lat"].to_numpy(), J["lon"].to_numpy())
    far = np.flatnonzero(d > km * 1000)
    if not len(far):
        return None
    r = J.iloc[far[0]]
    return {"lat": float(r["lat"]), "lon": float(r["lon"]), "dll": float(r["dll"]), "dist_km": float(d[far[0]] / 1000)}


def _plot(J: pd.DataFrame, out_dir: str):
    from .report import plt  # report 里设好了中文字体

    sub = J[J["dll"] <= 4 * CHI2_2DOF_95].head(20000)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, d in zip(axes, (sub, sub[sub["dll"] <= CHI2_2DOF_95].head(2000))):
        sc = ax.scatter(d["lon"], d["lat"], s=5, c=d["dll"], cmap="viridis_r", vmin=0, vmax=4 * CHI2_2DOF_95)
        ax.plot(J["lon"].iloc[0], J["lat"].iloc[0], "r*", ms=14)
        ax.set_xlabel("经度")
        ax.set_ylabel("纬度")
        fig.colorbar(sc, ax=ax, label="dll（越小越好）")
    axes[0].set_title(f"dll ≤ {4 * CHI2_2DOF_95:.0f} 的格子")
    axes[1].set_title(f"参考区域（dll ≤ {CHI2_2DOF_95}，未校准）")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "combined.png"), dpi=90)
    plt.close(fig)
