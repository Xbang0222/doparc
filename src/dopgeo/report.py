"""出报告：散点图、频谱叠加图、热力图、交互地图。"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .audio import Spectrogram  # noqa: E402
from .doppler import modeled_curve  # noqa: E402
from .geo import to_local  # noqa: E402
from .search import _G  # noqa: E402

# 图里的标题、坐标轴是中文：按顺序找第一个装了的中文字体（macOS 自带前三个；Linux 服务器上装
# fonts-noto-cjk 或 fonts-wqy-zenhei）。一个都没有时中文会显示成方框，出图前提示一次。
CJK_FONTS = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "Noto Sans CJK SC", "Noto Sans CJK JP",
             "Source Han Sans SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei"]
plt.rcParams["font.sans-serif"] = CJK_FONTS + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def has_cjk_font() -> bool:
    from matplotlib import font_manager

    manager = font_manager.fontManager
    if any(f.name in CJK_FONTS for f in manager.ttflist):
        return True
    # A long-lived notebook can install fonts after Matplotlib has populated its cache.
    # Register matching system fonts for this process only. Never clear a user's cache.
    prefixes = ("notosanscjk", "wqy-zenhei", "sourcehansans", "pingfang", "simhei", "msyh")
    for path in sorted(font_manager.findSystemFonts()):
        if not os.path.basename(path).lower().startswith(prefixes):
            continue
        try:
            manager.addfont(path)
        except (OSError, RuntimeError, ValueError):
            continue
    return any(f.name in CJK_FONTS for f in manager.ttflist)


if not has_cjk_font():
    import warnings

    warnings.warn("没找到中文字体，图里的中文会显示成方框。Linux 上可以 apt-get install fonts-noto-cjk"
                  "（或 fonts-wqy-zenhei），重新启动绘图进程后用 dopgeo report-pair 重画。", stacklevel=1)


def _curve_for(row, which: str, ev, scfg, t_audio, ev1_tcpa, dkey="delta"):
    store = _G["store"]
    ac = int(row["ac1"] if which == "e1" else row["ac2"])
    T = float(row["T1"] if which == "e1" else row["T2"])
    L = store.leg(ac, T - 300, T + 200, core=(T - 40, T))
    if L is None:
        return None
    lat0, lon0 = float(row["lat"]), float(row["lon"])
    x, y = to_local(L.lat, L.lon, lat0, lon0)
    P = np.c_[x, y, L.alt_m]
    V = np.c_[L.ve, L.vn, L.vu]
    obs = np.array([[0.0, 0.0, float(row["elev"]) + scfg.obs_height_m]])
    t_abs = float(row["T1"]) + (t_audio - ev1_tcpa - float(row[dkey]))
    scale = float(row["scale1"] if which == "e1" else row["scale2"])
    c = float(row["c"]) if "c" in row and pd.notna(row["c"]) else scfg.c  # 连续优化后每个点有自己的声速
    return modeled_curve(t_abs, L.t, P, V, obs, ev.f0 * scale, c)[0]


def _spec_panel(ax, spec: Spectrogram, ev, pad=15):
    sub = spec.crop(ev.window[0] - pad, ev.window[1] + pad, ev.band[0] * 0.85,
                    ev.band[1] * 1.15 * max(ev.harmonics))
    ax.pcolormesh(sub.t, sub.f, sub.db, vmin=0, vmax=15, cmap="magma", shading="auto")
    return sub


def pair_report(out_dir, spec, ev1, ev2, scfg, best: pd.DataFrame, ref: pd.DataFrame, top: pd.DataFrame,
                key: str = "score", asc: bool = False, refine_step_m: float = 50.0):
    use_rms = key == "rms"
    dkey = "delta_rms" if use_rms else "delta"
    a, b = ("rms1", "rms2") if use_rms else ("s1", "s2")
    # 1) 散点图：每对航班最佳点的 事件1 vs 事件2
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(best[a], best[b], s=10, c="#888", label="每对航班的最佳点")
    w = top.iloc[0]
    ax.scatter([w[a]], [w[b]], s=120, c="crimson", marker="*", label="第一名（细化后）")
    if use_rms:
        ax.set_xlabel("事件 1 描线误差（Hz，越小越好）")
        ax.set_ylabel("事件 2 描线误差（锁定时间后，Hz）")
        ax.set_title("左下角 = 两条曲线都吻合")
        ax.set_xscale("log")  # 对数坐标：左下角挤在一起的好点才看得清
        ax.set_yscale("log")
    else:
        ax.set_xlabel("事件 1 得分（沿曲线平均亮度，dB）")
        ax.set_ylabel("事件 2 得分（锁定时间后，dB）")
        ax.set_title("右上角 = 两条曲线都吻合")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "scatter.png"), dpi=110)
    plt.close(fig)

    # 2) 前三名的频谱叠加图
    n = min(3, len(top))
    fig, axes = plt.subplots(n, 2, figsize=(16, 4 * n), squeeze=False)
    for i in range(n):
        row = top.iloc[i]
        for j, (ev, ek) in enumerate(((ev1, "e1"), (ev2, "e2"))):
            ax = axes[i, j]
            sub = _spec_panel(ax, spec, ev)
            f = _curve_for(row, ek, ev, scfg, sub.t, ev1.t_cpa, dkey)
            if f is not None:
                for h in ev.harmonics:
                    ax.plot(sub.t, f * h, color="cyan", lw=1.2, alpha=0.8)
            sc = row["s1"] if ek == "e1" else row["s2"]
            txt = f"亮度 {sc:.2f}"
            if use_rms:
                txt += f"  描线误差 {row['rms1' if ek == 'e1' else 'rms2']:.2f} Hz"
            ax.set_title(f"第{i + 1}名 {ek}  {txt}  ({row['lat']:.4f}, {row['lon']:.4f})")
            ax.set_xlabel("录音时间 (s)")
            ax.set_ylabel("Hz")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "overlays.png"), dpi=80)
    plt.close(fig)

    # 3) 热力图（第一名所在航班对的细化网格）
    if len(ref):
        r1 = ref[(ref.ac1 == int(w["ac1"])) & (ref.ac2 == int(w["ac2"]))]
        if len(r1):
            fig, ax = plt.subplots(figsize=(7, 6))
            sc = ax.scatter(r1["lon"], r1["lat"], c=r1[key], s=18,
                            cmap="viridis_r" if use_rms else "viridis", marker="s")
            ax.plot(w["lon"], w["lat"], "r*", ms=14)
            plt.colorbar(sc, label="描线误差 Hz（越小越好）" if use_rms else "综合得分")
            ax.set_title(f"第一名附近 {refine_step_m:g} 米网格的得分热力图")
            ax.set_aspect(1 / np.cos(np.radians(w["lat"])))
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "heatmap.png"), dpi=110)
            plt.close(fig)

    # 4) 交互地图
    pts = [{"lat": float(r.lat), "lon": float(r.lon), "score": float(getattr(r, key)), "rank": i + 1,
            "icao": f"{r.icao1}+{r.icao2}"} for i, r in enumerate(top.itertuples())]
    heat = []
    if len(ref):
        r1 = ref[(ref.ac1 == int(w["ac1"])) & (ref.ac2 == int(w["ac2"]))]
        v = r1[key].to_numpy(float)
        if use_rms:  # 热力图要"越大越好"
            v = np.nanmax(v) - v
        heat = [[float(a_), float(b_), float(c_)] for a_, b_, c_ in zip(r1.lat, r1.lon, v)]
    write_map(os.path.join(out_dir, "map.html"), pts, heat)


def confidence_report(out_dir, ci: pd.DataFrame, info: dict, truth_xy=None):
    """置信区域图（对应视频 22:20 的"每个事件单独一张热力图"）。

    三张图并排：只看事件 1 的描线误差、只看事件 2 的、两者合起来。
    单独一个事件只能把位置限制成一条"带子"（离飞机航迹某个斜距的一圈），
    两条带子的**交叉处**才是一个点——这就是为什么要两个事件。
    白线圈出 95% 置信区域（Δχ² ≤ 5.991）。坐标是相对最优点的东西 / 南北偏移（米）。
    """
    xs, ys = np.unique(ci["x"]), np.unique(ci["y"])
    ix, iy = np.searchsorted(xs, ci["x"]), np.searchsorted(ys, ci["y"])

    def grid(col):
        g = np.full((len(ys), len(xs)), np.nan)
        g[iy, ix] = ci[col].to_numpy(float)
        return g

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), sharex=True, sharey=True)
    chi = grid("d_chi2")
    for ax, col, title in zip(axes, ("rms1", "rms2", "rms"),
                              ("只用事件 1", "只用事件 2（时间锁定）", "两个事件合起来")):
        g = grid(col)
        lo, hi = np.nanmin(g), np.nanpercentile(g, 95)
        m = ax.pcolormesh(xs, ys, g, cmap="viridis_r", vmin=lo, vmax=max(hi, lo + 1e-6), shading="nearest")
        plt.colorbar(m, ax=ax, label="描线误差 Hz（越小越好）", fraction=0.046)
        if np.nanmin(chi) <= 5.991 < np.nanmax(chi):
            ax.contour(xs, ys, chi, levels=[5.991], colors="white", linewidths=1.4)
        ax.plot(0, 0, "r*", ms=12)
        if truth_xy is not None:
            ax.plot(*truth_xy, "wx", ms=10, mew=2)
        ax.set_title(title)
        ax.set_xlabel("东西偏移 (m)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("南北偏移 (m)")
    cr = info.get("c_range_95") or [float("nan")] * 2
    nan = float("nan")
    fig.suptitle(f"95% 置信区域（白线）：面积 {info.get('area_m2', nan):,.0f} m²，"
                 f"东西 {info.get('extent_ew_m', nan):.0f} m × 南北 {info.get('extent_ns_m', nan):.0f} m；"
                 f"声速 95% 范围 {cr[0]:.1f}–{cr[1]:.1f} m/s")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confidence.png"), dpi=100)
    plt.close(fig)


def single_report(out_dir, spec, ev, scfg, best: pd.DataFrame, t_abs: float, tol_s: float = 0.0):
    n = min(3, len(best))
    fig, axes = plt.subplots(n, 1, figsize=(12, 3.6 * n), squeeze=False)
    store = _G["store"]
    for i in range(n):
        row = best.iloc[i]
        ax = axes[i, 0]
        sub = _spec_panel(ax, spec, ev)
        L = store.leg(int(row["ac"]), row["T"] - 300, row["T"] + 200, core=(row["T"] - 40, row["T"]))
        if L is not None:
            x, y = to_local(L.lat, L.lon, row["lat"], row["lon"])
            obs = np.array([[0.0, 0.0, row["elev"] + scfg.obs_height_m]])
            delta = float(row.get("delta", 0.0)) if "delta" in row else 0.0
            shift = (row["T"] - t_abs) if tol_s <= scfg.score_grid.dt_max else 0.0
            t_q = row["T"] + (sub.t - ev.t_cpa - shift - delta)
            f = modeled_curve(t_q, L.t, np.c_[x, y, L.alt_m], np.c_[L.ve, L.vn, L.vu], obs, ev.f0, scfg.c)[0]
            for h in ev.harmonics:
                ax.plot(sub.t, f * h, color="cyan", lw=1.2)
        if ev.trace_t is not None:
            ax.plot(ev.trace_t, ev.trace_f, "w.", ms=1.5, alpha=0.6)
        metric = f"rms={row['rms']:.2f}Hz" if "rms" in row else f"亮度={row['bright']:.2f}"
        ax.set_title(f"第{i + 1}名 {row['icao']}({row['type']})  {metric}  ({row['lat']:.4f}, {row['lon']:.4f})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "overlays.png"), dpi=80)
    plt.close(fig)
    pts = [{"lat": float(r.lat), "lon": float(r.lon), "score": float(getattr(r, "rms", 0) or 0),
            "rank": i + 1, "icao": str(r.icao)} for i, r in enumerate(best.head(20).itertuples())]
    write_map(os.path.join(out_dir, "map.html"), pts, [])


MAP_TMPL = """<!doctype html><html><head><meta charset="utf-8"><title>dopgeo 结果地图</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
  integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="anonymous">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
  integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin="anonymous"></script>
<style>html,body,#m{height:100%;margin:0}</style></head><body><div id="m"></div><script>
const pts = __PTS__; const heat = __HEAT__;
const map = L.map('m').setView([pts[0].lat, pts[0].lon], 14);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'© OpenStreetMap'}).addTo(map);
if (heat.length) {
  const s = heat.map(h=>h[2]); const lo = Math.min(...s), hi = Math.max(...s);
  heat.forEach(h => { const v = (h[2]-lo)/(hi-lo+1e-9);
    L.circle([h[0],h[1]],{radius:25,stroke:false,fillOpacity:0.15+0.6*v,
      fillColor:`hsl(${(1-v)*240},90%,50%)`}).addTo(map); });
}
pts.forEach(p => L.marker([p.lat,p.lon]).addTo(map)
  .bindPopup(`第${p.rank}名<br>${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}<br>得分 ${p.score.toFixed(2)}<br>${p.icao}`));
</script></body></html>"""


def write_map(path, pts, heat):
    html = MAP_TMPL.replace("__PTS__", json.dumps(pts)).replace("__HEAT__", json.dumps(heat))
    with open(path, "w") as f:
        f.write(html)
