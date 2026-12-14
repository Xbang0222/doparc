"""反向验证：已知（或猜测的）地点 + 录音开始时间 → 预测录音里每一架飞机的多普勒曲线。

用途：
  1. 搜索出结果后做独立验证：除了用来搜索的两条曲线，录音里其他飞机的曲线也应该对得上
  2. 找"听不见的曲线"：先知道什么时候有飞机经过，再去频谱图上那个位置仔细找

做法：对每架从附近飞过的非喷气机，算出它在录音时间轴上的"延迟 CPA"时刻和模拟曲线形状 f(t)/f0，
再扫描 f0，找频谱图上沿这条形状最亮的位置。z 值 = (最佳亮度 − 中位数) / 标准差，越大越可信。

注意：远处、慢速的飞机，预测曲线几乎是一条水平线（sweep_pct 很小），
会和录音里本来就有的水平音调（空调、变压器、发动机怠速）"对上"，z 值虚高。
只有 sweep_pct 够大（比如 > 8%）的曲线才有验证价值。
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .audio import compute_spectrogram, load_audio
from .dem import DEM
from .doppler import delayed_cpa, modeled_curve
from .geo import to_local
from .store import FlightStore


def predict_flyovers(parquet: str, lat: float, lon: float, start_unix: float, t0: float, t1: float,
                     audio: str | None = None, max_d_m: float = 15000.0, c: float = 343.0,
                     obs_height_m: float = 3.0, dem_cache: str = "data/dem_cache",
                     include_jets: bool = False, f0_range=(40.0, 450.0), out_png: str | None = None):
    """返回 DataFrame：每架飞机的延迟 CPA（录音秒）、斜距、速度、机型、最佳 f0、亮度 z 值。"""
    store = FlightStore(parquet, t_min=start_unix + t0 - 600, t_max=start_unix + t1 + 600,
                        bbox=[lat - 0.25, lat + 0.25, lon - 0.33, lon + 0.33])
    z = float(DEM(dem_cache).elevation(lat, lon)[0]) + obs_height_m
    o = np.array([[0.0, 0.0, z]])
    spec = None
    if audio:
        a0 = max(0.0, t0 - 60)
        x, sr = load_audio(audio, 8000, start=a0, duration=t1 - a0 + 60)
        spec = compute_spectrogram(x, sr, win_s=1.0, hop_s=0.125, fmin=30, fmax=f0_range[1] * 1.3, t_offset=a0)
        P_db = np.clip(spec.db, 0, 25)
    rows, curves = [], []
    for a in range(len(store)):
        if not include_jets and store.engine[a] == "J":
            continue
        for L in store.segments(a, start_unix + t0 - 400, start_unix + t1 + 300):
            xx, yy = to_local(L.lat, L.lon, lat, lon)
            P = np.c_[xx, yy, L.alt_m]
            V = np.c_[L.ve, L.vn, L.vu]
            _, dc, Tc, i = delayed_cpa(L.t, P, o, c)
            tr = float(Tc[0] - start_unix)
            if dc[0] > max_d_m or not (t0 <= tr <= t1) or not (0 < i[0] < len(L.t) - 1):
                continue
            rec = {"t_rec": tr, "d_km": dc[0] / 1000, "v_ms": float(L.gs[i[0]]), "alt_m": float(L.alt_m[i[0]]),
                   "icao": L.icao, "type": L.type, "engine": L.engine}
            if spec is not None:
                ta = np.arange(tr - 50, tr + 50, 0.125)
                ta = ta[(ta >= spec.t[0]) & (ta <= spec.t[-1])]
                if len(ta) > 10:
                    ratio = modeled_curve(start_unix + ta, L.t, P, V, o, 1.0, c)[0]
                    rec["sweep_pct"] = float((ratio.max() / ratio.min() - 1) * 100)
                    ki = np.clip(np.searchsorted(spec.t, ta), 0, len(spec.t) - 1)
                    f0s = np.arange(f0_range[0], f0_range[1], 0.25)
                    fb = np.clip(np.rint((ratio[None, :] * f0s[:, None] - spec.f[0]) / spec.df).astype(int),
                                 0, len(spec.f) - 1)
                    sc = P_db[fb, ki[None, :]].mean(1)
                    j = int(sc.argmax())
                    rec.update(best_f0=float(f0s[j]), bright=float(sc[j]),
                               z=float((sc[j] - np.median(sc)) / (np.std(sc) + 1e-9)))
                    curves.append((rec, ta, ratio * f0s[j]))
            rows.append(rec)
    df = pd.DataFrame(rows).sort_values("t_rec").reset_index(drop=True) if rows else pd.DataFrame()
    if out_png and curves:
        _plot(curves, spec, out_png)
    return df


def _plot(curves, spec, out_png):
    """每架飞机一行：左边是原始频谱图（自己先用眼睛找），右边叠上预测曲线。"""
    from .report import plt

    curves = sorted(curves, key=lambda c: c[0]["t_rec"])
    n = len(curves)
    fig, axes = plt.subplots(n, 2, figsize=(16, 2.8 * n), squeeze=False)
    for row, (r, ta, f) in zip(axes, curves):
        lo, hi = f.min() * 0.85, f.max() * 1.15
        m = (spec.f >= lo) & (spec.f <= hi)
        k = (spec.t >= ta[0] - 20) & (spec.t <= ta[-1] + 20)
        for j, ax in enumerate(row):
            ax.pcolormesh(spec.t[k], spec.f[m], spec.db[np.ix_(m, k)], vmin=0, vmax=14, cmap="magma",
                          shading="auto")
            ax.set_ylabel("Hz")
            if j == 1:
                ax.plot(ta, f, "c--", lw=1.2, alpha=0.9)
        row[0].set_title(f"{r['icao']} {r['type']}  预测CPA {r['t_rec']:.0f}s  斜距 {r['d_km']:.1f}km  "
                         f"速度 {r['v_ms']:.0f}m/s", fontsize=9)
        row[1].set_title(f"叠加预测曲线：f0={r['best_f0']:.1f}Hz  z={r['z']:.1f}  "
                         f"频率变化 {r['sweep_pct']:.0f}%", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("录音时间 (s)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=70)
    plt.close(fig)
