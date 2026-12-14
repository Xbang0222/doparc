"""把 ADS-B 原始轨迹点整理成"每秒一个点"的平滑航迹，方便后续物理计算。

原始 ADS-B 点的时间间隔不均匀（几秒到几十秒），还会有信号盲区。
这里做三件事：
  1. 按时间间隔把一架飞机当天的轨迹切成若干"航段"（中间断太久就不连起来）
  2. 每个航段插值到 1 秒一个点
  3. 速度矢量用 ADS-B 直接报告的地速 + 航迹角 + 升降率（GNSS 测得，比位置差分更准）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .geo import FPM, FT, KT


@dataclass
class Leg:
    """一个连续航段（1 秒采样）。"""
    leg_id: int
    icao: str
    type: str | None
    engine: str          # P 活塞 / T 涡桨 / J 喷气 / E 电动 / ? 未知
    t: np.ndarray        # Unix 秒，整数秒
    lat: np.ndarray
    lon: np.ndarray
    alt_m: np.ndarray    # 海拔高度（米）
    ve: np.ndarray       # 东向速度 m/s
    vn: np.ndarray       # 北向速度 m/s
    vu: np.ndarray       # 垂直速度 m/s

    @property
    def gs(self) -> np.ndarray:
        return np.hypot(self.ve, self.vn)

    def window(self, t0: float, t1: float) -> Leg:
        m = (self.t >= t0) & (self.t <= t1)
        return Leg(self.leg_id, self.icao, self.type, self.engine, self.t[m], self.lat[m],
                   self.lon[m], self.alt_m[m], self.ve[m], self.vn[m], self.vu[m])


def _interp_angle(tq, t, deg):
    rad = np.unwrap(np.radians(deg))
    return np.degrees(np.interp(tq, t, rad)) % 360.0


def build_legs(pts: pd.DataFrame, max_gap_s: float = 60.0, min_points: int = 5,
               prefer_geom_alt: bool = True, geoid_offset_m: float = 0.0,
               start_id: int = 0) -> list[Leg]:
    """把一个 DataFrame（可以包含很多架飞机）切成航段并插值到 1 秒。

    高度：
      ADS-B 有两种高度——气压高度（按标准大气 1013.25 hPa 换算，和真实海拔差几十米）
      和几何高度（GNSS 测的，相对 WGS84 椭球面）。
      默认优先用几何高度；geoid_offset_m 用于把椭球高换成海拔（美国本土大约 -10 ~ -35 米，
      填正数表示椭球高比海拔高多少要减去；不确定就保持 0，影响很小）。
    """
    legs: list[Leg] = []
    lid = start_id
    for icao, g in pts.groupby("icao", sort=False):
        g = g.sort_values("t")
        t = g["t"].to_numpy()
        if len(t) < min_points:
            continue
        gap = np.diff(t) > max_gap_s
        if "new_leg" in g:
            gap |= g["new_leg"].to_numpy()[1:]
        cut = np.flatnonzero(gap) + 1
        bounds = np.split(np.arange(len(t)), cut)
        typ = g["type"].iloc[0] if "type" in g else None
        eng = g["engine"].iloc[0] if "engine" in g else "?"
        for idx in bounds:
            if len(idx) < min_points:
                continue
            s = g.iloc[idx]
            ts = s["t"].to_numpy()
            # 去掉重复时间戳
            ts, uniq = np.unique(ts, return_index=True)
            s = s.iloc[uniq]
            if len(ts) < min_points or ts[-1] - ts[0] < 10:
                continue
            tq = np.arange(np.ceil(ts[0]), np.floor(ts[-1]) + 1)
            lat = np.interp(tq, ts, s["lat"].to_numpy())
            lon = np.interp(tq, ts, s["lon"].to_numpy())

            ag = s["alt_geom_ft"].to_numpy(dtype=float)
            ab = s["alt_baro_ft"].to_numpy(dtype=float)
            use = ag if (prefer_geom_alt and np.isfinite(ag).mean() > 0.5) else ab
            ok = np.isfinite(use)
            if ok.sum() < 2:
                use = ab if use is ag else ag
                ok = np.isfinite(use)
                if ok.sum() < 2:
                    continue
            alt = np.interp(tq, ts[ok], use[ok]) * FT - (geoid_offset_m if use is ag else 0.0)

            gs = s["gs_kt"].to_numpy(dtype=float)
            trk = s["track_deg"].to_numpy(dtype=float)
            okv = np.isfinite(gs) & np.isfinite(trk)
            if okv.sum() >= 2:
                gsi = np.interp(tq, ts[okv], gs[okv]) * KT
                trki = _interp_angle(tq, ts[okv], trk[okv])
                ve = gsi * np.sin(np.radians(trki))
                vn = gsi * np.cos(np.radians(trki))
            else:  # 没有速度报告就用位置差分
                k = np.pi / 180 * 6_371_008.8
                ve = np.gradient(lon, tq) * k * np.cos(np.radians(lat))
                vn = np.gradient(lat, tq) * k
            vr = s["vrate_fpm"].to_numpy(dtype=float)
            okr = np.isfinite(vr)
            vu = np.interp(tq, ts[okr], vr[okr]) * FPM if okr.sum() >= 2 else np.gradient(alt, tq)

            legs.append(Leg(lid, str(icao), None if pd.isna(typ) else str(typ),
                            "?" if pd.isna(eng) else str(eng), tq, lat, lon, alt, ve, vn, vu))
            lid += 1
    return legs


def load_legs(parquet: str, t_min: float | None = None, t_max: float | None = None,
              bbox=None, **kw) -> list[Leg]:
    """从 adsb.extract 生成的 parquet 读取并构建航段。"""
    pts = pd.read_parquet(parquet)
    if t_min is not None:
        pts = pts[pts["t"] >= t_min]
    if t_max is not None:
        pts = pts[pts["t"] <= t_max]
    if bbox is not None:
        la0, la1, lo0, lo1 = bbox
        pts = pts[(pts.lat >= la0) & (pts.lat <= la1) & (pts.lon >= lo0) & (pts.lon <= lo1)]
    return build_legs(pts, **kw)


@dataclass
class SampleTable:
    """把所有航段按固定步长（默认 2 秒）抽样，拼成一张大表，用于快速粗筛和空间查询。"""
    leg: np.ndarray
    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    alt_m: np.ndarray
    gs: np.ndarray

    @staticmethod
    def from_legs(legs: list[Leg], step_s: int = 2) -> SampleTable:
        parts = {k: [] for k in ("leg", "t", "lat", "lon", "alt_m", "gs")}
        for L in legs:
            m = (L.t.astype(np.int64) % step_s) == 0
            n = int(m.sum())
            if n == 0:
                continue
            parts["leg"].append(np.full(n, L.leg_id, dtype=np.int32))
            parts["t"].append(L.t[m])
            parts["lat"].append(L.lat[m])
            parts["lon"].append(L.lon[m])
            parts["alt_m"].append(L.alt_m[m].astype(np.float32))
            parts["gs"].append(L.gs[m].astype(np.float32))
        cat = {k: (np.concatenate(v) if v else np.array([])) for k, v in parts.items()}
        order = np.argsort(cat["t"], kind="stable")
        return SampleTable(**{k: v[order] for k, v in cat.items()})

    def subset(self, mask) -> SampleTable:
        return SampleTable(self.leg[mask], self.t[mask], self.lat[mask], self.lon[mask],
                           self.alt_m[mask], self.gs[mask])

    def __len__(self):
        return len(self.t)
