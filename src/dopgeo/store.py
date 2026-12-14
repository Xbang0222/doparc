"""航班数据仓库：把 parquet 里的几千万个原始点装进内存，支持两种快速访问。

  1. 按飞机取某个时间窗口的 1 秒插值航迹（Leg）——精确物理计算用
  2. 按时间窗口 + 空间范围取附近所有飞机——静音过滤用

全美一天低空数据约 4000 万个点，numpy 数组形式大约 1.5 GB 内存。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .flights import Leg, _interp_angle
from .geo import EARTH_R, FPM, FT, KT


def _longitude(times,t,lon,*,wrap=True):
    # Unwrap only crossings. Keep the previous bit pattern on ordinary legs.
    crossing=len(lon)>1 and np.ptp(lon)>180
    values=np.unwrap(lon,period=360.) if crossing else lon
    result=np.interp(times,t,values)
    return (result+180)%360-180 if crossing and wrap else result


@dataclass
class Samples:
    """按固定步长抽样后的点表（粗筛用）。"""
    ac: np.ndarray     # 飞机编号（store 内部索引）
    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    alt_m: np.ndarray
    gs: np.ndarray

    def __len__(self):
        return len(self.t)

    def mask(self, m) -> Samples:
        return Samples(self.ac[m], self.t[m], self.lat[m], self.lon[m], self.alt_m[m], self.gs[m])


class FlightStore:
    def __init__(self, parquet: str | Path | list[Path], t_min: float | None = None, t_max: float | None = None,
                 bbox=None, max_gap_s: float = 60.0, geoid_offset_m: float = 0.0, *, icaos=None,windows=None):
        import pyarrow.parquet as pq

        # 省内存的读法：
        #   - 时间/范围过滤交给 pyarrow，在读的时候就丢掉不要的行
        #   - icao 用字典编码读（每行存一个整数，而不是一个 Python 字符串）
        #   - 机型、发动机类型每架飞机只有一个值，从小的 *_aircraft.parquet 里读
        cols = ["icao", "t", "lat", "lon", "alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg",
                "vrate_fpm", "new_leg"]
        filters = []
        # Limit post-score evidence reconstruction to the locked winning tracks.
        # The retrieval path leaves this unset and reads every aircraft in scope.
        if icaos is not None:
            if isinstance(icaos, (str, bytes)):
                raise ValueError("航迹筛选应为非空的标识符列表")
            names = list(icaos)
            if not names or not all(isinstance(k, str) and k for k in names):
                raise ValueError("航迹筛选应为非空的标识符列表")
            filters.append(("icao", "in", names))
        if t_min is not None:
            filters.append(("t", ">=", t_min - 300))
        if t_max is not None:
            filters.append(("t", "<=", t_max + 300))
        if bbox is not None:
            la0, la1, lo0, lo1 = bbox
            filters += [("lat", ">=", la0), ("lat", "<=", la1), ("lon", ">=", lo0), ("lon", "<=", lo1)]
        paths=[Path(p) for p in parquet] if isinstance(parquet,list) else [Path(parquet)]
        if not paths or len(set(paths))!=len(paths):
            raise ValueError("请提供不重复的索引文件")
        if windows is not None:
            ranges=[]
            for a,b in sorted(windows):
                if not np.isfinite([a,b]).all() or b<=a:
                    raise ValueError("索引时间范围无效")
                if ranges and a<=ranges[-1][1]:
                    ranges[-1][1]=max(ranges[-1][1],b)
                else:
                    ranges.append([a,b])
            if not ranges:
                raise ValueError("至少需要一个索引时间窗")
            filters=[[*filters,("t",">=",a),("t","<=",b)] for a,b in ranges]
        source=[str(p) for p in paths] if len(paths)>1 else paths[0]
        tbl = pq.read_table(source, columns=cols, filters=filters or None, read_dictionary=["icao"])
        p = tbl.to_pandas()
        del tbl
        self.max_gap = max_gap_s
        if not len(p):
            # An empty Parquet file can lose dictionary encoding in Arrow.
            p["icao"] = p["icao"].astype("category")
        codes = p["icao"].cat.codes.to_numpy().astype(np.int32)
        cats = np.asarray(p["icao"].cat.categories, dtype=object)
        # 按（飞机, 时间）排序。extract 输出本来就排好了，这里保险起见再排一次
        order = np.lexsort((p["t"].to_numpy(), codes))
        if not np.all(order[1:] > order[:-1]):
            p = p.iloc[order].reset_index(drop=True)
            codes = codes[order]
        del order
        # 重新编号成 0..N-1（过滤后可能有飞机完全消失）
        used, codes = np.unique(codes, return_inverse=True)
        self.icao = cats[used]
        self.ac = codes.astype(np.int32)
        metas=[pd.read_parquet(p.with_name(p.stem+"_aircraft.parquet"),columns=["icao","type","engine"])
               for p in paths]
        meta = pd.concat(metas,ignore_index=True).drop_duplicates("icao")
        meta = meta.set_index("icao").reindex(self.icao)
        self.type = meta["type"].to_numpy(dtype=object)
        self.engine = meta["engine"].fillna("?").to_numpy(dtype=object)
        self.t = p["t"].to_numpy(np.float64)
        self.lat = p["lat"].to_numpy(np.float64)
        self.lon = p["lon"].to_numpy(np.float64)
        ag = p["alt_geom_ft"].to_numpy(np.float64)
        ab = p["alt_baro_ft"].to_numpy(np.float64)
        # 优先几何高度（GNSS），没有就用气压高度
        # 高度、速度、航迹角、升降率用单精度（精度足够），全美数据能省约 0.7 GB 内存
        self.alt_m = np.where(np.isfinite(ag), ag * FT - geoid_offset_m, ab * FT).astype(np.float32)
        del ag, ab
        self.gs = (p["gs_kt"].to_numpy(np.float64) * KT).astype(np.float32)
        self.trk = p["track_deg"].to_numpy(np.float32)
        self.vr = (p["vrate_fpm"].to_numpy(np.float64) * FPM).astype(np.float32)
        self.new_leg = p["new_leg"].to_numpy(bool)
        bounds = np.flatnonzero(np.diff(self.ac)) + 1
        edges=np.concatenate([[0],bounds,[len(self.ac)]]) if len(self.ac) else np.array([0])
        self.start,self.end=edges[:-1],edges[1:]
        del p
        # 按时间排序的索引（静音过滤时用）
        self.by_time = np.argsort(self.t, kind="stable").astype(np.int32)
        self.t_sorted = self.t[self.by_time]

    def __len__(self):
        return len(self.icao)

    # ------------------------------------------------------------------
    def segments(self, a: int, t0: float, t1: float, min_len_s: float = 10.0) -> list[Leg]:
        """飞机 a 在 [t0, t1] 内的所有连续航段（遇到超过 max_gap 的数据空洞就切开）。"""
        s, e = self.start[a], self.end[a]
        t = self.t[s:e]
        i0 = max(np.searchsorted(t, t0) - 1, 0)
        i1 = min(np.searchsorted(t, t1) + 1, len(t))
        if i1 - i0 < 2:
            return []
        rows = np.arange(s + i0, s + i1)
        ts = self.t[rows]
        cut = np.flatnonzero((np.diff(ts) > self.max_gap) | self.new_leg[rows][1:]) + 1
        out = []
        for part in np.split(rows, cut):
            if len(part) < 2:
                continue
            a0 = max(t0, self.t[part[0]])
            a1 = min(t1, self.t[part[-1]])
            if a1 - a0 < min_len_s:
                continue
            L = self._interp(a, part, a0, a1)
            if L is not None:
                out.append(L)
        return out

    def leg(self, a: int, t0: float, t1: float, core: tuple[float, float] | None = None) -> Leg | None:
        """取飞机 a 在 [t0, t1] 的 1 秒插值航迹。

        如果窗口里有数据空洞，只返回覆盖 core 时间段（默认是窗口中点）的那一段连续航迹。
        """
        if core is None:
            mid = 0.5 * (t0 + t1)
            core = (mid, mid)
        for L in self.segments(a, t0, t1):
            if L.t[0] <= core[0] + 1 and L.t[-1] >= core[1] - 1:
                return L
        return None

    def _interp(self, a: int, rows: np.ndarray, t0: float, t1: float) -> Leg | None:
        ts = self.t[rows]
        ts, u = np.unique(ts, return_index=True)
        if len(ts) < 2:
            return None
        idx = rows[u]
        tq = np.arange(np.ceil(t0), np.floor(t1) + 1)
        if len(tq) < 2:
            return None
        lat = np.interp(tq, ts, self.lat[idx])
        lon = _longitude(tq,ts,self.lon[idx],wrap=False)
        alt = self.alt_m[idx]
        ok = np.isfinite(alt)
        if ok.sum() < 2:
            return None
        alt = np.interp(tq, ts[ok], alt[ok])
        gs, trk = self.gs[idx], self.trk[idx]
        okv = np.isfinite(gs) & np.isfinite(trk)
        if okv.sum() >= 2:
            g = np.interp(tq, ts[okv], gs[okv])
            tr = _interp_angle(tq, ts[okv], trk[okv])
            ve, vn = g * np.sin(np.radians(tr)), g * np.cos(np.radians(tr))
        else:
            k = np.pi / 180 * EARTH_R
            ve = np.gradient(lon, tq) * k * np.cos(np.radians(lat))
            vn = np.gradient(lat, tq) * k
        vr = self.vr[idx]
        okr = np.isfinite(vr)
        vu = np.interp(tq, ts[okr], vr[okr]) if okr.sum() >= 2 else np.gradient(alt, tq)
        if np.any(np.abs(lon)>180):
            lon=(lon+180)%360-180
        return Leg(int(a), str(self.icao[a]), self.type[a], str(self.engine[a]), tq, lat, lon,
                   alt, ve, vn, vu)

    # ------------------------------------------------------------------
    def samples(self, step_s: float = 4.0, aircraft_mask=None, gs_range=None) -> Samples:
        """把（选中的）飞机按固定步长插值抽样，跨越数据空洞的部分不插值。

        gs_range=(lo, hi)：只保留地速在这个范围内的采样点（边抽样边过滤，省内存）。
        """
        out = {k: [] for k in ("ac", "t", "lat", "lon", "alt_m", "gs")}
        for a in range(len(self.icao)):
            if aircraft_mask is not None and not aircraft_mask[a]:
                continue
            s, e = self.start[a], self.end[a]
            t = self.t[s:e]
            if len(t) < 2:
                continue
            tq = np.arange(np.ceil(t[0] / step_s) * step_s, t[-1], step_s)
            if len(tq) == 0:
                continue
            j = np.clip(np.searchsorted(t, tq), 1, len(t) - 1)
            ok = ((t[j] - t[j - 1]) <= self.max_gap) & ~self.new_leg[s+j]
            ok |= (tq==t[j]) | (tq==t[j-1])
            tq = tq[ok]
            if len(tq) == 0:
                continue
            alt = self.alt_m[s:e]
            okA = np.isfinite(alt)
            aq = (np.interp(tq, t[okA], alt[okA]).astype(np.float32) if okA.sum() >= 2
                  else np.full(len(tq), np.nan, np.float32))
            gs = self.gs[s:e]
            okG = np.isfinite(gs)
            gq = (np.interp(tq, t[okG], gs[okG]).astype(np.float32) if okG.sum() >= 2
                  else np.full(len(tq), np.nan, np.float32))
            if gs_range is not None:
                keep = (gq >= gs_range[0]) & (gq <= gs_range[1])
                if not keep.any():
                    continue
                tq, aq, gq = tq[keep], aq[keep], gq[keep]
            out["ac"].append(np.full(len(tq), a, np.int32))
            out["t"].append(tq)
            out["lat"].append(np.interp(tq, t, self.lat[s:e]))
            out["lon"].append(_longitude(tq, t, self.lon[s:e]))
            out["alt_m"].append(aq)
            out["gs"].append(gq)
        cat = {k: np.concatenate(v) if v else np.array([]) for k, v in out.items()}
        return Samples(**cat)

    def aircraft_near(self, t0: float, t1: float, lat_c: float, lon_c: float, radius_m: float):
        """在时间窗口 [t0, t1] 内，曾经进入以 (lat_c, lon_c) 为中心、radius_m 为半径范围的飞机编号。"""
        i0, i1 = np.searchsorted(self.t_sorted, [t0, t1])
        idx = self.by_time[i0:i1]
        dlat = radius_m / (np.pi / 180 * EARTH_R)
        dlon = dlat / max(np.cos(np.radians(lat_c)), 0.05)
        dx=(self.lon[idx]-lon_c+180.)%360.-180.
        m = (np.abs(self.lat[idx] - lat_c) <= dlat) & (np.abs(dx) <= dlon)
        return np.unique(self.ac[idx[m]])
