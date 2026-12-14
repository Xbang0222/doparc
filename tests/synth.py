"""测试用的合成数据：直线飞行的飞机、ADS-B parquet、"完美"频谱图、合成描线。

所有东西都由已知真值生成，测试就能检查"算法能不能把真值找回来"。
坐标约定和 dopgeo 一致：本地平面坐标 x 向东、y 向北、z 为海拔（米）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dopgeo.audio import Spectrogram
from dopgeo.doppler import delayed_cpa, modeled_curve
from dopgeo.geo import FPM, FT, KT, from_local

# 真值：听者位置、地面海拔、录音第 0 秒对应的 Unix 时间（都是随手挑的数）
OBS_LAT, OBS_LON = 40.80, -73.40
GROUND_M = 50.0
REC_START = 1_788_000_000.0


@dataclass
class Plane:
    """一架匀速直线飞行的飞机（在以真值听者为原点的本地坐标系里描述）。"""

    icao: str
    t_ref: float  # Unix 秒：飞机位于 (x_ref, y_ref) 的时刻
    x_ref: float
    y_ref: float
    heading_deg: float  # 航向，正北为 0，顺时针
    gs: float  # 地速 m/s
    alt_m: float  # 海拔（米）
    vrate: float = 0.0  # 升降率 m/s
    type: str = "C172"
    engine: str = "P"

    @property
    def vel(self) -> np.ndarray:
        h = np.radians(self.heading_deg)
        return np.array([self.gs * np.sin(h), self.gs * np.cos(h), self.vrate])

    def xyz(self, t) -> np.ndarray:
        """t 时刻的位置 (N, 3)。"""
        dt = np.asarray(t, float) - self.t_ref
        v = self.vel
        return np.c_[self.x_ref + v[0] * dt, self.y_ref + v[1] * dt, self.alt_m + v[2] * dt]

    def traj(self, t0: float, t1: float, step: float = 1.0):
        """(t, xyz, vel) 三元组，可直接喂给 dopgeo.doppler 的函数。"""
        t = np.arange(t0, t1 + step / 2, step)
        return t, self.xyz(t), np.tile(self.vel, (len(t), 1))


def adsb_frame(plane: Plane, t0: float, t1: float, step: float = 2.0, drop=None, new_leg_at=None) -> pd.DataFrame:
    """把飞机轨迹写成和 `adsb.extract_traces` 输出同样列的 DataFrame。

    drop       : [(ta, tb), ...]，删掉这些时间段的点（模拟信号盲区）
    new_leg_at : 这些时刻的点打上 new_leg 标志
    """
    t = np.arange(t0, t1 + step / 2, step)
    if drop:
        keep = np.ones(len(t), bool)
        for ta, tb in drop:
            keep &= ~((t > ta) & (t < tb))
        t = t[keep]
    p = plane.xyz(t)
    lat, lon = from_local(p[:, 0], p[:, 1], OBS_LAT, OBS_LON)
    alt_ft = p[:, 2] / FT
    new_leg = np.zeros(len(t), bool)
    for tn in new_leg_at or []:
        new_leg |= np.abs(t - tn) < 1e-6
    n = len(t)
    return pd.DataFrame(
        {
            "icao": plane.icao,
            "t": t.astype(np.float64),
            "lat": lat.astype(np.float64),
            "lon": lon.astype(np.float64),
            # 气压高度故意偏 200 英尺，用来检查 store 优先用几何高度
            "alt_baro_ft": (alt_ft + 200).astype(np.float32),
            "alt_geom_ft": alt_ft.astype(np.float32),
            "gs_kt": np.full(n, plane.gs / KT, np.float32),
            "track_deg": np.full(n, plane.heading_deg % 360, np.float32),
            "vrate_fpm": np.full(n, plane.vrate / FPM, np.float32),
            "new_leg": new_leg,
            "type": plane.type,
            "engine": plane.engine,
        }
    )


def write_parquet(path, frames: list[pd.DataFrame]) -> str:
    """写出航班 parquet + 配套的 *_aircraft.parquet（FlightStore 需要两个文件）。"""
    pts = pd.concat(frames, ignore_index=True).sort_values(["icao", "t"]).reset_index(drop=True)
    path = str(path)
    pts.to_parquet(path, index=False)
    meta = pts.groupby("icao", as_index=False).first()[["icao", "type", "engine"]]
    meta.to_parquet(path.replace(".parquet", "_aircraft.parquet"), index=False)
    return path


def true_obs_xyz(obs_height_m: float) -> np.ndarray:
    return np.array([[0.0, 0.0, GROUND_M + obs_height_m]])


def heard_curve(plane: Plane, t_audio, f0: float, c: float, obs_height_m: float) -> np.ndarray:
    """真值听者在录音时刻 t_audio 听到的频率（含推迟时间），用 dopgeo.doppler.modeled_curve 计算。"""
    t_audio = np.asarray(t_audio, float)
    lo, hi = REC_START + t_audio.min() - 120, REC_START + t_audio.max() + 30
    t, xyz, vel = plane.traj(lo, hi)
    return modeled_curve(REC_START + t_audio, t, xyz, vel, true_obs_xyz(obs_height_m), f0, c)[0]


def audio_cpa(plane: Plane, c: float, obs_height_m: float) -> float:
    """真值听者处的"延迟 CPA"在录音时间轴上的时刻（秒）。"""
    t, xyz, _ = plane.traj(plane.t_ref - 600, plane.t_ref + 600, 0.5)
    _, _, T, _ = delayed_cpa(t, xyz, true_obs_xyz(obs_height_m), c)
    return float(T[0] - REC_START)


def iso_utc(unix: float) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(unix, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# 标准合成场景：两架直线飞行的螺旋桨飞机（两个多普勒事件）+ 一架不相干的喷气机
# ---------------------------------------------------------------------------

C_TRUE = 345.0  # 真值声速（m/s）
OBS_H = 2.0  # 麦克风离地高度（米）
_H2 = np.radians(20.0)
# 事件 1：向东飞，在听者以北 1800 米处经过，斜距约 2.1 km
PLANE1 = Plane("a1b2c3", REC_START + 100.0, 0.0, 1800.0, 90.0, 110.0, 1100.0, type="C208", engine="T")
# 事件 2：约 920 秒后，向北偏东 20° 飞，在听者西北 1300 米处经过，斜距约 1.45 km
PLANE2 = Plane("d4e5f6", REC_START + 1020.0, -1300 * np.cos(_H2), 1300 * np.sin(_H2), 20.0, 75.0, 700.0)
# 喷气机：会被机型过滤剔除
JET = Plane("0abcde", REC_START + 500.0, 0.0, -5000.0, 270.0, 200.0, 3000.0, type="B738", engine="J")
F0 = (115.0, 132.0)  # 两架飞机的螺旋桨原始频率（Hz）
BANDS = ((80.0, 180.0), (100.0, 180.0))
SCENE_SPAN = (REC_START - 300.0, REC_START + 1400.0)  # ADS-B 数据覆盖的时间段


def scene_frames(step: float = 2.0) -> list[pd.DataFrame]:
    return [adsb_frame(p, *SCENE_SPAN, step=step) for p in (PLANE1, PLANE2, JET)]


@dataclass
class Trace:
    t_cpa: float  # 真值听者处的延迟 CPA（录音秒）
    t: np.ndarray  # 描线时刻（录音秒）
    f_true: np.ndarray
    f: np.ndarray  # 加了噪声的描线频率


def scene_traces(hop: float = 0.125, sigma: float = 0.0, seed: int = 0, half_s: float = 45.0) -> list[Trace]:
    """两个事件的合成描线。hop=0.125 和 `dopgeo trace` 的输出间隔一样。"""
    rng = np.random.default_rng(seed)
    out = []
    for plane, f0 in zip((PLANE1, PLANE2), F0):
        tc = audio_cpa(plane, C_TRUE, OBS_H)
        t = np.arange(np.round(tc) - half_s, np.round(tc) + half_s, hop)
        f = heard_curve(plane, t, f0, C_TRUE, OBS_H)
        out.append(Trace(tc, t, f, f + rng.normal(0.0, sigma, t.size)))
    return out


def scene_events(traces: list[Trace], dt_err: float = 0.5, f0_err: float = 1.01):
    """把描线包装成 EventSpec。故意给 CPA 时刻加 dt_err 秒、给 f0 乘 f0_err，模拟测量误差。"""
    from dopgeo.score import EventSpec

    evs = []
    for i, (tr, f0, band) in enumerate(zip(traces, F0, BANDS)):
        evs.append(
            EventSpec(
                name=f"event{i + 1}",
                t_cpa=tr.t_cpa + dt_err,
                f0=f0 * f0_err,
                v_range=(60.0, 150.0),
                d_range=(800.0, 4000.0),
                window=(float(tr.t[0]), float(tr.t[-1])),
                band=band,
                harmonics=[1.0],
                trace_t=tr.t,
                trace_f=tr.f,
            )
        )
    return evs


def scene_spectrogram(traces: list[Trace]) -> Spectrogram:
    return painted_spectrogram([(tr.t, tr.f_true) for tr in traces], 30.0, 1100.0, 60.0, 210.0)


# ---------------------------------------------------------------------------
# 地形瓦片（Terrarium PNG），让 DEM 在测试里完全走本地缓存、不联网
# ---------------------------------------------------------------------------


def tile_of(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    n = 2**zoom
    fx = (lon + 180.0) / 360.0 * n
    lr = np.radians(lat)
    fy = (1 - np.log(np.tan(lr) + 1 / np.cos(lr)) / np.pi) / 2 * n
    return int(np.floor(fx)), int(np.floor(fy))


def pixel_latlon(tx: int, ty: int, lx: float, ly: float, zoom: int) -> tuple[float, float]:
    """瓦片 (tx, ty) 内像素坐标 (lx, ly)（以像素中心为整数）对应的经纬度。"""
    n = 2**zoom
    fx = (tx * 256 + lx + 0.5) / 256
    fy = (ty * 256 + ly + 0.5) / 256
    lon = fx / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * fy / n))))
    return float(lat), float(lon)


def write_terrarium_tile(cache_dir, zoom: int, tx: int, ty: int, elev: np.ndarray) -> str:
    """把 256×256 的海拔数组（米）按 Terrarium 编码写成 PNG：海拔 = R×256 + G + B/256 − 32768。"""
    import os

    from PIL import Image

    v = np.asarray(elev, float) + 32768.0
    r = np.floor(v / 256)
    g = np.floor(v - r * 256)
    b = np.round((v - r * 256 - g) * 256)
    rgb = np.stack([r, g, np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    path = os.path.join(str(cache_dir), f"{zoom}_{tx}_{ty}.png")
    Image.fromarray(rgb, "RGB").save(path)
    return path


def painted_spectrogram(
    curves,
    t0: float,
    t1: float,
    f_lo: float,
    f_hi: float,
    hop: float = 0.125,
    df: float = 0.5,
    width_hz: float = 0.8,
    peak_db: float = 15.0,
    noise_db: float = 1.0,
    seed: int = 0,
) -> Spectrogram:
    """直接"画"一张频谱图：每条曲线是一条高斯截面的亮线，背景是小噪声。

    curves : [(t_audio 数组, f 数组), ...]
    """
    rng = np.random.default_rng(seed)
    t = np.arange(t0, t1, hop)
    f = np.arange(f_lo, f_hi, df)
    db = rng.normal(0.0, noise_db, (len(f), len(t))).astype(np.float32)
    for tc, fc in curves:
        j = np.clip(np.rint((np.asarray(tc) - t0) / hop).astype(int), 0, len(t) - 1)
        db[:, j] += (peak_db * np.exp(-0.5 * ((f[:, None] - np.asarray(fc)[None, :]) / width_hz) ** 2)).astype(
            np.float32
        )
    return Spectrogram(t, f, db)
