"""合成真值基准（benchmark）：用真实 ADS-B 航迹造出"答案已知"的录音，批量检验双事件搜索准不准、稳不稳。

ELI5：真实录音的"正确答案"只有一个，没法做统计。这里反过来出题——
  1. 在真实航班数据里随便挑一架低空螺旋桨飞机 A，在它航迹旁边随便放一个"听者"；
  2. 找出之后 5–30 分钟内又从这个听者附近飞过的另一架飞机 B；
  3. 按物理模型（推迟时间、真实航迹）把这两次飞过"录"成一段合成录音，再像用户一样描线、拟合、写配置；
  4. 跑完整搜索后，拿搜索结果和出题时的答案（truth.json）对比：飞机对对不对、位置差几米、
     95% 置信区域有没有把答案圈进去。

两个子命令：

  dopgeo bench make  --parquet 某天.parquet --n 40 --seed 1 --out bench/名字    出题（每题一个文件夹）
  dopgeo bench score bench/名字                                                  判卷（metrics.csv + metrics.md）

每题的文件夹：
  audio.wav            8 kHz 合成录音（两次飞过：基频 + 2 倍谐波，幅度随距离衰减，加宽带噪声）
  event1.csv / event2.csv   描线（默认：真值曲线 + 高斯噪声；--trace-mode audio 用仓库自己的描线器在录音上描）
  config.toml          搜索配置（从 --template 派生；事件参数来自对描线的拟合 + 文档里的放宽规则）
  config_conus.toml    （部分题目）不加 bbox 的全美版本
  truth.json           答案（位置、声速、两架飞机、录音开始时间……）和出题过程的诊断信息
**配置里不含任何答案信息**（只有日期，和真实用户一样）。

和搜索"同一把尺子"：静音过滤直接调用 `search._silence_mask`，参数取自模板的 `[search]`；
拟合用 `doppler.fit_straight_line`，范围放宽规则和 docs/03-操作步骤.md 第 6 步一致。
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .dem import DEM, FlatDEM
from .doppler import delayed_cpa, emission_times, fit_straight_line, fit_vd_band, modeled_curve
from .geo import from_local, haversine_m, to_local
from .provenance import recorded_revision
from .store import FlightStore
from .worker_arrays import open_columns, stage_columns

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


# ---------------------------------------------------------------------------
# 出题参数
# ---------------------------------------------------------------------------

@dataclass
class BenchParams:
    """出题的全部参数（写进 manifest.json，方便复现）。"""
    n: int = 40                                   # 要几道题
    seed: int = 0                                 # 随机种子：同一个 seed + 同一份数据 → 同样的题
    sigma_hz: float = 0.5                         # 合成描线的高斯噪声（Hz）
    c_range: tuple[float, float] = (335.0, 350.0) # 真值声速的范围（每题均匀抽一个）
    region_deg: float = 1.0                       # 搜索范围 bbox 的半宽（度）
    conus_frac: float = 0.0                       # 多大比例的题额外写一个"不加 bbox（全美）"的配置
    snr_db: float = -20.0                         # CPA 处基频功率 / 宽带噪声功率（dB）。1 秒 FFT 窗下每格约再 +36 dB
    snr_jitter_db: float = 3.0                    # 每个事件的信噪比在 snr_db ± 这么多内随机
    trace_mode: str = "synthetic"                 # synthetic = 真值曲线 + 噪声；audio = 在合成录音上自动描线
    engines: str = "PT"                           # 飞机 A、B 的发动机类别（P 活塞、T 涡桨）
    gs_range: tuple[float, float] = (35.0, 130.0) # 飞机 A 的地速（m/s）
    agl_range: tuple[float, float] = (30.0, 1500.0)  # 飞机 A 的离地高度（m）
    offset_range: tuple[float, float] = (300.0, 4000.0)  # 听者离 A 航迹的垂直距离（m）
    d1_range: tuple[float, float] = (500.0, 7000.0)  # 事件 1 的 CPA 斜距（m）
    d2_range: tuple[float, float] = (300.0, 7000.0)  # 事件 2 的 CPA 斜距（m）
    v2_range: tuple[float, float] = (20.0, 150.0) # 飞机 B 在 CPA 时的地速（m/s）
    dt_range: tuple[float, float] = (300.0, 1800.0)  # 事件 2 比事件 1 晚多少秒
    min_sweep: float = 0.08                       # 事件 2 曲线在可见窗口内的频率变化（比例）至少这么大
    sweep_half_s: float = 40.0                    # 算频率变化用的窗口（CPA ± 秒）
    rec_lead_range: tuple[float, float] = (60.0, 600.0)  # 录音开始比事件 1 早多少秒
    rec_tail_s: float = 120.0                     # 录音在事件 2 之后还录多久
    tone_half_s: float = 180.0                    # 合成声音覆盖 CPA 前后多少秒（再远就淡出）
    vis_half_range: tuple[float, float] = (30.0, 50.0)  # 描线可见窗口：CPA 前、后各这么多秒（各自随机）
    gap_prob: float = 0.3                         # 描线中间随机丢一段的概率
    gap_len_range: tuple[float, float] = (5.0, 15.0)
    f0_range: tuple[float, float] = (80.0, 180.0) # 螺旋桨基频（Hz）
    h2_range: tuple[float, float] = (0.3, 0.8)    # 2 倍谐波相对基频的幅度
    obs_height_m: float = 2.0                     # 麦克风离地高度（写进配置的 obs_height_m）
    hop_s: float = 0.125                          # 描线点间隔（和 dopgeo trace 一样）
    sr: int = 8000
    fit_boot: int = 200                           # 拟合的自助法次数（和 dopgeo fit 默认一样）
    v_widen: float = 0.15                         # 速度区间两端各放宽 15%（docs/03 第 6 步）
    d_widen: float = 0.50                         # 斜距区间两端各放宽 50%
    region_edge_deg: float = 0.3                  # 真值离 bbox 边缘至少这么远（度），免得航迹被 bbox 截断
    # 每题写哪几种漏斗：box = v_range × d_range 矩形（config.toml），band = 速度–斜距山谷（config_band.toml）。
    # 同一批题两种都跑 = 消融实验
    gates: str = "box,band"
    band_tol: float = 1.0                         # 山谷的相对容差（同 dopgeo fit --band-tol）
    band_floor_hz: float = 1.0                    # 山谷的绝对容差下限（同 dopgeo fit --band-floor）
    band_c_range: tuple[float, float] = (325.0, 355.0)  # 山谷按这个声速范围展开（同 dopgeo fit --c-range）
    # 真值曲线（无噪声）偏离直线模型的 RMS 超过 这个数 × sigma_hz 就不出这题：
    # 绕圈、急转弯的飞机，曲线根本不像"飞过"，真人不会拿它当事件用。≤0 = 不检查
    max_model_rms_ratio: float = 1.0
    max_tries: int = 3000                         # 每道题最多尝试多少次随机抽样
    allow_water: bool = False                     # False：DEM 海拔 ≤ 0（海面）的听者位置不要


EDGE_COVER = (150.0, 120.0)  # 航迹必须覆盖 CPA（发声时刻）前 150 秒、后 120 秒


class Reject(Exception):
    """一次抽样不合格（原因写进统计）。"""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def load_toml(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


# ---------------------------------------------------------------------------
# 一个极简的 TOML 写出器（只覆盖配置文件用到的：表、表数组、标量、标量数组）
# ---------------------------------------------------------------------------

def _toml_value(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not math.isfinite(v):
            raise ValueError("TOML 写不了 inf/nan")
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)  # JSON 字符串转义是 TOML 基本字符串的子集
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"TOML 写不了 {type(v)}")


def toml_dumps(d: dict) -> str:
    """dict → TOML 文本。顶层只能是表 / 表数组（配置文件的结构）。"""
    out: list[str] = []

    def is_table_array(v):
        return isinstance(v, list) and len(v) > 0 and all(isinstance(x, dict) for x in v)

    def emit(prefix: str, t: dict, header: str | None):
        if header is not None:
            out.append(header)
        for k, v in t.items():
            if not isinstance(v, dict) and not is_table_array(v):
                out.append(f"{k} = {_toml_value(v)}")
        for k, v in t.items():
            name = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.append("")
                emit(name, v, f"[{name}]")
            elif is_table_array(v):
                for item in v:
                    out.append("")
                    emit(name, item, f"[[{name}]]")

    emit("", d, None)
    return "\n".join(out).lstrip("\n") + "\n"


# ---------------------------------------------------------------------------
# 物理小工具
# ---------------------------------------------------------------------------

def _local_track(L, lat0, lon0):
    """航迹 → 以 (lat0, lon0) 为原点的本地坐标 P (K,3) 和速度 V (K,3)。"""
    x, y = to_local(L.lat, L.lon, lat0, lon0)
    return np.c_[x, y, L.alt_m], np.c_[L.ve, L.vn, L.vu]


def _local_cpa(L, P, obs, c, t_lo, t_hi):
    """只在发声时刻 [t_lo, t_hi] 内找最近点（和 search._windowed_cpa 同样的做法）。

    返回 (t_cpa 发声时刻, 斜距 d, 延迟 CPA 到达时刻 T, 航迹下标 i)；最近点落在窗口边缘时返回 None。
    """
    k0 = max(int(np.searchsorted(L.t, t_lo)) - 1, 0)
    k1 = min(int(np.searchsorted(L.t, t_hi)) + 1, len(L.t))
    if k1 - k0 < 3:
        return None
    tc, d, T, i = delayed_cpa(L.t[k0:k1], P[k0:k1], obs, c)
    i = int(i[0])
    if not 0 < i < k1 - k0 - 1:
        return None
    return float(tc[0]), float(d[0]), float(T[0]), i + k0


def _covers(L, t_cpa) -> bool:
    return L.t[0] <= t_cpa - EDGE_COVER[0] and L.t[-1] >= t_cpa + EDGE_COVER[1]


def _sweep(L, P, V, obs, T, c, half_s) -> float:
    """CPA ± half_s 秒内听到的频率最高 / 最低 − 1（频率变化比例）。"""
    ta = np.arange(T - half_s, T + half_s + 0.125, 0.25)
    r = modeled_curve(ta, L.t, P, V, obs, 1.0, c)[0]
    return float(r.max() / r.min() - 1.0)


def _utc_day(t: float) -> float:
    """t 所在 UTC 日的 0 点（Unix 秒）。"""
    return float(np.floor(t / 86400.0) * 86400.0)


def _iso(t: float) -> str:
    return datetime.fromtimestamp(float(t), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# 出题：抽一个场景
# ---------------------------------------------------------------------------

@dataclass
class Flyover:
    """一次飞过（在真值听者处）。P/V 是以听者为原点的本地坐标。"""
    ac: int
    leg: object
    P: np.ndarray
    V: np.ndarray
    t_cpa: float   # 飞机最近点时刻（发声，Unix 秒）
    T: float       # 延迟 CPA（听到，Unix 秒）
    d: float       # CPA 斜距（m）
    v: float       # CPA 时地速（m/s）
    agl: float     # CPA 时相对听者地面的高度（m）
    sweep: float


class Sampler:
    """持有航班仓库、地形和搜索配置，反复抽样直到得到一个合格的场景。"""

    def __init__(self, store: FlightStore, dem_coarse, dem_truth, scfg, p: BenchParams,
                 sample_bbox=None, t_range=None):
        self.store, self.dem_c, self.dem_t, self.scfg, self.p = store, dem_coarse, dem_truth, scfg, p
        allowed = set(p.engines)
        self.eng_ok = np.array([str(e) in allowed for e in store.engine], bool)
        # 候选点（飞机 A 的抽样池）：发动机、地速、海拔粗筛（离地高度之后用 DEM 精确检查）
        m = self.eng_ok[store.ac]
        m &= (store.gs >= p.gs_range[0]) & (store.gs <= p.gs_range[1])
        m &= store.alt_m < p.agl_range[1] + 3500.0
        if sample_bbox is not None:
            la0, la1, lo0, lo1 = sample_bbox
            m &= (store.lat >= la0) & (store.lat <= la1) & (store.lon >= lo0) & (store.lon <= lo1)
        if t_range is not None:
            m &= (store.t >= t_range[0]) & (store.t <= t_range[1])
        self.cand = np.flatnonzero(m)
        del m
        self.stats: dict[str, int] = {}

    def _count(self, k: str):
        self.stats[k] = self.stats.get(k, 0) + 1

    def sample(self, rng: np.random.Generator) -> dict | None:
        """一次抽样。合格返回场景 dict，否则记录原因返回 None。"""
        self._count("attempts")
        try:
            sc = self._sample(rng)
        except Reject as e:
            self._count(f"reject_{e.reason}")
            return None
        self._count("accepted")
        return sc

    def _sample(self, rng: np.random.Generator) -> dict:
        p, store = self.p, self.store
        if len(self.cand) == 0:
            raise Reject("no_candidates")
        # 先把这次要用的随机数一次抽好：后面不管在哪一步被拒，随机数消耗都一样，题目更稳定
        u = rng.random(4)
        i = int(self.cand[int(u[0] * len(self.cand))])
        c_true = p.c_range[0] + u[1] * (p.c_range[1] - p.c_range[0])
        h = p.offset_range[0] + u[2] * (p.offset_range[1] - p.offset_range[0])
        side = 1.0 if u[3] < 0.5 else -1.0
        a, tp = int(store.ac[i]), float(store.t[i])

        # ---- 飞机 A 和听者 ----
        L = store.leg(a, tp - 400, tp + 400, core=(tp - EDGE_COVER[0], tp + EDGE_COVER[0]))
        if L is None:
            raise Reject("track_gap")
        k = int(np.clip(np.searchsorted(L.t, tp), 0, len(L.t) - 1))
        gs = float(L.gs[k])
        if gs < 1.0:
            raise Reject("speed")
        agl = float(L.alt_m[k] - self.dem_c.elevation(L.lat[k], L.lon[k])[0])
        if not p.agl_range[0] <= agl <= p.agl_range[1]:
            raise Reject("agl")
        nx, ny = L.vn[k] / gs, -L.ve[k] / gs   # 航迹右侧的单位法向量
        olat, olon = from_local(side * h * nx, side * h * ny, float(L.lat[k]), float(L.lon[k]))
        olat, olon = float(olat), float(olon)
        elev = float(self.dem_t.elevation(olat, olon)[0])
        if elev <= 0.0 and not p.allow_water:
            raise Reject("water")
        z = elev + p.obs_height_m
        obs = np.array([[0.0, 0.0, z]])
        P1, V1 = _local_track(L, olat, olon)
        cpa = _local_cpa(L, P1, obs, c_true, tp - 120, tp + 120)
        if cpa is None:
            raise Reject("cpa1_edge")
        tc1, d1, T1, i1 = cpa
        if not p.d1_range[0] <= d1 <= p.d1_range[1]:
            raise Reject("d1")
        v1 = float(L.gs[i1])
        if not p.gs_range[0] <= v1 <= p.gs_range[1]:
            raise Reject("v1")
        if not _covers(L, tc1):
            raise Reject("coverage1")
        ev1 = Flyover(a, L, P1, V1, tc1, T1, d1, v1, float(L.alt_m[i1] - elev),
                      _sweep(L, P1, V1, obs, T1, c_true, p.sweep_half_s))

        # ---- 飞机 B：之后最早一次合格的飞过 ----
        ev2 = self._find_event2(a, olat, olon, obs, T1, c_true, elev)
        if ev2 is None:
            raise Reject("no_event2")

        # ---- 录音时间段（整段在同一个 UTC 日内，和单日 parquet / 配置的日期范围一致）----
        lead = p.rec_lead_range[0] + rng.random() * (p.rec_lead_range[1] - p.rec_lead_range[0])
        rec_start = T1 - lead
        rec_end = ev2.T + p.rec_tail_s
        day0 = _utc_day(T1)
        if rec_start < day0 or rec_end > day0 + 86400.0:
            raise Reject("day_edge")

        # ---- 静音过滤：和搜索完全同一个函数、同一套参数（声速用配置里的猜测值，搜索就是这么算的）----
        self._count("silence_checked")
        if not self.silence_ok(olat, olon, z, ev1, ev2):
            raise Reject("silence")
        return dict(ev1=ev1, ev2=ev2, lat=olat, lon=olon, elev=elev, z=z, obs=obs, c=c_true,
                    rec_start=rec_start, rec_end=rec_end, offset_m=h, side=side)

    def _find_event2(self, a_excl, olat, olon, obs, T1, c, elev) -> Flyover | None:
        p, store = self.p, self.store
        t_lo, t_hi = T1 + p.dt_range[0], T1 + p.dt_range[1]
        pad = p.d2_range[1] / c + EDGE_COVER[0]
        near = store.aircraft_near(t_lo - pad, t_hi + 60.0, olat, olon, p.d2_range[1] + 1000.0)
        from scipy.signal import find_peaks

        best: Flyover | None = None
        for b in near:
            b = int(b)
            if b == a_excl or not self.eng_ok[b]:
                continue
            for L in store.segments(b, t_lo - 600.0, t_hi + 400.0):
                P, V = _local_track(L, olat, olon)
                r = np.linalg.norm(P - obs[0], axis=1)
                peaks, _ = find_peaks(-r, distance=30)
                for j in peaks:
                    if r[j] > p.d2_range[1] + 500.0:
                        continue
                    cpa = _local_cpa(L, P, obs, c, L.t[j] - 90.0, L.t[j] + 90.0)
                    if cpa is None:
                        continue
                    tc, d, T, i = cpa
                    if not (t_lo <= T <= t_hi and p.d2_range[0] <= d <= p.d2_range[1]):
                        continue
                    if best is not None and T >= best.T:
                        continue
                    v = float(L.gs[i])
                    if not (p.v2_range[0] <= v <= p.v2_range[1] and _covers(L, tc)):
                        continue
                    sw = _sweep(L, P, V, obs, T, c, p.sweep_half_s)
                    if sw <= p.min_sweep:
                        continue
                    best = Flyover(b, L, P, V, tc, T, d, v, float(L.alt_m[i] - elev), sw)
        return best

    def silence_ok(self, olat, olon, z, ev1: Flyover, ev2: Flyover) -> bool:
        """真值处能不能通过搜索的静音过滤（⑥）。"""
        from .search import _silence_mask

        c = self.scfg.c
        obs = np.array([[0.0, 0.0, z]])
        T = []
        for ev in (ev1, ev2):
            cpa = _local_cpa(ev.leg, ev.P, obs, c, ev.t_cpa - 60.0, ev.t_cpa + 60.0)
            T.append(cpa[2] if cpa is not None else ev.T)
        one = np.ones(1)
        ok = _silence_mask(self.store, one * olat, one * olon, one * z, olat, olon, np.zeros(1), np.zeros(1),
                           one * T[0], one * T[1], self.scfg)
        return bool(ok[0])


# ---------------------------------------------------------------------------
# 出题：合成录音、描线、拟合、配置
# ---------------------------------------------------------------------------

def _smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def add_tone(x: np.ndarray, sr: int, rec_start: float, ev: Flyover, obs, f0: float, c: float, amp: float,
             h2: float, phases=(0.0, 0.0), tone_half_s: float = 180.0):
    """把一次飞过的声音（基频 + 2 倍谐波）叠加到录音 x 上（原地修改）。

    瞬时频率 = modeled_curve（真实航迹 + 推迟时间）；相位 = 频率的积分；
    幅度 ∝ CPA 斜距 / 当前距离（球面扩散，CPA 处等于 amp）；航迹没覆盖的时段和窗口两端平滑淡出。
    """
    t_lo = max(ev.T - tone_half_s, rec_start)
    t_hi = min(ev.T + tone_half_s, rec_start + len(x) / sr)
    if t_hi - t_lo < 1.0:
        return
    L = ev.leg
    tg = np.arange(t_lo, t_hi + 0.01, 0.01)  # 粗网格（100 Hz）上算频率和幅度，再插值到采样率
    f = modeled_curve(tg, L.t, ev.P, ev.V, obs, f0, c)[0]
    te, pe = emission_times(tg, L.t, ev.P, obs, c)
    r = np.linalg.norm(pe[0] - obs[0], axis=-1)
    a = amp * ev.d / np.maximum(r, ev.d)
    cover = np.minimum(te[0] - L.t[0], L.t[-1] - te[0]) / 3.0      # 航迹两端 3 秒淡出
    edge = np.minimum(tg - tg[0], tg[-1] - tg) / 5.0                # 窗口两端 5 秒淡出
    a = a * _smooth01(cover) * _smooth01(edge)
    i0 = int(np.ceil((t_lo - rec_start) * sr))
    i1 = min(int(np.floor((t_hi - rec_start) * sr)), len(x))
    ts = rec_start + np.arange(i0, i1) / sr
    fs = np.interp(ts, tg, f)
    phase = 2 * np.pi * np.cumsum(fs) / sr + phases[0]
    x[i0:i1] += (np.interp(ts, tg, a) * (np.sin(phase) + h2 * np.sin(2 * phase + phases[1]))).astype(x.dtype)


def synth_trace(sc: dict, ev: Flyover, f0: float, p: BenchParams, rng: np.random.Generator):
    """合成描线：可见窗口内每 hop 秒一个点，真值曲线 + 高斯噪声，可能随机丢掉中间一段。"""
    left, right = rng.uniform(*p.vis_half_range, size=2)
    Tr = ev.T - sc["rec_start"]
    t = np.arange(np.ceil((Tr - left) / p.hop_s), np.floor((Tr + right) / p.hop_s) + 1) * p.hop_s
    gap = _random_gap(t, p, rng)
    if gap is not None:
        t = t[(t < gap[0]) | (t > gap[1])]
    f_true = modeled_curve(sc["rec_start"] + t, ev.leg.t, ev.P, ev.V, sc["obs"], f0, sc["c"])[0]
    f = f_true + rng.normal(0.0, p.sigma_hz, t.size)
    return t, f, None, {"t0": float(t[0]), "t1": float(t[-1]), "n": int(t.size), "gap": gap}


def _random_gap(t, p: BenchParams, rng):
    draw = rng.random(3)
    if draw[0] >= p.gap_prob or len(t) < 2:
        return None
    g = p.gap_len_range[0] + draw[1] * (p.gap_len_range[1] - p.gap_len_range[0])
    g0 = t[0] + draw[2] * max(t[-1] - t[0] - g, 0.0)
    return [float(g0), float(g0 + g)]


def trace_from_audio(x: np.ndarray, sc: dict, ev: Flyover, f0: float, p: BenchParams, rng, win_s=1.0):
    """像用户一样在合成录音上描线：框住可见窗口和曲线的频率范围，首尾各给一个锚点，跑 audio.extract_ridge。

    框和锚点来自真值曲线——相当于用户在频谱图上"用眼睛看到了曲线在哪"，描线本身完全由描线器决定。
    """
    from .audio import compute_spectrogram, extract_ridge

    left, right = rng.uniform(*p.vis_half_range, size=2)
    Tr = ev.T - sc["rec_start"]
    t0, t1 = Tr - left, Tr + right
    tt = np.arange(t0, t1, 0.25)
    ft = modeled_curve(sc["rec_start"] + tt, ev.leg.t, ev.P, ev.V, sc["obs"], f0, sc["c"])[0]
    f_lo, f_hi = float(ft.min() - 8.0), float(ft.max() + 8.0)
    pad = 30.0
    a0 = int(max(0.0, np.floor((t0 - pad) / p.hop_s) * p.hop_s) * p.sr)
    a1 = min(len(x), int((t1 + pad) * p.sr))
    spec = compute_spectrogram(x[a0:a1], p.sr, win_s=win_s, hop_s=p.hop_s, fmin=max(5.0, f_lo - 40.0),
                               fmax=f_hi + 40.0, t_offset=a0 / p.sr)
    slope = float(np.abs(np.gradient(ft, tt)).max())
    anchors = [(t0 + 1.0, float(np.interp(t0 + 1.0, tt, ft))), (t1 - 1.0, float(np.interp(t1 - 1.0, tt, ft)))]
    t, f, db = extract_ridge(spec, t0, t1, f_lo, f_hi, max_slope_hz_s=max(4.0, 1.5 * slope), anchors=anchors)
    gap = _random_gap(t, p, rng)
    if gap is not None:
        keep = (t < gap[0]) | (t > gap[1])
        t, f, db = t[keep], f[keep], db[keep]
    info = {"t0": float(t0), "t1": float(t1), "n": int(t.size), "gap": gap}
    return t, f, db, info


def model_misfit_hz(sc: dict, ev: Flyover, f0: float, c_fit: float, half_s: float) -> float:
    """真值曲线（无噪声）用直线模型能拟合到多好（RMS，Hz）。飞机转弯、爬升、变速越多，这个数越大。

    用直线拟合时的声速 c_fit（不是真值）：(v, d, c) 同比例缩放曲线不变，所以声速猜错不影响这个数。
    """
    t = np.arange(-half_s, half_s + 1e-9, 0.25)
    f = modeled_curve(ev.T + t, ev.leg.t, ev.P, ev.V, sc["obs"], f0, sc["c"])[0]
    return float(fit_straight_line(t, f, c=c_fit, n_boot=0).rms_hz)


def fit_event(t, f, c: float, p: BenchParams) -> tuple[dict, dict]:
    """像用户一样拟合并写配置：dopgeo fit 的直线模型 + docs/03 第 6 步的放宽规则。

    返回 (配置里的 [[event]] 字段, 拟合诊断)。
    """
    r = fit_straight_line(t, f, c=c, n_boot=p.fit_boot)
    v_rng = [math.floor(r.v_range[0] * (1 - p.v_widen)), math.ceil(r.v_range[1] * (1 + p.v_widen))]
    d_rng = [math.floor(r.d_range[0] * (1 - p.d_widen) / 10) * 10, math.ceil(r.d_range[1] * (1 + p.d_widen) / 10) * 10]
    ev = {"t_cpa": round(r.t_cpa, 2), "f0": round(r.f0, 2), "v_range": v_rng, "d_range": d_rng,
          "window": [math.floor(float(np.min(t))) - 4, math.ceil(float(np.max(t))) + 4],
          "band": [math.floor(float(np.min(f))) - 5, math.ceil(float(np.max(f))) + 5],
          "harmonics": [1, 2]}
    return ev, {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.to_dict().items()}


def search_bbox(lat: float, lon: float, p: BenchParams, rng) -> list[float]:
    """以"真值 + 随机偏移"为中心、半宽 region_deg 的 bbox；真值离边缘至少 region_edge_deg。"""
    r = p.region_deg
    m = max(0.0, r - min(p.region_edge_deg, 0.5 * r))
    dla, dlo = rng.uniform(-m, m, size=2)
    cla, clo = lat + dla, lon + dlo
    return [round(cla - r, 4), round(cla + r, 4), round(clo - r, 4), round(clo + r, 4)]


def case_config(template: dict, case_dir: str, parquet: str, day0: float, bbox, ev_cfgs: list[dict],
                out_name: str, p: BenchParams, dem_flat: float | None = None, workers: int | None = None) -> dict:
    """从模板派生一道题的搜索配置。除了日期，不含任何答案信息。"""
    cfg = copy.deepcopy(template)
    cfg.pop("_dir", None)
    cfg["audio"] = {**cfg.get("audio", {}), "path": os.path.join(case_dir, "audio.wav"), "sr": p.sr,
                    "hop_s": p.hop_s}
    adsb = {k: v for k, v in cfg.get("adsb", {}).items() if k != "bbox"}
    adsb.update(parquet=parquet, utc_start=_iso(day0), utc_end=_iso(day0 + 86400.0))
    if bbox is not None:
        adsb["bbox"] = [float(v) for v in bbox]
    cfg["adsb"] = adsb
    if dem_flat is not None:
        cfg["dem"] = {"flat_m": float(dem_flat)}
    search = dict(cfg.get("search", {}))
    search["obs_height_m"] = p.obs_height_m
    if workers is not None:
        search["workers"] = int(workers)
    cfg["search"] = search
    cfg["event"] = [{"name": f"event{k + 1}", **e, "trace": os.path.join(case_dir, f"event{k + 1}.csv")}
                    for k, e in enumerate(ev_cfgs)]
    cfg["output"] = {**cfg.get("output", {}), "dir": os.path.join(case_dir, out_name)}
    return cfg


def _flyover_truth(ev: Flyover, store, rec_start: float) -> dict:
    return {"icao": str(store.icao[ev.ac]), "type": None if pd.isna(store.type[ev.ac]) else str(store.type[ev.ac]),
            "engine": str(store.engine[ev.ac]), "T": ev.T, "t_cpa_rec": ev.T - rec_start, "d": ev.d, "v": ev.v,
            "agl": ev.agl, "sweep": ev.sweep}


def make_case(k: int, sc: dict, sampler: Sampler, template: dict, out_dir: str, parquet_cfg: str,
              rng: np.random.Generator, p: BenchParams, dem_flat=None, workers=None) -> dict:
    """把一个场景写成一道题（录音、描线、配置、答案）。返回 truth dict。"""
    from scipy.io import wavfile

    store, scfg = sampler.store, sampler.scfg
    name = f"case_{k:03d}"
    case_dir = os.path.join(out_dir, name)
    evs = (sc["ev1"], sc["ev2"])
    f0s = rng.uniform(*p.f0_range, size=2)
    h2s = rng.uniform(*p.h2_range, size=2)
    snrs = p.snr_db + rng.uniform(-p.snr_jitter_db, p.snr_jitter_db, size=2)
    phases = rng.uniform(0, 2 * np.pi, size=(2, 2))
    misfit = [model_misfit_hz(sc, ev, f0, scfg.c, p.vis_half_range[1]) for ev, f0 in zip(evs, f0s)]
    if p.max_model_rms_ratio > 0 and max(misfit) > p.max_model_rms_ratio * p.sigma_hz:
        return None   # 不像"飞过"（绕圈 / 急转弯），换一个场景
    os.makedirs(case_dir, exist_ok=True)

    # ---- 录音 ----
    n = int(round((sc["rec_end"] - sc["rec_start"]) * p.sr))
    noise_rms = 0.05
    x = rng.standard_normal(n, dtype=np.float32) * np.float32(noise_rms)
    for ev, f0, h2, snr, ph in zip(evs, f0s, h2s, snrs, phases):
        amp = noise_rms * math.sqrt(2 * 10 ** (snr / 10))  # 正弦功率 amp²/2 = SNR × 噪声功率
        add_tone(x, p.sr, sc["rec_start"], ev, sc["obs"], f0, sc["c"], amp, h2, ph, p.tone_half_s)
    peak = float(np.max(np.abs(x)))
    scale = 32767 * min(1.0, 0.9 / peak) if peak > 0 else 32767.0
    wavfile.write(os.path.join(case_dir, "audio.wav"), p.sr, np.round(x * scale).astype(np.int16))

    # ---- 描线 + 拟合（拟合用配置里猜的声速，和用户一样不知道真值）----
    ev_cfgs, ev_cfgs_band, fits, traces = [], [], {}, {}
    win_s = float(template.get("audio", {}).get("win_s", 1.0))
    for j, (ev, f0) in enumerate(zip(evs, f0s)):
        if p.trace_mode == "audio":
            t, f, db, info = trace_from_audio(x, sc, ev, f0, p, rng, win_s=win_s)
        else:
            t, f, db, info = synth_trace(sc, ev, f0, p, rng)
        cols = {"t": np.round(t, 4), "f": np.round(f, 4)}
        if db is not None:
            cols["db"] = np.round(db, 3)
        pd.DataFrame(cols).to_csv(os.path.join(case_dir, f"event{j + 1}.csv"), index=False)
        evc, fit = fit_event(t, f, scfg.c, p)
        ev_cfgs.append(evc)
        fit.update(v_range_cfg=evc["v_range"], d_range_cfg=evc["d_range"],
                   v_in_range=bool(evc["v_range"][0] <= ev.v <= evc["v_range"][1]),
                   d_in_range=bool(evc["d_range"][0] <= ev.d <= evc["d_range"][1]),
                   t_cpa_err_s=float(evc["t_cpa"] - (ev.T - sc["rec_start"])), model_rms_hz=misfit[j])
        if "band" in p.gates:
            # 和用户跑 dopgeo fit 一样：拟合 JSON 里带上山谷，配置写 gate = "band" + fit = 这个 JSON
            band = fit_vd_band(t, f, c=scfg.c, tol=p.band_tol, floor_hz=p.band_floor_hz,
                               c_range=tuple(p.band_c_range), t_cpa=fit["t_cpa"])
            fit_path = os.path.join(case_dir, f"event{j + 1}_fit.json")
            with open(fit_path, "w") as fh:
                json.dump({**{kk: fit[kk] for kk in ("f0", "v", "d", "t_cpa", "rms_hz")}, "c": scfg.c,
                           "vd_band": band.to_dict()}, fh, indent=1)
            ev_cfgs_band.append({**{kk: v for kk, v in evc.items() if kk not in ("v_range", "d_range")},
                                 "gate": "band", "fit": fit_path})
            fit.update(band_ok=bool(band.contains(ev.v, ev.d)), band_v_range=list(band.v_range),
                       band_d_range=list(band.d_range), band_rms_thr=band.rms_thr,
                       band_f0_range=[band.f0_lo, band.f0_hi])
        fits[f"event{j + 1}"] = fit
        traces[f"event{j + 1}"] = info
    del x

    # ---- 配置：bbox 版（每题都有）+ 全美版（部分题）----
    day0 = _utc_day(sc["ev1"].T)
    bbox = search_bbox(sc["lat"], sc["lon"], p, rng)
    conus = bool(rng.random() < p.conus_frac)
    variants = {}
    if "box" in p.gates:
        variants["bbox"] = "config.toml"
        with open(os.path.join(case_dir, "config.toml"), "w") as fh:
            fh.write(_config_header(name, "bbox") + toml_dumps(
                case_config(template, case_dir, parquet_cfg, day0, bbox, ev_cfgs, "out", p, dem_flat, workers)))
    if "band" in p.gates:
        variants["band"] = "config_band.toml"
        with open(os.path.join(case_dir, "config_band.toml"), "w") as fh:
            fh.write(_config_header(name, "band") + toml_dumps(
                case_config(template, case_dir, parquet_cfg, day0, bbox, ev_cfgs_band, "out_band", p, dem_flat,
                            workers)))
    if conus:
        variants["conus"] = "config_conus.toml"
        with open(os.path.join(case_dir, "config_conus.toml"), "w") as fh:
            fh.write(_config_header(name, "conus") + toml_dumps(
                case_config(template, case_dir, parquet_cfg, day0, None, ev_cfgs, "out_conus", p, dem_flat,
                            workers)))

    e1 = _flyover_truth(sc["ev1"], store, sc["rec_start"])
    e2 = _flyover_truth(sc["ev2"], store, sc["rec_start"])
    tol = float(scfg.offset_tol_s)
    offset_err = (ev_cfgs[1]["t_cpa"] - ev_cfgs[0]["t_cpa"]) - (e2["T"] - e1["T"])
    t_ok = abs(offset_err) <= tol
    box_ok = bool(all(fits[e]["v_in_range"] and fits[e]["d_in_range"] for e in fits) and t_ok)
    band_ok = bool(all(fits[e].get("band_ok", False) for e in fits) and t_ok)
    truth = {
        "case": name, "seed": p.seed, "case_index": k,
        "lat": sc["lat"], "lon": sc["lon"], "elev": sc["elev"], "obs_height_m": p.obs_height_m,
        "c": sc["c"], "f0s": [float(v) for v in f0s], "h2_amp": [float(v) for v in h2s],
        "snr_db": [float(v) for v in snrs], "sigma_hz": p.sigma_hz, "trace_mode": p.trace_mode,
        "icao1": e1["icao"], "icao2": e2["icao"], "type1": e1["type"], "type2": e2["type"],
        "engine1": e1["engine"], "engine2": e2["engine"],
        "rec_start_unix": sc["rec_start"], "rec_start_utc": _iso(sc["rec_start"]),
        "rec_duration_s": n / p.sr,
        "T1": e1["T"], "T2": e2["T"], "dt_s": e2["T"] - e1["T"], "t_cpa_rec": [e1["t_cpa_rec"], e2["t_cpa_rec"]],
        "d1": e1["d"], "d2": e2["d"], "v1": e1["v"], "v2": e2["v"], "agl1": e1["agl"], "agl2": e2["agl"],
        "sweep1": e1["sweep"], "sweep2": e2["sweep"],
        "offset_m": sc["offset_m"], "side": sc["side"],
        "search_bbox": bbox, "variants": variants, "silence_ok": True,
        # 诊断：按配置里的范围，真值能不能通过漏斗 ⑤（不能通过的题，搜索注定找不到）
        "funnel_ok": box_ok,
        "funnel_ok_by_variant": {v: (band_ok if v == "band" else box_ok) for v in variants},
        "model_rms_hz": [float(m) for m in misfit],
        "offset_err_s": float(offset_err),
        "fit": fits, "trace": traces,
    }
    with open(os.path.join(case_dir, "truth.json"), "w") as fh:
        json.dump(truth, fh, ensure_ascii=False, indent=2)
    return truth


def _config_header(name: str, variant: str) -> str:
    rule = ("速度–斜距山谷（gate = \"band\"，山谷在 event*_fit.json 里）" if variant == "band"
            else "docs/03 第 6 步的放宽规则（v_range × d_range）")
    return (f"# 合成基准题目 {name}（{variant} 版），由 dopgeo bench make 生成。\n"
            f"# 运行：dopgeo search-pair <这个文件>；判卷：dopgeo bench score <基准目录>\n"
            f"# 事件参数来自对描线的拟合 + {rule}；配置里不含答案（只有日期）。\n\n")


def stage_sampler(sampler, folder):
    """只把抽样池与航迹库中的大列写入临时目录，每个工作进程独立维护计数器。"""
    state = stage_columns(sampler, folder)
    state.store = stage_columns(sampler.store, folder)
    return state


def open_sampler(state):
    sampler = open_columns(state)
    sampler.store = open_columns(state.store)
    sampler.stats = {}
    return sampler


# 仅在 spawn 工作进程里设置。主进程串行运行时显式传参，多个批次不会共享状态。
_worker_state = None


def _init_bench(state):
    global _worker_state
    _worker_state = dict(state, sampler=open_sampler(state["sampler"]))


def _make_one(k: int, *, state=None):
    """按 (seed, k) 出题，统计只随这一题返回，主进程按题号合并。"""
    m = _worker_state if state is None else state
    sampler, p = copy.copy(m["sampler"]), m["p"]
    sampler.stats = {}
    tc = time.time()
    rng = np.random.default_rng([p.seed, k])
    tr = None
    for _ in range(p.max_tries):
        sc = sampler.sample(rng)
        if sc is None:
            continue
        tr = make_case(k, sc, sampler, m["template"], m["out_dir"], m["parquet"], rng, p, m["dem_flat"],
                       m["workers"])
        if tr is not None:
            break
        sampler._count("reject_maneuver")   # 合格场景，但曲线不像"飞过"
    return k, tr, sampler.stats, time.time() - tc


def make_bench(parquet: str, out_dir: str, p: BenchParams, template_path: str, *, config_parquet: str | None = None,
               dem_cache: str | None = None, dem_flat: float | None = None, sample_bbox=None, t_range=None,
               workers: int | None = None, jobs: int = 1, log=print) -> dict:
    """生成整套基准。题号 k 的随机数只由 (seed, k) 决定：同一份数据上重跑，每道题都一模一样。

    jobs：同时出几道题。独立启动工作进程，共享只读大数组。每道题只依赖 (seed, k)，所以并行和串行出的题逐字节相同；
    选中的永远是"题号从小到大前 n 道合格的题"。

    sample_bbox / t_range：只在这个范围 / 时间段里出题（同时只读这附近的航班，省内存）；
    写进配置的仍是 config_parquet（默认 = parquet），搜索时读全量数据。
    """
    from .pipeline import build_search_config

    if type(jobs) is not int or jobs < 1:
        raise ValueError("出题进程数应为正整数")
    t_start = time.time()
    template = load_toml(template_path)
    scfg = build_search_config(template.get("search", {}))
    scfg.obs_height_m = p.obs_height_m

    # 地形：判断飞机离地高度用搜索阶段的 zoom；听者海拔（"真实地面"）用模板里最细的 zoom
    dcfg = template.get("dem", {})
    if dem_flat is not None or "flat_m" in dcfg:
        dem_c = dem_t = FlatDEM(float(dem_flat if dem_flat is not None else dcfg["flat_m"]))
    else:
        cache = dem_cache or dcfg.get("cache", "data/dem_cache")
        dem_c = DEM(cache, zoom=int(dcfg.get("zoom", 10)))
        zt = int(dcfg.get("zoom_refine", dem_c.zoom))
        dem_t = DEM(cache, zoom=zt) if zt != dem_c.zoom else dem_c

    t_min = t_max = None
    if t_range is not None:
        t_min = t_range[0] - p.rec_lead_range[1] - 900.0
        t_max = t_range[1] + p.dt_range[1] + p.rec_tail_s + 900.0
    load_bbox = None
    if sample_bbox is not None:
        la0, la1, lo0, lo1 = sample_bbox
        m = p.region_edge_deg
        k_lon = m / max(math.cos(math.radians(max(abs(la0), abs(la1)))), 0.2)
        load_bbox = [la0 - m, la1 + m, lo0 - k_lon, lo1 + k_lon]
    t0 = time.time()
    store = FlightStore(parquet, t_min=t_min, t_max=t_max, bbox=load_bbox)
    log(f"读取航班数据：{len(store):,} 架飞机，{len(store.t):,} 个点（{time.time() - t0:.0f}s）")
    sampler = Sampler(store, dem_c, dem_t, scfg, p, sample_bbox=sample_bbox, t_range=t_range)
    log(f"飞机 A 的抽样池：{len(sampler.cand):,} 个点"
        f"（发动机 {p.engines}、地速 {p.gs_range[0]:g}–{p.gs_range[1]:g} m/s）")

    os.makedirs(out_dir, exist_ok=True)
    cases, failed, case_s = [], [], []
    max_k = p.n + max(5, p.n)  # 个别题号抽不到合格场景时顺延，最多多试这么多个题号
    state = dict(sampler=sampler, template=template, out_dir=out_dir, parquet=config_parquet or parquet, p=p,
                 dem_flat=dem_flat, workers=workers)
    k_next = 0
    jobs = min(jobs, p.n)
    with ExitStack() as stack:
        if jobs > 1:
            folder = stack.enter_context(TemporaryDirectory(prefix="dopgeo-bench-"))
            state["sampler"] = stage_sampler(sampler, folder)
            pool = stack.enter_context(ProcessPoolExecutor(
                jobs, mp_context=mp.get_context("spawn"), initializer=_init_bench, initargs=(state,)
            ))
            run = partial(pool.map, _make_one)
        else:
            run = partial(map, partial(_make_one, state=state))
        while len(cases) < p.n and k_next < max_k:
            # 只生成还缺的题，按题号顺序收集，失败后顺延补题。
            want = p.n - len(cases) if jobs > 1 else 1
            ks = range(k_next, min(max_k, k_next + want))
            k_next = ks.stop
            for k, tr, delta, dt in run(ks):
                for key, v in delta.items():
                    sampler.stats[key] = sampler.stats.get(key, 0) + v
                if tr is None:
                    log(f"  case_{k:03d}：{p.max_tries} 次抽样都不合格，跳过")
                    failed.append(k)
                    continue
                case_s.append(dt)
                cases.append({"case": tr["case"], "icao1": tr["icao1"], "icao2": tr["icao2"],
                              "d1": round(tr["d1"]), "d2": round(tr["d2"]), "dt_s": round(tr["dt_s"], 1),
                              "funnel_ok": tr["funnel_ok"], "funnel_ok_by_variant": tr["funnel_ok_by_variant"],
                              "variants": tr["variants"]})
                log(f"  {tr['case']}：{tr['icao1']} {tr['type1']} → {tr['icao2']} {tr['type2']}，"
                    f"斜距 {tr['d1'] / 1000:.1f} / {tr['d2'] / 1000:.1f} km，间隔 {tr['dt_s']:.0f} s，"
                    f"录音 {tr['rec_duration_s'] / 60:.1f} 分钟，"
                    + "".join(f"⚠️ {v} 漏斗漏掉真值，" for v, ok in tr["funnel_ok_by_variant"].items() if not ok)
                    + f"{dt:.1f}s")

    st = dict(sampler.stats)
    checked = st.get("silence_checked", 0)
    manifest = {
        "params": asdict(p), "parquet": parquet, "config_parquet": config_parquet or parquet,
        "template": template_path, "sample_bbox": sample_bbox, "t_range": t_range,
        "n_made": len(cases), "failed_case_indices": failed, "sampling": st,
        "silence_rejection_rate": (st.get("reject_silence", 0) / checked) if checked else None,
        "elapsed_s": round(time.time() - t_start, 1),
        "mean_case_s": round(float(np.mean(case_s)), 2) if case_s else None,
        "dopgeo_git_rev": recorded_revision(), "cases": cases,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    for var, fname in (("bbox", "configs.txt"), ("band", "configs_band.txt"), ("conus", "configs_conus.txt")):
        paths = [os.path.join(out_dir, c["case"], c["variants"][var]) for c in cases if var in c["variants"]]
        with open(os.path.join(out_dir, fname), "w") as fh:
            fh.write("".join(f"{q}\n" for q in paths))
    rate = manifest["silence_rejection_rate"]
    log(f"完成 {len(cases)} 道题（{manifest['elapsed_s']:.0f}s）；抽样 {st.get('attempts', 0)} 次，"
        f"静音过滤拒掉 {st.get('reject_silence', 0)}/{checked}"
        + (f"（{rate:.0%}）" if rate is not None else "") + f" → {out_dir}")
    return manifest


# ---------------------------------------------------------------------------
# 判卷
# ---------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """比例 k/n 的 Wilson 95% 置信区间（小样本时比"p ± 1.96·标准误"靠谱）。"""
    if n <= 0:
        return float("nan"), float("nan")
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def _truth_in_ci(conf_path: str, truth: dict, best_lat: float, best_lon: float) -> tuple[bool | None, float]:
    """真值所在格子是否在 95% 区域里。返回 (是否在内, 真值到最近格点的距离 m)。

    confidence.parquet 的 x/y 是相对最优点（= summary 的 best_lat/best_lon）的东/北偏移。
    真值在计算网格以外 → 算"不在区域内"。
    """
    ci = pd.read_parquet(conf_path)
    if ci.empty or "inside95" not in ci:
        return None, float("nan")
    if {"x", "y"} <= set(ci.columns):
        tx, ty = to_local(truth["lat"], truth["lon"], best_lat, best_lon)
        tx, ty = float(tx), float(ty)
        d2 = (ci["x"].to_numpy() - tx) ** 2 + (ci["y"].to_numpy() - ty) ** 2
        j = int(np.argmin(d2))
        xs = np.unique(ci["x"].to_numpy())
        step = float(np.min(np.diff(xs))) if len(xs) > 1 else 0.0
        outside = (abs(tx) > np.abs(ci["x"]).max() + step / 2) or (abs(ty) > np.abs(ci["y"]).max() + step / 2)
        dist = float(np.sqrt(d2[j]))
    else:
        d = haversine_m(ci["lat"].to_numpy(), ci["lon"].to_numpy(), truth["lat"], truth["lon"])
        j = int(np.argmin(d))
        dist, outside = float(d[j]), False
    return (False if outside else bool(ci["inside95"].iloc[j])), dist


def _out_dir_of(case_dir: str, cfg_name: str, default_out: str) -> str:
    """配置里写的输出目录（相对运行命令的目录）；基准文件夹被挪过位置时退回 <题目>/<默认名>。"""
    try:
        d = load_toml(os.path.join(case_dir, cfg_name)).get("output", {}).get("dir")
    except FileNotFoundError:
        d = None
    if d and os.path.exists(os.path.join(d, "summary.json")):
        return d
    return os.path.join(case_dir, default_out)


def score_case(case_dir: str, truth: dict, variant: str, cfg_name: str) -> dict:
    """一道题的一个版本（bbox / conus）的判卷结果。"""
    out = _out_dir_of(case_dir, cfg_name, "out" if variant == "bbox" else f"out_{variant}")
    row = {"case": truth["case"], "variant": variant, "status": "missing",
           "d1": truth["d1"], "d2": truth["d2"], "dt_s": truth["dt_s"], "v1": truth["v1"], "v2": truth["v2"],
           "c_true": truth["c"],
           "funnel_ok": truth.get("funnel_ok_by_variant", {}).get(variant, truth.get("funnel_ok")),
           "model_rms_hz": max(truth.get("model_rms_hz") or [float("nan")])}
    sp = os.path.join(out, "summary.json")
    if not os.path.exists(sp):
        return row
    with open(sp) as fh:
        s = json.load(fh)
    if "best_lat" not in s:
        row.update(status="no_candidates", top1=False)
        return row
    row["status"] = "ok"
    row["top1"] = (str(s.get("icao1", "")).lower(), str(s.get("icao2", "")).lower()) == \
        (str(truth["icao1"]).lower(), str(truth["icao2"]).lower())
    row["err_m"] = float(haversine_m(s["best_lat"], s["best_lon"], truth["lat"], truth["lon"]))
    row["runner_up_ratio"] = s.get("runner_up_ratio")
    row["rms_hz"] = s.get("rms_hz")
    if s.get("recording_start_unix") is not None:
        row["rec_start_err_s"] = float(s["recording_start_unix"]) - float(truth["rec_start_unix"])
    if s.get("c_fit") is not None:
        row["c_fit"] = float(s["c_fit"])
        row["c_err"] = float(s["c_fit"]) - float(truth["c"])
    ci = s.get("confidence95") or {}
    row["ci_area_m2"] = ci.get("area_m2")
    cp = os.path.join(out, "confidence.parquet")
    if os.path.exists(cp):
        row["in_ci95"], row["ci_truth_cell_m"] = _truth_in_ci(cp, truth, s["best_lat"], s["best_lon"])
    bp = os.path.join(out, "best_per_pair.csv")
    if os.path.exists(bp):
        best = pd.read_csv(bp, usecols=["icao1", "icao2"], dtype=str)
        hit = np.flatnonzero((best["icao1"].str.lower() == str(truth["icao1"]).lower())
                             & (best["icao2"].str.lower() == str(truth["icao2"]).lower()))
        row["n_pairs"] = len(best)
        row["truth_rank"] = int(hit[0]) + 1 if len(hit) else None
    return row


def _flag(s: pd.Series) -> pd.Series:
    """真/假/缺失混在一起的列 → 布尔列（缺失算假）。"""
    return s.map(lambda v: isinstance(v, (bool, np.bool_)) and bool(v)).astype(bool)


def _q(s: pd.Series, q: float) -> float:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(np.quantile(s, q)) if len(s) else float("nan")


def aggregate(df: pd.DataFrame) -> dict:
    """一组判卷结果（同一个版本）的汇总指标。"""
    ran = df[df["status"] != "missing"]
    n = len(ran)
    top1 = _flag(ran["top1"]) if "top1" in ran else pd.Series(False, index=ran.index)
    k1 = int(top1.sum())
    out = {"n_cases": len(df), "n_ran": n, "n_missing": int((df["status"] == "missing").sum()),
           "top1": k1, "top1_rate": k1 / n if n else float("nan")}
    out["top1_ci95"] = list(wilson(k1, n))
    err = ran["err_m"] if "err_m" in ran else pd.Series(dtype=float)
    out["err_median_m"], out["err_p90_m"] = _q(err, 0.5), _q(err, 0.9)
    out["err_median_m_top1"], out["err_p90_m_top1"] = _q(err[top1], 0.5), _q(err[top1], 0.9)
    if "in_ci95" in ran:
        has = ran["in_ci95"].map(lambda v: isinstance(v, (bool, np.bool_))).astype(bool)
        inside = _flag(ran["in_ci95"])
        for tag, m in (("", has), ("_top1", has & top1)):
            kk, nn = int((inside & m).sum()), int(m.sum())
            out[f"ci_coverage{tag}"] = kk / nn if nn else float("nan")
            out[f"ci_coverage{tag}_n"] = nn
            out[f"ci_coverage{tag}_ci95"] = list(wilson(kk, nn))
    if "truth_rank" in ran:
        rk = pd.to_numeric(ran["truth_rank"], errors="coerce")
        out["truth_rank_median"], out["truth_rank_p90"] = _q(rk, 0.5), _q(rk, 0.9)
        out["truth_missing_from_ranking"] = int(rk.isna().sum())
    for col, key in (("runner_up_ratio", "runner_up_ratio_median"), ("rec_start_err_s", "rec_start_abs_err_median_s"),
                     ("c_err", "c_abs_err_median")):
        if col in ran:
            v = pd.to_numeric(ran[col], errors="coerce")
            out[key] = _q(v.abs() if col != "runner_up_ratio" else v, 0.5)
    if "funnel_ok" in df:
        out["funnel_ok_cases"] = int(_flag(df["funnel_ok"]).sum())
    return out


def _fmt(v, nd=1) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "✓" if v else "✗"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{v:.{nd}f}"


def _pct(v):
    return None if v is None else 100.0 * v


def _metrics_md(name: str, agg: dict, df: pd.DataFrame, manifest: dict | None) -> str:
    L = [f"# 合成基准判卷：{name}", ""]
    if manifest:
        pr = manifest.get("params", {})
        L += [f"- 题目：{manifest.get('n_made')} 道，seed {pr.get('seed')}，描线 {pr.get('trace_mode')}"
              f"（σ = {pr.get('sigma_hz')} Hz），SNR {pr.get('snr_db')} dB，声速 {pr.get('c_range')}，"
              f"bbox 半宽 {pr.get('region_deg')}°",
              f"- 出题时静音过滤拒绝率：{_fmt(_pct(manifest.get('silence_rejection_rate')))}%", ""]
    for var, a in agg.items():
        t1 = a["top1_ci95"]
        L += [f"## 版本：{var}", "", "| 指标 | 值 |", "|---|---|",
              f"| 题数（已跑 / 总数） | {a['n_ran']} / {a['n_cases']} |",
              f"| Top-1 正确率（飞机对完全对上） | {a['top1']}/{a['n_ran']} = {_fmt(a['top1_rate'] * 100)}%"
              f"（Wilson 95%：{_fmt(t1[0] * 100)}–{_fmt(t1[1] * 100)}%） |",
              f"| 定位误差 中位数 / 90 分位（全部） | {_fmt(a['err_median_m'], 0)} / {_fmt(a['err_p90_m'], 0)} m |",
              f"| 定位误差 中位数 / 90 分位（Top-1 正确的） | {_fmt(a['err_median_m_top1'], 0)} / "
              f"{_fmt(a['err_p90_m_top1'], 0)} m |"]
        for tag, label in (("", "全部有置信区域的"), ("_top1", "Top-1 正确的")):
            if f"ci_coverage{tag}" in a:
                ci = a[f"ci_coverage{tag}_ci95"]
                L.append(f"| 95% 区域覆盖率（{label}，理想 95%） | {_fmt(a[f'ci_coverage{tag}'] * 100)}%"
                         f"（n={a[f'ci_coverage{tag}_n']}，Wilson 95%：{_fmt(ci[0] * 100)}–{_fmt(ci[1] * 100)}%） |")
        if "truth_rank_median" in a:
            L.append(f"| 真值排名 中位数 / 90 分位（best_per_pair，细化前） | {_fmt(a['truth_rank_median'], 0)} / "
                     f"{_fmt(a['truth_rank_p90'], 0)}；没进排名 {a['truth_missing_from_ranking']} 题 |")
        for key, label, nd in (("runner_up_ratio_median", "区分度（第二名/第一名）中位数", 2),
                               ("rec_start_abs_err_median_s", "录音开始时间 |误差| 中位数（s）", 2),
                               ("c_abs_err_median", "声速 |误差| 中位数（m/s）", 2)):
            if key in a:
                L.append(f"| {label} | {_fmt(a[key], nd)} |")
        if "funnel_ok_cases" in a:
            L.append(f"| 拟合范围包含真值的题（理论上搜得到） | {a['funnel_ok_cases']} / {a['n_cases']} |")
        L.append("")
    L += ["## 每道题", "",
          "| 题 | 版本 | 状态 | Top-1 | 误差 m | 在 95% 区域 | 真值排名 | 区分度 | 录音开始误差 s | 声速误差 "
          "| d1/d2 km |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.to_dict("records"):
        L.append(f"| {r['case']} | {r['variant']} | {r['status']} | {_fmt(r.get('top1'))} "
                 f"| {_fmt(r.get('err_m'), 0)} | "
                 f"{_fmt(r.get('in_ci95'))} | {_fmt(r.get('truth_rank'))} | {_fmt(r.get('runner_up_ratio'), 2)} | "
                 f"{_fmt(r.get('rec_start_err_s'), 2)} | {_fmt(r.get('c_err'), 2)} | "
                 f"{r['d1'] / 1000:.1f}/{r['d2'] / 1000:.1f} |")
    L.append("")
    return "\n".join(L)


def score_bench(bench_dir: str, log=print) -> tuple[pd.DataFrame, dict]:
    """读每道题的 truth.json 和搜索输出，写 metrics.csv（每题一行）和 metrics.md（汇总 + 明细）。"""
    rows = []
    for name in sorted(os.listdir(bench_dir)):
        case_dir = os.path.join(bench_dir, name)
        tp = os.path.join(case_dir, "truth.json")
        if not os.path.isfile(tp):
            continue
        with open(tp) as fh:
            truth = json.load(fh)
        for var, cfg_name in truth.get("variants", {"bbox": "config.toml"}).items():
            rows.append(score_case(case_dir, truth, var, cfg_name))
    if not rows:
        raise FileNotFoundError(f"{bench_dir} 里没有题目（找不到 */truth.json）")
    df = pd.DataFrame(rows)
    agg = {var: aggregate(g) for var, g in df.groupby("variant", sort=False)}
    manifest = None
    mp = os.path.join(bench_dir, "manifest.json")
    if os.path.exists(mp):
        with open(mp) as fh:
            manifest = json.load(fh)
    df.to_csv(os.path.join(bench_dir, "metrics.csv"), index=False)
    with open(os.path.join(bench_dir, "metrics.md"), "w") as fh:
        fh.write(_metrics_md(os.path.basename(os.path.normpath(bench_dir)), agg, df, manifest))
    with open(os.path.join(bench_dir, "metrics.json"), "w") as fh:
        json.dump(agg, fh, ensure_ascii=False, indent=2)
    for var, a in agg.items():
        cov = a.get("ci_coverage_top1")
        log(f"[{var}] 已跑 {a['n_ran']}/{a['n_cases']}：Top-1 {a['top1']}/{a['n_ran']}，"
            f"误差中位数 {_fmt(a['err_median_m'], 0)} m（90 分位 {_fmt(a['err_p90_m'], 0)} m），"
            f"95% 区域覆盖率（Top-1 正确的）{_fmt(cov * 100 if cov is not None else None)}%")
    log(f"→ {os.path.join(bench_dir, 'metrics.csv')}、metrics.md")
    return df, agg
