"""搜索主流程：从"全美国"一步步缩小到"一个点"。

漏斗（和视频完全对应）：

  ① 机型过滤：剔除已知喷气机（保留活塞、涡桨、未知机型）
  ② 速度过滤：飞机地速要落在多普勒曲线测出的速度范围内
  ③ 航班配对：事件 1 的飞机和事件 2 的飞机，时间差 ≈ 920 秒，且两者相距不太远
     （用"时空 KD 树"在全美几千万个点里一次性找出所有可能的配对）
  ④ 斜距布点：沿事件 1 飞机的航迹两侧，在"斜距符合测量范围"的位置铺 200 米网格候选点
  ⑤ 精确时间差过滤：对每个候选点精确计算两架飞机的"延迟 CPA 时刻"，差值必须 ≈ 920 秒，
     同时 CPA 斜距、CPA 时的速度都要符合测量
  ⑥ 静音过滤：两个事件之间，候选点附近不能有别的飞机近距离飞过（否则录音里应该听得到）
  ⑦ 精确物理建模 + 锁定打分：用真实航迹 + 推迟时间算出每个候选点"应该听到"的曲线，
     和频谱图比对打分
  ⑧ 加密细化：对得分最高的几组航班，在最佳点周围用 50 米网格重新打分，画热力图
  ⑨ 高精度收尾：连续优化（位置 + 声速）+ 95% 置信区域

计算后端（`[search] backend`，见 backend.py）：
  - CPU：①–⑥ 和 ⑦ 在独立的 CPU 工作进程里逐组完成。
  - GPU：进程池只做 ①–⑥ 的过滤，把每组的"打分任务"交回主进程；主进程攒够一大批后在 GPU 上一次打完分。
    ⑧ 细化、⑨ 置信区域也是所有任务攒成一批算；⑨ 连续优化让各对航班的 Nelder-Mead 在线程里"齐步走"，
    每一步的目标函数值攒成一批在 GPU 上算。GPU 只在主进程里用。CPU 工作进程独立启动，以只读映射共享大数组。
  打分的数值算法两边完全相同（engine.py），GPU 内核和 NumPy 逐步对应（gpu_engine.py）。
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import engine, worker_arrays
from .backend import CPU
from .doppler import delayed_cpa
from .engine import ScoreJob, Track
from .geo import EARTH_R, from_local, haversine_m, snap_to_grid, to_local
from .score import EventSpec, ScoreGrid
from .single import Candidates, score_single
from .store import FlightStore


@dataclass
class SearchConfig:
    c: float = 343.0                  # 声速
    grid_m: float = 200.0             # 候选点网格间距
    offset_tol_s: float = 8.0         # 两事件时间差的容差（秒）
    join_step_s: float = 4.0          # 配对粗筛时的抽样步长
    exclude_engines: str = "J"        # 剔除的发动机类型
    obs_height_m: float = 2.0         # 听者（麦克风）离地高度
    silence: bool = True
    silence_radius_m: float = 2000.0  # 静音过滤：这个斜距以内飞过的飞机"一定听得到"
    silence_margin_s: float = 120.0   # 事件前后这么多秒内不算（事件本身的声音持续 1–2 分钟）
    silence_max_agl_m: float = 3000.0 # 只考虑离地这么高以下的飞机
    score_grid: ScoreGrid = field(default_factory=ScoreGrid)          # 精细打分的扫描设置
    coarse_grid: ScoreGrid = field(default_factory=lambda: ScoreGrid(dt_step=1.0, fs_max=0.05, fs_step=0.01))
    fine_top_n: int = 40              # 每组只对粗打分最高的这么多个点做精细打分；0 = 全部精细打分（高精度模式）
    # 并行进程数。默认最多 3 个：16 GB 内存的笔记本上开太多会把内存吃满导致系统卡死。
    workers: int = min(3, max(1, (os.cpu_count() or 2) // 3))
    nice: int = 10                    # 子进程降低优先级，不抢界面的 CPU
    single_dt_max: float = 15.0       # 单事件搜索、时间只知道大概时，曲线允许滑动的秒数
    single_keep_coarse: bool = False  # 单事件搜索：没进精细打分的候选点也写进 candidates.parquet（只有 rms_coarse），
                                      # 多个事件合并（dopgeo combine-single）时要用到每一格的误差
    group_max_span_s: float = 240.0   # 配对组最长时间跨度（秒）。机场附近盘旋的飞机会形成半小时长的组，
                                      # 单个组算十几分钟、拖住整个并行；切成小段后各进程负载均衡（结果不变）
    backend: str = "auto"             # 计算后端："auto"（有 GPU 就用）/"cpu"/"gpu"，见 backend.py
    gpu_batch_points: int = 262_144   # GPU 模式下攒够这么多候选点再一起打分（越大越省调度开销，显存按块控制）


def _ecef_km(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    r = EARTH_R / 1000
    return np.c_[r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)]


# ---------------------------------------------------------------------------
# ①②③ 航班配对
# ---------------------------------------------------------------------------

def find_pairs(store: FlightStore, ev1: EventSpec, ev2: EventSpec, cfg: SearchConfig,
               log=print) -> pd.DataFrame:
    delta = ev2.t_cpa - ev1.t_cpa
    keep_ac = np.array([e not in cfg.exclude_engines for e in store.engine])
    log(f"① 机型过滤：{len(store)} 架飞机中保留 {keep_ac.sum()} 架（剔除已知喷气机）")
    gs_any = (min(ev1.v_range[0], ev2.v_range[0]), max(ev1.v_range[1], ev2.v_range[1]))
    S = store.samples(cfg.join_step_s, keep_ac, gs_range=gs_any)
    m1 = ev1.v_ok(S.gs)
    m2 = ev2.v_ok(S.gs)
    A, B = S.mask(m1), S.mask(m2)
    del S
    log(f"② 速度过滤：事件1 候选采样点 {len(A):,}，事件2 候选采样点 {len(B):,}"
        f"（每 {cfg.join_step_s:g} 秒一个点）")

    c = cfg.c
    R_km = (ev1.d_range[1] + ev2.d_range[1]) / 1000 + 0.5
    lo = delta - cfg.offset_tol_s - ev2.d_range[1] / c + ev1.d_range[0] / c - cfg.join_step_s
    hi = delta + cfg.offset_tol_s - ev2.d_range[0] / c + ev1.d_range[1] / c + cfg.join_step_s
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    k = R_km / half
    if len(A) == 0 or len(B) == 0:
        return pd.DataFrame(columns=["ac1", "ac2", "t1", "t2"])
    t_ref = float(min(A.t.min(), B.t.min()))
    tree = cKDTree(np.c_[_ecef_km(B.lat, B.lon), (B.t - t_ref) * k])
    QA = np.c_[_ecef_km(A.lat, A.lon), (A.t - t_ref + mid) * k]
    slack = cfg.offset_tol_s + cfg.join_step_s
    ia_all, ib_all = [], []
    # 分块查询，并且每块当场收紧、只留下通过的组合。query_ball_point 返回 Python 列表（每个匹配约 36 字节），
    # 矩形漏斗在繁忙地区一块就能有上亿个粗匹配：以前先把所有块攒齐再收紧，50 GB 内存的机器会被 OOM 杀掉。
    chunk = 20_000
    for s in range(0, len(QA), chunk):
        res = tree.query_ball_point(QA[s:s + chunk], r=R_km, p=np.inf, workers=cfg.workers)
        lens = np.fromiter((len(r) for r in res), np.int64, len(res))
        if lens.sum() == 0:
            continue
        ia = np.repeat(np.arange(s, s + len(res)), lens)
        ib = np.concatenate([np.asarray(r, np.int64) for r in res if len(r)])
        del res
        dt = B.t[ib] - A.t[ia]
        dist = haversine_m(A.lat[ia], A.lon[ia], B.lat[ib], B.lon[ib])
        # 逐对收紧：KD 树用的是所有速度下最宽的斜距范围；每一对按两架飞机各自的地速查允许的斜距
        # （矩形漏斗时和上面完全一样；山谷漏斗时慢飞机只允许近，范围窄很多）
        a_lo, a_hi = ev1.d_bounds(A.gs[ia])
        b_lo, b_hi = ev2.d_bounds(B.gs[ib])
        ok = ((dt >= delta - slack - b_hi / c + a_lo / c) & (dt <= delta + slack - b_lo / c + a_hi / c)
              & (dist <= a_hi + b_hi + 500.0))
        ia_all.append(ia[ok])
        ib_all.append(ib[ok])
    if not ia_all:
        return pd.DataFrame(columns=["ac1", "ac2", "t1", "t2"])
    ia, ib = np.concatenate(ia_all), np.concatenate(ib_all)
    df = pd.DataFrame({"ac1": A.ac[ia], "ac2": B.ac[ib], "t1": A.t[ia], "t2": B.t[ib]})
    log(f"③ 航班配对：找到 {len(df):,} 个（事件1采样点, 事件2采样点）组合，"
        f"涉及 {df[['ac1', 'ac2']].drop_duplicates().shape[0]:,} 对飞机")
    return df


def group_pairs(df: pd.DataFrame, gap_s: float = 60.0, max_span_s: float | None = None) -> pd.DataFrame:
    """把同一对飞机、时间上连续的配对合并成一个"组"。

    max_span_s：组的最长时间跨度。超过就切成几段（每段单独布点打分）。
    相邻两段在边界附近会重复布到同一个格点，最后按 (ac1, ac2, row, col) 去重，所以不会漏点也不会重复计分。
    """
    if df.empty:
        return pd.DataFrame(columns=["ac1", "ac2", "t1min", "t1max", "t2min", "t2max"])
    df = df.sort_values(["ac1", "ac2", "t1"]).reset_index(drop=True)
    new = (df.ac1.diff() != 0) | (df.ac2.diff() != 0) | (df.t1.diff() > gap_s)
    gid = np.cumsum(new.to_numpy()) - 1
    if max_span_s:
        start = df.t1.groupby(gid).transform("min").to_numpy()
        sub = np.floor((df.t1.to_numpy() - start) / max_span_s).astype(np.int64)
        key = gid.astype(np.int64) * 1_000_000 + sub
        gid = np.unique(key, return_inverse=True)[1]
    g = df.groupby(gid).agg(ac1=("ac1", "first"), ac2=("ac2", "first"), t1min=("t1", "min"),
                            t1max=("t1", "max"), t2min=("t2", "min"), t2max=("t2", "max"))
    return g.reset_index(drop=True)


# ---------------------------------------------------------------------------
# ④⑤⑥⑦ 每个组：布点、精确过滤、静音过滤、建模打分
# ---------------------------------------------------------------------------

_G: dict = {}  # 每个进程独立绑定本次搜索的状态，数值大列采用只读映射


def _leg_xyz(L, lat0, lon0):
    x, y = to_local(L.lat, L.lon, lat0, lon0)
    return np.c_[x, y, L.alt_m], np.c_[L.ve, L.vn, L.vu]


# ---------------------------------------------------------------------------
# 打分（⑦⑧⑨ 共用；算法在 engine.py，CPU / GPU 两个实现）
# ---------------------------------------------------------------------------

_PLANS: dict = {}  # 扫描设置 + 事件 → engine.ScorePlan 的缓存（_init_globals 时清空）


def _plan(ev1: EventSpec, ev2: EventSpec, sg: ScoreGrid, a1: float, coarse: bool) -> engine.ScorePlan:
    """取当前事件/扫描设置下的打分"时刻表"（和候选点无关的常量，GPU 上只上传一次）。"""
    scorers = _G["scorers_coarse"] if coarse else _G["scorers"]
    tracers = None if coarse else _G.get("tracers")
    objs = (ev1, ev2, scorers, tracers, *scorers.values(), *(tracers or {}).values())
    key = (coarse, sg.dt_max, sg.dt_step, sg.fs_max, sg.fs_step, float(a1), float(ev1.f0), float(ev2.f0),
           tuple(id(o) for o in objs))
    hit = _PLANS.get(key)
    if hit is None:
        # 缓存里同时留住这些对象的引用：它们活着，id 就不会被别的对象复用
        hit = _PLANS[key] = (objs, engine.make_plan(ev1, ev2, sg, a1, scorers, tracers))
    return hit[1]


def _backend():
    """本进程打分用的后端（None = CPU）。

    GPU 仅由配置它的主进程使用。工作进程只接收 CPU 状态，不继承 CUDA 上下文。
    """
    b = _G.get("backend")
    if b is not None and b.is_gpu and os.getpid() == _G.get("_pid"):
        return b
    return None


def _score(jobs: list[ScoreJob], ev1, ev2, cfg, a1, coarse: bool = False) -> list[dict]:
    """给一批打分任务打分（扫描设置取自 cfg.score_grid / cfg.coarse_grid，声速在每个任务里）。"""
    sg: ScoreGrid = cfg.coarse_grid if coarse else cfg.score_grid
    return engine.score_jobs(jobs, _plan(ev1, ev2, sg, a1, coarse), _backend())


def _job(L1, L2, E: dict, c: float, sel=None) -> ScoreJob:
    """由 _evaluate_points 的结果建打分任务（sel：只取其中一部分点）。"""
    obs, T1 = (E["obs"], E["T1"]) if sel is None else (E["obs"][sel], E["T1"][sel])
    return ScoreJob((Track(L1.t, E["P1"], E["V1"]), Track(L2.t, E["P2"], E["V2"])), obs, T1, c)


def score_points(L1, L2, obs, T1, ev1, ev2, cfg, a1, coarse: bool = False):
    """锁定打分（combined locked scoring）。返回 dict of arrays (M,)。

    L1/L2 是两架飞机的 (位置, 速度) 数组，航迹时刻取 _G["traj_t"]（旧接口，保留给外部脚本；
    包内部直接建 engine.ScoreJob，不再改全局变量）。

    coarse=True 时用粗网格（δ 步长 1 秒、f0 步长 1%、频率容差 ±3 格），快约 30 倍，用于初筛。

    两种模式：
    - 没有描线：亮度打分。事件 1 在 (δ, f0 比例) 网格上取最亮，事件 2 锁定同一个 δ。
    - 有描线（精细打分时）：描线误差打分。事件 1 在 δ 网格上取误差最小，事件 2 锁定同一个 δ；
      f0 比例用最小二乘闭式解。亮度只在选中的 δ 上算一次，作为参考指标（不参与排名）。
    """
    tt = _G["traj_t"]
    job = ScoreJob((Track(tt["e1"], *L1), Track(tt["e2"], *L2)), obs, T1, cfg.c)
    return _score([job], ev1, ev2, cfg, a1, coarse)[0]


def _near_mask(cx, cy, qx, qy, thr: float) -> np.ndarray:
    """每个点 (cx, cy) 到折线点集 (qx, qy) 的最近距离是否 ≤ thr。

    判定和逐对算 np.hypot 再取最小值完全相同：先用 KD 树求最近距离（和 hypot 只差 1e-15 量级的舍入），
    离阈值 1 微米以内的少数点再用 hypot 精确判定。以前是 (点数 × 航迹点数) 的 hypot 大矩阵，占布点时间的大头。
    """
    near = np.zeros(len(cx), bool)
    if len(cx) == 0 or len(qx) == 0:
        return near
    eps = 1e-6
    d, _ = cKDTree(np.c_[qx, qy]).query(np.c_[cx, cy], k=1, distance_upper_bound=thr + 1.0)
    near[d <= thr - eps] = True
    amb = np.flatnonzero((d > thr - eps) & (d <= thr + eps))
    if len(amb):
        dd = np.hypot(cx[amb, None] - qx[None, :], cy[amb, None] - qy[None, :])
        near[amb] = dd.min(1) <= thr
    return near


def _silence_mask(store, obs_lat, obs_lon, obs_z, lat0, lon0, x, y, T1, T2, cfg):
    """静音过滤：返回 True 表示"通过"（两个事件之间没有别的飞机近距离飞过）。

    先去掉"不可能对任何候选点构成违规"的航迹点（离所有候选点的水平距离都超过半径、高度太高、
    时间对不上），剩下的才建 (候选点 × 航迹点) 矩阵。去掉的列在原算法里本来就判为"没问题"，
    其余列的计算不变，所以结果和逐列全算完全相同，只是快了。
    """
    ok = np.ones(len(x), bool)
    if not cfg.silence or len(x) == 0:
        return ok
    t_a = float(T1.min() + cfg.silence_margin_s - 30)
    t_b = float(T2.max() - cfg.silence_margin_s + 5)
    if t_b <= t_a:
        return ok
    lat_c, lon_c = float(np.mean(obs_lat)), float(np.mean(obs_lon))
    rad = float(np.max(haversine_m(obs_lat, obs_lon, lat_c, lon_c))) + cfg.silence_radius_m
    segs = [L for a in store.aircraft_near(t_a, t_b, lat_c, lon_c, rad)
            for L in store.segments(int(a), t_a, t_b)]
    CH = 1000  # 分块：候选点 × 航迹点 的矩阵很大，一次只算 1000 个候选点，控制内存
    R, c, mg = cfg.silence_radius_m, cfg.c, cfg.silence_margin_s
    xmin, xmax, ymin, ymax = float(x.min()), float(x.max()), float(y.min()), float(y.max())
    z_top = float(np.max(obs_z)) + cfg.silence_max_agl_m
    t_lo = float(T1.min()) + mg - R / c - 1.0     # 声音到达时刻 arr < t + R/c，要 > T1 + margin
    t_hi = float(T2.max()) - mg + 1.0             # arr ≥ t，要 < T2 − margin
    for L in segs:
        P, _ = _leg_xyz(L, lat0, lon0)
        # 预筛（留 1 米 / 1 秒余量，保证不会错删）：水平距离到候选点外包矩形 ≤ R、高度够低、时间可能落在窗口里
        hx = np.maximum(np.maximum(xmin - P[:, 0], P[:, 0] - xmax), 0.0)
        hy = np.maximum(np.maximum(ymin - P[:, 1], P[:, 1] - ymax), 0.0)
        keep = (hx * hx + hy * hy <= (R + 1.0) ** 2) & (P[:, 2] < z_top + 1.0) & (L.t > t_lo) & (L.t < t_hi)
        if not keep.any():
            continue
        P, Lt = P[keep], L.t[keep]
        for s in range(0, len(x), CH):
            sl = slice(s, s + CH)
            if not ok[sl].any():
                continue
            dx = P[None, :, 0] - x[sl, None]
            dy = P[None, :, 1] - y[sl, None]
            dz = P[None, :, 2] - obs_z[sl, None]
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            arr = Lt[None, :] + r / cfg.c
            bad = ((r < cfg.silence_radius_m) & (dz < cfg.silence_max_agl_m)
                   & (arr > T1[sl, None] + cfg.silence_margin_s)
                   & (arr < T2[sl, None] - cfg.silence_margin_s))
            ok[sl] &= ~bad.any(1)
    return ok


def _windowed_cpa(L, P, obs, c, win):
    """只在时间窗 win=(t0, t1) 内找最近点（局部 CPA）。

    盘旋/绕圈的飞机在一条长航迹上会多次经过同一个点。如果在整条航迹上找全局最近点，
    可能选到另一圈（时间对不上）而把正确候选误删。限制在配对给出的时间窗里找，就是"这一次经过"的最近点。
    返回 (d, T, i, ok)：i 是在整条航迹上的下标；ok=False 表示最近点落在窗口边缘（真正的最近点在窗外）。
    """
    if win is None:
        k0, k1 = 0, len(L.t)
    else:
        k0 = max(int(np.searchsorted(L.t, win[0])) - 1, 0)
        k1 = min(int(np.searchsorted(L.t, win[1])) + 1, len(L.t))
        if k1 - k0 < 3:
            k0, k1 = 0, len(L.t)
    _, d, T, i = delayed_cpa(L.t[k0:k1], P[k0:k1], obs, c)
    ok = (i > 0) & (i < k1 - k0 - 1)
    return d, T, i + k0, ok


def _evaluate_points(L1, L2, lat0, lon0, cand_lat, cand_lon, ev1, ev2, cfg, check_ranges=True, dem=None,
                     win1=None, win2=None):
    """对一批候选点做 ⑤ 精确 CPA/时间差检查。返回 dict（含通过检查的点）。

    win1/win2：在这个时间窗里找两架飞机的局部最近点（见 _windowed_cpa）；None = 整条航迹。
    """
    dem = dem if dem is not None else _G["dem"]
    delta = ev2.t_cpa - ev1.t_cpa
    x, y = to_local(cand_lat, cand_lon, lat0, lon0)
    elev = dem.elevation(cand_lat, cand_lon)
    z = elev + cfg.obs_height_m
    obs = np.c_[x, y, z]
    P1, V1 = _leg_xyz(L1, lat0, lon0)
    P2, V2 = _leg_xyz(L2, lat0, lon0)
    d1, T1, i1, in1 = _windowed_cpa(L1, P1, obs, cfg.c, win1)
    d2, T2, i2, in2 = _windowed_cpa(L2, P2, obs, cfg.c, win2)
    v1 = L1.gs[i1]
    v2 = L2.gs[i2]
    ok = np.ones(len(x), bool)
    if check_ranges:
        ok &= in1 & in2
        ok &= ev1.vd_ok(v1, d1) & ev2.vd_ok(v2, d2)   # 矩形（v_range × d_range）或山谷（gate = "band"）
        ok &= np.abs((T2 - T1) - delta) <= cfg.offset_tol_s
    return dict(x=x, y=y, z=z, elev=elev, obs=obs, T1=T1, T2=T2, d1=d1, d2=d2, v1=v1, v2=v2,
                ok=ok, P1=P1, V1=V1, P2=P2, V2=V2)


def process_group(g) -> tuple[pd.DataFrame, dict]:
    """处理一个航班配对组，返回通过所有过滤并打完分的候选点。"""
    out, stats, job = _group_funnel(g)
    if job is not None:
        _score_groups([(out, job)])
    return out, stats


def _group_funnel(g) -> tuple[pd.DataFrame, dict, ScoreJob | None]:
    """④⑤⑥：布点、精确过滤、静音过滤。返回 (候选点表, 统计, ⑦ 的打分任务或 None)。

    GPU 模式下进程池只跑这一步，打分任务交回主进程攒成大批次在 GPU 上算。
    """
    store: FlightStore = _G["store"]
    dem = _G["dem"]
    ev1: EventSpec = _G["ev1"]
    ev2: EventSpec = _G["ev2"]
    cfg: SearchConfig = _G["cfg"]
    stats = {"placed": 0, "offset_ok": 0, "silence_ok": 0}
    L1 = store.leg(int(g.ac1), g.t1min - 150, g.t1max + 150, core=(g.t1min, g.t1max))
    L2 = store.leg(int(g.ac2), g.t2min - 150, g.t2max + 150, core=(g.t2min, g.t2max))
    if L1 is None or L2 is None:
        return pd.DataFrame(), stats, None

    # ④ 斜距布点：沿飞机 1 航迹两侧铺点
    sel = (L1.t >= g.t1min - 30) & (L1.t <= g.t1max + 30)
    gs = L1.gs[sel]
    sel_idx = np.flatnonzero(sel)[ev1.v_ok(gs) & (gs > 1)]
    if len(sel_idx) == 0:
        return pd.DataFrame(), stats, None
    lat0, lon0 = float(L1.lat[sel_idx].mean()), float(L1.lon[sel_idx].mean())
    px, py = to_local(L1.lat[sel_idx], L1.lon[sel_idx], lat0, lon0)
    ground = dem.elevation(L1.lat[sel_idx], L1.lon[sel_idx])
    H = L1.alt_m[sel_idx] - ground - cfg.obs_height_m
    dlo, dhi = ev1.d_bounds(L1.gs[sel_idx])   # 山谷模式：每个采样点按自己的地速查允许的斜距
    hlo = np.sqrt(np.clip(dlo ** 2 - H ** 2, 0, None))
    hhi = np.sqrt(np.clip(dhi ** 2 - H ** 2, 0, None))
    step = cfg.grid_m / 2
    offs = np.arange(0, hhi.max() + step, step)
    if len(offs) == 0:
        return pd.DataFrame(), stats, None
    use = (offs[None, :] >= hlo[:, None] - step) & (offs[None, :] <= hhi[:, None] + step) & (hhi[:, None] > 0)
    gsv = L1.gs[sel_idx]
    nx, ny = L1.vn[sel_idx] / gsv, -L1.ve[sel_idx] / gsv  # 航迹右侧的单位法向量
    xs, ys = [], []
    for side in (1.0, -1.0):
        X = px[:, None] + side * offs[None, :] * nx[:, None]
        Y = py[:, None] + side * offs[None, :] * ny[:, None]
        xs.append(X[use])
        ys.append(Y[use])
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    la, lo = from_local(xs, ys, lat0, lon0)
    row, col, la_c, lo_c = snap_to_grid(la, lo, cfg.grid_m)
    key = row * 10_000_000 + col
    _, u = np.unique(key, return_index=True)
    la_c, lo_c, row, col = la_c[u], lo_c[u], row[u], col[u]

    # 预筛：离飞机 2 的航迹不能太远
    sel2 = (L2.t >= g.t2min - 40) & (L2.t <= g.t2max + 40)
    qx, qy = to_local(L2.lat[sel2], L2.lon[sel2], lat0, lon0)
    cx, cy = to_local(la_c, lo_c, lat0, lon0)
    near = _near_mask(cx, cy, qx, qy, ev2.d_range[1] + cfg.grid_m)
    la_c, lo_c, row, col = la_c[near], lo_c[near], row[near], col[near]
    stats["placed"] = len(la_c)
    if len(la_c) == 0:
        return pd.DataFrame(), stats, None

    # ⑤ 精确时间差、斜距、速度检查
    ev = _evaluate_points(L1, L2, lat0, lon0, la_c, lo_c, ev1, ev2, cfg,
                          win1=(g.t1min - 60, g.t1max + 60), win2=(g.t2min - 60, g.t2max + 60))
    ok = ev["ok"]
    stats["offset_ok"] = int(ok.sum())
    if not ok.any():
        return pd.DataFrame(), stats, None
    per_point = ("x", "y", "z", "elev", "obs", "T1", "T2", "d1", "d2", "v1", "v2")
    pick = {k: (ev[k][ok] if k in per_point else ev[k]) for k in ev}

    # ⑥ 静音过滤
    sil = _silence_mask(store, la_c[ok], lo_c[ok], pick["z"], lat0, lon0, pick["x"], pick["y"],
                        pick["T1"], pick["T2"], cfg)
    stats["silence_ok"] = int(sil.sum())
    if not sil.any():
        return pd.DataFrame(), stats, None

    out = pd.DataFrame({
        "lat": la_c[ok][sil], "lon": lo_c[ok][sil], "row": row[ok][sil], "col": col[ok][sil],
        "elev": pick["elev"][sil], "ac1": int(g.ac1), "ac2": int(g.ac2),
        "icao1": store.icao[int(g.ac1)], "icao2": store.icao[int(g.ac2)],
        "type1": store.type[int(g.ac1)], "type2": store.type[int(g.ac2)],
        "T1": pick["T1"][sil], "T2": pick["T2"][sil], "d1": pick["d1"][sil], "d2": pick["d2"][sil],
        "v1": pick["v1"][sil], "v2": pick["v2"][sil],
    })

    # ⑦ 的打分任务（没有频谱打分器时只做过滤）
    needs_score = _G.get("prepare_scores") or _G.get("scorers")
    job = _job(L1, L2, pick, cfg.c, sil) if needs_score else None
    return out, stats, job


def _score_groups(items: list[tuple[pd.DataFrame, ScoreJob]]) -> None:
    """⑦ 精确建模 + 锁定打分（先粗后细），分数直接写进每组的候选点表。

    items 可以来自很多组：CPU 模式下每组单独调用；GPU 模式下主进程攒够一批一起调用。
    """
    ev1: EventSpec = _G["ev1"]
    ev2: EventSpec = _G["ev2"]
    cfg: SearchConfig = _G["cfg"]
    jobs = [job for _, job in items]
    if cfg.fine_top_n and cfg.fine_top_n > 0:
        coarse = _score(jobs, ev1, ev2, cfg, ev1.t_cpa, coarse=True)
        tops = []
        for (out, _), sc in zip(items, coarse):
            out["score_coarse"] = sc["score"]
            tops.append(np.argsort(-sc["score"])[: cfg.fine_top_n])
        jobs = [job.take(top) for job, top in zip(jobs, tops)]
    else:  # 高精度模式：不粗筛，所有点都精细打分
        tops = [slice(None)] * len(items)
    fine = _score(jobs, ev1, ev2, cfg, ev1.t_cpa)
    for (out, _), top, res in zip(items, tops, fine):
        for k, v in res.items():
            full = np.full(len(out), np.nan)
            full[top] = v
            out[k] = full


def _init_globals(**kw):
    """设置子进程共享的全局对象。kw 里可以有 backend（backend.Backend；不给就是 CPU）。"""
    _G.clear()
    _G.update(kw)
    _G["_pid"] = os.getpid()   # 只有这个进程能用 GPU（见 _backend）
    _PLANS.clear()


_TABLES = ("scorers", "scorers_coarse", "tracers")


def _cpu_start(state, nice):
    if nice and hasattr(os, "nice"):
        os.nice(nice)
    if "store" in state:
        state["store"] = worker_arrays.open_columns(state["store"])
    for name in _TABLES:
        if state.get(name):
            state[name] = {k: worker_arrays.open_columns(v) for k, v in state[name].items()}
    _init_globals(**state)


@contextmanager
def _cpu_pool(workers, *, geometry_only=False, nice=0):
    """只传一次初始化参数。父进程做 GPU 打分时，子进程连打分矩阵都不用接收。"""
    with TemporaryDirectory(prefix="dopgeo-search-") as folder:
        state = dict(_G, backend=CPU)
        if "store" in state:
            state["store"] = worker_arrays.stage_columns(state["store"], folder)
        if geometry_only:
            state["prepare_scores"] = bool(state.get("scorers"))
        for name in _TABLES:
            if geometry_only:
                state.pop(name, None)
            elif state.get(name):
                state[name] = {k: worker_arrays.stage_columns(v, folder) for k, v in state[name].items()}
        with ProcessPoolExecutor(
            workers, mp_context=mp.get_context("spawn"), initializer=_cpu_start, initargs=(state, nice)
        ) as pool:
            yield pool


def run_groups(groups: pd.DataFrame, log=print, workers: int = 1) -> tuple[pd.DataFrame, dict]:
    """并行处理配对组，按固定输入顺序收集以稳定同分时的结果。

    CPU：每个子进程完整处理一组（过滤 + 打分）。
    GPU：子进程只做过滤，打分任务交回主进程，攒够 cfg.gpu_batch_points 个点在 GPU 上一起打分；
         子进程独立启动，不访问 GPU。
    """
    tot = {"placed": 0, "offset_ok": 0, "silence_ok": 0}
    frames = []
    # 先算大的组（按时间跨度估计工作量，"最长任务优先"），避免最后只剩一两个进程在跑大组
    cost = (groups["t1max"] - groups["t1min"]) + (groups["t2max"] - groups["t2min"])
    groups = groups.loc[cost.sort_values(ascending=False, kind="stable").index]
    rows = [SimpleNamespace(**r) for r in groups.to_dict("records")]  # 普通对象才能传给子进程
    t0 = time.time()
    gpu = _backend() is not None and bool(_G.get("scorers"))
    batch_pts = int(getattr(_G.get("cfg"), "gpu_batch_points", 262_144))
    pending: list = []
    n_pending = 0
    t_gpu = 0.0

    def flush():
        nonlocal n_pending, t_gpu
        if pending:
            t = time.time()
            _score_groups(pending)
            t_gpu += time.time() - t
            frames.extend(df for df, _ in pending)
            pending.clear()
            n_pending = 0

    def collect(i, res):
        nonlocal n_pending
        df, st, job = res if gpu else (*res, None)
        for k in tot:
            tot[k] += st[k]
        if job is not None:
            pending.append((df, job))
            n_pending += len(job)
            if n_pending >= batch_pts:
                flush()
        elif len(df):
            frames.append(df)
        if (i + 1) % 200 == 0 or i + 1 == len(rows):
            el = time.time() - t0
            print(f"\r  处理配对组 {i + 1:,}/{len(rows):,}（{el:.0f}s），"
                  f"布点 {tot['placed']:,} → 时间差通过 {tot['offset_ok']:,} → 静音通过 {tot['silence_ok']:,}",
                  end="", file=sys.stderr)

    fn = _group_funnel if gpu else process_group
    if workers > 1 and len(rows) > 50:
        nice = int(getattr(_G.get("cfg"), "nice", 10))
        with _cpu_pool(workers, geometry_only=gpu, nice=nice) as pool:
            for i, res in enumerate(worker_arrays.ordered_map(pool, fn, rows, limit=3 * workers)):
                collect(i, res)
    else:
        for i, g in enumerate(rows):
            collect(i, fn(g))
    flush()
    print(file=sys.stderr)
    if gpu:
        tot["gpu_score_s"] = round(t_gpu, 1)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(out):
        # 组被切段后，边界附近同一格点会被相邻两段各算一次：保留更好的那个
        n0 = len(out)
        key = "rms" if "rms" in out and out["rms"].notna().any() else ("score" if "score" in out else None)
        if key is not None:
            out = out.sort_values(key, ascending=(key == "rms"), na_position="last", kind="stable")
        out = out.drop_duplicates(["ac1", "ac2", "row", "col"]).reset_index(drop=True)
        tot["duplicates_removed"] = n0 - len(out)
        tot["unique_candidates"] = len(out)
    return out, tot


def _star(task):
    fn, args, kw = task
    return fn(*args, **kw)


def pool_map(fn, arg_list, workers: int = 1, progress_log=None, **kw):
    """对 arg_list 里的每组参数并行调用 fn(*args, **kw)，大列通过只读映射共享。

    progress_log：给一个打印函数（比如 log）就每完成 10% 报一次进度，长任务不再"黑箱"。

    参数要能 pickle：行数据用 SimpleNamespace / dict，不要用 itertuples 产生的 namedtuple。
    子进程被系统杀掉（比如内存不够）时直接报错（BrokenProcessPool），而不是像 multiprocessing.Pool 那样永远卡住。
    子进程打分一律用 CPU（见 _backend）。
    """
    tasks = [(fn, tuple(a), kw) for a in arg_list]
    if workers <= 1 or len(tasks) <= 1:
        return [_star(t) for t in tasks]

    with _cpu_pool(min(workers, len(tasks))) as ex:
        futs = [ex.submit(_star, t) for t in tasks]
        if progress_log is not None:
            t0, n, step = time.time(), len(futs), 1
            for k, _ in enumerate(as_completed(futs), 1):
                if k * 10 >= step * n:
                    progress_log(f"  进度 {k}/{n}（{100 * k // n}%，{time.time() - t0:.0f}s）")
                    step = k * 10 // n + 1
        return [f.result() for f in futs]


# ---------------------------------------------------------------------------
# ⑧ 加密细化
# ---------------------------------------------------------------------------

def _refine_job(row, ev1, ev2, cfg: SearchConfig, half_m: float, step_m: float, dem):
    """细化网格上的点和打分任务。航迹缺失时返回 (None, None)。"""
    L1, L2 = _pair_legs(row)
    if L1 is None or L2 is None:
        return None, None
    lat0, lon0 = float(row.lat), float(row.lon)
    g = np.arange(-half_m, half_m + step_m / 2, step_m)
    X, Y = np.meshgrid(g, g)
    la, lo = from_local(X.ravel(), Y.ravel(), lat0, lon0)
    ev = _evaluate_points(L1, L2, lat0, lon0, la, lo, ev1, ev2, cfg, check_ranges=False, dem=dem)
    out = pd.DataFrame({"lat": la, "lon": lo, "elev": ev["elev"], "T1": ev["T1"], "T2": ev["T2"],
                        "d1": ev["d1"], "d2": ev["d2"], "offset_err": (ev["T2"] - ev["T1"]) - (ev2.t_cpa - ev1.t_cpa)})
    return out, _job(L1, L2, ev, cfg.c)


def _refine_finish(out: pd.DataFrame, sc: dict, row) -> pd.DataFrame:
    for k, v in sc.items():
        out[k] = v
    out["ac1"], out["ac2"] = int(row.ac1), int(row.ac2)
    out["icao1"], out["icao2"] = row.icao1, row.icao2
    return out


def refine_pair(row, ev1, ev2, cfg: SearchConfig, half_m: float = 600.0, step_m: float = 50.0, dem=None):
    """在某对航班的最佳候选点周围，用更细的网格重新打分（不再做范围过滤），得到热力图。"""
    out, job = _refine_job(row, ev1, ev2, cfg, half_m, step_m, dem)
    if out is None:
        return pd.DataFrame()
    return _refine_finish(out, _score([job], ev1, ev2, cfg, ev1.t_cpa)[0], row)


def refine_pairs(rows, ev1, ev2, cfg: SearchConfig, half_m: float = 600.0, step_m: float = 50.0, dem=None,
                 workers: int = 1) -> list[pd.DataFrame]:
    """⑧ 对多对航班做加密细化，返回和 rows 一一对应的热力图表（航迹缺失的是空表）。

    CPU：进程池里每对单独算（和以前一样）。GPU：所有对的网格点攒成一批，一次打完分。
    """
    if _backend() is None:
        return pool_map(refine_pair, [(r, ev1, ev2, cfg) for r in rows], workers=workers,
                        half_m=half_m, step_m=step_m, dem=dem)
    built = [_refine_job(r, ev1, ev2, cfg, half_m, step_m, dem) for r in rows]
    have = [i for i, (o, _) in enumerate(built) if o is not None]
    scores = _score([built[i][1] for i in have], ev1, ev2, cfg, ev1.t_cpa)
    outs = [pd.DataFrame() for _ in rows]
    for i, sc in zip(have, scores):
        outs[i] = _refine_finish(built[i][0], sc, rows[i])
    return outs


# ---------------------------------------------------------------------------
# ⑨ 高精度收尾：连续优化（位置 + 声速）+ 置信区域
# ---------------------------------------------------------------------------

def _pair_legs(row):
    store: FlightStore = _G["store"]
    T1, T2 = float(row.T1), float(row.T2)
    L1 = store.leg(int(row.ac1), T1 - 200, T1 + 150, core=(T1 - 40, T1))
    L2 = store.leg(int(row.ac2), T2 - 200, T2 + 150, core=(T2 - 40, T2))
    return L1, L2


def _rms_job(L1, L2, lat0, lon0, xs, ys, ev1, ev2, cfg, dem=None):
    """候选点 (xs, ys)（相对 lat0/lon0 的米）在声速 cfg.c 下的 ⑤ 几何量和打分任务。"""
    la, lo = from_local(np.atleast_1d(xs), np.atleast_1d(ys), lat0, lon0)
    E = _evaluate_points(L1, L2, lat0, lon0, la, lo, ev1, ev2, cfg, check_ranges=False, dem=dem)
    return la, lo, E, _job(L1, L2, E, cfg.c)


def _rms_at(L1, L2, lat0, lon0, xs, ys, ev1, ev2, cfg, dem=None):
    """候选点 (xs, ys)（相对 lat0/lon0 的米）在声速 cfg.c 下的锁定描线误差等。"""
    la, lo, E, job = _rms_job(L1, L2, lat0, lon0, xs, ys, ev1, ev2, cfg, dem)
    return la, lo, E, _score([job], ev1, ev2, cfg, ev1.t_cpa)[0]


def _polish(row, ev1, ev2, cfg: SearchConfig, c_bounds, dt_step: float, evaluate) -> dict | None:
    """polish_pair 的主体。evaluate(L1, L2, lat0, lon0, x, y, cfg_c) → _rms_at 的返回值。"""
    from scipy.optimize import minimize

    L1, L2 = _pair_legs(row)
    if L1 is None or L2 is None or not _G.get("tracers"):
        return None
    lat0, lon0 = float(row.lat), float(row.lon)
    sg = replace(cfg.score_grid, dt_step=dt_step)

    def f(p):
        c = float(np.clip(p[2], *c_bounds))
        _, _, _, sc = evaluate(L1, L2, lat0, lon0, p[0], p[1], replace(cfg, c=c, score_grid=sg))
        return float(sc["rms"][0])

    x0 = np.array([0.0, 0.0, cfg.c])
    simplex = np.array([x0, x0 + [40, 0, 0], x0 + [0, 40, 0], x0 + [0, 0, 3]])
    r = minimize(f, x0, method="Nelder-Mead",
                 options={"initial_simplex": simplex, "xatol": 0.5, "fatol": 1e-4, "maxfev": 400})
    c = float(np.clip(r.x[2], *c_bounds))
    cfg_c = replace(cfg, c=c, score_grid=sg)
    la, lo, E, sc = evaluate(L1, L2, lat0, lon0, r.x[0], r.x[1], cfg_c)
    out = {"lat": float(la[0]), "lon": float(lo[0]), "c": c, "elev": float(E["elev"][0]),
           "T1": float(E["T1"][0]), "T2": float(E["T2"][0]), "d1": float(E["d1"][0]), "d2": float(E["d2"][0]),
           "nfev": int(r.nfev), "ac1": int(row.ac1), "ac2": int(row.ac2),
           "icao1": row.icao1, "icao2": row.icao2}
    for k, v in sc.items():
        out[k] = float(v[0])
    return out


def polish_pair(row, ev1, ev2, cfg: SearchConfig, dem=None, c_bounds=(325.0, 360.0),
                dt_step: float = 0.05) -> dict | None:
    """从网格最佳点出发，用 Nelder-Mead 连续优化 (东西偏移, 南北偏移, 声速)，目标 = 锁定描线误差。

    为什么要拟合声速：真实"有效声速" = 气温决定的声速 ± 风速分量，事先不知道。
    把它当未知数一起拟合，比固定一个猜测值更准，拟合结果本身也能和当天气温/风对照检验。
    """
    def evaluate(L1, L2, lat0, lon0, x, y, cfg_c):
        return _rms_at(L1, L2, lat0, lon0, x, y, ev1, ev2, cfg_c, dem)

    return _polish(row, ev1, ev2, cfg, c_bounds, dt_step, evaluate)


class _Lockstep:
    """让几个线程"齐步走"：每个线程提交一个请求后等着；所有还在跑的线程都交了，就把这批请求一起算。

    用于 ⑨ 连续优化的 GPU 批处理：每对航班一个线程，跑的就是 scipy 原版 Nelder-Mead
    （算法、停止条件和单独跑完全一样），只是每一步的目标函数值攒成一批在 GPU 上算。
    """

    def __init__(self, n: int, run_batch):
        self._cv = threading.Condition()
        self._live = n
        self._req: dict = {}
        self._res: dict = {}
        self._err: BaseException | None = None
        self._gen = 0
        self._run_batch = run_batch   # {线程号: 请求} → {线程号: 结果}

    def call(self, i: int, payload):
        with self._cv:
            self._check()
            self._req[i] = payload
            if len(self._req) >= self._live:
                self._flush()
            else:
                gen = self._gen
                self._cv.wait_for(lambda: self._gen != gen)
            self._check()
            return self._res.pop(i)

    def leave(self):
        """线程结束（正常或出错）时调用：不用再等它了。"""
        with self._cv:
            self._live -= 1
            if self._req and len(self._req) >= self._live:
                self._flush()

    def _check(self):
        if self._err is not None:
            raise RuntimeError("批量计算出错（见上一个异常）") from self._err

    def _flush(self):   # 调用时已持有锁
        req, self._req = self._req, {}
        try:
            self._res.update(self._run_batch(req))
        except BaseException as e:  # noqa: BLE001 - 交给每个等待的线程重新抛出
            self._err = e
        self._gen += 1
        self._cv.notify_all()


def polish_pairs(rows, ev1, ev2, cfg: SearchConfig, dem=None, workers: int = 1, c_bounds=(325.0, 360.0),
                 dt_step: float = 0.05) -> list[dict | None]:
    """⑨ 对多对航班做连续优化，返回和 rows 一一对应的结果（见 polish_pair）。

    CPU：进程池里每对单独优化（和以前一样）。GPU：各对的 Nelder-Mead 在线程里齐步走，
    每一步所有对的目标函数一起在 GPU 上算（见 _Lockstep）。两种方式每一步的数值完全相同。
    """
    if _backend() is None:
        return pool_map(polish_pair, [(r, ev1, ev2, cfg) for r in rows], workers=workers, dem=dem,
                        c_bounds=c_bounds, dt_step=dt_step)

    def run_batch(req: dict) -> dict:
        keys = list(req)
        # req[i] = (L1, L2, lat0, lon0, x, y, cfg_c)
        built = [_rms_job(*req[i][:6], ev1, ev2, req[i][6], dem) for i in keys]
        # 同一批里所有请求的扫描设置相同（只有声速不同，声速记在每个任务里）
        scores = _score([b[3] for b in built], ev1, ev2, req[keys[0]][6], ev1.t_cpa)
        return {i: (b[0], b[1], b[2], sc) for i, b, sc in zip(keys, built, scores)}

    lock = _Lockstep(len(rows), run_batch)
    results: list = [None] * len(rows)
    errors: list = []

    def work(i, row):
        try:
            results[i] = _polish(row, ev1, ev2, cfg, c_bounds, dt_step,
                                 lambda *a: lock.call(i, a))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            lock.leave()

    threads = [threading.Thread(target=work, args=(i, r), daemon=True) for i, r in enumerate(rows)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


def _ci_grid(half_m: float, step_m: float):
    g = np.arange(-half_m, half_m + step_m / 2, step_m)
    X, Y = np.meshgrid(g, g)
    return X.ravel(), Y.ravel()


def _ci_cfg(c: float, dt_step: float) -> SearchConfig:
    return replace(_G["cfg"], c=float(c), score_grid=replace(_G["cfg"].score_grid, dt_step=dt_step))


def _ci_rms_for_c(r: dict, c: float, half_m: float, step_m: float, dt_step: float, dem=None):
    """置信区域网格上，在声速 c 下每个点的锁定描线误差（δ、f0 比例已在每个点上取最优）。"""
    L1, L2 = _pair_legs(SimpleNamespace(**r))
    xs, ys = _ci_grid(half_m, step_m)
    la, lo, _, sc = _rms_at(L1, L2, r["lat"], r["lon"], xs, ys, _G["ev1"], _G["ev2"], _ci_cfg(c, dt_step), dem)
    return la, lo, xs, ys, sc["rms"], sc["rms1"], sc["rms2"]


def _ci_rms_all(r: dict, cs, half_m: float, step_m: float, dt_step: float, dem=None):
    """GPU：所有声速的置信区域网格攒成一批打分。返回值和 [_ci_rms_for_c(c) for c in cs] 相同。"""
    L1, L2 = _pair_legs(SimpleNamespace(**r))
    xs, ys = _ci_grid(half_m, step_m)
    ev1, ev2 = _G["ev1"], _G["ev2"]
    built = [_rms_job(L1, L2, r["lat"], r["lon"], xs, ys, ev1, ev2, _ci_cfg(c, dt_step), dem) for c in cs]
    scores = _score([b[3] for b in built], ev1, ev2, _ci_cfg(cs[0], dt_step), ev1.t_cpa)
    return [(b[0], b[1], xs, ys, sc["rms"], sc["rms1"], sc["rms2"]) for b, sc in zip(built, scores)]


def confidence_region(row_polished: dict, ev1, ev2, cfg: SearchConfig, dem=None, half_m: float = 400.0,
                      step_m: float = 10.0, level_chi2: float = 5.991, win_s: float = 1.0,
                      c_span: float = 6.0, c_step: float = 1.0, dt_step: float = 0.05, workers: int = 1):
    """在最优点周围算描线误差地图，给出近似 95% 置信区域（剖面似然）。

    统计假设（写论文时要说明）：
      描线残差按"每个 FFT 窗口长度（win_s 秒）一个独立样本"计，有效样本数 n_eff = 描线总时长 / win_s；
      残差方差用最优点的 rms² 估计。于是 Δχ² = n_eff·(rms² − rms_min²)/rms_min²，
      二维位置的 95% 区域是 Δχ² ≤ 5.991。
      其余未知量按"剖面似然"处理，即在每个网格点上都取最优：
        - 时间偏移 δ、两条曲线的 f0 比例：打分时本来就在每个点上扫描取最优
        - 声速 c：在 c_best ± c_span 内按 c_step 扫描，每个点取最小值，再用抛物线插值细化
      （只固定在最优声速上算，会忽略位置和声速的相关性，区域偏小。）
      没有计入的误差：风场空间变化、ADS-B 系统误差 → 真实不确定度可能更大。
    """
    r = dict(row_polished)
    _G.setdefault("cfg", cfg)
    _G.setdefault("ev1", ev1)
    _G.setdefault("ev2", ev2)
    cs = r["c"] + np.arange(-c_span, c_span + c_step / 2, c_step)
    if _backend() is None:
        res = pool_map(_ci_rms_for_c, [(r, c, half_m, step_m, dt_step, dem) for c in cs], workers=workers)
    else:
        res = _ci_rms_all(r, cs, half_m, step_m, dt_step, dem)
    la, lo, xs_all, ys_all = res[0][:4]
    R = np.stack([x[4] for x in res])                     # (C, N)
    R1 = np.stack([x[5] for x in res])
    R2 = np.stack([x[6] for x in res])
    k = np.nanargmin(np.where(np.isfinite(R), R, np.inf), axis=0)
    n = np.arange(R.shape[1])
    rms = R[k, n]
    c_best = cs[k].astype(float)
    # 抛物线插值：在 rms² 上用相邻三个声速点拟合，得到连续的剖面最小值
    inner = (k > 0) & (k < len(cs) - 1)
    if inner.any():
        y0, y1, y2 = (R[k[inner] - 1, n[inner]] ** 2, R[k[inner], n[inner]] ** 2, R[k[inner] + 1, n[inner]] ** 2)
        den = y0 - 2 * y1 + y2
        ok = den > 1e-12
        off = np.where(ok, 0.5 * (y0 - y2) / np.where(ok, den, 1), 0.0).clip(-0.5, 0.5)
        ymin = np.where(ok, y1 - 0.25 * (y0 - y2) * off, y1)
        rms[inner] = np.sqrt(np.maximum(ymin, 0))
        c_best[inner] = c_best[inner] + off * c_step
    tr = _G["tracers"]
    n_eff = sum((ts.t.max() - ts.t.min()) / win_s for ts in tr.values())
    rmin = float(np.nanmin(rms))
    d_chi2 = n_eff * (rms ** 2 - rmin ** 2) / max(rmin ** 2, 1e-9)
    inside = d_chi2 <= level_chi2
    df = pd.DataFrame({"lat": la, "lon": lo, "x": xs_all, "y": ys_all, "rms": rms,
                       "rms1": R1[k, n], "rms2": R2[k, n], "c_best": c_best, "d_chi2": d_chi2,
                       "inside95": inside})
    area = float(inside.sum() * step_m ** 2)
    xs, ys = xs_all[inside], ys_all[inside]
    info = {"n_eff": float(n_eff), "rms_min": rmin, "area_m2": area,
            "radius_equiv_m": float(np.sqrt(area / np.pi)),
            "extent_ew_m": float(xs.max() - xs.min() + step_m) if inside.any() else float("nan"),
            "extent_ns_m": float(ys.max() - ys.min() + step_m) if inside.any() else float("nan"),
            "touches_edge": bool(inside.any() and (np.abs(xs).max() >= half_m or np.abs(ys).max() >= half_m)),
            "c_range_95": [float(c_best[inside].min()), float(c_best[inside].max())] if inside.any() else None,
            "touches_c_edge": bool(inside.any() and ((k[inside] == 0) | (k[inside] == len(cs) - 1)).any()),
            "c_grid": [float(cs[0]), float(cs[-1]), float(c_step)], "dt_step": dt_step}
    return df, info

# ---------------------------------------------------------------------------
# 单事件 + 已知时间（视频后半段："只有 1 分钟听不见的录音，但知道录音时间"）
# ---------------------------------------------------------------------------

def _single_geometry(g, ev: EventSpec, t_abs: float, tol_s: float, cfg: SearchConfig,
                     cpa_tol_s: float | None = None):
    """对一架飞机，在其航迹两侧按斜距布点，检查延迟 CPA 时刻是否 ≈ 已知的绝对时间。

    tol_s 是时钟误差：≤ dt_max 时曲线直接钉在绝对时间上打分。cpa_tol_s（默认 = tol_s）只用于布点后的粗筛
    "延迟 CPA 离 t_abs 多远"：半条曲线的 t_cpa 拟合不准时放宽它，时钟仍按 tol_s 钉死。"""
    cpa_tol_s = tol_s if cpa_tol_s is None else max(tol_s, cpa_tol_s)
    store: FlightStore = _G["store"]
    dem = _G["dem"]
    L = store.leg(int(g.ac), g.tmin - 150, g.tmax + 150, core=(g.tmin, g.tmax))
    if L is None:
        return None
    sel = (L.t >= g.tmin - 30) & (L.t <= g.tmax + 30) & ev.v_ok(L.gs)
    idx = np.flatnonzero(sel)
    if len(idx) == 0:
        return None
    lat0, lon0 = float(L.lat[idx].mean()), float(L.lon[idx].mean())
    px, py = to_local(L.lat[idx], L.lon[idx], lat0, lon0)
    H = L.alt_m[idx] - dem.elevation(L.lat[idx], L.lon[idx]) - cfg.obs_height_m
    dlo, dhi = ev.d_bounds(L.gs[idx])
    hlo = np.sqrt(np.clip(dlo ** 2 - H ** 2, 0, None))
    hhi = np.sqrt(np.clip(dhi ** 2 - H ** 2, 0, None))
    step = cfg.grid_m / 2
    offs = np.arange(0, hhi.max() + step, step)
    use = (offs[None, :] >= hlo[:, None] - step) & (offs[None, :] <= hhi[:, None] + step) & (hhi[:, None] > 0)
    gsv = L.gs[idx]
    nx, ny = L.vn[idx] / gsv, -L.ve[idx] / gsv
    xs, ys = [], []
    for side in (1.0, -1.0):
        xs.append((px[:, None] + side * offs[None, :] * nx[:, None])[use])
        ys.append((py[:, None] + side * offs[None, :] * ny[:, None])[use])
    la, lo = from_local(np.concatenate(xs), np.concatenate(ys), lat0, lon0)
    row, col, la, lo = snap_to_grid(la, lo, cfg.grid_m)
    _, u = np.unique(row * 10_000_000 + col, return_index=True)
    la, lo = la[u], lo[u]
    x, y = to_local(la, lo, lat0, lon0)
    elev = dem.elevation(la, lo)
    obs = np.c_[x, y, elev + cfg.obs_height_m]
    P, V = _leg_xyz(L, lat0, lon0)
    _, d, T, i = delayed_cpa(L.t, P, obs, cfg.c)
    ok = (i > 0) & (i < len(L.t) - 1) & ev.vd_ok(L.gs[i], d) & (np.abs(T - t_abs) <= cpa_tol_s)
    if not ok.any():
        return None
    obs, T, d, la, lo, elev = obs[ok], T[ok], d[ok], la[ok], lo[ok], elev[ok]
    out = pd.DataFrame({"lat": la, "lon": lo, "elev": elev, "ac": int(g.ac), "icao": store.icao[int(g.ac)],
                        "type": store.type[int(g.ac)], "T": T, "d": d, "v": L.gs[i[ok]]})
    return Candidates(Track(L.t, P, V), obs, out)


def _finish_single(batch, ev, t_abs, tol_s, cfg):
    if batch is None:
        return pd.DataFrame()
    return score_single(batch, ev, t_abs, tol_s, cfg, _G["tracers"].get("e1"),
                        _G["scorers"].get("e1"), _backend() or CPU)


def single_event_candidates(g, ev: EventSpec, t_abs: float, tol_s: float, cfg: SearchConfig,
                            cpa_tol_s: float | None = None):
    batch = _single_geometry(g, ev, t_abs, tol_s, cfg, cpa_tol_s)
    return _finish_single(batch, ev, t_abs, tol_s, cfg)


def run_single_groups(rows, ev, t_abs, tol_s, cfg, cpa_tol_s, log=print):
    """CPU 进程并行准备几何，GPU 只在主进程使用。限制预取，避免同时保留所有航迹。"""
    args = [(r, ev, t_abs, tol_s, cfg, cpa_tol_s) for r in rows]
    if not _backend() or cfg.workers <= 1 or len(rows) < 2:
        return pool_map(single_event_candidates, args, workers=cfg.workers, progress_log=log)

    workers = min(cfg.workers, len(rows))
    results = []
    with _cpu_pool(workers, geometry_only=True) as pool:
        jobs = ((_single_geometry, a, {}) for a in args)
        for batch in worker_arrays.ordered_map(pool, _star, jobs, limit=2 * workers):
            results.append(_finish_single(batch, ev, t_abs, tol_s, cfg))
            if len(results) % max(1, len(rows) // 10) == 0:
                log(f"  GPU 打分 {len(results)}/{len(rows)}")
    return results
