"""批量打分引擎：⑦ 打分、⑧ 细化、⑨ 连续优化 / 置信区域共用的"模拟曲线 + 锁定打分"。

一句话：给一批候选点（可以来自很多对飞机），算出每个点的描线误差 rms、亮度分 score 等，
结果和以前的 `search.score_points` 完全一样，只是：

  1. 输入是"打分任务"（`ScoreJob`）：一对航迹 + 这对航迹下的一批候选点 + 声速。
     很多任务可以攒成一大批一起算——GPU 只有一次处理几万个点才划算。
  2. 两个后端，算法逐步对应：
       - CPU：NumPy，逐个任务、每 256 个点一块（和以前一样省内存）。
       - GPU：CuPy 自定义 CUDA 内核（见 `gpu_engine.py`），float64，
         每一步运算（禁用 FMA、同样的运算顺序、同样的成对求和）和 NumPy 对应，结果逐位一致。
  3. 有描线时不再为亮度建 (点数, δ 个数, 帧数) 的大数组：亮度只在描线选中的 δ 上算，
     所以亮度曲线也只在这个 δ 上建模（结果逐位相同，省掉约一半的建模和一个大数组）。

打分规则（和以前一致，详见 search.score_points 的说明）：
  - 有描线（两个事件都有）：事件 1 在 δ 网格上取描线误差最小，事件 2 锁定同一个 δ；
    f0 比例用最小二乘闭式解；亮度只在这个 δ 上扫 f0 比例，作参考。
  - 没有描线（或粗打分）：亮度在 (δ, f0 比例) 网格上取最亮，事件 2 锁定同一个 δ。

时间精度：曲线建模全程 float64，时间用绝对 Unix 秒（和 NumPy 版完全相同的加减顺序），
插值时减去航迹起点（这一步减法是精确的），所以没有 float32 的"1.79e9 秒只剩 7 位有效数字"问题。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .doppler import modeled_curve
from .score import BrightnessScorer, EventSpec, ScoreGrid, TraceScorer

RESULT_KEYS = ("s1", "s2", "score", "delta", "scale1", "scale2", "rms1", "rms2", "rms", "delta_rms")
CPU_CHUNK = 256  # CPU 每块候选点数（控制 (块, δ, 帧) 数组的内存，和以前一样）


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Track:
    """一架飞机的一段航迹：1 秒等间隔（`store.leg` 的输出），本地坐标（米）。"""
    t: np.ndarray   # (K,) 绝对时间（Unix 秒），t[i] = t[0] + i
    P: np.ndarray   # (K, 3) 位置
    V: np.ndarray   # (K, 3) 速度


@dataclass
class ScoreJob:
    """一个打分任务：一对航迹（事件 1、事件 2）下的一批候选点。"""
    tracks: tuple[Track, Track]
    obs: np.ndarray       # (M, 3) 候选点位置（和航迹同一个本地坐标系）
    T1: np.ndarray        # (M,) 每个点上事件 1 的延迟 CPA 时刻（绝对时间）
    c: float              # 声速（置信区域里不同任务的声速不同）

    def __len__(self):
        return len(self.T1)

    def take(self, idx) -> ScoreJob:
        """只取其中一部分候选点（同一对航迹、同一个声速）。"""
        return ScoreJob(self.tracks, self.obs[idx], self.T1[idx], self.c)


@dataclass
class EventPlan:
    """一个事件在某个扫描网格下的"建模时刻表"。

    u 是相对 T1 的时刻：模拟曲线在 T1 + u[n] 处建模一次，δ 扫描只是对 u 取不同的下标
    （帧 k 在 δ_j 下用 u[idx[j, k]]），所以所有 δ 共用一次建模。
    """
    key: str
    f0: float
    scorer: BrightnessScorer
    u_b: np.ndarray          # (N_b,) 亮度帧用的时刻表
    kk_b: np.ndarray         # (K_b,) 帧 k 对应 u_b 的基准下标
    idx_b: np.ndarray        # (D, K_b) = clip(kk_b + D-1-j)
    tracer: TraceScorer | None = None
    u_t: np.ndarray | None = None
    kk_t: np.ndarray | None = None
    idx_t: np.ndarray | None = None


@dataclass
class ScorePlan:
    """一次打分的全部常量（和候选点无关）。"""
    sg: ScoreGrid
    deltas: np.ndarray
    scales: np.ndarray
    a1: float
    events: tuple[EventPlan, EventPlan]
    use_trace: bool

    @property
    def D(self) -> int:
        return len(self.deltas)


def _u_grid(t_frames: np.ndarray, a1: float, sg: ScoreGrid):
    """和以前的 _event_models / _trace_models 完全相同的 np.arange 写法（保证 u 的每个值逐位一致）。"""
    step = sg.dt_step
    D = len(sg.deltas)
    u = np.arange(t_frames[0] - a1 - sg.dt_max, t_frames[-1] - a1 + sg.dt_max + step / 2, step)
    kk = np.rint((t_frames - t_frames[0]) / step).astype(int)
    idx = np.clip(kk[None, :] + (D - 1 - np.arange(D))[:, None], 0, len(u) - 1)
    return u, kk, idx


def make_plan(ev1: EventSpec, ev2: EventSpec, sg: ScoreGrid, a1: float, scorers: dict,
              tracers: dict | None) -> ScorePlan:
    use_trace = bool(tracers) and "e1" in tracers and "e2" in tracers
    evs = []
    for key, ev in (("e1", ev1), ("e2", ev2)):
        sc: BrightnessScorer = scorers[key]
        u_b, kk_b, idx_b = _u_grid(sc.t, a1, sg)
        ep = EventPlan(key, float(ev.f0), sc, u_b, kk_b, idx_b)
        if use_trace:
            ts: TraceScorer = tracers[key]
            ep.tracer = ts
            ep.u_t, ep.kk_t, ep.idx_t = _u_grid(ts.t, a1, sg)
        evs.append(ep)
    return ScorePlan(sg, sg.deltas, sg.scales, float(a1), tuple(evs), use_trace)


# ---------------------------------------------------------------------------
# 结果整理（CPU / GPU 共用，在主机上用 NumPy 做 argmin/argmax，保证并列时的取法一致）
# ---------------------------------------------------------------------------

def finalize_trace(R1: np.ndarray, R2: np.ndarray, deltas: np.ndarray):
    """R1/R2: (m, D) 两个事件在每个 δ 上的描线误差。返回事件 1 最佳 δ 的下标和描线相关结果。"""
    jr = R1.argmin(-1)
    r = np.arange(len(jr))
    r1, r2 = R1[r, jr], R2[r, jr]
    return jr, {"rms1": r1, "rms2": r2, "rms": np.sqrt((r1 * r1 + r2 * r2) / 2), "delta_rms": deltas[jr]}


def finalize_trace_brightness(B1: np.ndarray, B2: np.ndarray, jr, plan: ScorePlan) -> dict:
    """B1/B2: (m, S) 描线选中的 δ 上的亮度。"""
    s1, s2 = B1.max(-1), B2.max(-1)
    return {"s1": s1, "s2": s2, "score": s1 + s2, "delta": plan.deltas[jr],
            "scale1": plan.scales[B1.argmax(-1)], "scale2": plan.scales[B2.argmax(-1)]}


def finalize_brightness(B1: np.ndarray, B2: np.ndarray, plan: ScorePlan) -> dict:
    """B1/B2: (m, D, S) 亮度锁定打分：事件 1 选最亮的 (δ, 比例)，事件 2 锁定同一个 δ。"""
    S1 = B1.max(-1)
    j = S1.argmax(-1)
    r = np.arange(len(j))
    s1 = S1[r, j]
    s2 = B2[r, j].max(-1)
    nan = np.full(len(j), np.nan)
    return {"s1": s1, "s2": s2, "score": s1 + s2, "delta": plan.deltas[j],
            "scale1": plan.scales[B1[r, j].argmax(-1)], "scale2": plan.scales[B2[r, j].argmax(-1)],
            "rms1": nan, "rms2": nan.copy(), "rms": nan.copy(), "delta_rms": nan.copy()}


def _ordered(d: dict) -> dict:
    return {k: d[k] for k in RESULT_KEYS}


def _concat(parts: list[dict]) -> dict:
    if not parts:
        return {k: np.array([]) for k in RESULT_KEYS}
    return {k: np.concatenate([p[k] for p in parts]) for k in RESULT_KEYS}


# ---------------------------------------------------------------------------
# CPU（NumPy）
# ---------------------------------------------------------------------------

def _model_cpu(job: ScoreJob, e: int, t_abs: np.ndarray, obs: np.ndarray, plan: ScorePlan) -> np.ndarray:
    tr = job.tracks[e]
    return modeled_curve(t_abs, tr.t, tr.P, tr.V, obs, plan.events[e].f0, job.c)


def score_job_cpu(job: ScoreJob, plan: ScorePlan) -> dict:
    """一个任务，NumPy 实现。和以前 search.score_points 的结果逐位一致（亮度只在选中的 δ 上建模）。"""
    parts = []
    e1, e2 = plan.events
    for s in range(0, len(job), CPU_CHUNK):
        obs, T1 = job.obs[s:s + CPU_CHUNK], job.T1[s:s + CPU_CHUNK]
        if plan.use_trace:
            R = []
            for e, ep in enumerate(plan.events):
                f = _model_cpu(job, e, T1[:, None] + ep.u_t[None, :], obs, plan)
                R.append(ep.tracer.rms(f[:, ep.idx_t]))                   # (m, D)
            jr, res = finalize_trace(R[0], R[1], plan.deltas)
            B = []
            for e, ep in enumerate(plan.events):
                u_sel = ep.u_b[ep.idx_b[jr]]                               # (m, K_b)：选中的 δ 上的时刻
                f = _model_cpu(job, e, T1[:, None] + u_sel, obs, plan)
                B.append(ep.scorer.score(f[:, None, :], plan.scales)[:, 0])  # (m, S)
            res.update(finalize_trace_brightness(B[0], B[1], jr, plan))
        else:
            B = []
            for e, ep in enumerate(plan.events):
                f = _model_cpu(job, e, T1[:, None] + ep.u_b[None, :], obs, plan)
                B.append(ep.scorer.score(f[:, ep.idx_b], plan.scales))      # (m, D, S)
            res = finalize_brightness(B[0], B[1], plan)
        parts.append(_ordered(res))
    return _concat(parts)


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------

def score_jobs(jobs: list[ScoreJob], plan: ScorePlan, backend=None) -> list[dict]:
    """给一批任务打分，返回和 jobs 一一对应的结果 dict（键见 RESULT_KEYS，每个值 (M_job,)）。"""
    if backend is not None and backend.is_gpu:
        from . import gpu_engine
        return gpu_engine.score_jobs(jobs, plan)
    return [score_job_cpu(j, plan) for j in jobs]
