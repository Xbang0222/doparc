"""对同一固定接收点的多个事件做联合拟合。无文件 I/O，无进程全局状态。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backend import CPU, Backend
from .doppler import modeled_curve
from .engine import Track
from .score import EventSpec, TraceScorer
from .sweep import Sweep


@dataclass(frozen=True)
class Settings:
    delay_min_s: float = 0.0
    delay_max_s: float = 60.0
    step_s: float = 0.25
    c: float = 343.0
    max_range_m: float = 8000.0
    tolerance: float = 0.02  # 相对频率误差，避免高次谐波天然受到更重惩罚
    holdout: float = 0.15   # 首尾各留多少比例，只有排名完成后才能评分
    guard_s: float = 1.0
    min_events: int = 2
    separation_m: float = 1000.0
    margin: float = 0.05

    def __post_init__(self):
        if (not np.isfinite(list(vars(self).values())).all()
                or min(self.step_s, self.c, self.max_range_m, self.tolerance, self.separation_m) <= 0
                or not 0 < self.holdout < 0.4 or self.guard_s < 0 or self.margin < 0
                or not isinstance(self.min_events, int) or self.min_events < 2):
            raise ValueError("不合法的联合搜索参数")
        n = (self.delay_max_s - self.delay_min_s) / self.step_s
        if not 0 <= n <= 10000 or abs(round(n) - n) > 1e-7:
            raise ValueError("延迟范围须递增且为步长的整数倍，最多 10001 档")

    @property
    def delays(self):
        n = round((self.delay_max_s - self.delay_min_s) / self.step_s)
        return self.delay_min_s + self.step_s * np.arange(n + 1)


@dataclass(frozen=True)
class Observation:
    """epoch + t 是录制时间（Unix 秒）。轨迹和网格使用同一 ENU 原点和高程基准。"""

    name: str
    epoch: float
    t: np.ndarray
    f: np.ndarray
    tracks: dict[str | tuple[str, int], Track]


@dataclass(frozen=True)
class Prepared:
    obs: Observation
    sweep: Sweep
    check: np.ndarray
    unit: float


def prepare(event: Observation, settings: Settings) -> Prepared:
    t, f = np.asarray(event.t, float), np.asarray(event.f, float)
    if (not event.name or not np.isfinite(event.epoch) or t.ndim != 1 or t.shape != f.shape or len(t) < 8
            or not np.isfinite(t).all() or not np.isfinite(f).all() or np.any(f <= 0) or np.any(np.diff(t) <= 0)):
        raise ValueError(f"{event.name} 需要至少 8 个时间递增、频率为正的有效样本")
    # 不按样本数切分。时间上隔开，避免重叠 FFT 窗将留出片段泄漏给拟合。
    span = (t[-1] - t[0]) * settings.holdout
    edge = np.minimum(t - t[0], t[-1] - t)
    check = edge <= span
    train = edge > span + settings.guard_s
    if train.sum() < 4 or check.sum() < 4:
        raise ValueError(f"{event.name} 留出或拟合样本不足")
    freq = float(np.median(f[train]))
    ev = EventSpec(event.name, 0, freq, (0, settings.c), (0, settings.max_range_m),
                   (t[0], t[-1]), (0, 2 * freq), trace_t=t[train], trace_f=f[train])
    tracer = TraceScorer(ev, fs_max=0.5, step=settings.step_s)
    if len(tracer.t) < 4:
        raise ValueError("时间步长过大，拟合有效帧不足")
    for key, tr in event.tracks.items():
        if (not key or len(tr.t) < 2 or tr.P.shape != (len(tr.t), 3) or tr.V.shape != tr.P.shape
                or not np.all(np.diff(tr.t) == 1) or not np.isfinite(tr.P).all() or not np.isfinite(tr.V).all()
                or np.any(np.linalg.norm(np.diff(tr.P, axis=0), axis=1) >= settings.c)
                or np.any(np.linalg.norm(tr.V, axis=1) >= settings.c)):
            raise ValueError(f"{event.name}/{key} 需要连续、亚声速、每秒一帧的航迹")
    obs = Observation(event.name, event.epoch, t, f, event.tracks)
    return Prepared(obs, Sweep.build(tracer, freq, settings.delays, settings.step_s), check, freq)


def within_range(track: Track, xyz, starts, ends, c, radius):
    """检查整个接收窗口的航迹覆盖与斜距，拒绝插值器的端点外推。

    亚声速下到达时刻单调。接收时刻 t 对应的斜距不超 R，等价于在 t−R/c
    时飞机位于半径 R 的球内（早于航迹起点时先检查覆盖）。分段直线路径在
    球内只需验证首尾和中间的折点，用坏点的前缀和一次验证全部时钟。
    """
    lo, hi = track.t[0], track.t[-1]
    start_r = np.linalg.norm(xyz - track.P[0], axis=1)
    end_r = np.linalg.norm(xyz - track.P[-1], axis=1)
    ok = (starts >= lo + start_r[:, None] / c) & (ends <= hi + end_r[:, None] / c)
    if not ok.any():
        return ok
    if len(starts)==1:
        # Fast path for a single absolute clock. A ball containing the entire
        # trajectory's bounding box also contains every linear interpolation.
        # Only ambiguous rows need the more expensive exact segment test.
        farthest = np.maximum(abs(xyz-track.P.min(axis=0)), abs(xyz-track.P.max(axis=0)))
        outside = np.sum(farthest*farthest,axis=1) >= radius**2
        rows = np.flatnonzero(outside & ok[:,0])
        if len(rows)<len(xyz):
            if len(rows):
                ok[rows]=within_range(track,xyz[rows],starts,ends,c,radius)
            return ok
    left, right = starts - radius / c, ends - radius / c
    a = track.t.searchsorted(left, side="right")
    b = track.t.searchsorted(right, side="left")
    begin, stop = int(a.min()), int(b.max())
    if stop > begin:
        p = track.P[begin:stop]
        r2 = sum((xyz[:, i, None] - p[:, i]) ** 2 for i in range(3))
        bad = np.empty((len(xyz), len(p) + 1), np.int32)
        bad[:, 0] = 0
        np.cumsum(r2 > radius**2, axis=1, dtype=np.int32, out=bad[:, 1:])
        ok &= bad[:, b - begin] == bad[:, a - begin]
    for tq in (left, right):
        r2 = sum((xyz[:, i, None] - np.interp(tq, track.t, track.P[:, i])) ** 2 for i in range(3))
        ok &= (tq < lo) | (r2 <= radius**2)
    return ok


def _profile(item, xyz, settings, backend):
    event, sweep = item.obs, item.sweep
    starts = event.epoch + event.t[0] - sweep.delays
    ends = event.epoch + event.t[-1] - sweep.delays
    best = np.full((len(xyz), len(starts)), np.inf)
    choice = np.full(best.shape, -1, np.int32)
    for i, track in enumerate(event.tracks.values()):
        valid = within_range(track, xyz, starts, ends, settings.c, settings.max_range_m)
        ix = np.flatnonzero(valid.any(1))
        if not len(ix):
            continue
        rms = sweep.score(track, xyz[ix], event.epoch, settings.c, backend)
        rows, cols = np.nonzero(valid[ix] & (rms < best[ix]))
        best[ix[rows], cols] = rms[rows, cols]
        choice[ix[rows], cols] = i
    return best / item.unit, choice


def _check(item, point, delay, track_id, cfg):
    """只验证锁定的第一名。不得借助留出片段更换航班、时钟、频率或候选点。"""
    event, plan = item.obs, item.sweep
    if track_id < 0:
        return {"event": event.name, "track": None, "supported": False}
    key = list(event.tracks)[track_id]
    tr = event.tracks[key]

    def model(t):
        return modeled_curve(event.epoch + t - delay, tr.t, tr.P, tr.V, point, plan.f0, cfg.c)[0]

    f = model(plan.trace.t)
    scale = float(np.clip(f @ plan.trace.f / (f @ f), plan.trace.s_lo, plan.trace.s_hi))
    train = float(np.sqrt(np.mean((f * scale - plan.trace.f)**2)))
    held = model(event.t[item.check]) * scale
    test = float(np.sqrt(np.mean((held - event.f[item.check])**2)))
    supported = max(train, test) <= item.unit * cfg.tolerance
    return dict(event=event.name, track=key[0] if isinstance(key, tuple) else key,
                f0_hz=plan.f0 * scale, fit_hz=train, holdout_hz=test,
                fit_fraction=train / item.unit, holdout_fraction=test / item.unit,
                fit_n=len(f), holdout_n=len(held), supported=bool(supported))


def locate(events: list[Observation], xyz, cfg: Settings, backend: Backend = CPU, block=8192):
    """每格每事件先选航迹，再在相同时钟上累加有上限的稳健损失。返回诊断和每格最优得分。"""
    xyz = np.asarray(xyz, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all() or block < 1:
        raise ValueError("候选点须为非空的 N×3 有限坐标")
    if len(events) < cfg.min_events or len({e.name for e in events}) != len(events):
        raise ValueError("事件数不足或名称重复")
    plans = [prepare(e, cfg) for e in events]
    delays = cfg.delays
    # 限制时间剖面和斜距前缀和两种工作数组。长录音不按总网格大小预分配。
    span = max(int(p.obs.t[-1] - p.obs.t[0] + delays[-1] - delays[0]) + 2 for p in plans)
    block = min(block, max(1, 1_000_000 // len(delays)), max(1, 4_000_000 // span))
    scores, clock = np.empty(len(xyz)), np.empty(len(xyz), dtype=int)
    best, profile = np.inf, None
    for i in range(0, len(xyz), block):
        sl = slice(i, i + block)
        loss = np.zeros((len(xyz[sl]), len(delays)))
        for plan in plans:
            err, _ = _profile(plan, xyz[sl], cfg, backend)
            loss += np.log1p(np.minimum(err / cfg.tolerance, 3)**2)
        loss /= len(plans)
        clock[sl] = loss.argmin(1)
        scores[sl] = loss.min(1)
        k = int(scores[sl].argmin())
        if scores[i+k] < best:
            best, profile = scores[i+k], loss[k].copy()
    k = int(scores.argmin())
    j = clock[k]
    point = xyz[k]
    delay = float(delays[j])
    checks = []
    for plan in plans:
        _, choice = _profile(plan, xyz[k:k+1], cfg, backend)
        checks.append(_check(plan, point, delay, choice[0, j], cfg))
    matches = {x["track"] for x in checks if x["supported"]}
    far = np.linalg.norm(xyz[:, :2] - point[:2], axis=1) >= cfg.separation_m
    gap = float(scores[far].min() - best) if far.any() else None
    reasons = []
    if len(matches) < cfg.min_events:
        reasons.append("insufficient_distinct_tracks")
    if gap is None or gap <= cfg.margin:
        reasons.append("spatially_ambiguous")
    if len(delays) > 1 and j in (0, len(delays) - 1):
        reasons.append("clock_boundary")
    near = delays[profile <= best + cfg.margin]
    if len(delays) > 1 and len(near) == len(delays):
        reasons.append("clock_unresolved")
    details = dict(status="inconclusive" if reasons else "candidate", reasons=reasons,
                   index=k, delay_s=delay, delay_span_s=[float(near.min()), float(near.max())],
                   loss=float(best), far_gap=gap, supported_tracks=len(matches), checks=checks)
    return details, scores, delays[clock]
