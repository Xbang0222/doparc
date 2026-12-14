"""打分：把"模拟出来的多普勒曲线"放到真实频谱图上，看它和真实曲线有多吻合。

两种打分方式（视频里都用到了）：

1. 亮度打分（brightness）：沿着模拟曲线，把频谱图上经过的像素亮度加起来求平均。
   曲线越贴合真实的亮线，分数越高。适合清晰的曲线。

2. 描线打分（trace）：先在频谱图上把真实曲线描成一串点 (t, f)，
   再算模拟曲线到这些点的均方根误差（越小越好）。适合非常微弱、亮度不可靠的曲线。
   （视频里那段"根本听不见"的 1 分钟录音就是这样打分的。）

测量误差的处理（视频里的 "combined locked scoring"）：
  - 事件 1：CPA 时刻和原始频率 f0 都是从频谱图上量出来的，有误差，
    所以允许它在 ±几秒、±几% 范围内滑动，取最佳。
  - 事件 2：频率允许微调；但时间位置不许单独动——
    它相对事件 1 的时间差完全由两架飞机的真实航迹决定。
    换句话说，两个事件共用同一个"录音时钟 ↔ 真实时钟"的换算关系。
    事件 1 对齐后，事件 2 落在哪里就是哪里；对不上，就说明这个候选点是错的。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter1d

from .audio import Spectrogram
from .doppler import VDBand


@dataclass
class EventSpec:
    """一个多普勒事件的测量结果（来自 fit 步骤）+ 打分设置。"""
    name: str
    t_cpa: float                         # 录音时间轴上的"延迟 CPA"时刻（秒）
    f0: float                            # 拟合出的原始频率（Hz）
    v_range: tuple[float, float]         # 速度范围（m/s），宁宽勿窄
    d_range: tuple[float, float]         # 最近点斜距范围（m），宁宽勿窄
    window: tuple[float, float]          # 打分时使用的录音时间窗口（秒）
    band: tuple[float, float]            # 打分时使用的频段（Hz）
    harmonics: list[float] = field(default_factory=lambda: [1.0])
    trace_t: np.ndarray | None = None    # 描线点（可选）
    trace_f: np.ndarray | None = None
    # gate = "band" 时：速度–斜距山谷（doppler.VDBand）。None = 老办法，v_range × d_range 的矩形
    vd_band: VDBand | None = None
    f0_range: tuple[float, float] | None = None  # f0 允许范围（Hz）；None = f0 × (1 ± fs_max)

    def v_ok(self, v) -> np.ndarray:
        """地速 v（m/s，数组）能不能是这条曲线的飞机。"""
        v = np.asarray(v, float)
        ok = (v >= self.v_range[0]) & (v <= self.v_range[1])
        if self.vd_band is not None:
            ok &= np.isfinite(self.vd_band.bounds(v)[0])
        return ok

    def d_bounds(self, v) -> tuple[np.ndarray, np.ndarray]:
        """速度 v 下允许的 CPA 斜距 (lo, hi)。矩形：常数；山谷：查表（不允许的速度给 NaN）。"""
        v = np.asarray(v, float)
        lo = np.full(v.shape, float(self.d_range[0]))
        hi = np.full(v.shape, float(self.d_range[1]))
        if self.vd_band is not None:
            bl, bh = self.vd_band.bounds(v)
            lo, hi = np.maximum(lo, bl), np.minimum(hi, bh)   # NaN 会传下去
        return lo, hi

    def vd_ok(self, v, d) -> np.ndarray:
        """（速度, 斜距）这一对合不合理：漏斗 ⑤ 的检查。"""
        lo, hi = self.d_bounds(v)
        d = np.asarray(d, float)
        return self.v_ok(v) & (d >= lo) & (d <= hi)


@dataclass
class ScoreGrid:
    """扫描设置。"""
    dt_max: float = 5.0      # CPA 时刻允许误差（秒）
    dt_step: float = 0.25
    fs_max: float = 0.05     # f0 允许误差（比例）。风、气温、拟合偏差都会让 f0 偏几个百分点，±2.5% 会漏掉正确答案
    fs_step: float = 0.0025

    @property
    def deltas(self):
        n = int(round(self.dt_max / self.dt_step))
        return np.arange(-n, n + 1) * self.dt_step

    @property
    def scales(self):
        n = int(round(self.fs_max / self.fs_step))
        return 1.0 + np.arange(-n, n + 1) * self.fs_step


class BrightnessScorer:
    """沿模拟曲线取频谱图亮度的平均值。"""

    def __init__(self, spec: Spectrogram, ev: EventSpec, frame_step: float = 0.25,
                 freq_tol_bins: int = 1, clip_db: tuple[float, float] = (0.0, 20.0)):
        sub = spec.crop(ev.window[0], ev.window[1], ev.band[0] * 0.9, ev.band[1] * 1.1 * max(ev.harmonics))
        stride = max(1, int(round(frame_step / sub.dt)))
        self.t = sub.t[::stride]
        P = np.clip(sub.db[:, ::stride], *clip_db)
        if freq_tol_bins > 0:  # 允许 ±1 个频率格的误差
            P = maximum_filter1d(P, size=2 * freq_tol_bins + 1, axis=0)
        self.P = P.astype(np.float32)
        self.f0 = sub.f[0]
        self.df = sub.df
        self.ev = ev

    def score(self, freq: np.ndarray, scales: np.ndarray) -> np.ndarray:
        """freq: (M, D, K) 模拟曲线在每帧的频率（基频），返回 (M, D, S) 的平均亮度。"""
        F = self.P.shape[0]
        K = self.P.shape[1]
        out = np.zeros(freq.shape[:2] + (len(scales),), np.float32)
        kk = np.arange(K)
        for si, s in enumerate(scales):
            acc = np.zeros(freq.shape[:2], np.float32)
            cnt = np.zeros(freq.shape[:2], np.float32)
            for h in self.ev.harmonics:
                fb = np.rint((freq * (s * h) - self.f0) / self.df)
                inside = (fb >= 0) & (fb < F)
                # Mask missing or extreme model frequencies before integer conversion.
                fb[~inside] = 0
                vals = self.P[fb.astype(np.int64), kk]
                acc += np.where(inside, vals, 0).sum(-1)
                cnt += inside.sum(-1)
            out[..., si] = acc / np.maximum(cnt, 1)
        return out


class TraceScorer:
    """描线打分：返回均方根误差（Hz，越小越好）。f0 比例用最小二乘闭式求解。"""

    def __init__(self, ev: EventSpec, fs_max: float = 0.05, step: float = 0.25):
        assert ev.trace_t is not None
        t = np.asarray(ev.trace_t, float)
        f = np.asarray(ev.trace_f, float)
        # 对齐到 step 的网格（每格取离格点时刻最近的那个描线点），方便和 δ 扫描共用一次建模。
        # 以前取"每格第一个点"：描线每 0.125 s 一个点时，每隔一格用的是半步之前的频率，
        # 无噪声合成数据上误差下限从 ~0.001 Hz 变成 ~0.06 Hz、δ 偏 0.05 s。
        q = np.rint(t / step)
        err = np.abs(t - q * step)
        order = np.lexsort((err, q))          # 先按格子、再按离格点的距离排序
        _, u = np.unique(q[order], return_index=True)
        pick = order[u]
        self.t = q[pick] * step
        self.f = f[pick]
        self.fs_max = fs_max
        # f0 比例的允许范围：默认 1 ± fs_max；山谷模式下 f0 沿山谷会变（"快而远"和"慢而近"的 f0 不同），
        # 用山谷里出现过的 f0 范围再各放宽 fs_max
        self.s_lo, self.s_hi = 1 - fs_max, 1 + fs_max
        if ev.f0_range is not None:
            self.s_lo = min(self.s_lo, ev.f0_range[0] / ev.f0 * (1 - fs_max))
            self.s_hi = max(self.s_hi, ev.f0_range[1] / ev.f0 * (1 + fs_max))

    def rms(self, freq: np.ndarray) -> np.ndarray:
        """freq: (M, D, K) 模拟曲线在描线点时刻的频率（已乘 f0），返回 (M, D) 的 RMS。"""
        num = (freq * self.f).sum(-1)
        den = (freq * freq).sum(-1)
        s = np.clip(num / np.maximum(den, 1e-9), self.s_lo, self.s_hi)
        r = freq * s[..., None] - self.f
        return np.sqrt((r * r).mean(-1))
