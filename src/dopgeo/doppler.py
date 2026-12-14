"""多普勒物理：理想直线模型（用于拟合）+ 真实航迹模型（用于精确打分）。

核心公式（声源运动、听者静止、空气静止）：

    f_听到 = f0 / (1 + v_r / c)

  f0  : 螺旋桨发出的原始频率（叶片通过频率或其谐波）
  c   : 声速（约 343 m/s，随气温变化：c ≈ 331.3 + 0.606 × 摄氏度）
  v_r : 飞机"远离听者"方向的速度分量（径向速度），远离为正、靠近为负

视频里博主特别强调的坑："推迟时间"（retarded time）。
  在 t 时刻听到的声音，是飞机在更早的 t_e 时刻发出的，满足
      t = t_e + |P(t_e) - O| / c
  所以计算 t 时刻听到的频率，必须用 t_e 时刻飞机的位置和速度，而不是 t 时刻的。
  这不是"整体平移几秒"那么简单：飞机靠近时延迟短、远离时延迟长，曲线会变形。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .backend import CPU, Backend, batch_size


def speed_of_sound(temp_c: float = 20.0) -> float:
    """干燥空气中的声速（m/s）。"""
    return 331.3 + 0.606 * temp_c


# ---------------------------------------------------------------------------
# 1. 理想模型：飞机匀速直线飞行
# ---------------------------------------------------------------------------

def straight_line_curve(t_obs, f0: float, v: float, d: float, t_cpa_obs: float, c: float = 343.0):
    """匀速直线飞过时，听者在 t_obs 时刻听到的频率。

    参数
      f0        : 原始频率 (Hz)
      v         : 飞机速度 (m/s)
      d         : 最近点（CPA）时的斜距 (m)，也就是飞机离听者最近时的直线距离
      t_cpa_obs : "延迟 CPA 时刻"——飞机在最近点发出的声音到达听者的时刻（录音时间轴上，秒）
      c         : 声速

    推导（闭式解，不需要迭代）：
      设飞机在最近点的时刻为 τ，s = t_e - τ 为发声时刻相对最近点的偏移，
      飞机到听者距离 r(s) = sqrt(v²s² + d²)。
      听到时刻 t = τ + s + r(s)/c。令 u = t - τ，解二次方程得
          s = [c²u - sqrt(v²c²u² + (c²-v²)d²)] / (c² - v²)
      径向速度 v_r = v · (v s) / r(s)。
    """
    return _straight(np.asarray(t_obs, dtype=float), f0, v, d, t_cpa_obs, c, np)


def _straight(t_obs, f0, v, d, t_cpa_obs, c, xp):
    """共享的浮点公式，xp 为 NumPy 或 CuPy。"""
    tau = t_cpa_obs - d / c
    u = t_obs - tau
    c2, v2 = c * c, v * v
    s = (c2 * u - xp.sqrt(v2 * c2 * u * u + (c2 - v2) * d * d)) / (c2 - v2)
    r = xp.sqrt(v2 * s * s + d * d)
    v_r = v * v * s / r
    return f0 / (1.0 + v_r / c)


@dataclass
class FitResult:
    f0: float
    v: float
    d: float
    t_cpa: float
    rms_hz: float
    n_points: int
    # 自助法（bootstrap）给出的 95% 区间
    f0_range: tuple[float, float]
    v_range: tuple[float, float]
    d_range: tuple[float, float]
    t_cpa_range: tuple[float, float]

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def fit_straight_line(t, f, c: float = 343.0, weights=None, n_boot: int = 200, seed: int = 0,
                      v_bounds=(15.0, 160.0), d_bounds=(30.0, 15000.0)) -> FitResult:
    """把理想直线模型拟合到提取出的曲线点 (t, f) 上，得到速度 v、斜距 d、f0、CPA 时刻。

    用"块自助法"估计不确定区间：曲线点是连续的、误差相关，按块重采样比逐点重采样更诚实。
    """
    t = np.asarray(t, float)
    f = np.asarray(f, float)
    w = np.ones_like(t) if weights is None else np.asarray(weights, float)

    # 初值：f0 取首尾频率的中间值；CPA 取频率下降最快的位置
    order = np.argsort(t)
    t, f, w = t[order], f[order], w[order]
    f_hi, f_lo = np.percentile(f, 95), np.percentile(f, 5)
    f0_init = 2 * f_hi * f_lo / (f_hi + f_lo)
    ratio = max(f_hi / max(f_lo, 1e-6), 1.0001)
    v_init = float(np.clip(c * (ratio - 1) / (ratio + 1), v_bounds[0] + 1, v_bounds[1] - 1))
    df = np.gradient(f, t) if len(t) > 3 else np.zeros_like(t)
    t_init = float(t[np.argmin(df)]) if len(t) > 3 else float(np.mean(t))

    lo = [f_lo * 0.8, v_bounds[0], d_bounds[0], t.min() - 60]
    hi = [f_hi * 1.2, v_bounds[1], d_bounds[1], t.max() + 60]

    def solve(tt, ff, ww, p0):
        def resid(p):
            return (straight_line_curve(tt, p[0], p[1], p[2], p[3], c) - ff) * np.sqrt(ww)
        best = None
        for d0 in (300.0, 800.0, 2000.0, 5000.0):
            x0 = np.clip([p0[0], p0[1], d0, p0[3]], np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            r = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=1.0)
            if best is None or r.cost < best.cost:
                best = r
        return best.x

    p = solve(t, f, w, [f0_init, v_init, 800.0, t_init])
    res = straight_line_curve(t, *p, c=c) - f
    rms = float(np.sqrt(np.mean(res ** 2)))

    rng = np.random.default_rng(seed)
    n = len(t)
    block = max(3, n // 15)
    boots = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block), size=int(np.ceil(n / block)))
        idx = np.concatenate([np.arange(s, min(n, s + block)) for s in starts])[:n]
        try:
            boots.append(solve(t[idx], f[idx], w[idx], p))
        except Exception:  # noqa: BLE001 - 个别重采样失败不影响整体
            continue
    boots = np.array(boots) if boots else np.array([p])
    q = np.percentile(boots, [2.5, 97.5], axis=0)
    rngs = [(float(q[0, i]), float(q[1, i])) for i in range(4)]
    return FitResult(f0=float(p[0]), v=float(p[1]), d=float(p[2]), t_cpa=float(p[3]),
                     rms_hz=rms, n_points=n, f0_range=rngs[0], v_range=rngs[1],
                     d_range=rngs[2], t_cpa_range=rngs[3])


# ---------------------------------------------------------------------------
# 1b. 速度–斜距"山谷"（v–d 带）：比"速度范围 × 斜距范围"更诚实的约束
# ---------------------------------------------------------------------------

@dataclass
class VDBand:
    """一条曲线允许的（速度, 斜距）组合。

    ELI5：一条多普勒曲线经常分不清"快而远"还是"慢而近"——两种情况听起来几乎一样，
    在 (v, d) 平面上是一条又长又窄的"山谷"。直线拟合只给出谷底的一个点，自助法区间只反映噪声，
    不反映这种"模型本身分不清"，所以真值常常落在区间外面（合成基准里实测到）。
    这里把整条山谷记下来：对每个速度 v，列出描线误差不超过 rms_thr 的斜距范围 [d_lo, d_hi]。
    搜索时拿 ADS-B 里**这架飞机自己的速度**去查表，判断它的斜距合不合理。

    声速：(v, d, c) 同时乘同一个比例 k 时曲线完全不变（推导见 fit_vd_band），
    所以声速未知时，把山谷按 k ∈ c_range / c_ref 展开即可，不用重新拟合。
    """
    v: np.ndarray          # 速度网格（m/s），升序
    d_lo: np.ndarray       # 每个速度允许的最小 CPA 斜距（m）；NaN = 这个速度不允许
    d_hi: np.ndarray
    f0_lo: float           # 山谷里出现过的 f0（Hz）范围
    f0_hi: float
    rms_min: float         # 网格上的最小描线误差（Hz）
    rms_thr: float         # 允许的描线误差上限（Hz）
    c_ref: float           # 拟合时用的声速
    c_range: tuple[float, float] | None  # 展开用的声速范围；None = 不展开

    def bounds(self, v):
        """速度 v（标量或数组）→ 允许的斜距 (d_lo, d_hi)；不允许的速度给 NaN。"""
        v = np.asarray(v, float)
        ok = np.isfinite(self.d_lo)
        if not ok.any():
            nan = np.full(v.shape, np.nan)
            return nan, nan.copy()
        vv = self.v[ok]
        lo = np.interp(v, vv, self.d_lo[ok], left=np.nan, right=np.nan)
        hi = np.interp(v, vv, self.d_hi[ok], left=np.nan, right=np.nan)
        return lo, hi

    def contains(self, v, d):
        lo, hi = self.bounds(v)
        d = np.asarray(d, float)
        return (d >= lo) & (d <= hi)   # NaN 比较为 False

    @property
    def v_range(self) -> tuple[float, float]:
        ok = np.isfinite(self.d_lo)
        return (float(self.v[ok].min()), float(self.v[ok].max())) if ok.any() else (np.nan, np.nan)

    @property
    def d_range(self) -> tuple[float, float]:
        ok = np.isfinite(self.d_lo)
        return (float(self.d_lo[ok].min()), float(self.d_hi[ok].max())) if ok.any() else (np.nan, np.nan)

    def to_dict(self) -> dict:
        def r(a, nd):
            return [None if not np.isfinite(x) else round(float(x), nd) for x in a]
        return {"v": r(self.v, 2), "d_lo": r(self.d_lo, 1), "d_hi": r(self.d_hi, 1),
                "f0_lo": round(self.f0_lo, 3), "f0_hi": round(self.f0_hi, 3),
                "rms_min": round(self.rms_min, 4), "rms_thr": round(self.rms_thr, 4), "c_ref": self.c_ref,
                "c_range": None if self.c_range is None else list(self.c_range)}

    @classmethod
    def from_dict(cls, d: dict) -> VDBand:
        def a(x):
            return np.array([np.nan if v is None else v for v in x], float)
        return cls(v=a(d["v"]), d_lo=a(d["d_lo"]), d_hi=a(d["d_hi"]), f0_lo=float(d["f0_lo"]),
                   f0_hi=float(d["f0_hi"]), rms_min=float(d["rms_min"]), rms_thr=float(d["rms_thr"]),
                   c_ref=float(d["c_ref"]), c_range=None if d.get("c_range") is None else tuple(d["c_range"]))


def vd_profile(t, f, c: float = 343.0, *, t_cpa: float | None = None, v_grid=None, d_grid=None,
               tc_half_s: float = 15.0, tc_step_s: float = 1.0, max_points: int = 300,
               backend: Backend = CPU) -> dict:
    """剖面拟合：在 (v, d) 网格的每个点上，求直线模型能达到的最小描线误差 rms(v, d)。

    f0 用最小二乘闭式解；延迟 CPA 时刻在 t_cpa ± tc_half_s 内按 tc_step_s 扫描，再抛物线细化。
    返回 {"v", "d", "rms" (nv, nd), "f0" (nv, nd), "c", "t_cpa"}。
    """
    t = np.asarray(t, float)
    f = np.asarray(f, float)
    order = np.argsort(t)
    t, f = t[order], f[order]
    if len(t) > max_points:  # 描线点高度相关（FFT 窗重叠），均匀抽一部分不损失信息，省计算
        idx = np.unique(np.linspace(0, len(t) - 1, max_points).round().astype(int))
        t, f = t[idx], f[idx]
    if t_cpa is None:
        t_cpa = fit_straight_line(t, f, c=c, n_boot=0).t_cpa
    # 网格：速度 10–160 m/s（美国 1 万英尺以下限速 250 节 ≈ 129 m/s，加上顺风）；
    # 斜距 30 m – 20 km（再远基本听不到），对数均匀，相邻两格差 2.2%
    v_grid = np.arange(10.0, 161.0, 1.0) if v_grid is None else np.atleast_1d(np.asarray(v_grid, float))
    d_grid = np.geomspace(30.0, 20000.0, 301) if d_grid is None else np.atleast_1d(np.asarray(d_grid, float))
    tcs = t_cpa + np.arange(-tc_half_s, tc_half_s + 1e-9, tc_step_s)
    xp = np
    block = 32
    if backend.is_gpu:
        import cupy as xp

        block = batch_size(8 * 10 * len(tcs) * len(t), 8192)
    t, f, tcs = map(xp.asarray, (t, f, tcs))
    shape = (len(v_grid), len(d_grid))
    vv = xp.repeat(xp.asarray(v_grid), len(d_grid))
    dd = xp.tile(xp.asarray(d_grid), len(v_grid))
    R, F0 = xp.empty_like(vv), xp.empty_like(vv)

    def evaluate(v, d, tc):
        g = _straight(t, 1.0, v, d, tc, c, xp)
        f0 = (g * f).sum(-1) / xp.maximum((g * g).sum(-1), 1e-12)
        return ((f0[..., None] * g - f) ** 2).mean(-1), f0

    for start in range(0, len(vv), block):
        sl = slice(start, start + block)
        v, d = vv[sl, None], dd[sl, None]
        r2, f0 = evaluate(v[:, None], d[:, None], tcs[:, None])
        j0 = r2.argmin(1)
        rows = xp.arange(len(j0))
        best, freq = r2[rows, j0], f0[rows, j0]
        if len(tcs) >= 3:
            j = xp.clip(j0, 1, len(tcs) - 2)
            y0, y1, y2 = r2[rows, j - 1], r2[rows, j], r2[rows, j + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / xp.where(den > 0, den, 1.0)
            good = (j0 == j) & (den > 0) & (xp.abs(off) <= 1.0)
            # 抛物线只提议时刻，必须重算实际残差，避免尖 V 形误差产生假的零误差。
            tc_ref = tcs[j] + xp.where(good, off, 0.0) * tc_step_s
            r1, f01 = evaluate(v, d, tc_ref[:, None])
            use = good & (r1 < best)
            best, freq = xp.where(use, r1, best), xp.where(use, f01, freq)
        R[sl], F0[sl] = xp.sqrt(best), freq
    if backend.is_gpu:
        R, F0 = xp.asnumpy(R), xp.asnumpy(F0)
    R, F0 = R.reshape(shape), F0.reshape(shape)
    return {"v": v_grid, "d": d_grid, "rms": R, "f0": F0, "c": float(c), "t_cpa": float(t_cpa)}


def band_from_profile(prof: dict, *, tol: float = 1.0, floor_hz: float = 1.0,
                      c_range: tuple[float, float] | None = (325.0, 355.0)) -> VDBand:
    """从剖面拟合结果划出山谷：rms ≤ rms_min + max(tol·rms_min, floor_hz)，再按声速范围展开。"""
    v_grid, d_grid, R, F0, c = prof["v"], prof["d"], prof["rms"], prof["f0"], prof["c"]
    rms_min = float(R.min())
    thr = rms_min + max(tol * rms_min, floor_hz)
    allowed = R <= thr
    step = float(d_grid[1] / d_grid[0]) if len(d_grid) > 1 else 1.0
    lo = np.full(len(v_grid), np.nan)
    hi = np.full(len(v_grid), np.nan)
    for i in range(len(v_grid)):
        js = np.flatnonzero(allowed[i])
        if len(js):
            lo[i], hi[i] = d_grid[js[0]] / step, d_grid[js[-1]] * step   # 往外多放一格
    # 速度方向也往外多放一格：山谷是斜的（d ∝ v² 附近），窄山谷可能从两行网格之间穿过
    lo0, hi0 = lo.copy(), hi.copy()
    for i in range(len(v_grid)):
        nb = [k for k in (i - 1, i, i + 1) if 0 <= k < len(v_grid) and np.isfinite(lo0[k])]
        if nb:
            lo[i], hi[i] = min(lo0[k] for k in nb), max(hi0[k] for k in nb)
    f0s = F0[allowed]
    if c_range is not None:
        ks = np.linspace(c_range[0] / c, c_range[1] / c, 13)
        ok = np.isfinite(lo)
        L = np.full((len(ks), len(v_grid)), np.nan)
        H = np.full_like(L, np.nan)
        if ok.any():
            for a, k in enumerate(ks):
                L[a] = k * np.interp(v_grid / k, v_grid[ok], lo[ok], left=np.nan, right=np.nan)
                H[a] = k * np.interp(v_grid / k, v_grid[ok], hi[ok], left=np.nan, right=np.nan)
        with np.errstate(all="ignore"):
            any_ok = np.isfinite(L).any(0)
            lo = np.where(any_ok, np.nanmin(np.where(np.isfinite(L), L, np.inf), 0), np.nan)
            hi = np.where(any_ok, np.nanmax(np.where(np.isfinite(H), H, -np.inf), 0), np.nan)
    return VDBand(v=v_grid, d_lo=lo, d_hi=hi, f0_lo=float(f0s.min()), f0_hi=float(f0s.max()),
                  rms_min=rms_min, rms_thr=float(thr), c_ref=float(c),
                  c_range=None if c_range is None else (float(c_range[0]), float(c_range[1])))


def fit_vd_band(t, f, c: float = 343.0, *, tol: float = 1.0, floor_hz: float = 1.0,
                c_range: tuple[float, float] | None = (325.0, 355.0), t_cpa: float | None = None,
                v_grid=None, d_grid=None, tc_half_s: float = 15.0, tc_step_s: float = 1.0,
                max_points: int = 300, return_grid: bool = False, backend: Backend = CPU):
    """在 (v, d) 网格上做剖面拟合（vd_profile），划出允许的山谷（band_from_profile）。

    允许条件：rms(v, d) ≤ rms_thr = rms_min + max(tol × rms_min, floor_hz)。
      - tol：相对容差。吸收直线模型和真实航迹的差别（轻微转弯、爬升、变速）和噪声；
      - floor_hz：绝对下限。描线特别干净（rms_min 很小）时，模型误差相对噪声就显得很大，不能只按比例。
    默认 tol = 1.0、floor = 1.0 Hz（"不超过最佳的 2 倍、或比最佳多不到 1 Hz，取较宽的"），来自 800 个模拟事件的校准
    （scripts/calib_band.py，docs/08 第 7 节）：飞机基本直飞时真值 100% 在山谷里，轻微机动约 93%。

    声速展开：straight_line_curve 里 c、v、d 只以 v/c、d/c、d/v 的形式出现，
    所以 (k·v, k·d, k·c) 和 (v, d, c) 给出同一条曲线。声速真值在 c_range 里时，
    允许的 (v, d) = ∪_k k × 山谷(c_ref)，k ∈ [c_lo/c_ref, c_hi/c_ref]。
    """
    prof = vd_profile(t, f, c, t_cpa=t_cpa, v_grid=v_grid, d_grid=d_grid, tc_half_s=tc_half_s,
                      tc_step_s=tc_step_s, max_points=max_points, backend=backend)
    band = band_from_profile(prof, tol=tol, floor_hz=floor_hz, c_range=c_range)
    return (band, prof) if return_grid else band


# ---------------------------------------------------------------------------
# 2. 真实航迹模型：用 ADS-B 插值出的飞机轨迹，算任意听者位置会听到的曲线
# ---------------------------------------------------------------------------

def _norm3(dx, dy, dz):
    """sqrt(dx² + dy² + dz²)，相加顺序 ((dx²+dy²)+dz²) 和 np.linalg.norm(axis=-1) 完全相同（结果逐位一致）。"""
    return np.sqrt(dx * dx + dy * dy + dz * dz)


def _emission(t_obs, traj_t, traj_xyz, obs_xyz, c: float, n_iter: int):
    """emission_times 的实现：按 x/y/z 三个分量分别算，不建 (M, T, 3) 的大数组。

    以前写成 np.stack + np.linalg.norm(axis=-1)，在长度为 3 的轴上求和非常慢（占建模时间的一半）；
    现在每一步的运算和运算顺序都没变，所以结果逐位相同，只是快了。返回 t_e 和发声位置的三个分量。
    """
    obs = np.atleast_2d(obs_xyz)
    ox, oy, oz = (obs[:, k][:, None] for k in range(3))          # (M,1)
    t_obs = np.asarray(t_obs, float)
    if t_obs.ndim == 1:
        t_obs = np.broadcast_to(t_obs, (obs.shape[0], t_obs.size))
    cols = [np.ascontiguousarray(traj_xyz[:, k], dtype=float) for k in range(3)]

    def pos(tq):
        return [np.interp(tq, traj_t, col) for col in cols]

    t_e = t_obs
    for _ in range(n_iter):
        px, py, pz = pos(t_e)
        t_e = t_obs - _norm3(px - ox, py - oy, pz - oz) / c
    return t_e, pos(t_e)


def emission_times(t_obs, traj_t, traj_xyz, obs_xyz, c: float = 343.0, n_iter: int = 6):
    """求"推迟时间"：对每个听到时刻 t_obs，求发声时刻 t_e，使 t_obs = t_e + |P(t_e)-O|/c。

    用不动点迭代 t_e ← t_obs - |P(t_e) - O|/c。因为飞机速度远小于声速，
    每次迭代误差缩小到 v/c（约 1/3）以下，6 次就到毫秒级。

    traj_t   : (K,) 航迹采样时刻（秒，单调递增）
    traj_xyz : (K, 3) 航迹位置（米，本地坐标）
    obs_xyz  : (M, 3) 听者位置；t_obs 可以是 (T,) 或 (M, T)
    返回 t_e、发声位置 P (M,T,3)
    """
    t_e, p = _emission(t_obs, traj_t, traj_xyz, obs_xyz, c, n_iter)
    return t_e, np.stack(p, axis=-1)


def modeled_curve(t_obs, traj_t, traj_xyz, traj_vel, obs_xyz, f0: float, c: float = 343.0):
    """真实航迹 + 推迟时间 → 听者在 t_obs 各时刻听到的频率 (M, T)。

    traj_vel : (K, 3) 飞机速度矢量（米/秒），来自 ADS-B 的地速、航向、升降率

    （按分量计算，和以前 np.stack / np.linalg.norm / np.sum(axis=-1) 的写法逐位一致。
    GPU 版 gpu_engine 的 model_curve 内核按同样的顺序计算。）
    """
    t_e, (px, py, pz) = _emission(t_obs, traj_t, traj_xyz, obs_xyz, c, 6)
    vx, vy, vz = (np.interp(t_e, traj_t, np.ascontiguousarray(traj_vel[:, k], dtype=float)) for k in range(3))
    obs = np.atleast_2d(obs_xyz)
    rx, ry, rz = px - obs[:, 0][:, None], py - obs[:, 1][:, None], pz - obs[:, 2][:, None]
    r = _norm3(rx, ry, rz)
    v_r = (vx * rx + vy * ry + vz * rz) / np.maximum(r, 1e-6)
    return f0 / (1.0 + v_r / c)


def modeled_curve_naive(t_obs, traj_t, traj_xyz, traj_vel, obs_xyz, f0: float, c: float = 343.0):
    """【错误示范】直接用 t_obs 时刻的飞机速度算频率（忽略声音传播时间）。

    保留这个函数只是为了在文档里对比"错误做法"和"正确做法"的区别。
    """
    t_obs = np.asarray(t_obs, float)
    p = np.stack([np.interp(t_obs, traj_t, traj_xyz[:, k]) for k in range(3)], axis=-1)[None]
    vel = np.stack([np.interp(t_obs, traj_t, traj_vel[:, k]) for k in range(3)], axis=-1)[None]
    obs = np.atleast_2d(obs_xyz)[:, None, :]
    rvec = p - obs
    r = np.linalg.norm(rvec, axis=-1)
    v_r = np.sum(vel * rvec, axis=-1) / np.maximum(r, 1e-6)
    return f0 / (1.0 + v_r / c)


def delayed_cpa(traj_t, traj_xyz, obs_xyz, c: float = 343.0):
    """对每个听者，求：飞机最近点时刻 t_cpa、最近斜距 d_cpa、延迟 CPA 时刻（= t_cpa + d_cpa/c）。

    traj 已经是 1 秒（或更细）采样；先粗找最小值，再用抛物线插值细化到亚秒级。
    返回 (t_cpa, d_cpa, t_delayed, idx)
    """
    obs = np.atleast_2d(obs_xyz)
    M, K = len(obs), len(traj_t)
    px, py, pz = (np.ascontiguousarray(traj_xyz[:, k], dtype=float) for k in range(3))
    # 分块算距离矩阵 (块, K)，每块只留下最近点附近的 3 个距离，不保存整张 (M, K) 矩阵。
    # 距离按分量算：((dx²+dy²)+dz²) 和以前 (diff*diff).sum(-1) 的相加顺序相同，结果逐位一致。
    i = np.empty(M, dtype=np.intp)
    y0, y1, y2, d_i = (np.empty(M) for _ in range(4))
    ch = max(1, (1 << 17) // max(K, 1))      # 每块约 13 万个距离（1 MB），放得进 CPU 缓存
    for s in range(0, M, ch):
        o = obs[s:s + ch]
        d = _norm3(px[None, :] - o[:, 0, None], py[None, :] - o[:, 1, None], pz[None, :] - o[:, 2, None])
        ic = np.argmin(d, axis=1)
        iic = np.clip(ic, 1, K - 2)
        rows = np.arange(len(ic))
        i[s:s + ch] = ic
        y0[s:s + ch], y1[s:s + ch], y2[s:s + ch] = d[rows, iic - 1], d[rows, iic], d[rows, iic + 1]
        d_i[s:s + ch] = d[rows, ic]
    ii = np.clip(i, 1, K - 2)
    denom = y0 - 2 * y1 + y2
    off = np.where(np.abs(denom) > 1e-9, 0.5 * (y0 - y2) / denom, 0.0)
    off = np.clip(off, -1, 1)
    dt = np.diff(traj_t).mean() if K > 1 else 1.0
    t_c = traj_t[ii] + off * dt
    d_c = y1 - 0.25 * (y0 - y2) * off
    # 最近点落在航迹端点上时，说明这段航迹没覆盖到真正的最近点
    at_edge = (i == 0) | (i == K - 1)
    t_c = np.where(at_edge, traj_t[i], t_c)
    d_c = np.where(at_edge, d_i, d_c)
    return t_c, d_c, t_c + d_c / c, i
