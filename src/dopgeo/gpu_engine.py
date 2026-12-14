"""GPU 版批量打分（CuPy 自定义 CUDA 内核）。只在 backend="gpu" 时被 engine.score_jobs 导入。

设计要点（为什么能保证"结果不变"）：

1. **全程 float64**（亮度和 NumPy 版一样用 float32），而且每一步运算的顺序和 NumPy 版
   （doppler.modeled_curve、TraceScorer.rms、BrightnessScorer.score）一一对应；编译时关掉 FMA（`--fmad=false`），
   每次乘、加都单独舍入，和 CPU 上的 IEEE 运算逐位相同。
   求和的顺序也照 NumPy 来：NumPy 的 sum 视数组内存排列用"成对求和"或"依次相加"（见内核源码开头），
   这里按 CPU 版每种情况实际用的那种算，所以**打分结果和 CPU 逐位一致**（tests/test_gpu.py 检查；
   将来 NumPy 如果改了求和方式，差别也只在 1e-15（float64）/ 1e-7（亮度 float32）量级；
   tests/test_sum_order.py 在没有 GPU 的 CI 上守着这个假设）。
   "逐位一致"指和 x86-64 上的 NumPy 比；ARM（Apple Silicon 等）上 np.interp 可能用 FMA，最后一位会不同。
2. **时间用绝对 Unix 秒**：t = T1 + u、t_e = t − r/c 都和 NumPy 一样在 1.79e9 量级上做，
   插值时才减去航迹起点 t0（两个接近的 double 相减是精确的），所以和 np.interp 的结果逐位相同。
   不能先减参考时间再算——那样反而和 CPU 版的舍入不一样（虽然更精确，但无法逐位对比）。
3. **插值**：航迹是 1 秒等间隔（store.leg 的输出），下标直接算，不用二分查找；
   边界规则和 np.interp 完全相同（左右外推取端点值、正好落在采样点上取该点值）。
4. **argmin / argmax 在主机上用 NumPy 做**（engine.finalize_*），并列时取第一个，和 CPU 版一致。

显存：按"每块最多多少个点"分块，每块的大数组控制在约 1 GB 以内（L4 有 24 GB，留足余量）。

精度为什么不降到 float32：实测 float64 内核已经不是瓶颈（见 docs/06-架构.md §9），
降精度换来的速度在整条流程里看不出来，却要多一套误差分析，不划算。
"""

from __future__ import annotations

import numpy as np

from .backend import batch_size
from .engine import (
    CPU_CHUNK,
    RESULT_KEYS,
    ScoreJob,
    ScorePlan,
    finalize_brightness,
    finalize_trace,
    finalize_trace_brightness,
)

_SRC = r"""
// 和 np.interp 逐位一致的线性插值。航迹第 i 个采样点的时刻是 t0 + i（1 秒等间隔），
// x = t - t0（精确）。tab 是 (K, 6) 行优先：位置 xyz + 速度 xyz。
__device__ __forceinline__ double interp_col(const double* __restrict__ tab, int K, double x, int col) {
    if (isnan(x)) return x;
    if (x < 0.0) return tab[col];                              // 左外推：取第一个点
    if (x >= (double)(K - 1)) return tab[(long long)(K - 1) * 6 + col];  // 右外推 / 正好在最后一点
    double jf = floor(x);
    int j = (int)jf;
    double y0 = tab[(long long)j * 6 + col];
    if (x == jf) return y0;                                    // 正好落在采样点上
    double slope = tab[(long long)(j + 1) * 6 + col] - y0;     // (y1 - y0) / 1.0
    return slope * (x - jf) + y0;
}

// 模拟曲线：每个线程算一个 (候选点 m, 时刻 n) 的听到频率，和 doppler.modeled_curve 逐位一致。
// 模式 0：第 n 列用 u[n]，Nc == Nu。
// 模式 1：第 n 列用 u[clip(kk[n] + off[m], 0, Nu-1)]（只在选中的 δ 上建模）。
extern "C" __global__ void model_curve(
    const double* __restrict__ T1, const int* __restrict__ job, const double* __restrict__ obs,
    const double* __restrict__ u, int Nu, int mode, const int* __restrict__ kk, const int* __restrict__ off, int Nc,
    const double* __restrict__ trk, const long long* __restrict__ trk_off, const int* __restrict__ trk_len,
    const double* __restrict__ trk_t0, const double* __restrict__ c_job,
    double f0, int n_iter, long long M, double* __restrict__ out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * (long long)Nc) return;
    long long m = i / Nc;
    int n = (int)(i - m * Nc);
    int jb = job[m];
    int ui = n;
    if (mode == 1) {
        ui = kk[n] + off[m];
        ui = ui < 0 ? 0 : (ui > Nu - 1 ? Nu - 1 : ui);
    }
    const double tobs = T1[m] + u[ui];                         // 绝对时间，和 NumPy 的 T1 + u 相同
    const double* tab = trk + trk_off[jb] * 6;
    const int K = trk_len[jb];
    const double t0 = trk_t0[jb];
    const double c = c_job[jb];
    const double ox = obs[3 * m], oy = obs[3 * m + 1], oz = obs[3 * m + 2];
    double te = tobs;
    for (int it = 0; it < n_iter; ++it) {                      // 推迟时间不动点迭代
        const double x = te - t0;
        const double dx = interp_col(tab, K, x, 0) - ox;
        const double dy = interp_col(tab, K, x, 1) - oy;
        const double dz = interp_col(tab, K, x, 2) - oz;
        te = tobs - sqrt(dx * dx + dy * dy + dz * dz) / c;     // ((dx²+dy²)+dz²)，和 np.linalg.norm 同序
    }
    const double x = te - t0;
    const double rx = interp_col(tab, K, x, 0) - ox;
    const double ry = interp_col(tab, K, x, 1) - oy;
    const double rz = interp_col(tab, K, x, 2) - oz;
    const double vx = interp_col(tab, K, x, 3);
    const double vy = interp_col(tab, K, x, 4);
    const double vz = interp_col(tab, K, x, 5);
    const double r = sqrt(rx * rx + ry * ry + rz * rz);
    const double vr = (vx * rx + vy * ry + vz * rz) / fmax(r, 1e-6);
    out[i] = f0 / (1.0 + vr / c);
}

// 求和顺序必须和 NumPy 完全一样，结果才能逐位相同。NumPy 的 x.sum(-1) 有两种顺序，取决于数组在内存里的排列：
//  - 最后一轴连续（C 顺序）：成对求和（pairwise summation，numpy/_core/src/umath/loops_utils.h.src 的
//    pairwise_sum：≤128 个数用 8 个累加器展开，更长的对半（按 8 对齐）递归）；
//  - 最后一轴不连续：从 0 开始依次相加。
// CPU 版里 f[:, idx]（花式索引）得到的数组是"候选点那一轴连续"的，所以描线误差、亮度全网格打分都是依次相加；
// 但一块里只有 1 个点时数组又变成连续的，走成对求和。下面两种都实现，由调用方按 CPU 版的情况选。
// g(k) 给出第 k 个加数。
template <typename T, typename G>
__device__ T pw_block(const G& g, int a, int n) {
    if (n < 8) {
        T res = (T)(-0.0);
        for (int i = 0; i < n; ++i) res += g(a + i);
        return res;
    }
    T r0 = g(a), r1 = g(a + 1), r2 = g(a + 2), r3 = g(a + 3);
    T r4 = g(a + 4), r5 = g(a + 5), r6 = g(a + 6), r7 = g(a + 7);
    int i;
    for (i = 8; i < n - (n % 8); i += 8) {
        r0 += g(a + i);     r1 += g(a + i + 1); r2 += g(a + i + 2); r3 += g(a + i + 3);
        r4 += g(a + i + 4); r5 += g(a + i + 5); r6 += g(a + i + 6); r7 += g(a + i + 7);
    }
    T res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    for (; i < n; ++i) res += g(a + i);
    return res;
}

template <typename T, typename G>
__device__ T pw_sum(const G& g, int a, int n) {
    if (n <= 128) return pw_block<T>(g, a, n);
    int n2 = n / 2;
    n2 -= n2 % 8;
    return pw_sum<T>(g, a, n2) + pw_sum<T>(g, a + n2, n - n2);
}

template <typename T, typename G>
__device__ T seq_sum(const G& g, int n) {
    T acc = (T)0;
    for (int k = 0; k < n; ++k) acc += g(k);
    return acc;
}

// np.add.reduce 的结果 = 初值 0 加上（成对或依次）求和
template <typename T, typename G>
__device__ T np_sum(const G& g, int n, bool pairwise) {
    if (pairwise) {
        T z = (T)0;
        return z + pw_sum<T>(g, 0, n);
    }
    return seq_sum<T>(g, n);
}

// 描线误差：每个线程算一个 (候选点 m, δ 下标 j)，和 TraceScorer.rms 逐步对应。
// 帧 k 在 δ_j 下取 f[m, clip(kk[k] + D-1-j)]。f0 比例 s 用最小二乘闭式解并截断到 [lo, hi]。
// pw[m] = 1：这个点在 CPU 版里是单独一块（成对求和），否则依次相加。
extern "C" __global__ void trace_rms(
    const double* __restrict__ f, int Nu, const int* __restrict__ kk, int K, int D,
    const double* __restrict__ F, double lo, double hi, const unsigned char* __restrict__ pw,
    long long M, double* __restrict__ out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * (long long)D) return;
    long long m = i / D;
    int j = (int)(i - m * D);
    const double* row = f + m * (long long)Nu;
    const int o = D - 1 - j;
    const bool p = pw[m] != 0;
    auto x_at = [&](int k) {
        int q = kk[k] + o;
        q = q < 0 ? 0 : (q > Nu - 1 ? Nu - 1 : q);
        return row[q];
    };
    const double num = np_sum<double>([&](int k) { return x_at(k) * F[k]; }, K, p);
    const double den = np_sum<double>([&](int k) { const double x = x_at(k); return x * x; }, K, p);
    double s = num / fmax(den, 1e-9);
    s = fmin(fmax(s, lo), hi);                                 // np.clip
    const double acc = np_sum<double>([&](int k) { const double r = x_at(k) * s - F[k]; return r * r; }, K, p);
    out[i] = sqrt(acc / (double)K);                            // np.mean = 和 / 个数
}

// 亮度：每个线程算一个 (候选点 m, δ 下标 j, f0 比例下标 s)，和 BrightnessScorer.score 逐步对应：
// 频率格 fb = rint((f·(scale·h) − fmin)/df)，落在频谱图里才计数；每个谐波的和是 float32 求和
// （顺序规则同上：pw[m] 或 all_pw 为真时成对求和），谐波之间按 float32 依次相加，结果 = 和 / max(个数, 1)。
extern "C" __global__ void brightness(
    const double* __restrict__ f, int Nu, const int* __restrict__ kk, int K, int D,
    const float* __restrict__ P, int F, double fmin, double df,
    const double* __restrict__ scales, int S, const double* __restrict__ harm, int H,
    const unsigned char* __restrict__ pw, int all_pw, long long M, float* __restrict__ out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long DS = (long long)D * S;
    if (i >= M * DS) return;
    long long m = i / DS;
    long long rem = i - m * DS;
    int j = (int)(rem / S);
    int si = (int)(rem - (long long)j * S);
    const double* row = f + m * (long long)Nu;
    const int o = D - 1 - j;
    const double sc = scales[si];
    const bool p = all_pw != 0 || pw[m] != 0;
    float acc = 0.0f, cnt = 0.0f;
    for (int h = 0; h < H; ++h) {
        const double sh = sc * harm[h];
        int n = 0;
        auto val = [&](int k) {
            int q = kk[k] + o;
            q = q < 0 ? 0 : (q > Nu - 1 ? Nu - 1 : q);
            const double v = rint((row[q] * sh - fmin) / df);
            if (v >= 0.0 && v < (double)F) {
                n += 1;
                // 同一 warp 的相邻线程读取同一时刻、相邻频率，按帧存放可合并读请求。
                return P[(long long)k * F + (long long)v];
            }
            return 0.0f;
        };
        acc += np_sum<float>(val, K, p);
        cnt += (float)n;
    }
    out[i] = acc / fmaxf(cnt, 1.0f);
}
"""

_THREADS = 256
_MAX_POINTS = 1 << 17        # 每块最多 13 万个点（太大了主机端拼数组也慢）

_mod = None
_gpu_used = False


def _cp():
    global _gpu_used
    import cupy as cp
    _gpu_used = True
    return cp


def _module():
    global _mod
    if _mod is None:
        cp = _cp()
        _mod = cp.RawModule(code=_SRC, options=("--fmad=false", "-std=c++14"))
    return _mod


def initialized() -> bool:
    """本进程是否已经用过 GPU（用过之后就不能再 fork 子进程去碰 GPU 了）。"""
    return _gpu_used or _mod is not None


def _launch(name: str, n_threads: int, args):
    if n_threads <= 0:
        return
    k = _module().get_function(name)
    k(((n_threads + _THREADS - 1) // _THREADS,), (_THREADS,), args)


# ---------------------------------------------------------------------------
# 常量上传（每个 ScorePlan 一次）
# ---------------------------------------------------------------------------

def _brightness_data(sc):
    cp = _cp()
    return {
        "P": cp.asarray(np.ascontiguousarray(sc.P.T, dtype=np.float32)),
        "F": int(sc.P.shape[0]),
        "fmin": float(sc.f0),
        "df": float(sc.df),
        "harm": cp.asarray(np.asarray(sc.ev.harmonics, dtype=np.float64)),
    }


class _DevPlan:
    def __init__(self, plan: ScorePlan):
        cp = _cp()
        self.scales = cp.asarray(plan.scales, dtype=cp.float64)
        self.ev = []
        for ep in plan.events:
            sc = ep.scorer
            d = {
                "u_b": cp.asarray(ep.u_b, dtype=cp.float64),
                "kk_b": cp.asarray(ep.kk_b, dtype=cp.int32),
                "ar_b": cp.arange(len(ep.kk_b), dtype=cp.int32),
                **_brightness_data(sc),
            }
            if plan.use_trace:
                ts = ep.tracer
                d.update(u_t=cp.asarray(ep.u_t, dtype=cp.float64), kk_t=cp.asarray(ep.kk_t, dtype=cp.int32),
                         Ftr=cp.asarray(np.asarray(ts.f, dtype=np.float64)),
                         lo=float(ts.s_lo), hi=float(ts.s_hi))
            self.ev.append(d)


def _dev_plan(plan: ScorePlan) -> _DevPlan:
    dp = getattr(plan, "_dev", None)
    if dp is None:
        dp = _DevPlan(plan)
        plan._dev = dp   # 缓存在 plan 上：同一个 plan 只上传一次
    return dp


# ---------------------------------------------------------------------------
# 分块
# ---------------------------------------------------------------------------

def _chunk_points(plan: ScorePlan) -> int:
    """同时保留一张频率矩阵、一次归约结果及候选点元数据。"""
    per_point = []
    for ep in plan.events:
        per_point.append(len(ep.u_b) * 8)
        if plan.use_trace:
            per_point.append(len(ep.u_t) * 8)
    per_point.append(plan.D * len(plan.scales) * 4 if not plan.use_trace else plan.D * 8)
    return batch_size(128 + max(per_point[:-1]) + per_point[-1], _MAX_POINTS)


def _segments(jobs: list[ScoreJob], cap: int):
    """把任务切成若干块，每块的点数 ≤ cap。大任务会被拆开（按点切，结果拼回去即可，点之间互不影响）。"""
    chunk, n = [], 0
    for ji, job in enumerate(jobs):
        s = 0
        M = len(job)
        while s < M:
            take = min(M - s, cap - n)
            chunk.append((ji, s, s + take))
            n += take
            s += take
            if n >= cap:
                yield chunk
                chunk, n = [], 0
    if chunk:
        yield chunk


def _check_track(tr) -> None:
    t = np.asarray(tr.t, dtype=np.float64)
    if len(t) < 2 or not np.all(np.diff(t) == 1.0):
        raise ValueError("GPU 打分要求航迹是 1 秒等间隔（store.leg 的输出）")


# ---------------------------------------------------------------------------
# 一块
# ---------------------------------------------------------------------------

class _Chunk:
    """一块候选点在显存上的数据：点、所属任务、两条航迹表。"""

    def __init__(self, jobs: list[ScoreJob], segs):
        cp = _cp()
        uj = sorted({ji for ji, _, _ in segs})
        local = {ji: i for i, ji in enumerate(uj)}
        self.M = sum(b - a for _, a, b in segs)
        self.T1 = cp.asarray(np.concatenate([jobs[ji].T1[a:b] for ji, a, b in segs]).astype(np.float64))
        self.obs = cp.asarray(np.ascontiguousarray(
            np.concatenate([jobs[ji].obs[a:b] for ji, a, b in segs]), dtype=np.float64))
        self.job = cp.asarray(np.concatenate([np.full(b - a, local[ji], np.int32) for ji, a, b in segs]))
        # CPU 版按 CPU_CHUNK 个点一块算；只有一个点的块（任务点数 % CPU_CHUNK == 1 时的最后一个点）
        # 数组是连续的，NumPy 用成对求和，其余依次相加（见内核源码开头的说明）
        self.pw = cp.asarray(np.concatenate([_single_point_chunk(len(jobs[ji]), a, b) for ji, a, b in segs]))
        self.c = cp.asarray(np.array([float(jobs[ji].c) for ji in uj], np.float64))
        self.trk = []
        for e in range(2):
            if e == 1 and all(jobs[ji].tracks[0] is jobs[ji].tracks[1] for ji in uj):
                self.trk.append(self.trk[0])
                continue
            tabs = [np.ascontiguousarray(np.c_[jobs[ji].tracks[e].P, jobs[ji].tracks[e].V], dtype=np.float64)
                    for ji in uj]
            lens = np.array([len(t) for t in tabs], np.int32)
            offs = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
            t0 = np.array([float(jobs[ji].tracks[e].t[0]) for ji in uj], np.float64)
            self.trk.append((cp.asarray(np.concatenate(tabs)), cp.asarray(offs), cp.asarray(lens), cp.asarray(t0)))

    def model(self, e: int, f0: float, u, kk=None, off=None, n_cols=None):
        """模拟曲线 (M, n_cols)。kk/off 为 None 时 n_cols = len(u)。"""
        cp = _cp()
        Nu = int(u.shape[0])
        mode = 0 if kk is None else 1
        Nc = Nu if mode == 0 else int(n_cols)
        if mode == 0:   # 指针参数不能传 None：给一个用不到的占位数组
            kk = off = cp.zeros(1, dtype=cp.int32)
        out = cp.empty((self.M, Nc), dtype=cp.float64)
        trk, offs, lens, t0 = self.trk[e]
        _launch("model_curve", self.M * Nc,
                (self.T1, self.job, self.obs, u, np.int32(Nu), np.int32(mode), kk, off, np.int32(Nc), trk, offs,
                 lens, t0, self.c, np.float64(f0), np.int32(6), np.int64(self.M), out))
        return out


def _single_point_chunk(M: int, a: int, b: int) -> np.ndarray:
    """任务里第 a..b-1 个点：在 CPU 版里是不是"只有一个点的块"（uint8 标记）。"""
    i = np.arange(a, b)
    return ((M % CPU_CHUNK == 1) & (i == M - 1)).astype(np.uint8)


def _trace_rms(f, d: dict, D: int, pw):
    cp = _cp()
    M, Nu = f.shape
    K = int(d["kk_t"].shape[0])
    out = cp.empty((M, D), dtype=cp.float64)
    _launch("trace_rms", M * D, (f, np.int32(Nu), d["kk_t"], np.int32(K), np.int32(D), d["Ftr"],
                                 np.float64(d["lo"]), np.float64(d["hi"]), pw, np.int64(M), out))
    return out


def _brightness(f, d: dict, kk, D: int, scales, pw, all_pw: bool):
    cp = _cp()
    M, Nu = f.shape
    K = int(kk.shape[0])
    S = int(scales.shape[0])
    out = cp.empty((M, D, S), dtype=cp.float32)
    _launch("brightness", M * D * S,
            (f, np.int32(Nu), kk, np.int32(K), np.int32(D), d["P"], np.int32(d["F"]), np.float64(d["fmin"]),
             np.float64(d["df"]), scales, np.int32(S), d["harm"], np.int32(int(d["harm"].shape[0])),
             pw, np.int32(1 if all_pw else 0), np.int64(M), out))
    return out


def _score_chunk(ch: _Chunk, plan: ScorePlan, dp: _DevPlan) -> dict:
    cp = _cp()
    D = plan.D
    if plan.use_trace:
        R = []
        for e, ep in enumerate(plan.events):
            d = dp.ev[e]
            f = ch.model(e, ep.f0, d["u_t"])
            R.append(cp.asnumpy(_trace_rms(f, d, D, ch.pw)))
            del f
        jr, res = finalize_trace(R[0], R[1], plan.deltas)
        off = cp.asarray((D - 1 - jr).astype(np.int32))
        B = []
        for e, ep in enumerate(plan.events):
            d = dp.ev[e]
            f = ch.model(e, ep.f0, d["u_b"], kk=d["kk_b"], off=off, n_cols=int(d["kk_b"].shape[0]))
            # 描线选中的 δ 上的亮度：CPU 版的数组是 (点, 1, 帧) 连续的，总是成对求和
            B.append(cp.asnumpy(_brightness(f, d, d["ar_b"], 1, dp.scales, ch.pw, True))[:, 0])
            del f
        res.update(finalize_trace_brightness(B[0], B[1], jr, plan))
    else:
        B = []
        for e, ep in enumerate(plan.events):
            d = dp.ev[e]
            f = ch.model(e, ep.f0, d["u_b"])
            B.append(cp.asnumpy(_brightness(f, d, d["kk_b"], D, dp.scales, ch.pw, False)))
            del f
        res = finalize_brightness(B[0], B[1], plan)
    return {k: res[k] for k in RESULT_KEYS}


def score_jobs(jobs: list[ScoreJob], plan: ScorePlan) -> list[dict]:
    """GPU 批量打分。返回和 jobs 一一对应的结果（和 engine.score_job_cpu 的输出格式相同）。"""
    for job in jobs:
        if len(job):
            _check_track(job.tracks[0])
            _check_track(job.tracks[1])
    dp = _dev_plan(plan)
    parts: list[list[tuple[int, dict]]] = [[] for _ in jobs]
    live = [j if len(j) else None for j in jobs]
    idx = [i for i, j in enumerate(live) if j is not None]
    sub = [jobs[i] for i in idx]
    for segs in _segments(sub, _chunk_points(plan)):
        ch = _Chunk(sub, segs)
        res = _score_chunk(ch, plan, dp)
        del ch
        p = 0
        for ji, a, b in segs:
            n = b - a
            parts[idx[ji]].append((a, {k: v[p:p + n] for k, v in res.items()}))
            p += n
    out = []
    for i in range(len(jobs)):
        ps = sorted(parts[i], key=lambda x: x[0])
        if ps:
            out.append({k: np.concatenate([r[k] for _, r in ps]) for k in RESULT_KEYS})
        else:
            out.append({k: np.array([]) for k in RESULT_KEYS})
    return out


def model_curve_points(T1, obs, u, track, f0: float, c: float) -> np.ndarray:
    """测试用：单个任务的模拟曲线 (M, len(u))，对应 doppler.modeled_curve(T1[:,None]+u[None,:], ...)。"""
    cp = _cp()
    job = ScoreJob((track, track), np.asarray(obs, float), np.asarray(T1, float), float(c))
    _check_track(track)
    ch = _Chunk([job], [(0, 0, len(job))])
    return cp.asnumpy(ch.model(0, f0, cp.asarray(np.asarray(u, np.float64))))


def sweep_rms(track, obs, times, c, sweep) -> np.ndarray:
    """单航迹延迟剖面。沿用双事件 CUDA 内核，只有 (位置, 延迟) 传回主机。"""
    cp = _cp()
    _check_track(track)
    job = ScoreJob((track, track), obs, times, c)
    chunk = _Chunk([job], [(0, 0, len(job))])
    f = chunk.model(0, sweep.f0, cp.asarray(sweep.offsets))
    trace = sweep.trace
    data = {"kk_t": cp.asarray(sweep.frame), "Ftr": cp.asarray(np.ascontiguousarray(trace.f, dtype=float)),
            "lo": trace.s_lo, "hi": trace.s_hi}
    # Sweep 的 CPU 实现按连续的最后一维求和。
    return cp.asnumpy(_trace_rms(f, data, len(sweep.delays), cp.ones(len(job), dtype=cp.uint8)))


def single_brightness(track, obs, base, offsets, c, scorer, scales):
    """将每个选中的 (点, 延迟) 作为一行，支持任意间隔的频谱帧。"""
    cp = _cp()
    _check_track(track)
    m, d = base.shape
    job = ScoreJob((track, track), np.repeat(obs, d, axis=0), base.ravel(), c)
    chunk = _Chunk([job], [(0, 0, len(job))])
    f = chunk.model(0, scorer.ev.f0, cp.asarray(offsets, dtype=cp.float64))
    data = _brightness_data(scorer)
    cols = cp.arange(len(offsets), dtype=cp.int32)
    b = _brightness(f, data, cols, 1, cp.asarray(scales, dtype=cp.float64), chunk.pw, True)
    return cp.asnumpy(b.max(-1)).reshape(m, d)


def spectral_peaks(track, obs, epoch, c, scorer, frequencies):
    """直接在设备上归约频率扫描。每格只传回峰值与频率下标。"""
    cp = _cp()
    _check_track(track)
    job = ScoreJob((track, track), obs, np.full(len(obs), epoch), c)
    ch = _Chunk([job], [(0, 0, len(job))])
    f = ch.model(0, 1.0, cp.asarray(scorer.t, dtype=cp.float64))
    cols = cp.arange(len(scorer.t), dtype=cp.int32)
    b = _brightness(f, _brightness_data(scorer), cols, 1, cp.asarray(frequencies), ch.pw, False)[:, 0]
    j = b.argmax(1)
    return cp.asnumpy(b[cp.arange(len(obs)), j]), cp.asnumpy(j)


def spectral_bank(jobs, scorer, frequencies, *, limit=131072, specialized=True,
                  motion="reported", harmonic_weight=0.):
    """Score many trajectories against ONE spectrogram without a per-flight CUDA launch."""
    from .backend import batch_size

    cp = _cp()
    if not jobs:
        return np.empty(0), np.empty(0, dtype=int)
    for job in jobs:
        _check_track(job.tracks[0])
    from .retrieval.arrival import device_ratios, harmonic_score
    from .retrieval.cuda import compatible, tone_energy, tone_peaks

    if motion not in ("reported","arrival"):
        raise ValueError("未知的多普勒模型")

    k = len(scorer.t)
    if limit <= 0:
        raise ValueError("GPU 批量上限必须为正")
    optimized = specialized and compatible(scorer, np.asarray(frequencies))
    per_pitch = 20 if harmonic_weight else 8
    cap = batch_size(512 + 24 * k + per_pitch * len(frequencies), min(limit, (2**31-1)//k))
    data = _brightness_data(scorer)
    cols = cp.arange(k, dtype=cp.int32)
    time = cp.asarray(scorer.t, dtype=cp.float64)
    scales = cp.asarray(frequencies, dtype=cp.float64)
    values, indices = [], []
    for segs in _segments(jobs, cap):
        ch = _Chunk(jobs, segs)
        ratio = device_ratios(ch,time) if motion=="arrival" else ch.model(0, 1., time)
        if optimized and not harmonic_weight:
            top, idx = tone_peaks(ratio, data, scales)
            values.append(top)
            indices.append(idx)
            del ratio, ch
            continue
        if optimized:
            scores = tone_energy(ratio,data,scales)
        else:
            # A fixed linear reduction, even for one-point jobs, makes results batch independent.
            scores = _brightness(ratio, data, cols, 1, scales, cp.zeros_like(ch.pw), False)[:, 0]
        scores = harmonic_score(scores,frequencies,harmonic_weight)
        idx = scores.argmax(1)
        values.append(scores[cp.arange(len(idx)), idx])
        indices.append(idx)
        del ratio, scores, ch
    # Defer the host synchronisation until the final pitch batch has completed.
    return cp.asnumpy(cp.concatenate(values)), cp.asnumpy(cp.concatenate(indices))


def shared_profile(jobs, sweeps, limit):
    """Relative RMS at each shared delay. Never minimize the two clocks separately."""
    from .backend import batch_size

    cp = _cp()
    width = len(sweeps[0].delays)
    cap = batch_size(512 + 8*(max(len(s.offsets) for s in sweeps)+4*width), limit)
    parts = []
    for segs in _segments(jobs, cap):
        chunk = _Chunk(jobs, segs)
        loss = cp.zeros((chunk.M, width), dtype=cp.float64)
        for e, sweep in enumerate(sweeps):
            f = chunk.model(e, sweep.f0, cp.asarray(sweep.offsets, dtype=cp.float64))
            data = dict(kk_t=cp.asarray(sweep.frame), Ftr=cp.asarray(sweep.trace.f, dtype=cp.float64),
                        lo=sweep.trace.s_lo, hi=sweep.trace.s_hi)
            rms = _trace_rms(f, data, width, cp.ones_like(chunk.pw))
            loss += (rms/sweep.f0)**2
            del f, rms
        parts.append(cp.asnumpy(cp.sqrt(loss/len(sweeps))))
    return np.concatenate(parts) if parts else np.empty((0, width))
