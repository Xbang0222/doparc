"""CUDA specialization for the single-tone, unit-Hz pitch sweep in blind retrieval."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# For an integer pitch, first round an approximate bin. Within the guard around a
# half-integer, use exactly the same double expression as the reference kernel.
# For |u|<=32768, |bias|<=8192, the float32 input/product/subtraction error is
# <= (2 * 40960 + 8192 + 32768) * 2**-24 + O(2**-48). Use a per-bin bound to
# avoid taking the expensive divide on an entire warp for almost every frame.
_KERNEL = r"""
extern "C" __global__ void tone(
 const double* __restrict__ ratio, const float* __restrict__ scaled,
 const float* __restrict__ p, const double* __restrict__ freqs, double fmin, double df,
 float bias, int F, int T, int S, int blocks, float* __restrict__ out,
 int* __restrict__ winning) {
    const int m=blockIdx.x / blocks;
    const int s=(blockIdx.x-m*blocks)*blockDim.x + threadIdx.x;
    // A full warp must participate in shuffles, including a possible tail.
    if (s>=S && !winning) return;
    const int base=m*T;
    const double f=(s<S) ? freqs[s] : 0.;
    const float scale=(float)f;
    float acc=0.0f;
    int count=0;
    #pragma unroll __FRAME_UNROLL__
    for(int t=0;t<T;t++) {
        const float v=scaled[base+t]*scale - bias;
        int j=__float2int_rn(v);
        const float guard=0x1.0p-21f*(fabsf(v)+fabsf(bias)+1.f);
        if(!(fabsf(v-(float)j)<0.5f-guard)) {
            j=__double2int_rn((ratio[base+t]*f-fmin)/df);
        }
        if((unsigned)j<(unsigned)F) {
            acc+=p[t*F+j];
            count++;
        }
    }
    float value=acc/(float)max(1,count);
    if(!winning) {
        out[(long long)m*S+s]=value;
        return;
    }
    if(s>=S) value=-__int_as_float(0x7f800000);
    int best=s;
    #pragma unroll
    for(int delta=16;delta>0;delta>>=1) {
        const float v=__shfl_down_sync(0xffffffff,value,delta);
        const int j=__shfl_down_sync(0xffffffff,best,delta);
        if(v>value || (v==value && j<best)) {
            value=v;
            best=j;
        }
    }
    if(!(s&31) && s<S) {
        const long long offset=(long long)m*((S+31)/32)+(s/32);
        out[offset]=value;
        winning[offset]=best;
    }
}
"""


def unroll_factor(capability):
    """Loop lengths measured on A100 and L4. Other architectures keep the baseline setting."""
    return {"80": 16, "89": 8}.get(str(capability), 4)


@lru_cache(maxsize=3)
def _kernel(unroll):
    import cupy as cp

    source = _KERNEL.replace("__FRAME_UNROLL__", str(unroll))
    return cp.RawKernel(source, "tone", options=("--fmad=false", "-std=c++17"))


def compatible(scorer, freqs):
    return (
        tuple(scorer.ev.harmonics) == (1,)
        and 0.01 <= scorer.df <= 100
        and abs(scorer.f0) <= 8192 * scorer.df
        and scorer.P.size < 2**31
        and np.all((freqs >= 1) & (freqs <= 32768) & (np.floor(freqs) == freqs))
    )


def _tone(ratio, data, freqs, *, peaks):
    import cupy as cp

    # RawKernel receives pointers only. Views, mixed dtypes or a stale frame
    # count must never become an out-of-bounds device read.
    if ratio.ndim != 2 or freqs.ndim != 1:
        raise ValueError("需要二维频移矩阵和一维音调序列")
    m, t = ratio.shape
    s, f = len(freqs), data["F"]
    if min(m, t, s, f) < 1 or data["P"].shape != (t, f) or not 0 < data["df"] < np.inf:
        raise ValueError("频率间隔、频谱或音调维度无效")
    blocks = (s + 127) // 128
    if max(m * t, t * f, m * blocks, s + 127) >= 2**31:
        raise ValueError("分批的时频数组过大")
    ratio = cp.ascontiguousarray(ratio, dtype=cp.float64)
    freqs = cp.ascontiguousarray(freqs, dtype=cp.float64)
    power = cp.ascontiguousarray(data["P"], dtype=cp.float32)
    width = (s + 31) // 32 if peaks else s
    out = cp.empty((m, width), cp.float32)
    winners = cp.empty((m, width), cp.int32) if peaks else np.uint64(0)
    scaled = (ratio / data["df"]).astype(cp.float32)
    kernel = _kernel(unroll_factor(cp.cuda.Device().compute_capability))
    kernel(
        (m * blocks,),
        (128,),
        (
            ratio,
            scaled,
            power,
            freqs,
            np.float64(data["fmin"]),
            np.float64(data["df"]),
            np.float32(data["fmin"] / data["df"]),
            np.int32(data["F"]),
            np.int32(t),
            np.int32(s),
            np.int32(blocks),
            out,
            winners,
        ),
    )
    return out, winners


def tone_energy(ratio, data, freqs):
    """Full pitch matrix, including the harmonics and diagnostic paths."""
    return _tone(ratio, data, freqs, peaks=False)[0]


def tone_peaks(ratio, data, freqs):
    """Reduce each 32-pitch warp, then choose the first winning warp per point."""
    import cupy as cp

    values, winners = _tone(ratio, data, freqs, peaks=True)
    row = cp.arange(len(values))
    col = values.argmax(axis=1)
    return values[row, col], winners[row, col].astype(cp.int64)
