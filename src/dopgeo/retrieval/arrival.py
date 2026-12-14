"""Doppler ratios from path geometry, independent of reported ADS-B velocities.

On a linear subsonic segment with initial relative position r, velocity v and
reception time d relative to its start, solve ||r + v q|| = c (d - q).
The smaller root is evaluated in conjugate form to avoid cancellation.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


def ratio(times,track,xyz,c,window=.5):
    """Average compression of the emission-time axis within each analysis window."""
    if not np.isfinite(window) or window<=0 or c<=0:
        raise ValueError("窗长和声速必须为正")
    dt=np.diff(track.t)
    if not np.all(dt>0):
        raise ValueError("航迹时间必须严格递增")
    velocity=np.diff(track.P,axis=0)/dt[:,None]
    if np.any(np.linalg.norm(velocity,axis=1)>=c):
        raise ValueError("轨迹段必须亚声速")
    clocks=track.t-track.t[0]
    t=np.asarray(times,dtype=float)-track.t[0]
    result=[]
    for point in np.atleast_2d(xyz):
        r=track.P-point
        arrival=clocks+np.linalg.norm(r,axis=1)/c
        # The first/last STFT centre is exactly half a window from the edge.
        # Extend no farther than the track when the edge lies in the guard band.
        def emit(tr,positions=r,arr=arrival):
            j=np.clip(np.searchsorted(arr,tr,side="right")-1,0,len(dt)-1)
            d=tr-clocks[j]
            offset,v=positions[j],velocity[j]
            a=c*c-(v*v).sum(-1)
            b=c*c*d+(offset*v).sum(-1)
            constant=(c*d)**2-(offset*offset).sum(-1)
            denom=b+np.sqrt(np.maximum(b*b-a*constant,0))
            q=constant/np.maximum(denom,1e-12)
            return clocks[j]+np.clip(q,0,dt[j])
        result.append((emit(t+window/2)-emit(t-window/2))/window)
    return np.asarray(result)


def harmonic_score(energy,frequencies,weight):
    """Add only overlapping evidence at octave-related pitch bins (1 Hz grid)."""
    if not weight:
        return energy
    if not 0<weight<=1 or len(frequencies)!=energy.shape[1] or not np.all(np.diff(frequencies)==1):
        raise ValueError("谐波打分需要连续 1 Hz 网格和 (0,1] 权重")
    # A single contiguous source range maps to every other bin one octave up.
    start=int(frequencies[0])
    n=(len(frequencies)-start+1)//2
    if n<=0:
        return energy
    bonus=energy.copy()
    bonus.fill(0)
    a,b=energy[:,:n],energy[:,start:start+2*n:2]
    # NumPy ufuncs dispatch to CuPy via __array_ufunc__.
    support=np.maximum(0,np.minimum(a,b)-1)
    bonus[:,:n]=support
    high=bonus[:,start:start+2*n:2]
    high[:]=np.maximum(high,support)
    return energy+weight*bonus


_SOURCE=r"""
__device__ double emit(const double* tab, int K, const double *obs, double time, double c) {
    int lo=0, hi=K-1;
    while (hi-lo>1) {
        int mid=(lo+hi)/2;
        const double* p=tab+6*mid;
        double x=p[0]-obs[0], y=p[1]-obs[1], z=p[2]-obs[2];
        if (mid+sqrt(x*x+y*y+z*z)/c<=time) lo=mid;
        else hi=mid;
    }
    const double* p=tab+6*lo;
    double x=p[0]-obs[0], y=p[1]-obs[1], z=p[2]-obs[2];
    double vx=p[6]-p[0], vy=p[7]-p[1], vz=p[8]-p[2], d=time-lo;
    double a=c*c-(vx*vx+vy*vy+vz*vz), b=c*c*d+(x*vx+y*vy+z*vz);
    double constant=(c*d)*(c*d)-(x*x+y*y+z*z);
    double q=constant/fmax(b+sqrt(fmax(b*b-a*constant,0.)),1.e-12);
    return lo+fmin(1.,fmax(0.,q));
}
extern "C" __global__ void arrival(
 const double* base,const int* job,const double* xyz,const double* u,int cols,
 const double* tab,const long long* offs,const int* lens,const double* t0,
 const double* speed,long long n,double* out) {
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (idx>=n) return;
    int i=idx/cols,j=job[i];
    double t=(base[i]+u[idx%cols])-t0[j];
    const double* positions=tab+6*offs[j];
    const double* obs=xyz+3*i;
    out[idx]=2.*(emit(positions,lens[j],obs,t+0.25,speed[j])-emit(positions,lens[j],obs,t-0.25,speed[j]));
}
"""


@lru_cache(maxsize=1)
def _kernel():
    import cupy as cp

    return cp.RawKernel(_SOURCE,"arrival",options=("--fmad=false","-std=c++17"))


def device_ratios(chunk,time):
    import cupy as cp

    out=cp.empty((chunk.M,len(time)),dtype=cp.float64)
    _kernel()(((out.size+255)//256,),(256,),(chunk.T1,chunk.job,chunk.obs,time,np.int32(len(time)),
              *chunk.trk[0],chunk.c,np.int64(out.size),out))
    return out
