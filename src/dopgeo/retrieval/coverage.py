"""Coverage for a single absolute clock across a ragged batch of flight legs.

Use the same geometric test as joint.within_range. Coordinates, slant ranges
and timestamps remain double precision. Near boundaries, a tri-state result
delegates the decision to the exact NumPy implementation.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..joint import within_range

_SOURCE=r"""
__device__ inline double dist2(const double *v,const double *x) {
    const double a=v[0]-x[0],b=v[1]-x[1],d=v[2]-x[2];
    return a*a+b*b+d*d;
}

__device__ inline int lower(const double *p, int n, double t) {
    int lo=0,hi=n;
    while (lo<hi) {
        const int m=lo+(hi-lo)/2;
        if (p[7LL*m]<t) lo=m+1; else hi=m;
    }
    return lo;
}

__device__ inline double interpolate_dist2(const double *p, int n, const double *x, double t) {
    const int right=lower(p,n,t);
    if (!right) return dist2(p+1,x);
    if (right==n) return dist2(p+7LL*(n-1)+1,x);
    const double *q=p+7LL*right,*a=q-7;
    if (*q==t) return dist2(q+1,x);
    double v[3];
    for(int i=0;i<3;i++)
        v[i]=(q[i+1]-a[i+1])/(*q-*a)*(t-*a)+a[i+1];
    return dist2(v,x);
}

extern "C" __global__ void check_range(
    const double *table,const long long *begin,const long long *length,
    const int *ids,const double *points,long long size,double start,double end,
    double left,double right,double c,double r2,double epsilon,unsigned char *result
) {
    const long long i=blockDim.x*(long long)blockIdx.x+threadIdx.x;
    if(i>=size) return;
    const int k=ids[i], n=(int)length[k];
    const double *p=table+7LL*begin[k],*last=p+7LL*(n-1),*x=points+3LL*i;
    const double lo=*p+sqrt(dist2(p+1,x))/c;
    const double hi=*last+sqrt(dist2(last+1,x))/c;
    // Exact endpoint decisions, including the equality cases, stay on the host.
    if (fabs(start-lo)<0.000002 || fabs(end-hi)<0.000002) { result[i]=2;return; }
    if (start<lo || end>hi) { result[i]=0;return; }
    const double a=left<*p ? 0. : interpolate_dist2(p,n,x,left);
    const double b=right<*p ? 0. : interpolate_dist2(p,n,x,right);
    double worst=fmax(a,b);
    if (worst>r2+epsilon) { result[i]=0;return; }
    // On a linear segment the maximum occurs at an endpoint.
    for(int j=lower(p,n,left);j<n && p[7LL*j]<right;j++){
        if (p[7LL*j]>left) worst=fmax(worst,dist2(p+7LL*j+1,x));
        if (worst>r2+epsilon) break;
    }
    result[i]=fabs(worst-r2)<=epsilon?2:(worst<r2?1:0);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    from ..gpu_engine import _cp
    return _cp().RawKernel(_SOURCE,"check_range",options=("--fmad=false","--prec-div=true","--prec-sqrt=true"))


def device_mask(bank,ids,xyz,start,end,c,radius):
    """Dispatch a whole window, leaving enough space for other CUDA contexts."""
    from ..gpu_engine import _cp

    cp=_cp()
    count=len(ids)
    if not count:
        return np.empty(0,dtype=bool)
    free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
    if bank.table.nbytes+count*48>free*.75:
        return None
    if bank.table.ndim!=2 or bank.table.shape[1]!=7 or np.any(bank.length<2):
        return None
    if xyz.shape!=(count,3) or ids.ndim!=1 or np.min(ids)<0 or np.max(ids)>=len(bank):
        raise ValueError("候选点和航迹编号不一致")
    if np.any(bank.start<0) or np.any(bank.start+bank.length>len(bank.table)):
        raise ValueError("轨迹区间越界")
    r2=float(radius)**2
    try:
        flags=cp.empty(count,dtype=cp.uint8)
        arrays=tuple(cp.asarray(a,dtype=d,order="C") for a,d in
                     ((bank.table,cp.float64),(bank.start,cp.int64),(bank.length,cp.int64),
                      (ids,cp.int32),(xyz,cp.float64)))
        times=tuple(np.float64(v) for v in (start,end,start-radius/c,end-radius/c,c,r2,max(1e-5,1e-12*r2)))
        _kernel()(((count+255)//256,),(256,),(*arrays,np.int64(count),*times,flags))
        state=cp.asnumpy(flags)
    except cp.cuda.memory.OutOfMemoryError:
        return None
    uncertain=np.flatnonzero(state==2)
    if len(uncertain):
        for ac in np.unique(ids[uncertain]):
            rows=uncertain[ids[uncertain]==ac]
            state[rows]=within_range(bank.track(ac),xyz[rows],np.array([start]),np.array([end]),c,radius)[:,0]
    return state.astype(bool)
