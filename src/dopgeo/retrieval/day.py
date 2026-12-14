"""Generate a shared UTC-start shortlist from relative frequency traces over one day."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..doppler import fit_straight_line
from ..geo import EARTH_R
from .tracks import METERS_PER_DEG, wrap


@dataclass(frozen=True)
class Curve:
    t: np.ndarray
    f: np.ndarray
    keep: np.ndarray
    hold: np.ndarray
    fit: object
    offset: float

    @classmethod
    def from_trace(cls,t,f,offset,c=340.,edge=.15):
        t,f=np.asarray(t,float),np.asarray(f,float)
        if (t.ndim!=1 or f.shape!=t.shape or len(t)<10 or not np.isfinite([t,f]).all()
                or np.any(f<=0) or t[0]<0 or not np.all(np.diff(t)>0) or not 0<edge<.4):
            raise ValueError("需要等长、有序、相对录音起点的频率描线")
        dt=np.minimum(t-t[0],t[-1]-t)
        hold=dt<=edge*np.ptp(t)
        keep=dt>edge*np.ptp(t)+.5
        if keep.sum()<8 or hold.sum()<4:
            raise ValueError("拟合或留出点不足")
        fit=fit_straight_line(t[keep],f[keep],c=c,n_boot=0)
        return cls(t,f,keep,hold,fit,offset)


def _knots(store, curve, start, count, step, c):
    """Sample at the emission time implied by every shared-start hypothesis."""
    event=curve.fit
    delta=curve.offset+event.t_cpa-event.d/c
    origin=start+delta
    parts=[]
    # Chunk by raw segments, never make a sample matrix of all aircraft x 24 h.
    for i in range(0,len(store.t)-1,1_000_000):
        j=min(len(store.t)-1,i+1_000_000)
        k=np.arange(i,j)
        dt=store.t[k+1]-store.t[k]
        v=store.gs[k]
        keep=((store.ac[k]==store.ac[k+1]) & (~store.new_leg[k+1]) & (dt>0) & (dt<=store.max_gap)
              & (v>=.60*event.v) & (v<=min(200.,1.45*event.v))
              & np.isfinite(store.trk[k]) & np.isfinite(store.alt_m[k]))
        k=k[keep]
        a=np.ceil((store.t[k]-origin)/step).astype(int).clip(0,count)
        b=np.ceil((store.t[k+1]-origin)/step).astype(int).clip(0,count)
        reps=b-a
        idx=np.repeat(k,reps)
        if not len(idx):
            continue
        tick=np.repeat(a-np.cumsum(reps)+reps,reps)+np.arange(len(idx))
        frac=(origin+tick*step-store.t[idx])/(store.t[idx+1]-store.t[idx])
        def lerp(values,indices=idx,r=frac):
            return values[indices]+(values[indices+1]-values[indices])*r
        lon=wrap(store.lon[idx]+wrap(store.lon[idx+1]-store.lon[idx])*frac)
        parts.append(pd.DataFrame(dict(tick=tick.astype(np.int32),ac=store.ac[idx],lat=lerp(store.lat),lon=lon,
                     alt=lerp(store.alt_m).astype(np.float32),v=store.gs[idx],heading=store.trk[idx])))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts,ignore_index=True).dropna().sort_values("tick",ignore_index=True)


def _normal_points(frame, event, terrain, scale):
    lat,lon=frame.lat.to_numpy(),frame.lon.to_numpy()
    g=terrain.elevation(lat,lon)
    h=frame.alt.to_numpy()-g
    speed=frame.v.to_numpy()
    angle=np.deg2rad(frame.heading.to_numpy())
    # Fit a velocity-dependent slant range. A faster pass of the same duration allows more range.
    d=(event.d*(speed/event.v)**1.5).clip(150.,15000.)
    width=np.sqrt(np.maximum(0,d*d-h*h))
    penalty=((speed/event.v-1)/.20)**2+(np.maximum(0,h-d)/1300)**2
    valid=(h>-400)&(h<d+3500)
    i=np.flatnonzero(valid)
    j=np.r_[i,i[width[i]>0]]
    across=np.r_[width[i],-width[i][width[i]>0]]
    la=lat[j]-across*np.sin(angle[j])/METERS_PER_DEG
    lo=wrap(lon[j]+across*np.cos(angle[j])/(METERS_PER_DEG*np.cos(np.deg2rad(lat[j]))))
    a,b=np.deg2rad(la),np.deg2rad(lo)
    tick=frame.tick.to_numpy()[j]
    # The fourth dimension separates adjacent ticks strictly. Both events use ONE start clock.
    xyz=np.column_stack((EARTH_R*np.cos(a)*np.cos(b),EARTH_R*np.cos(a)*np.sin(b),
                         EARTH_R*np.sin(a),tick.astype(float)*(scale+1)))
    return xyz,la,lo,tick,frame.ac.to_numpy()[j],penalty[j]


def day_seeds(store,curves,day_start,terrain,*,step=5.,radius=4000.,c=340.,limit=60000,log=print):
    """Match the two predicted closest-approach loci at identical hypothetical start times."""
    if len(curves)!=2 or curves[0].offset!=0 or not 0<curves[1].offset<86400:
        raise ValueError("第二事件须提供相对第一事件的同日时间差")
    if step<=0 or radius<=0 or (limit is not None and limit<=0):
        raise ValueError("非法时间间隔、搜索半径或保留数量")
    count=int(np.ceil((86400-curves[1].offset)/step))
    tables=[]
    for curve in curves:
        table=_knots(store,curve,day_start,count,step,c)
        tables.append(table)
        log(f"STEP 日期检索 · {count:,} 个共同起点 · 第 {len(tables)} 条描线 {len(table):,} 个速度候选")
    stats=dict(start_ticks=count,step_s=step,knots=[len(t) for t in tables],matched=0,groups=0)
    if any(t.empty for t in tables):
        return pd.DataFrame(),stats
    chunks=[]
    groups=0
    for lower in range(0,count,600):
        pos=[]
        for table,curve in zip(tables,curves,strict=True):
            start,end=np.searchsorted(table.tick,[lower,lower+600])
            pos.append(_normal_points(table.iloc[start:end],curve.fit,terrain,radius))
        a,b=pos
        if not len(a[0]) or not len(b[0]):
            continue
        tree,other=cKDTree(a[0]),cKDTree(b[0])
        pairs=tree.sparse_distance_matrix(other,radius,output_type="ndarray")
        i,j,d=pairs["i"],pairs["j"],pairs["v"]
        ok=(a[4][i]!=b[4][j]) & (a[3][i]==b[3][j])
        i,j,d=i[ok],j[ok],d[ok]
        if not len(i):
            continue
        stats["matched"]+=len(i)
        tick=a[3][i]
        part=pd.DataFrame(dict(ac0=a[4][i],ac1=b[4][j],epoch=day_start+tick*step,slot=(tick*step//45).astype(int),
                               lat=(a[1][i]+b[1][j])/2,lon=wrap(a[2][i]+.5*wrap(b[2][j]-a[2][i])),
                               penalty=a[5][i]+b[5][j]+(d/1400)**2))
        distinct=part.sort_values("penalty",kind="stable").drop_duplicates(["ac0","ac1","slot"])
        chunks.append(distinct.head(limit) if limit is not None else distinct)
        groups+=len(distinct)
        if lower%2400==0:
            log(f"STEP 扫描 UTC 日 · {min(lower+600,count):,}/{count:,} 时刻 · {groups:,} 组")
    if not chunks:
        return pd.DataFrame(),stats
    all_seeds=pd.concat(chunks,ignore_index=True).sort_values("penalty",kind="stable")
    seeds=all_seeds.drop_duplicates(["ac0","ac1","slot"]).reset_index(drop=True)
    if limit is not None:
        seeds=seeds.head(limit)
    stats.update(groups=groups,shortlist=len(seeds))
    return seeds,stats
