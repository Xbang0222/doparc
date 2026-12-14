"""Rank paired flight windows on a single shared clock. Only measured intervals count."""

from __future__ import annotations

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from .. import worker_arrays
from ..backend import resolve
from ..doppler import modeled_curve
from ..engine import ScoreJob, Track
from ..geo import haversine_m
from ..joint import within_range
from ..score import EventSpec, TraceScorer
from ..sweep import Sweep, shared_profile
from .tracks import METERS_PER_DEG, wrap


@dataclass(frozen=True)
class Stage:
    count: int
    radius: int
    spacing: int
    half_time: float
    step: float


STAGES=(Stage(60000,2500,500,12.,2.), Stage(2500,1200,150,8.,.5),
        Stage(300,400,50,4.,.25), Stage(32,120,10,2.,.125))


def _sweep(curve, stage):
    fit=curve.fit
    m=curve.keep
    event=EventSpec("relative",fit.t_cpa,fit.f0,(0.,340.),(0.,25000.),(curve.t[0],curve.t[-1]),(0.,5000.),
                    trace_t=curve.t[m],trace_f=curve.f[m])
    tracer=TraceScorer(event,fs_max=.30,step=stage.step)
    delays=np.arange(-stage.half_time,stage.half_time+stage.step/2,stage.step)
    return Sweep.build(tracer,fit.f0,delays,stage.step,anchor=-curve.offset)


def _track(store,ac,epoch,lat,lon,curve,margin,c):
    begin=epoch+curve.offset+curve.t[0]-margin
    end=epoch+curve.offset+curve.t[-1]+margin
    mid=epoch+curve.offset+curve.fit.t_cpa-curve.fit.d/c
    leg=store.leg(int(ac),begin-25000/c-3,end+3,core=(mid,mid))
    if leg is None:
        return None
    x=wrap(leg.lon-lon)*METERS_PER_DEG*np.cos(np.deg2rad(lat))
    y=(leg.lat-lat)*METERS_PER_DEG
    tr=Track(leg.t,np.column_stack((x,y,leg.alt_m)),np.column_stack((leg.ve,leg.vn,leg.vu)))
    if (not np.isfinite(tr.P).all() or not np.isfinite(tr.V).all()
            or np.max(np.linalg.norm(np.diff(tr.P,axis=0),axis=1))>=c
            or np.max(np.linalg.norm(tr.V,axis=1))>=c):
        return None
    return tr


def _prepare(store,curves,seeds,terrain,stage,c,*,batched=True):
    axis=np.arange(-stage.radius,stage.radius+1,stage.spacing)
    x,y=[a.ravel() for a in np.meshgrid(axis,axis)]
    lat=seeds.lat.to_numpy()[:,None]+y/METERS_PER_DEG
    lon=wrap(seeds.lon.to_numpy()[:,None]+x/(METERS_PER_DEG*np.cos(np.deg2rad(seeds.lat.to_numpy()[:,None]))))
    z=terrain.elevation(lat,lon)+2.
    if not batched or len(seeds)<8:
        return _scalar_packet(store,curves,seeds,stage,c,lat,lon,z,x,y)
    from .day_batch import range_mask, tracks

    epoch=seeds.epoch.to_numpy()
    pairs=[tracks(store,seeds[key].to_numpy(),epoch,seeds.lat.to_numpy(),seeds.lon.to_numpy(),
                  curve,stage.half_time,c,_track) for key,curve in zip(("ac0","ac1"),curves,strict=True)]
    use=np.array([i for i,(a,b) in enumerate(zip(*pairs,strict=True))
                  if a is not None and b is not None],dtype=np.int64)
    obs=np.empty((len(use),len(x),3))
    obs[:,:,0]=x
    obs[:,:,1]=y
    obs[:,:,2]=z[use]
    ok=np.ones(obs.shape[:2],dtype=bool)
    for legs,ev in zip(pairs,curves,strict=True):
        first=epoch[use]+ev.offset+ev.t[0]-stage.half_time
        last=epoch[use]+ev.offset+ev.t[-1]+stage.half_time
        ok &= range_mask([legs[i] for i in use],obs,first,last,c)
    jobs,valid,meta=[],[],[]
    left,right=seeds.ac0.to_numpy(),seeds.ac1.to_numpy()
    for j in np.flatnonzero(ok.any(axis=1)):
        i=use[j]
        points=np.flatnonzero(ok[j])
        jobs.append(ScoreJob((pairs[0][i],pairs[1][i]),obs[j,points],np.full(len(points),epoch[i]),c))
        valid.append(points)
        meta.append((i,epoch[i],left[i],right[i]))
    return jobs,valid,meta,lat,lon,z,x,y


def _scalar_packet(store,curves,seeds,stage,c,lat,lon,z,x,y):
    """Reference path for small batches and parity tests."""
    jobs,valid,meta=[],[],[]
    for i,seed in enumerate(seeds.itertuples(index=False)):
        ac=(seed.ac0,seed.ac1)
        tracks=tuple(_track(store,a,seed.epoch,seed.lat,seed.lon,ev,stage.half_time,c)
                     for a,ev in zip(ac,curves,strict=True))
        if any(t is None for t in tracks):
            continue
        obs=np.column_stack((x,y,z[i]))
        ok=np.ones(len(obs),bool)
        for t,ev in zip(tracks,curves,strict=True):
            first=seed.epoch+ev.offset+ev.t[0]-stage.half_time
            last=seed.epoch+ev.offset+ev.t[-1]+stage.half_time
            ok &= within_range(t,obs,np.array([first]),np.array([last]),c,25000.)[:,0]
        if not ok.any():
            continue
        jobs.append(ScoreJob(tracks,obs[ok],np.full(int(ok.sum()),seed.epoch),c))
        valid.append(np.flatnonzero(ok))
        meta.append((i,seed.epoch,seed.ac0,seed.ac1))
    return jobs,valid,meta,lat,lon,z,x,y


def _score_batch(packet,curves,stage,sweeps,day_start,backend):
    jobs,valid,meta,lat,lon,z,x,y=packet
    if not jobs:
        return [],0
    loss=shared_profile(jobs,sweeps,backend)
    offset=0
    out=[]
    for job,ix,(i,epoch,ac0,ac1) in zip(jobs,valid,meta,strict=True):
        scores=loss[offset:offset+len(job)]
        offset+=len(job)
        starts=epoch-sweeps[0].delays
        scores[:,(starts<day_start)|(starts+curves[1].offset>=day_start+86400)]=np.inf
        p,d=np.unravel_index(np.argmin(scores),scores.shape)
        j=ix[p]
        if np.isfinite(scores[p,d]):
            out.append(dict(ac0=ac0,ac1=ac1,epoch=starts[d],lat=lat[i,j],lon=lon[i,j],
                            height=z[i,j],loss=scores[p,d],time_edge=d in (0,len(starts)-1),
                            spatial_edge=max(abs(x[j]),abs(y[j]))==stage.radius))
    return out,len(loss)


def check_winner(store,curves,winner,c):
    checks=[]
    for ac,ev in zip((winner.ac0,winner.ac1),curves,strict=True):
        tr=_track(store,ac,winner.epoch,winner.lat,winner.lon,ev,0.,c)
        if tr is None:
            return []
        pos=np.array([[0.,0.,winner.height]])
        ratio=modeled_curve(winner.epoch+ev.offset+ev.t,tr.t,tr.P,tr.V,pos,1.,c)[0]
        f0=np.dot(ev.f[ev.keep],ratio[ev.keep])/np.dot(ratio[ev.keep],ratio[ev.keep])
        f0=float(np.clip(f0,ev.fit.f0*.7,ev.fit.f0*1.3))
        err=(ev.f-ratio*f0)/f0
        train=float(np.sqrt(np.mean(err[ev.keep]**2)))
        test=float(np.sqrt(np.mean(err[ev.hold]**2)))
        checks.append(dict(hz=f0,train=train,holdout=test,track=str(store.icao[int(ac)]),
                           supported=max(train,test)<=.02))
    return checks


def _setup_worker(store,curves,terrain,stage,c):
    global _worker_args
    _worker_args=worker_arrays.open_columns(store),curves,terrain,stage,c


def _prepare_chunk(frame):
    store,curves,terrain,stage,c=_worker_args
    return _prepare(store,curves,frame,terrain,stage,c)


def _prepared(store,curves,terrain,stage,c,shortlist,workers):
    batches=(shortlist.iloc[j:j+512] for j in range(0,len(shortlist),512))
    if workers==1:
        for batch in batches:
            yield _prepare(store,curves,batch,terrain,stage,c)
        return
    with TemporaryDirectory(prefix="dopgeo-day-") as folder:
        columns = worker_arrays.stage_columns(store, folder)
        with ProcessPoolExecutor(
            workers, mp_context=mp.get_context("spawn"), initializer=_setup_worker,
            initargs=(columns, curves, terrain, stage, c),
        ) as pool:
            yield from worker_arrays.ordered_map(pool, _prepare_chunk, batches, limit=2 * workers)


def solve_day(store,curves,day_start,seeds,terrain,fine,backend,*,stages=STAGES,c=340.,workers=1,log=print):
    stats=[]
    ranked=seeds
    for number,stage in enumerate(stages,1):
        t=perf_counter()
        sweeps=[_sweep(ev,stage) for ev in curves]
        shortlist=ranked.head(stage.count)
        records=[]
        evaluated=0
        dem=fine if number==len(stages) else terrain
        packets=_prepared(store,curves,dem,stage,c,shortlist,workers if number==1 else 1)
        for batch_index,packet in enumerate(packets):
            j=batch_index*512
            rows,n=_score_batch(packet,curves,stage,sweeps,day_start,backend)
            records.extend(rows)
            evaluated+=n
            if j%4096==0:
                done=min(j+512,len(shortlist))
                log(f"STEP 日期检索 · 第 {number}/{len(stages)} 级 · {done:,}/{len(shortlist):,} 组")
        stats.append(dict(spacing_m=stage.spacing,step_s=stage.step,groups=len(shortlist),valid=len(records),
                          points=evaluated,seconds=perf_counter()-t))
        if not records:
            return dict(status="inconclusive",reasons=["no_coverage"],ranked=[],checks=[],candidate=None,stats=stats)
        ranked=pd.DataFrame(records).sort_values("loss",kind="stable").reset_index(drop=True)
    w=next(ranked.itertuples(index=False))
    checks=check_winner(store,curves,w,c)
    distant=(haversine_m(w.lat,w.lon,ranked.lat,ranked.lon)>=1000)|(np.abs(w.epoch-ranked.epoch)>30.)
    other=ranked.loc[distant]
    gap=float(other.loss.min()/max(w.loss,1e-12)-1) if len(other) else None
    reasons=[]
    if len({r["track"] for r in checks if r["supported"]})<2:
        reasons.append("insufficient_distinct_tracks")
    if gap is None or gap<=.05:
        reasons.append("ambiguous_time_or_location")
    if w.time_edge or w.spatial_edge:
        reasons.append("grid_boundary")
    top=ranked[["lat","lon","epoch","loss"]].head(20).to_dict("records")
    return dict(status="inconclusive" if reasons else "candidate",candidate=None if reasons else top[0],
                ranked=top,checks=checks,reasons=reasons,far_gap=gap,stats=stats)


def rank_day(store,curves,day_start,terrain,fine,out,*,full=False,workers=1):
    be=resolve("gpu")
    seeds=pd.read_parquet(out/"seeds.parquet")
    stages=(replace(STAGES[0],count=len(seeds)),*STAGES[1:]) if full else STAGES
    result=solve_day(store,curves,day_start,seeds,terrain,fine,be,stages=stages,workers=workers)
    with (out/"prediction.json").open("x") as f:
        json.dump(dict(prediction=result,backend=be.to_dict()),f,indent=2,allow_nan=False)
    print("STEP 日期检索已冻结",flush=True)
