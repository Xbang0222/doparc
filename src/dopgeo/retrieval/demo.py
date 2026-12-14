"""Offline two-pass experiment, with a procedurally generated distractor and control."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ..backend import resolve
from ..dem import FlatDEM
from ..geo import haversine_m
from ..joint import Settings
from ..reporting.evidence import evidence_row, spectrum_evidence
from ..reporting.study import SCHEMA, write_report
from ..spectral import audio_frames
from .grid import Grid
from .search import SearchPlan, prepare_grid, retrieve
from .tracks import METERS_PER_DEG, Bank


def scene():
    """Build two perpendicular synthetic passes plus a remote, slower pair."""
    rng=np.random.default_rng(613)
    sr=8000
    t=np.arange(-85.,40.)
    audio_time=np.arange(sr*32)/sr
    pt=np.array([160.,-100.,2.])
    banks,signals,backgrounds=[],[],[]
    for i,(v,pitch) in enumerate(((92.,221.),(74.,277.))):
        epoch=1_700_000_000.+100*i
        chunks=[]
        for j in range(2):
            velocity=np.roll([v*(1-.38*j),0.,0.],i)
            pos=(t[:,None]-14.)*velocity+np.roll([0.,230.,0.],i)+[0.,0.,740.+j*420]
            chunks.append(np.column_stack((epoch+t,pos,np.broadcast_to(velocity,pos.shape))))
            if not j:
                # Independent forward propagation then interpolation on the microphone clock.
                u=np.arange(-30.,37.,.0005)
                r=np.linalg.norm((u[:,None]-14.)*velocity+pos[0]-(t[0]-14.)*velocity-pt,axis=1)
                emission=np.interp(audio_time,u+r/340.,u)
                phase=2*np.pi*pitch*emission
                bg=.22*rng.normal(size=len(phase))+.05*np.cos(2*np.pi*168*audio_time)
                backgrounds.append(bg)
                signals.append(np.sin(phase)+.24*np.sin(2*phase)+bg)
        banks.append(Bank(np.array([f"source{i}",f"other{i}"]),np.array([0.,1.]),np.array([0.,1.]),
                    np.array([0,len(t)]),np.array([len(t)]*2),np.vstack(chunks),epoch,32.,2))
    return banks,signals,backgrounds,sr,(pt[1]/METERS_PER_DEG,pt[0]/METERS_PER_DEG)


def demo(out,backend="cpu"):
    be=resolve(backend)
    banks,signals,noise,sr,truth=scene()
    cfg=Settings(delay_max_s=0,c=340.,max_range_m=25000.)
    plan=SearchPlan(grid=Grid(400,2400),stages=((10,400,100),(4,120,30),(3,40,10)),
                    low_hz=180,high_hz=310,boundary_retries=3)
    terrain=FlatDEM()
    groups=[]
    prepared=None
    for kind,name,waves in (("tone","合成过飞",signals),("background","纯背景",noise)):
        frames=[audio_frames(str(i),x,sr,cfg) for i,x in enumerate(waves)]
        if prepared is None:
            prepared=prepare_grid(banks,frames,terrain,cfg,plan)
        pred=retrieve(banks,frames,terrain,terrain,cfg=cfg,plan=plan,backend=be,prepared=prepared)
        charts=spectrum_evidence(pred,banks,frames,terrain,cfg,plan)
        grade={}
        if kind=="tone":
            top=pred["ranked"][0] if pred["ranked"] else None
            error=float(haversine_m(*truth,top["lat"],top["lon"])) if top else None
            grade=dict(same_site=True,error_m=error,
                       matched=sum(c["track"]==f"source{i}" for i,c in enumerate(pred["checks"])))
        groups.append(dict(suite="demo",profile="v1",kind=kind,name=name,
                 note="两段合成录音和一对干扰航迹。用纯背景作配对对照。此演示只检查流程，不代表实录准确率。",
                 cases=[evidence_row(1,pred,charts,grade=grade)],
                 params=dict(seed=613,device=be.device or be.name,cfg=asdict(cfg),plan=asdict(plan))))
    path=write_report(out,dict(schema=SCHEMA,groups=groups))
    print(f"STEP 离线演示报告 {path}")
    return groups
