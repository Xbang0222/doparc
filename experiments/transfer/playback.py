"""Out-of-month national retrieval with a forward-time waveform generator."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.spatial import cKDTree

from dopgeo.backend import resolve
from dopgeo.geo import EARTH_R, haversine_m
from dopgeo.joint import Settings
from dopgeo.joint_run import utc_seconds
from dopgeo.retrieval.search import SearchPlan, prepare_grid, retrieve
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank, time_slice, wrap
from dopgeo.spectral import audio_frames
from dopgeo.store import FlightStore

START=utc_seconds("2026-06-21T18:00:00Z")
DURATION=60
SR=8000


def vectors(lat,lon):
    a,b=np.deg2rad(lat),np.deg2rad(lon)
    return EARTH_R*np.column_stack((np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)))


def sites(banks,terrain,rng):
    vectors_by_time=[vectors(b.lat,b.lon) for b in banks]
    near=cKDTree(vectors_by_time[0]).sparse_distance_matrix(
          cKDTree(vectors_by_time[1]),6000.,output_type="ndarray")
    pairs=rng.permutation(np.column_stack((near["i"],near["j"])))
    eligible=[]
    for i,j in pairs:
        if banks[0].code[i]==banks[1].code[j]:
            continue
        paths=[b.track(q) for b,q in zip(banks,(i,j),strict=True)]
        if not all(t.t[0]<=b.epoch-45 and t.t[-1]>=b.epoch+DURATION for t,b in zip(paths,banks,strict=True)):
            continue
        v,w=[t.V[np.argmin(abs(t.t-b.epoch-23)),:2] for t,b in zip(paths,banks,strict=True)]
        if abs(v@w)>.85*np.linalg.norm(v)*np.linalg.norm(w):
            continue
        lat=(banks[0].lat[i]+banks[1].lat[j])/2 + rng.uniform(-.003,.003)
        lon=wrap(banks[0].lon[i]+wrap(banks[1].lon[j]-banks[0].lon[i])/2 + rng.uniform(-.003,.003))
        eligible.append((i,j,lat,lon))
    if not eligible:
        raise ValueError("没有连续的交叉航迹")
    lat,lon=np.asarray(eligible)[:,2:].T
    distance=np.full(len(lat),np.inf)
    selected=[]
    while len(selected)<12 and distance.max()>0:
        k=int(distance.argmax())
        distance[k]=-1
        i,j,la,lo=eligible[k]
        height=float(terrain.elevation(la,lo)[0]+2)
        if not all(200<b.track(q).P[:,2].min()-height<5500 for b,q in zip(banks,(i,j),strict=True)):
            continue
        selected.append((i,j,la,lo,height))
        d=haversine_m(la,lo,lat,lon)
        distance=np.minimum(distance,d)
        distance[d<150000]=-1
    if not selected:
        raise ValueError("没有满足高程条件的样本")
    return selected


def synthesize(bank,idx,lat,lon,height,rng):
    # Invert an independently constructed arrival-time sequence. No analytic Doppler code.
    tr=bank.track(idx)
    point=bank.xyz(idx,lat,lon,height)[0]
    emit=np.arange(tr.t[0]-bank.epoch,tr.t[-1]-bank.epoch,.01)
    xyz=np.column_stack([np.interp(emit,tr.t-bank.epoch,col) for col in tr.P.T])
    distance=np.linalg.norm(xyz-point,axis=1)
    receive=emit+distance/rng.uniform(337,344)
    t=np.arange(DURATION*SR)/SR
    if receive[0]>0 or receive[-1]<t[-1] or np.any(np.diff(receive)<=0):
        raise ValueError("生成器不允许外推")
    u=np.interp(t,receive,emit)
    pitch=rng.uniform(170.,810.)
    phase=2*np.pi*pitch*(u+.0015*4*np.sin(.25*u))
    gain=1500/(500+np.interp(t,receive,distance))
    signal=gain*(np.cos(phase)+.28*np.sin(2*phase+.35))
    noise=lfilter([1.],[1.,-.72],rng.standard_normal(len(u)))
    bg=.4*noise+.32*np.cos(2*np.pi*120*t)+.15*np.sin(2*np.pi*452*t)
    return (signal+bg).astype(np.float32), bg.astype(np.float32)


def make(day,out,terrain,start=START,seed=21062026):
    if any(out.glob("case*.npz")) or (out/"answers.json").exists():
        raise FileExistsError("请为新回放选择空目录")
    rng=np.random.default_rng(seed)
    store=FlightStore(str(day),start-100,start+350)
    banks=[time_slice(store,start+dt,DURATION) for dt in (0,270)]
    for j,b in enumerate(banks):
        b.write(out/f"bank{j}.npz")
    truth=[]
    for n,(a,b,lat,lon,h) in enumerate(sites(banks,terrain,rng)):
        data=[synthesize(bank,idx,lat,lon,h,rng) for bank,idx in zip(banks,(a,b),strict=True)]
        np.savez(out/f"case{n:02}.npz",tone=[d[0] for d in data],background=[d[1] for d in data])
        truth.append(dict(lat=lat,lon=lon,codes=[str(banks[0].code[a]),str(banks[1].code[b])]))
    with (out/"answers.json").open("x") as f:
        json.dump(truth,f)
    print(f"STEP 生成 {len(truth)} 个新地点，每个地点含带飞机声与纯背景两种输入")


def predict(out,terrain,fine,plan,destination):
    destination.mkdir(parents=True,exist_ok=True)
    prepared=None
    cfg=Settings(delay_min_s=0,delay_max_s=0,c=340.,max_range_m=25000.)
    backend=resolve("gpu")
    banks=[Bank.load(out/f"bank{j}.npz") for j in (0,1)]
    files=sorted(out.glob("case??.npz"))
    if not files:
        raise ValueError("没有回放输入")
    for mode in ("tone","background"):
        for i,p in enumerate(files):
            dest=destination/f"{mode}-{i:02}.json"
            if dest.exists():
                continue
            with np.load(p) as data:
                frames=[audio_frames(f"q{j}",x,SR,cfg) for j,x in enumerate(data[mode])]
            if prepared is None:
                prepared=prepare_grid(banks,frames,terrain,cfg,plan)
            info=retrieve(banks,frames,terrain,fine,cfg=cfg,plan=plan,backend=backend,prepared=prepared)
            with dest.open("x") as f:
                json.dump(info,f,allow_nan=False)
            print(f"STEP 跨区回放 {mode} · 已冻结 {i+1}/{len(files)} 组",flush=True)


def seal(out):
    files=sorted(out.glob("case??.npz"))
    if not files:
        raise ValueError("没有回放输入")
    manifest={}
    for sub in (out,out/"explore"):
        for mode in ("tone","background"):
            for i in range(len(files)):
                f=sub/f"{mode}-{i:02}.json"
                payload=f.read_bytes()
                if json.loads(payload)["status"] not in ("candidate","inconclusive"):
                    raise ValueError(f"预测未完成 {f}")
                manifest[str(f.relative_to(out))]=hashlib.sha256(payload).hexdigest()
    return manifest


def score(out,destination):
    if (out/"seal.json").exists() and json.loads((out/"seal.json").read_bytes())!=seal(out):
        raise ValueError("预测摘要有变动")
    n=len(list(out.glob("case??.npz")))
    payloads={(mode,i):(destination/f"{mode}-{i:02}.json").read_bytes()
              for mode in ("tone","background") for i in range(n)}
    digest=hashlib.sha256(b"".join(payloads.values())).hexdigest()
    truth=json.loads((out/"answers.json").read_bytes())
    if not n or n!=len(truth):
        raise ValueError("缺失预测或答案")
    rows=[]
    for i,actual in enumerate(truth):
        pred=json.loads(payloads["tone",i])
        bg=json.loads(payloads["background",i])
        z=pred["ranked"][0] if pred["ranked"] else None
        error=float(haversine_m(actual["lat"],actual["lon"],z["lat"],z["lon"])) if z else None
        rows.append(dict(index=i,error_m=error,tracks_correct=[r["track"] for r in pred["checks"]]==actual["codes"],
                         accepted=pred["candidate"] is not None,noise_accepted=bg["candidate"] is not None))
    errors=[row["error_m"] for row in rows if row["error_m"] is not None]
    result=dict(n=n,valid=len(errors),within_1km=sum(e<=1000 for e in errors),within_250m=sum(e<=250 for e in errors),
                median_m=float(np.median(errors)) if errors else None,accepted=sum(r["accepted"] for r in rows),
                noise_accepted=sum(r["noise_accepted"] for r in rows),
                tracks_correct=sum(r["tracks_correct"] for r in rows),prediction_sha256=digest)
    print(result)
    (destination/"metrics.json").write_text(json.dumps(dict(summary=result,rows=rows),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("make","predict","seal","score"))
    p.add_argument("out",type=Path)
    p.add_argument("--day",type=Path)
    p.add_argument("--terrain",type=Path,default=Path("data/terrain"))
    p.add_argument("--start-utc",default="2026-06-21T18:00:00Z")
    p.add_argument("--seed",type=int,default=21062026)
    p.add_argument("--profile",choices=("v1","explore"),default="v1")
    a=p.parse_args()
    destination=a.out if a.profile=="v1" else a.out/a.profile
    a.out.mkdir(parents=True,exist_ok=True)
    if a.action=="make":
        if a.day is None:
            p.error("make 需要 --day")
        make(a.day,a.out,Terrain(str(a.terrain),10),utc_seconds(a.start_utc),a.seed)
    elif a.action=="seal":
        manifest=seal(a.out)
        with (a.out/"seal.json").open("x") as stream:
            json.dump(manifest,stream,indent=2)
        print(f"STEP 两个模型共冻结 {len(manifest)} 份预测",flush=True)
    elif a.action=="predict":
        plan=SearchPlan.exploratory() if a.profile=="explore" else SearchPlan()
        predict(a.out,Terrain(str(a.terrain),7),Terrain(str(a.terrain),10),plan,destination)
    else:
        score(a.out,destination)
