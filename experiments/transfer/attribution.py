"""Blind, fixed-reference-point check of flight identity. See ATTRIBUTION.md.

The predictor only reads anonymous waveforms, public reference points and the
regional track store. It does not estimate or refine any microphone location.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from dopgeo.backend import CPU
from dopgeo.joint import Settings
from dopgeo.retrieval.search import SearchPlan, evaluate
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import time_slice
from dopgeo.spectral import audio_frames
from dopgeo.store import FlightStore
from experiments.transfer.aero_fetch import DIGESTS, md5
from experiments.transfer.flight_days import DAYS, REGION

RATE=8000
MODES=("local","plus_hour","utc")
N=99


def write_new(path, obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def read(path):
    return json.loads(path.read_bytes())


def clocks(date,time):
    wall=datetime.strptime(f"{date} {time}","%Y-%m-%d %H-%M-%S")
    local=wall.replace(tzinfo=ZoneInfo("Australia/Adelaide")).timestamp()
    return dict(local=local,plus_hour=local+3600,utc=wall.replace(tzinfo=timezone.utc).timestamp())


def prepare(root, out, truth, cache):
    for name in ("sample_meta.csv","locations.json","audio.zip"):
        if md5(root/name)!=DIGESTS[name]:
            raise ValueError(f"未通过发布方校验 {name}")
    # Exactly this MD5-verified version lacks the outer closing brace and
    # publishes the field as 'lattitude'. Do not repair arbitrary JSON.
    locations=json.loads((root/"locations.json").read_text()+"}")
    table=pd.read_csv(root/"sample_meta.csv",dtype={"hex_id":str})
    table=table[(table.fold=="test") & (table["class"]==1)]
    if len(table)!=N or not (table.file_length==60).all() or not table.filename.is_unique:
        raise ValueError("官方测试集与协议不符")
    terrain=Terrain(str(cache),10)
    points={}
    for key,entry in locations.items():
        lat,lon=entry["lattitude"],entry["longitude"]
        points[key]=(lat,lon,float(terrain.elevation(lat,lon)[0])+2.)
    out.mkdir(exist_ok=False,parents=True)
    queries,answers={},{}
    with ZipFile(root/"audio.zip") as z:
        files={Path(name).name:name for name in z.namelist() if name.lower().endswith(".wav")}
        for i,row in enumerate(table.sample(frac=1,random_state=8371595).itertuples(index=False),1):
            name=f"event_{i:03}"
            x,sr=sf.read(io.BytesIO(z.read(files[row.filename])),dtype="float32")
            if x.ndim!=1 or len(x)!=sr*60:
                raise ValueError("需要完整的 60 秒单通道录音")
            g=math.gcd(RATE,sr)
            np.save(out/(name+".npy"),resample_poly(x,RATE//g,sr//g),allow_pickle=False)
            queries[name]=dict(clocks=clocks(row.date,row.time),point=points[str(row.location)])
            answers[name]=row.hex_id.strip().lower()
    write_new(truth,answers)
    write_new(out/"queries.json",queries)


def ranking(bank,frames,point,cfg):
    ids=np.arange(len(bank))
    lat,lon,z=point
    xyz=bank.xyz(ids,lat,lon,np.full(len(ids),z))
    values,_=evaluate(bank,frames,ids,xyz,cfg,SearchPlan(),CPU)
    scores,nearest={},{}
    for i in np.flatnonzero(np.isfinite(values)):
        code=str(bank.code[i]).lower()
        track=bank.track(i)
        distance=np.linalg.norm(track.P-xyz[i],axis=1)
        arrival=track.t+distance/cfg.c
        selected=(arrival>=bank.epoch) & (arrival<=bank.epoch+bank.duration)
        if not selected.any():
            raise ValueError("可评分的航迹没有任何到达时刻位于窗口内的采样点")
        nearest[code]=min(float(distance[selected].min()),nearest.get(code,math.inf))
        scores[code]=max(float(values[i]),scores.get(code,-math.inf))
    return dict(acoustic=sorted(scores,key=lambda k:(-scores[k],k)),
                nearest=sorted(nearest,key=lambda k:(nearest[k],k)))


@lru_cache(maxsize=6)
def store_at(days,day):
    manifest=read(days/(day+".json"))
    if tuple(manifest["filter"]["bbox"])!=REGION or manifest["filter"]["max_alt_ft"]!=25000 or not manifest["files"]:
        raise ValueError("航迹索引不满足澳洲测试协议")
    if not manifest["points"]:
        return None
    return FlightStore(days/(day+".parquet"))


def one(args):
    inputs,days,name,query=args
    cfg=Settings(delay_max_s=0,c=340.,max_range_m=25000.)
    results={}
    frames=None
    for mode in MODES:
        epoch=query["clocks"][mode]
        day=datetime.fromtimestamp(epoch,timezone.utc).date().isoformat()
        if day not in DAYS:
            raise ValueError("时间窗超出预先指定的日期")
        store=store_at(days,day)
        if store is None:
            results[mode]=dict(acoustic=[],nearest=[])
            continue
        if frames is None:
            x=np.load(inputs/(name+".npy"),allow_pickle=False)
            frames=audio_frames(name,x,RATE,cfg)
        bank=time_slice(store,epoch,60.,speeds=(0.,300.))
        results[mode]=ranking(bank,frames,query["point"],cfg)
    return name,results


def predict(inputs,days,out,workers):
    queries=read(inputs/"queries.json")
    if set(queries)!={f"event_{i:03}" for i in range(1,N+1)}:
        raise ValueError("匿名输入不完整")
    args=[(inputs,days,k,q) for k,q in queries.items()]
    out.mkdir(parents=True,exist_ok=False)
    guesses={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n,(name,rows) in enumerate(pool.map(one,args,chunksize=3),1):
            guesses[name]=rows
            if n%10==0 or n==N:
                print(f"STEP 澳洲航迹 · {n}/{N}",flush=True)
    file=out/"predictions.json"
    write_new(file,guesses)
    write_new(out/"sha256.json",{file.name:hashlib.sha256(file.read_bytes()).hexdigest()})


def summarize(guesses,answers,mode):
    if set(guesses)!=set(answers):
        raise ValueError("预测与答案不对应")
    rows=[]
    for name,ans in answers.items():
        pred=guesses[name][mode]
        a,g=pred["acoustic"],pred["nearest"]
        if len(set(a))!=len(a) or len(g)!=len(a) or set(g)!=set(a):
            raise ValueError("声学和几何候选池不一致")
        rows.append((len(a),ans in a,a[:1]==[ans],g[:1]==[ans]))
    def stats(selected):
        return dict(n=len(selected),in_pool=sum(x[1] for x in selected),
                    acoustic=sum(x[2] for x in selected),nearest=sum(x[3] for x in selected),
                    random_expected_hits=sum(1/k for k,in_pool,_,_ in selected if in_pool))
    full=stats(rows)
    full.update(empty=sum(x[0]==0 for x in rows),one=sum(x[0]==1 for x in rows))
    return dict(all=full,discriminative=stats([x for x in rows if x[0]>=2 and x[1]]))


def score(out,truth,days):
    path=out/"predictions.json"
    seal=hashlib.sha256(path.read_bytes()).hexdigest()
    if read(out/"sha256.json")!={path.name:seal}:
        raise ValueError("封存摘要不匹配")
    predictions=read(path)
    if len(predictions)!=N:
        raise ValueError("预测数量不足")
    answers=read(truth)
    data=dict(dataset="10.5281/zenodo.8371595",version="1.1.1",tracks="ADSB.lol prod",
              license="CC BY-NC 4.0 (audio), ODbL (tracks)",prediction_sha256=seal,
              coverage=[{k:read(days/(d+".json"))[k] for k in ("files","aircraft","points")} for d in DAYS],
              **{mode:summarize(predictions,answers,mode) for mode in MODES})
    write_new(out/"metrics.json",data)
    print(json.dumps(data,indent=2))
    print("STEP 澳洲航迹归属评估完成")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","predict","score"))
    parser.add_argument("work",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    root=args.work
    inputs=root/"anonymous"
    out=root/"attribution"
    truth=root/"answers.json"
    if args.action=="prepare":
        prepare(root/"au",inputs,truth,root/"terrain")
    elif args.action=="predict":
        predict(inputs,root/"days",out,args.workers)
    else:
        score(out,truth,root/"days")


if __name__=="__main__":
    main()
