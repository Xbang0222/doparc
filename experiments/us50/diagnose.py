"""Post-score analysis only. Oracle neighbourhoods must never feed the blind predictors."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dopgeo.backend import resolve
from dopgeo.joint import Settings
from dopgeo.retrieval.search import SearchPlan, evaluate
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import METERS_PER_DEG, Bank
from dopgeo.spectral import audio_frames
from experiments.us50.cache import date


def diagnostic(a):
    truth=pd.read_csv(a/"key.csv").set_index("case")
    pairs=json.loads((a/"blinded/key/mapping.json").read_bytes())["pairs"]
    settings=Settings(c=340,max_range_m=25000,delay_max_s=0)
    terrain=Terrain(str(a/"terrain"),10)
    be=resolve("gpu")
    plan=SearchPlan()
    rows=[]
    for mode in ("utc","tone"):
        if mode=="tone":
            keys=json.loads((a/"transfer/answers.json").read_bytes())
        else:
            keys=pairs
        for i,key in enumerate(keys):
            if mode=="utc":
                one=truth.loc[key[0]]
                lat,lon=one.observer_lat,one.observer_lon
                target=(lat,lon)
                if target!=(truth.loc[key[1]].observer_lat,truth.loc[key[1]].observer_lon):
                    continue
                pred=json.loads((a/f"frozen/utc/{i+1:02}.json").read_bytes())["prediction"]
            else:
                lat,lon=key["lat"],key["lon"]
                pred=json.loads((a/f"transfer/tone-{i:02}.json").read_bytes())
            axis=np.arange(-1200,1201,50)
            x,y=np.meshgrid(axis,axis)
            la=lat+y.ravel()/METERS_PER_DEG
            lo=lon+x.ravel()/(METERS_PER_DEG*np.cos(np.deg2rad(lat)))
            z=terrain.elevation(la,lo)+2
            peaks=[]
            for j in (0,1):
                if mode=="utc":
                    event=f"event_{2*i+j+1:02}.npz"
                    b=Bank.load(a/"banks/utc"/event)
                    df=pd.read_parquet(a/"days"/(date(b.epoch)+"_aircraft.parquet"))
                    code=df.loc[df.reg==key[j].split("_")[0],"icao"].tolist()
                    with np.load(a/"blinded/utc"/event) as src:
                        frames=audio_frames("case",src["x"],int(src["sr"]),settings)
                else:
                    b=Bank.load(a/f"transfer/bank{j}.npz")
                    code=[key["codes"][j]]
                    with np.load(a/f"transfer/case{i:02}.npz") as src:
                        frames=audio_frames("case",src["tone"][j],8000,settings)
                cand=np.flatnonzero(np.isin(b.code,code))
                if not len(cand):
                    continue
                ids=np.full(len(la),cand[0])
                power,_=evaluate(b,frames,ids,b.xyz(ids,la,lo,z),settings,plan,be)
                peaks.append(power)
            candidate=pred["ranked"][0]["score"]
            ok=len(peaks)==2 and np.isfinite(peaks).all(axis=0).any()
            if ok:
                mask=np.isfinite(peaks).all(axis=0)
                scores=np.log1p(np.asarray(peaks)[:,mask]).mean(axis=0)
                advantage=float(scores.max()-candidate)
                displacement=float(np.hypot(x.ravel()[mask],y.ravel()[mask])[scores.argmax()])
            else:
                advantage=displacement=None
            row=dict(mode=mode,case=i+1,in_bank=len(peaks),usable=bool(ok),
                     advantage=advantage,displacement_m=displacement)
            print(row,flush=True)
            rows.append(row)
    (a/"audit.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    print("STEP 误差归因完成",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    diagnostic(p.parse_args().root)
