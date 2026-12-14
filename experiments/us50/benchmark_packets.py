"""Check accelerated day packets against the scalar reference on a frozen search."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from dopgeo.retrieval.day import Curve
from dopgeo.retrieval.day_rank import STAGES, _prepare
from dopgeo.retrieval.terrain import Terrain
from dopgeo.store import FlightStore


def compare(first, second):
    assert first[2] == second[2], "航迹分组不一致"
    for a,b in zip(first[1], second[1], strict=True):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(first[0], second[0], strict=True):
        for x,y in zip(a.tracks,b.tracks,strict=True):
            for key in ("t","P","V"):
                left,right=getattr(x,key),getattr(y,key)
                if not np.array_equal(left,right):
                    print("最大绝对差",key,np.max(abs(left-right)),flush=True)
                    raise ValueError("reference mismatch")
        np.testing.assert_array_equal(a.obs,b.obs)
        np.testing.assert_array_equal(a.T1,b.T1)


def benchmark(work, jobs, count):
    results=[]
    terrain=Terrain(str(work/"terrain"),7)
    for name in jobs:
        inputs=work/"dayinputs"/name
        seed_table=pd.read_parquet(work/"series"/name/"seeds.parquet")
        sample=seed_table.sample(n=min(count,len(seed_table)),random_state=412)
        q=json.loads((inputs/"query.json").read_bytes())
        store=FlightStore(str(work/"days"/(q["day"]+".parquet")))
        curves=[]
        for k in (0,1):
            with np.load(inputs/f"trace{k}.npz") as raw:
                curves.append(Curve.from_trace(raw["t"],raw["f"],k*q["delta_s"]))
        stage=STAGES[0]
        times=[0.,0.]
        kept=points=0
        # Prime the tile cache without measuring a network transfer.
        terrain.elevation(sample.lat.to_numpy(),sample.lon.to_numpy())
        for i in range(0,len(sample),512):
            frames=sample.iloc[i:i+512]
            packets=[None,None]
            for k in ((0,1) if i%1024==0 else (1,0)):
                t=perf_counter()
                packets[k]=_prepare(store,curves,frames,terrain,stage,340.,batched=bool(k))
                times[k]+=perf_counter()-t
            compare(*packets)
            kept+=len(packets[0][0])
            points+=sum(map(len,packets[0][0]))
        row=dict(job=name,groups=len(sample),valid=kept,points=points,reference_s=times[0],
                 batch_s=times[1],speedup=times[0]/times[1],exact=True)
        print("STEP",row,flush=True)
        del store
        results.append(row)
        (work/"packet-timing.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("jobs",nargs="+")
    p.add_argument("--count",type=int,default=4096)
    a=p.parse_args()
    benchmark(a.work,a.jobs,a.count)
