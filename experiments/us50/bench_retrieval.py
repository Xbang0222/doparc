"""Measure the full cached UTC search and check output identity across versions.

Audio preprocessing, I/O, GPU compilation and terrain downloads are kept out
of the timed region. All grids, interpolation checks and rankings are rebuilt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from dopgeo.backend import resolve
from dopgeo.joint import Settings
from dopgeo.retrieval import search
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from dopgeo.spectral import audio_frames


def prepare(root,i,cfg):
    banks,frames=[],[]
    for n in (2*i-1,2*i):
        file=f"event_{n:02}.npz"
        banks.append(Bank.load(root/"banks/utc"/file))
        with np.load(root/"blinded/utc"/file) as z:
            frames.append(audio_frames("x",z["x"],int(z["sr"]),cfg))
    return banks,frames


def timed(fn,key,stats):
    def measured(*args,**kwargs):
        t=perf_counter()
        out=fn(*args,**kwargs)
        stats[key]+=perf_counter()-t
        return out
    return measured


def signature(pred):
    # Timings vary. All ordered candidates, holdouts, margins and counts must match.
    data=dict(pred,stats={k:v for k,v in pred["stats"].items() if k not in ("seconds","coarse_s","timings")})
    payload=json.dumps(data,sort_keys=True,allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def run(root,pairs,repeat,batch):
    import cupy as cp

    cfg=Settings(c=340.,delay_max_s=0,max_range_m=25000.)
    plan=search.SearchPlan(batch=batch)
    gpu=resolve("gpu")
    terrain,fine=Terrain(str(root/"terrain"),7),Terrain(str(root/"terrain"),10)
    docs={}
    for pair in pairs:
        inputs=prepare(root,pair,cfg)
        data=[]
        for i in range(repeat+1):
            stats=Counter()
            with ExitStack() as stack:
                for key in ("prepare_grid","intersect","_score","fuse","_refine"):
                    stack.enter_context(patch.object(search,key,timed(getattr(search,key),key,stats)))
                cp.cuda.runtime.deviceSynchronize()
                begin=perf_counter()
                pred=search.retrieve(*inputs,terrain,fine,cfg=cfg,plan=plan,backend=gpu)
                cp.cuda.runtime.deviceSynchronize()
                stats["total"]=perf_counter()-begin
            digest=signature(pred)
            if not i:
                stamp=digest
            elif digest!=stamp:
                raise ValueError("相同输入在不同重复间改变了预测")
            else:
                data.append(dict(stats))
            print(f"STEP 第 {pair} 组 · {i}/{repeat} · {stats['total']:.3f}s · {digest[:10]}",flush=True)
        docs[str(pair)]=dict(prediction_sha256=stamp,runs=data,
                             median_s={key:median(r[key] for r in data) for key in data[0]})
    return dict(device=gpu.device,batch=batch,cupy=cp.__version__,numpy=np.__version__,warmups=1,
                memory_pool_bytes=cp.get_default_memory_pool().total_bytes(),pairs=docs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pairs",type=int,nargs="+",default=[1,4,12])
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--batch",type=int,default=131072)
    a=p.parse_args()
    if a.repeat<1:
        p.error("至少重复一次")
    results=run(a.root,a.pairs,a.repeat,a.batch)
    with a.out.open("x") as f:
        json.dump(results,f,indent=2,allow_nan=False)
    print("STEP 端到端检索复核已完成")
