"""Measure GPU sharing on real, already staged input. No labels or ranking output."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from scripts.rank_worker import Runtime, digest


def initialize(root,terrain,profile,limit):
    global runtime
    os.environ["CUPY_GPU_MEMORY_LIMIT"]=limit
    runtime=Runtime(root,terrain,profile,"gpu",2)
    if not runtime.backend.is_gpu:
        raise RuntimeError("并行度测量要求实际 CUDA 计算")


def job(key):
    import cupy as cp
    i,mode=key
    item=runtime.stage(i,mode)
    prediction=runtime.rank(item,i,mode)["prediction"]
    return (digest(prediction),cp.get_default_memory_pool().total_bytes(),runtime.backend.device)


def measure(root,terrain,keys,profile,lanes,limit):
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=lanes,mp_context=mp.get_context("spawn"),initializer=initialize,
                             initargs=(root,terrain,profile,limit)) as pool:
        if not keys:
            raise ValueError("并发测试需要非空任务")
        hashes=[]
        devices=set()
        maximum=0
        for n,(h,used,device) in enumerate(pool.map(job,keys),1):
            devices.add(device)
            hashes.append(h)
            maximum=max(maximum,used)
            if n==1:
                first=perf_counter()-start
            if n%8==0:
                print(f"STEP GPU 并发 {lanes} · {n}/{len(keys)}",flush=True)
        elapsed=perf_counter()-start
    if len(devices)!=1:
        raise ValueError("同一台机器上的测试设备不一致")
    return dict(processes=lanes,jobs=len(keys),device=devices.pop(),peak_pool_per_process_bytes=maximum,
                first_result_s=first,elapsed_s=elapsed,including_teardown_s=perf_counter()-start,
                digest=hashlib.sha256("".join(hashes).encode()).hexdigest())


def run(args):
    keys=[(i,mode) for i in range(1,args.last+1) for mode in ("utc","control")]
    rows=[]
    for count in args.lanes:
        value=measure(args.root,args.terrain,keys,args.profile,count,args.limit)
        if rows and value["digest"]!=rows[0]["digest"]:
            raise ValueError("并行结果与单路基线不一致")
        rows.append(value)
        print("STEP 并发测试",value,flush=True)
        tmp=args.out.with_suffix(".partial")
        tmp.write_text(json.dumps(dict(profile=args.profile,pool_limit=args.limit,results=rows),indent=2))
        tmp.replace(args.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--terrain",type=Path,default=Path("/content/terrain"))
    p.add_argument("--last",type=int,default=32)
    p.add_argument("--profile",choices=["v1","dense"],default="v1")
    p.add_argument("--lanes",type=int,nargs="+",default=[1,2,4])
    p.add_argument("--limit",default="18%")
    a=p.parse_args()
    if a.last<1 or a.lanes[0]!=1 or not all(1<=n<=8 for n in a.lanes) or a.out.exists():
        p.error("首轮须为单进程，最多 8 路，不能覆盖已有实验")
    run(a)
