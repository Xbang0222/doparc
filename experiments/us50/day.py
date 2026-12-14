"""Date-only arm. Never read UTC clips, their manifests or the key directory."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from dopgeo.retrieval.day import Curve, day_seeds
from dopgeo.retrieval.terrain import Terrain
from dopgeo.store import FlightStore


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["seeds","rank"])
    for key in ("inputs","days","terrain","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--full",action="store_true",help="第一阶段检查全部时空分组")
    p.add_argument("--workers",type=int,default=1)
    args=p.parse_args()
    query=json.loads((args.inputs/"query.json").read_text())
    t0=datetime.fromisoformat(query["day"]).replace(tzinfo=timezone.utc).timestamp()
    args.out.mkdir(parents=True,exist_ok=True)
    curves=[]
    for i in (0,1):
        with np.load(args.inputs/f"trace{i}.npz") as a:
            curves.append(Curve.from_trace(a["t"],a["f"],i*query["delta_s"]))
    print("STEP 读取全天全国航迹",flush=True)
    store=FlightStore(str(args.days/(query["day"]+".parquet")))
    terrain=Terrain(str(args.terrain),7)
    if args.command=="seeds":
        start=perf_counter()
        seeds,stats=day_seeds(store,curves,t0,terrain,limit=None if args.full else 60000)
        stats["seconds"]=perf_counter()-start
        seeds.to_parquet(args.out/"seeds.parquet",index=False)
        (args.out/"seeds.json").write_text(json.dumps(stats,indent=2))
        print(f"STEP 已缓存 {len(seeds):,} 组时空候选",flush=True)
    else:
        from dopgeo.retrieval.day_rank import rank_day

        rank_day(store,curves,t0,terrain,Terrain(str(args.terrain),10),args.out,full=args.full,workers=args.workers)


if __name__=="__main__":
    main()
