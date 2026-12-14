"""One archive pass per date for all UTC queries and their matched negative controls."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from dopgeo.retrieval.tracks import time_slice
from dopgeo.store import FlightStore


def date(t):
    return datetime.fromtimestamp(t, timezone.utc).date().isoformat()


def shift_for(pair):
    return next((shift for shift in (3600,-3600)
                 if all(date(x["epoch"]) == date(x["epoch"] + shift) for x in pair)),None)


def continuous_index(folder,queries):
    """Do not silently mix a legacy by-UTC cache with a cross-midnight experiment."""
    dig=hashlib.sha256(queries.read_bytes()).hexdigest()
    kinds=set()
    for path in sorted(folder.glob("*.json")):
        doc=json.loads(path.read_bytes())
        enabled=doc.get("partition")=="recording_day"
        if enabled and (doc.get("control_seconds")!=3600 or doc.get("queries_sha256")!=dig):
            raise ValueError("跨日索引和实验请求不一致")
        if not enabled and ("control_seconds" in doc or "partition" in doc):
            raise ValueError("航迹分区方式无效")
        kinds.add(enabled)
    if not kinds:
        raise ValueError("时窗索引为空，不能判断对照时钟")
    if len(kinds)>1:
        raise ValueError("禁止混合使用跨日和单日索引")
    return True in kinds


def prepare_day(args):
    root,day,events,out,speeds=args
    path=root/f"{day}.parquet"
    if not path.with_suffix(".json").exists():
        raise ValueError("需要已建完的日索引")
    store=FlightStore(str(path),min(a[0] for a in events)-90,max(a[0]+a[1] for a in events)+5)
    for epoch,duration,dest in events:
        bank=time_slice(store,epoch,duration,speeds=speeds)
        bank.write(out/dest)
        print(f"STEP {day} · {dest} · {len(bank):,} 段候选 / {bank.observed:,} 架",flush=True)
    return len(events)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","days","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--first-pair",type=int,default=1)
    p.add_argument("--last-pair",type=int)
    p.add_argument("--timing-only",action="store_true",help="按清单中的 duration_s 预取航迹，不读取波形")
    p.add_argument("--speeds", nargs=2, type=float, default=[20.,180.], metavar=("MIN", "MAX"))
    args=p.parse_args()
    events=defaultdict(list)
    pairs=json.loads((args.inputs/"queries.json").read_text())
    end=len(pairs) if args.last_pair is None else args.last_pair
    if not 1<=args.first_pair<=end<=len(pairs):
        p.error("样本范围超出清单")
    continuous=continuous_index(args.days,args.inputs/"queries.json")
    for pair in pairs[args.first_pair-1:end]:
        for mode,shift in (("utc",0),("control",3600 if continuous else shift_for(pair))):
            if shift is None:
                continue
            for item in pair:
                epoch=item["epoch"]+shift
                name=item["name"]+".npz"
                if args.timing_only:
                    duration=item["duration_s"]
                    if not np.isfinite(duration) or duration<=0:
                        raise ValueError("清单的录音时长无效")
                else:
                    with np.load(args.inputs/name) as z:
                        duration=len(z["x"])/int(z["sr"])
                events[date(item["epoch"] if continuous else epoch)].append((epoch,duration,Path(mode)/name))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        n=sum(pool.map(prepare_day,[(args.days,d,items,args.out,args.speeds) for d,items in events.items()]))
    print(f"STEP {n} 个时间窗口已缓存",flush=True)


if __name__=="__main__":
    main()
