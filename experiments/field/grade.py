"""Seal the planned 164 environmental predictions, then compare to published reference points."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dopgeo.geo import haversine_m
from experiments.field.catalog import REVISION
from experiments.field.prepare import pairs

MODES=("utc","control")
COUNT=82


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(out):
    totals={}
    for mode in MODES:
        for i in range(1,COUNT+1):
            key=f"{mode}/{i:02}.json"
            path=out/key
            obj=json.loads(path.read_bytes())
            if (obj["mode"]!=mode or obj["pair"]!=i or obj["profile"]!="v1"
                    or obj["prediction"]["status"] not in ("inconclusive","candidate")):
                raise ValueError("未取得有效的预定预测")
            totals[key]=digest(path)
    return totals


def summary(rows):
    errors=[r["error_m"] for r in rows if r["error_m"] is not None]
    near=sum(x<=1000 for x in errors)
    return dict(n=len(rows),valid=len(errors),within_1km=near,within_250m=sum(x<=250 for x in errors),
                median_m=float(np.median(errors)) if errors else None,
                p90_m=float(np.percentile(errors,90)) if errors else None,
                top20_within_1km=sum(r["best_20_m"] is not None and r["best_20_m"]<=1000 for r in rows),
                accepted=sum(r["accepted"] for r in rows),
                accepted_far=sum(r["accepted"] and r["error_m"] is not None and r["error_m"]>1000 for r in rows),
                supported_both=sum(r["supported"]==2 for r in rows))


def evaluate(out,source):
    manifest=out/"sha256.json"
    if json.loads(manifest.read_text())!=seal(out):
        raise ValueError("日食实验的预测封存不一致")
    key=pairs(source)
    scheduled=json.loads((out/"queries.json").read_bytes())
    if len(scheduled)!=COUNT:
        raise ValueError("输入数量与预定配对不一致")
    from datetime import datetime

    for i,(entries,answers) in enumerate(zip(scheduled,key,strict=True)):
        for j,(query,item) in enumerate(zip(entries,answers,strict=True)):
            if (query["epoch"]!=datetime.fromisoformat(item["utc_start"].replace("Z","+00:00")).timestamp()
                    or query["duration_s"]!=float(item["duration_s"]) or query["name"]!=f"event_{2*i+1+j:03}"):
                raise ValueError("输入时间或顺序与原始来源不符")
    result=dict(dataset="Eclipse Soundscapes",index_revision=REVISION,planned=COUNT,
                clips=187,unused_unpaired=23,sources=38,seal_sha256=digest(manifest),
                input_sha256=digest(out/"queries.json"))
    for mode in MODES:
        selected=[]
        sites={}
        for i,(a,b) in enumerate(key,1):
            point=(float(a["public_latitude"]),float(a["public_longitude"]))
            if point!=(float(b["public_latitude"]),float(b["public_longitude"])):
                raise ValueError("同一对的参考点不一致")
            pred=json.loads((out/mode/f"{i:02}.json").read_bytes())["prediction"]
            distances=[float(haversine_m(*point,row["lat"],row["lon"])) for row in pred["ranked"]]
            data=dict(pair=i,accepted=pred["status"]=="candidate",reasons=pred["reasons"],same_site=True,
                      error_m=distances[0] if distances else None,best_20_m=min(distances,default=None),
                      supported=sum(ch["supported"] for ch in pred["checks"]))
            selected.append(data)
            sites.setdefault(point,[]).append(data)
        summaries=[summary(group) for group in sites.values()]
        sums=summary(selected)
        sums.update(sites=len(sites),macro_within_1km=float(np.mean([r["within_1km"]/r["n"] for r in summaries])),
                    sites_with_hit=sum(r["within_1km"]>0 for r in summaries))
        result[mode]=dict(rows=selected,summary=sums,by_site=summaries)
        print(mode,sums)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("seal","score"))
    p.add_argument("out",type=Path)
    p.add_argument("--source",type=Path)
    a=p.parse_args()
    if a.action=="seal":
        data=seal(a.out)
        with (a.out/"sha256.json").open("x") as f:
            json.dump(data,f,indent=2)
        print(f"STEP 日食 · 已封存 {len(data)} 份未评分预测")
    else:
        if not a.source:
            p.error("score 需要 --source 指向公开目录")
        data=evaluate(a.out,a.source)
        with (a.out/"metrics.json").open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
        print("STEP 日食录音 · 跨地点验证完成")
