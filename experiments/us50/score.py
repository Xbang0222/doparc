"""Blind scoring only. Emit errors, aggregate coverage and content digests, never absolute locations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dopgeo.geo import haversine_m
from experiments.us50.prepare import KEY_MD5, check


def scan(root,*,paired_only=False):
    expected=[f"{mode}/{p:02}.json" for mode in ("utc","control") for p in range(1,21)]
    if not paired_only:
        expected += ["date/prediction.json","full/prediction.json"]
    rows={}
    for key in expected:
        payload=(root/key).read_bytes()
        doc=json.loads(payload)
        if "pair" in doc and key!=f"{doc['mode']}/{doc['pair']:02}.json":
            raise ValueError(f"预测文件编号不匹配 {key}")
        if doc["prediction"]["status"] not in {"inconclusive","candidate"}:
            raise ValueError("缺少结论")
        rows[key]=hashlib.sha256(payload).hexdigest()
    return rows


def aggregate(rows):
    same=[r for r in rows if r["same_site"]]
    mixed=[r for r in rows if not r["same_site"]]
    def group(seq):
        errors=[r["error_m"] for r in seq if r["error_m"] is not None]
        return dict(n=len(seq),valid=len(errors),missing=len(seq)-len(errors),
                    median_m=float(np.median(errors)) if errors else None,
                    p90_m=float(np.percentile(errors,90)) if errors else None,
                    within_250m=sum(v<=250 for v in errors),within_1km=sum(v<=1000 for v in errors),
                    within_10km=sum(v<=10000 for v in errors),
                    within_100km=sum(v<=100000 for v in errors),
                    correct_both_tracks=sum(r["matched"]==2 for r in seq))
    return dict(all_same=group(same),accepted_same=group([r for r in same if r["accepted"]]),
                n=len(rows),accepted=sum(r["accepted"] for r in rows),mixed=len(mixed),
                accepted_mixed=sum(r["accepted"] for r in mixed),
                reasons=dict(Counter(k for row in rows for k in row["reasons"])),
                cells=sum(r["cells"] for r in rows),comparisons=sum(r["comparisons"] for r in rows),
                elapsed_s=sum(r["elapsed_s"] for r in rows))


def make_grader(blind, truth_csv, days):
    """Read truth only in the scoring process, after every prediction is locked."""
    check(truth_csv,KEY_MD5)
    with truth_csv.open() as stream:
        truth={r["case"]:(float(r["observer_lat"]),float(r["observer_lon"])) for r in csv.DictReader(stream)}
    mapping=json.loads((blind/"key/mapping.json").read_bytes())
    queries=json.loads((blind/"utc/queries.json").read_bytes())
    if {it for pair in mapping["pairs"] for it in pair}!=set(truth) or len(truth)!=40:
        raise ValueError("答案标签不完整")
    reg={}
    def registration(item,code):
        day=datetime.fromtimestamp(item["epoch"],timezone.utc).date().isoformat()
        if day not in reg:
            data=pd.read_parquet(days/(day+"_aircraft.parquet"),columns=["icao","reg"])
            reg[day]=dict(zip(data.icao,data.reg,strict=True))
        return reg[day].get(code)

    def one(pred,k,*,wrong_day=False):
        names=mapping["pairs"][k-1]
        ends=queries[k-1]
        a,b=[truth[name] for name in names]
        distances=[float(haversine_m(*a,z["lat"],z["lon"])) for z in pred["ranked"]] if a==b else []
        matched=0 if wrong_day else sum(registration(entry,t["track"])==name.split("_")[0]
                    for entry,t,name in zip(ends,pred["checks"],names,strict=False))
        return dict(pair=k,accepted=pred["status"]=="candidate",reasons=pred["reasons"],
                    same_site=a==b,error_m=distances[0] if distances else None,
                    best_20_m=min(distances) if distances else None,matched=matched,
                    supported=sum(v["supported"] for v in pred["checks"]))

    return one, queries, mapping, len(set(truth.values()))


def evaluate(root,blind,truth_csv,days,*,paired_only=False):
    one, queries, mapping, sites=make_grader(blind,truth_csv,days)
    results=dict(dataset="10.5281/zenodo.24075029",sites=sites,utc={},control={})
    for mode in ("utc","control"):
        rows=[]
        for k in range(1,21):
            pred=json.loads((root/mode/f"{k:02}.json").read_bytes())["prediction"]
            row=one(pred,k)
            s=pred["stats"]
            row.update(cells=s["distinct_cells"],comparisons=sum(s["evaluated"]),
                       elapsed_s=s["seconds"] if "seconds" in s else s["coarse_s"])
            rows.append(row)
        results[mode]=dict(rows=rows,summary=aggregate(rows))
    if paired_only:
        return results
    k=mapping["date_pair"]
    for mode in ("date","full"):
        pred=json.loads((root/mode/"prediction.json").read_bytes())["prediction"]
        data=one(pred,k)
        epoch=queries[k-1][0]["epoch"]
        data.update(time_error_s=abs(pred["ranked"][0]["epoch"]-epoch) if pred["ranked"] else None,
                    stats=pred["stats"],funnel=json.loads((root/mode/"seeds.json").read_bytes()))
        results[mode]=data
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("seal","score"))
    p.add_argument("root",type=Path)
    p.add_argument("--blind",type=Path)
    p.add_argument("--truth",type=Path)
    p.add_argument("--days",type=Path)
    p.add_argument("--paired-only",action="store_true")
    args=p.parse_args()
    hashes=scan(args.root,paired_only=args.paired_only)
    seal=args.root/"sha256.json"
    if args.command=="seal":
        with seal.open("x") as stream:
            json.dump(hashes,stream,indent=2)
        print(f"STEP 已锁定 {len(hashes)} 份预测")
        return
    if json.loads(seal.read_bytes())!=hashes:
        raise ValueError("判分前预测摘要有变动")
    if not all((args.blind,args.truth,args.days)):
        p.error("判分需要 --blind、--truth 和 --days")
    result=evaluate(args.root,args.blind,args.truth,args.days,paired_only=args.paired_only)
    result["seal_sha256"]=hashlib.sha256(seal.read_bytes()).hexdigest()
    with (args.root/"metrics.json").open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    for name in ("utc","control","date","full"):
        if name in result:
            print(name,result[name].get("summary",result[name]))


if __name__=="__main__":
    main()
