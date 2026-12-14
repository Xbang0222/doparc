"""Grade only complete, locked stress predictions. Keep no locations or registrations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiments.stress.waveforms import TAGS
from experiments.us50.score import make_grader


def summarize(rows,*,negative=False):
    same=[r for r in rows if r["same_site"]]
    hits=[r for r in same if r.get("error_m") is not None and r["error_m"]<=1000]
    joint=[r for r in hits if r["matched"]==2]
    report=dict(n=len(rows),same_site=len(same),supported_both=sum(r["supported"]==2 for r in rows),
                passed=sum(r["accepted"] for r in rows),
                wrong_pass=sum(r["accepted"] and (negative or r not in joint) for r in rows))
    if not negative:
        report.update(within_1km=len(hits),both_aircraft=sum(r["matched"]==2 for r in same),joint_1km=len(joint))
    return report


def grade(root,method="v1"):
    out=root/"stress"/("predictions" if method=="v1" else method)
    seal=json.loads((out/"sha256.json").read_bytes())
    files=[out/f"{i:02}.json" for i in range(1,21)]
    if seal!={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}:
        raise ValueError("不完整或已更改的压力测试结果")
    one,_,_,_=make_grader(root/"blinded",root/"key.csv",root/"days")
    groups={k:[] for k in TAGS}
    for i,path in enumerate(files,1):
        variants=json.loads(path.read_bytes())["variants"]
        for tag in TAGS:
            row=one(variants[tag],i)
            if tag.endswith("_only"):
                for key in ("matched","error_m","best_20_m"):
                    row.pop(key)
            groups[tag].append(row)
    summary={k:summarize(rows,negative=k.endswith("_only")) for k,rows in groups.items()}
    for k,r in summary.items():
        print(k,r)
    with (out/"metrics.json").open("x") as f:
        json.dump(dict(summary=summary,rows=groups),f,indent=2,allow_nan=False)
    print("STEP 手机音频压力测试判分完成")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--method",choices=("v1","coherent","autotrace"),default="v1")
    a=p.parse_args()
    grade(a.work,a.method)
