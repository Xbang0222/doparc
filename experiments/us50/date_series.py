"""Evaluate every same-day pair with the fixed full day search and a shifted-date control."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from dopgeo.joint_run import utc_seconds
from experiments.us50.prepare import RAW_MD5, check, day_at, epoch


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root,out):
    check(root/"raw_flight_data.zip",RAW_MD5)
    paths=sorted(root.glob("raw_flight_data/*/*/*.wav"),key=epoch)
    if len(paths)!=40 or len({epoch(p) for p in paths})!=40:
        raise ValueError("需要 40 个不同的录音时刻")
    days=sorted({day_at(epoch(p)) for p in paths})
    jobs=[]
    skipped=[]
    for k in range(20):
        first,second=paths[2*k:2*k+2]
        day=day_at(epoch(first))
        if day!=day_at(epoch(second)):
            skipped.append(k+1)
            continue
        later=days[(days.index(day)+1)%len(days)]
        for mode,date in (("date",day),("shift",later)):
            name=f"{mode}/{k+1:02}"
            dest=out/name
            dest.mkdir(parents=True,exist_ok=False)
            for i,audio in enumerate((first,second)):
                with (audio.parent/"frequency_vs_time_used.csv").open() as stream:
                    rows=list(csv.DictReader(stream))
                t=[utc_seconds(r["time_utc"])-epoch(audio) for r in rows]
                f=[float(r["frequency_hz"]) for r in rows]
                np.savez(dest/f"trace{i}.npz",t=np.round(t,6),f=f)
            query=dict(day=date,delta_s=round(epoch(second)-epoch(first),6))
            (dest/"query.json").write_text(json.dumps(query))
            jobs.append(name)
    (out/"jobs.json").write_text(json.dumps(dict(jobs=jobs,cross_day=skipped),indent=2))
    print(f"STEP 准备 {len(jobs)} 个日期检索输入，跨日跳过 {skipped}",flush=True)


def run(inputs,days,terrain,out,workers,reuse,part=0,parts=1):
    if workers<1 or not 0<=part<parts:
        raise ValueError("进程数或分片无效")
    listing=read(inputs/"jobs.json")["jobs"]
    if reuse is not None and "date/12" in listing:
        if digest(reuse/"full/prediction.json")!=read(reuse/"sha256.json")["full/prediction.json"]:
            raise ValueError("首轮日期预测的摘要有变动")
        target=out/"date/12"
        target.mkdir(parents=True,exist_ok=True)
        for name in ("seeds.json","prediction.json"):
            source=reuse/"full"/name
            if (target/name).exists():
                if digest(target/name)!=digest(source):
                    raise ValueError("预测目标已存在且摘要不同")
            else:
                shutil.copyfile(source,target/name)
        (target/"from_v1").touch()

    def finished(name):
        path=out/name/"prediction.json"
        if not path.exists():
            return False
        return read(path)["prediction"]["status"] in ("candidate","inconclusive")

    def execute(job,task):
        i,name=job
        path=out/name
        path.mkdir(exist_ok=True,parents=True)
        if task=="seeds" and (path/"seeds.json").exists() and (path/"seeds.parquet").exists():
            return
        command=[sys.executable,"-u",str(Path(__file__).with_name("day.py")),task,
                 str(inputs/name),str(days),str(terrain),str(path),"--full","--workers",str(workers)]
        print(f"STEP 日期扩展 · {i}/{len(listing)} · {name} · {task}",flush=True)
        with (path/(task+".log")).open("w") as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(f"STEP 日期扩展 · {i}/{len(listing)} · {name} · {task} 完成",flush=True)

    queue=[(i,n) for i,n in enumerate(listing,1) if (i-1)%parts==part and not finished(n)]
    if queue:
        # Keep at most one next-day CPU stage in flight. Independent child
        # processes ensure the CUDA driver is never inherited by a fork pool.
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(execute,queue[0],"seeds")
            for idx,job in enumerate(queue):
                future.result()
                if idx+1<len(queue):
                    future=pool.submit(execute,queue[idx+1],"seeds")
                execute(job,"rank")
    print(f"STEP 日期扩展 · 分片 {part+1}/{parts} 已完成",flush=True)


def seal(inputs,out):
    payload={}
    for name in read(inputs/"jobs.json")["jobs"]:
        p=out/name/"prediction.json"
        if read(p)["prediction"]["status"] not in ("candidate","inconclusive"):
            raise ValueError("缺少判定")
        payload[name]=digest(p)
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare")
    a.add_argument("source",type=Path)
    a.add_argument("inputs",type=Path)
    for mode in ("run","seal"):
        a=sub.add_parser(mode)
        a.add_argument("inputs",type=Path)
        a.add_argument("out",type=Path)
        if mode=="run":
            a.add_argument("days",type=Path)
            a.add_argument("terrain",type=Path)
            a.add_argument("--workers",type=int,default=7)
            a.add_argument("--reuse",type=Path)
            a.add_argument("--part",type=int,default=0)
            a.add_argument("--parts",type=int,default=1)
    args=p.parse_args()
    if args.command=="prepare":
        prepare(args.source,args.inputs)
    elif args.command=="run":
        run(args.inputs,args.days,args.terrain,args.out,args.workers,args.reuse,args.part,args.parts)
    else:
        manifest=seal(args.inputs,args.out)
        with (args.out/"sha256.json").open("x") as stream:
            json.dump(manifest,stream,indent=2)
        print(f"STEP 日期扩展 · 已封存 {len(manifest)} 份预测")


if __name__=="__main__":
    main()
