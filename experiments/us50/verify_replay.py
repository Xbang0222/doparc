"""Validate the whole ordered retrieval output after overlapping CPU and GPU work."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def digest(pred):
    # Ignore only timing fields. Compare every rank, count, check and rejection reason.
    obj=dict(pred,stats={k:v for k,v in pred["stats"].items() if k not in ("coarse_s","seconds","timings")})
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def elapsed(log):
    times=re.findall(r"^real\s+(\d+)m(\d+(?:\.\d+)?)s$",log.read_text(),re.M)
    if len(times)!=2:
        raise ValueError("必须保留原时和错时两次完整的 time 日志")
    return [int(m)*60+float(s) for m,s in times]


def verify(root,first,last):
    target=root/"run-overlap"
    stamps={}
    for mode in ("utc","control"):
        for i in range(first,last+1):
            path=f"{mode}/{i:02}.json"
            a,b=[json.loads((d/path).read_bytes()) for d in (root/"run-serial",target)]
            if any(a[k]!=b[k] for k in ("mode","pair","plan","profile","cfg")) or a["pair"]!=i or a["mode"]!=mode:
                raise ValueError("预测任务不一致 "+path)
            h=digest(a["prediction"])
            if h!=digest(b["prediction"]):
                raise ValueError("预取改变了结果 "+path)
            stamps[path]=h
    old,new=elapsed(root/"serial.log"),elapsed(root/"pipeline.log")
    return dict(device=a["backend"]["device"],first=first,last=last,predictions=len(stamps),
                inputs="precomputed track banks and anonymous waveform files",
                included=["process startup","backend probe","waveform preprocessing","grid","ranking","output"],
                excluded=["remote provisioning","archive download","bank building","cross-machine sync","grading"],
                serial_seconds=old,overlapped_seconds=new,speedup=sum(old)/sum(new),
                prediction_sha256=stamps)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("file",type=Path)
    p.add_argument("first",type=int)
    p.add_argument("last",type=int)
    a=p.parse_args()
    report=verify(a.root,a.first,a.last)
    with a.file.open("x") as f:
        json.dump(report,f,indent=2)
    print(f"STEP {report['predictions']} 条输出全部一致 · {report['speedup']:.3f} 倍")
