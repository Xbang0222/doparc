"""Positive-only US cross-check of a frozen Australian screening model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dopgeo.screening import LENGTH, SR, Detector, features


def check(inputs,model):
    detector=Detector.load(model)
    records=[]
    for path in sorted(inputs.glob("event_*.npz")):
        with np.load(path) as blob:
            x=blob["x"]
            if int(blob["sr"])!=SR:
                raise ValueError("需要 8 kHz 波形")
        windows=x[:len(x)//LENGTH*LENGTH].reshape(-1,LENGTH)
        values=np.array([detector.score(features(w)[0]) for w in windows])
        records.append(dict(windows=len(values),positive=int((values>=.5).sum()),
                            middle=bool(values[len(values)//2]>=.5),
                            adjacent=bool(np.any((values[:-1]>=.5)&(values[1:]>=.5)))))
    if len(records)!=40:
        raise ValueError("需要全部 40 段匿名录音")
    return dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),positive_files=len(records),
                middle=sum(r["middle"] for r in records),adjacent=sum(r["adjacent"] for r in records),
                any_window=sum(r["positive"]>0 for r in records),rows=records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    data=check(a.inputs,a.model)
    a.out.write_text(json.dumps(data,indent=2,allow_nan=False))
    print({k:v for k,v in data.items() if k!="rows"})
    print("STEP 跨洲片段筛查完成")
