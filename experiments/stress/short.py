"""Independently rebuild the national candidate banks for short, centred excerpts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.us50.predict import freeze


def build(root):
    source=root/"blinded/utc"
    manifest=json.loads((source/"queries.json").read_bytes())
    for duration in (10,20,30):
        out=root/"short"/str(duration)/"input"
        out.mkdir(parents=True,exist_ok=True)
        pairs=[]
        for pair in manifest:
            queries=[]
            for q in pair:
                name=q["name"]
                with np.load(source/(name+".npz")) as z:
                    x,sr=z["x"],int(z["sr"])
                i=(len(x)-duration*sr)//2
                if i<0:
                    raise ValueError("短于计划时长")
                np.savez(out/(name+".npz"),x=x[i:i+duration*sr],sr=sr)
                queries.append(dict(name=name,epoch=q["epoch"]+i/sr,duration_s=duration))
            pairs.append(queries)
        freeze(out/"queries.json",pairs)
        print("STEP 已截取 40 段录音",duration,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    build(p.parse_args().root)
