"""Convert published trajectory annotations into anonymous relative-frequency inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dopgeo.joint_run import utc_seconds
from experiments.us50.prepare import RAW_MD5, check, epoch


def prepare(source,raw,out):
    check(source/"raw_flight_data.zip",RAW_MD5)
    paths=sorted(source.glob("raw_flight_data/*/*/*.wav"),key=epoch)
    queries=json.loads((raw/"queries.json").read_bytes())
    out.mkdir(exist_ok=False,parents=True)
    for item,path in zip([it for pair in queries for it in pair],paths,strict=True):
        if item["epoch"]!=epoch(path):
            raise ValueError("脱敏音频和原始时钟不匹配")
        with (path.parent/"frequency_vs_time_used.csv").open() as stream:
            rows=list(csv.DictReader(stream))
        t=[utc_seconds(row["time_utc"])-item["epoch"] for row in rows]
        f=[float(row["frequency_hz"]) for row in rows]
        with np.load(raw/(item["name"]+".npz")) as w:
            sr=int(w["sr"])
            duration=len(w["x"])/sr
        coverage=[.25,.25+int((duration-.5)/.25)*.25]
        np.savez(out/(item["name"]+".npz"),t=np.round(t,6),f=f,coverage=coverage)
    (out/"queries.json").write_text(json.dumps(queries,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    prepare(a.source,a.raw,a.out)
