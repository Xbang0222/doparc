"""Four-event post-score check with nonoverlapping consecutive pairs."""

import argparse
import csv
import json
from pathlib import Path

from dopgeo.geo import haversine_m
from dopgeo.retrieval.consensus import agree
from experiments.us50.prepare import KEY_MD5, check
from experiments.us50.score import scan


def read(path):
    return json.loads(path.read_bytes())


def evaluate(work):
    frozen=work/"frozen"
    if scan(frozen)!=read(frozen/"sha256.json"):
        raise ValueError("首轮摘要不符")
    output={}
    pairs=read(work/"blinded/key/mapping.json")["pairs"]
    check(work/"key.csv",KEY_MD5)
    with (work/"key.csv").open() as stream:
        truth={r["case"]:(float(r["observer_lat"]),float(r["observer_lon"])) for r in csv.DictReader(stream)}
    for mode in ("utc","control"):
        records=[]
        for i in range(0,len(pairs),2):
            predictions=[read(frozen/mode/f"{j:02}.json")["prediction"] for j in (i+1,i+2)]
            data=agree(*predictions)
            position=data.pop("midpoint")
            answers={truth[name] for group in pairs[i:i+2] for name in group}
            same=len(answers)==1
            error=float(haversine_m(*answers.pop(),*position)) if same and position else None
            records.append(dict(pairs=[i+1,i+2],same_site=same,error_m=error,**data))
        valid=[r for r in records if r["same_site"]]
        summary=dict(total=len(records),same=len(valid),consistent=sum(r["agreed"] for r in valid),
                     mixed_consistent=sum(r["agreed"] for r in records if not r["same_site"]),
                     within_1km=sum(r["error_m"] is not None and r["error_m"]<=1000 for r in valid))
        output[mode]=dict(summary=summary,rows=records)
        print(mode,summary)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    (a.work/"consensus.json").write_text(json.dumps(evaluate(a.work),indent=2,allow_nan=False))
