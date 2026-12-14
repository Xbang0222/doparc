"""Five prespecified public xeno-canto pairs. CC BY-NC-SA 4.0, research only."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from dopgeo.audio import load_audio
from dopgeo.screening import Detector
from experiments.field.catalog import REVISION, metadata
from experiments.regional.common import prepare, select, sha256

XC_PAIRS=(("XC1101344","XC1101340"),("XC1091187","XC1091192"),
          ("XC1091193","XC1091196"),("XC909296","XC909299"),("XC1001222","XC1001223"))
DAYS=("2026-04-19","2026-03-18","2024-05-30","2025-05-20")


def fetch(root,item):
    identifier=item["recording_id"]
    if item["audio_licence"]!="CC BY-NC-SA 4.0" or item["source"]!="xeno-canto":
        raise ValueError("非预期来源或许可")
    url=item["audio_url"]
    parts=urlsplit(url)
    if parts.scheme!="https" or parts.hostname!="xeno-canto.org":
        raise ValueError("下载地址无效")
    path=root/"clips"/identifier
    if not path.is_file():
        with urlopen(url,timeout=90) as r:
            if r.status!=200 or urlsplit(r.url).scheme!="https":
                raise ValueError("未返回完整媒体")
            raw=r.read((64<<20)+1)
        if len(raw)>64<<20 or (not raw.startswith((b"ID3",b"RIFF")) and raw[:1]!=b"\xff"):
            raise ValueError("音频格式异常")
        if item["audio_sha256"] and hashlib.sha256(raw).hexdigest()!=item["audio_sha256"]:
            raise ValueError("原始音频摘要不符")
        temp=path.with_suffix(".partial")
        temp.write_bytes(raw)
        temp.replace(path)
    return path


def build(root,model):
    (root/"clips").mkdir(parents=True,exist_ok=True)
    detector=Detector.load(model)
    records={r["recording_id"]:r for r in metadata(root,"recordings.csv")}
    def one(identifier):
        r=records[identifier]
        path=fetch(root,r)
        x,sr=load_audio(str(path))
        if abs(len(x)/sr-float(r["duration_s"]))>1.0:
            raise ValueError("实际时长与目录不一致 "+identifier)
        y,meta=select(x,detector)
        epoch=datetime.fromisoformat(r["utc_start"].replace("Z","+00:00")).timestamp()
        point=(float(r["public_latitude"]),float(r["public_longitude"]))
        return point,epoch+meta["start"]/sr,y,dict(meta,source=identifier,credit=r["credit"],
                    original_sha256=sha256(path),duration_s=len(x)/sr)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,[v for p in XC_PAIRS for v in p]))
    prepare(root,list(zip(rows[::2],rows[1::2],strict=True)),
            credits="xeno-canto · CC BY-NC-SA 4.0 · see window credits · decoded and excerpted in mono at 8 kHz",
            extra=dict(index_revision=REVISION,detector_sha256=sha256(model),conditional=[1,2,3,4],additional=[5]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("model",type=Path)
    a=p.parse_args()
    build(a.root,a.model)
