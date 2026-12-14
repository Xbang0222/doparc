"""Read only the ZIP central directories for a frozen public field recording inventory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

REVISION="9dacbaaa8363a267dd5674429410fb4904f21b1c"
SOURCE=f"https://raw.githubusercontent.com/nyu-kr/aircraftwitness/{REVISION}/data/"
DIGESTS={
    "recordings.csv":"53bff07e1ba6679fc9a48130a8a543a04f378b4a8ca3fffe282c12a001087631",
    "assets.csv":"91d72ca96d4efe3039ffdc24ad607218e8102eae44d13fee421494551a90d110",
}


def metadata(root,name):
    path=root/name
    if not path.exists():
        with urlopen(SOURCE+name,timeout=45) as response:
            payload=response.read()
    else:
        payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=DIGESTS[name]:
        raise ValueError("录音目录与固定版本不一致")
    if not path.exists():
        path.write_bytes(payload)
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def group_records(root):
    assets=metadata(root,"assets.csv")
    groups=defaultdict(list)
    for item in metadata(root,"recordings.csv"):
        if item["source"]=="Eclipse Soundscapes (Zenodo)":
            if item["audio_licence"].lower()!="cc by 4.0":
                raise ValueError("该录音不在预期许可范围内")
            groups[item["source_url"]].append(item)
    if len(groups)!=38 or sum(map(len,groups.values()))!=187:
        raise ValueError("需要完整的 38 个公开记录组和 187 个窗口")
    for url,rows in sorted(groups.items()):
        records=[a for a in assets if a["source_url"]==url and a["url"].lower().endswith(".zip/content")]
        bins=defaultdict(list)
        for row in rows:
            date=row["utc_start"][:10].replace("-","_")
            options=[i for i,r in enumerate(records) if len(records)==1 or date in r["asset_id"]]
            if len(options)!=1:
                older=[(r["asset_id"][-14:-4],i) for i,r in enumerate(records) if "2024_04" in r["asset_id"]
                       and r["asset_id"][-14:-4]<date]
                if not older:
                    raise ValueError("无法确定文件日期 "+row["recording_id"])
                options=[max(older)[1]]
            bins[options[0]].append(row)
        for i,selected in bins.items():
            asset=records[i]
            if not re.fullmatch(r"https://zenodo.org/api/records/[0-9]+/files/[^/]+\.zip/content",asset["url"],re.I):
                raise ValueError("非预期的录音来源")
            yield asset,sorted(selected,key=lambda x:x["utc_start"])


def slice_bytes(url,size,first,stop):
    """Fetch a bounded range, respecting server backoff. Never stream a whole 20 GB asset."""
    if not 0<=first<stop<=size or stop-first>64<<20:
        raise ValueError("文件读取区间无效")
    for attempt in range(6):
        req=Request(url,headers={"Range":f"bytes={first}-{stop-1}","Accept-Encoding":"identity"})
        try:
            with urlopen(req,timeout=80) as r:
                if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {first}-{stop-1}/{size}":
                    raise ValueError("来源未确认所请求的文件范围")
                data=r.read(stop-first+1)
                if len(data)==stop-first:
                    return data
        except HTTPError as exc:
            if exc.code not in (429,500,502,503,504):
                raise
            delay=exc.headers.get("Retry-After","60")
            time.sleep(int(delay) if delay.isdigit() else 60)
            continue
        except (TimeoutError,ConnectionError):
            pass
        time.sleep(2**attempt)
    raise OSError("多次重试后仍未取得指定范围")


def inventory(group,cache):
    asset,rows=group
    size=int(asset["bytes"])
    url=asset["url"].replace("/api/","/").replace("/content","?download=1")
    tail=cache/("tail-"+hashlib.sha256(url.encode()).hexdigest()[:24])
    offset=max(0,size-(1<<20))
    if not tail.is_file():
        tail.write_bytes(slice_bytes(url,size,offset,size))
    if tail.stat().st_size!=size-offset:
        raise ValueError("ZIP 目录缓存截断")
    with tempfile.TemporaryFile() as f:
        f.seek(offset)
        f.write(tail.read_bytes())
        f.seek(0)
        with ZipFile(f) as z:
            members=[]
            for info in z.infolist():
                name=Path(info.filename).name
                if not re.fullmatch(r"202404[0-9]{2}_[0-9]{6}\.wav",name,re.I):
                    continue
                dt=datetime.strptime(name[:-4],"%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
                members.append((dt,info))
    data=[]
    for row in rows:
        utc=datetime.fromisoformat(row["utc_start"].replace("Z","+00:00"))
        candidates=[(t,info) for t,info in members if t<=utc]
        if not candidates:
            data.append(dict(record=row["recording_id"],unavailable="missing member"))
            continue
        start,info=max(candidates,key=lambda pair:pair[0])
        data.append(dict(record=row["recording_id"],offset_s=(utc-start).total_seconds(),
                         duration_s=float(row["duration_s"]),member=info.filename,base=info.header_offset,
                         method=info.compress_type,uncompressed=info.file_size,compressed=info.compress_size))
    return dict(size=size,url=url,windows=data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    root=args.root
    root.mkdir(parents=True,exist_ok=True)
    cache=root/"headers"
    cache.mkdir(exist_ok=True)
    groups=list(group_records(root))
    with ThreadPoolExecutor(max_workers=3) as pool:
        catalog=[]
        for i,item in enumerate(pool.map(lambda g:inventory(g,cache),groups),1):
            catalog.append(item)
            print(f"STEP 日食录音 · 目录 {i}/{len(groups)}",flush=True)
    (root/"inventory.json").write_text(json.dumps(catalog,indent=2))
    windows=[w for g in catalog for w in g["windows"]]
    print("可找到时间起点",sum("member" in w for w in windows))
    print("压缩方式",{w.get("method") for w in windows})
    print("距源文件开头偏移秒数",sorted([w["offset_s"] for w in windows if "member" in w])[::10])


if __name__=="__main__":
    main()
