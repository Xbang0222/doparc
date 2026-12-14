"""ADSB.lol daily releases: bounded downloads, resumable parts, explicit integrity."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

API="https://api.github.com/repos/adsblol/globe_history_{year}/releases/tags/{tag}"


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    size: int
    digest: str | None


def tag_for(day,flavor):
    if date.fromisoformat(day).isoformat()!=day or flavor not in ("prod","staging"):
        raise ValueError("日期必须为 YYYY-MM-DD，归档来源须为 prod 或 staging")
    return f"v{day.replace('-', '.')}-planes-readsb-{flavor}-0"


def _check_parts(tag,entries):
    """Older small daily releases use a single tar. Never concatenate both variants."""
    single = len(entries) == 1 and entries[0][0] == tag+".tar"
    if (not entries or len(entries)>26 or any(size<=0 for _,size in entries)
            or not single and any(name!=tag+".tar.a"+chr(97+i) for i,(name,_) in enumerate(entries))):
        raise ValueError(f"归档为空或不连续，或混用了单文件和分片 {tag}")


def assets(day,flavor):
    tag=tag_for(day,flavor)
    with urllib.request.urlopen(API.format(year=day[:4],tag=tag),timeout=30) as response:
        items=json.load(response)["assets"]
    parts=sorted((Asset(a["name"],a["browser_download_url"],a["size"],a.get("digest"))
                  for a in items if re.fullmatch(re.escape(tag)+r"\.tar(?:\.[a-z]{2})?",a["name"])),
                 key=lambda a:a.name)
    _check_parts(tag,[(part.name,part.size) for part in parts])
    return parts


def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda:stream.read(4<<20),b""):
            h.update(data)
    return h.hexdigest()


def fetch(asset,directory):
    if (not asset.name or asset.name in (".","..") or Path(asset.name).name!=asset.name
            or not asset.url.startswith("https://") or asset.size<=0):
        raise ValueError("归档文件名或地址无效")
    path=Path(directory)/asset.name
    tmp=path.with_name("."+asset.name+".partial")
    if path.is_file() and path.stat().st_size==asset.size:
        digest=sha256(path)
        if not asset.digest or "sha256:"+digest==asset.digest:
            return dict(file=asset.name,bytes=asset.size,sha256=digest,verified=bool(asset.digest))
    if tmp.exists() and tmp.stat().st_size>=asset.size:
        tmp.unlink()
    print(f"STEP 下载 {asset.name} · {asset.size/1e9:.2f} GB",flush=True)
    subprocess.run(["curl","-fsSL","--retry","5","--connect-timeout","20","--speed-limit","1024",
                    "--speed-time","60","-C","-","-o",str(tmp),asset.url],check=True)
    if tmp.stat().st_size!=asset.size:
        raise OSError(f"下载大小不符 {asset.name}")
    digest=sha256(tmp)
    if asset.digest and "sha256:"+digest!=asset.digest:
        tmp.unlink()
        raise OSError(f"SHA-256 不符 {asset.name}")
    tmp.replace(path)
    return dict(file=asset.name,bytes=asset.size,sha256=digest,verified=bool(asset.digest))


def download_day(date, out_dir, flavor="prod", *, workers=3):
    """Fetch all parts, returning only files that passed size and available digest checks."""
    if type(workers) is not int or workers<1:
        raise ValueError("下载线程数应为正整数")
    root=Path(out_dir)
    root.mkdir(parents=True,exist_ok=True)
    parts=assets(date,flavor)
    with ThreadPoolExecutor(max_workers=min(len(parts),workers)) as pool:
        records=list(pool.map(lambda part:fetch(part,root),parts))
    path=root/(tag_for(date,flavor)+".json")
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records,indent=2))
    tmp.replace(path)
    return [str(root/a.name) for a in parts]


def parts_for(day, root, flavor="prod", *, require_manifest=False):
    """Resolve contiguous local parts and, when available, verify the complete download manifest."""
    root=Path(root)
    tag=tag_for(day,flavor)
    parts=sorted(root.glob(tag+".tar.[a-z][a-z]"))
    single=root/(tag+".tar")
    if single.is_file():
        parts.insert(0,single)
    if not parts:
        raise FileNotFoundError(f"没有找到 {day} 的归档分片")
    _check_parts(tag,[(p.name,p.stat().st_size if p.is_file() else 0) for p in parts])
    manifest=root/(tag+".json")
    if not manifest.exists():
        if require_manifest:
            raise ValueError(f"缺少完整性清单 {day}")
        return parts
    rows=json.loads(manifest.read_bytes())
    if (not isinstance(rows,list) or not all(isinstance(row,dict) for row in rows)
            or [row.get("file") for row in rows]!=[p.name for p in parts]):
        raise ValueError("磁盘分片与清单不一致")
    for path,row in zip(parts,rows,strict=True):
        if row.get("bytes")!=path.stat().st_size or row.get("sha256")!=sha256(path):
            raise ValueError(f"分片大小或摘要不符 {path.name}")
    return parts
