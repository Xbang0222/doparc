"""Local archive integrity, interrupted downloads, regional bounds and stream transactions."""
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import synth as sy
from dopgeo import archive
from dopgeo.adsb import ExtractFilter
from dopgeo.index import US50, build_index
from dopgeo.store import FlightStore
from test_adsb import POINTS, TABLE, _tar_parts, _trace_json

DAY="2026-05-17"
TAG=archive.tag_for(DAY,"prod")


def test_download_resume_reuse_and_detect_local_damage(tmp_path,monkeypatch):
    values={"aa":b"part-a","ab":b"second part"}
    records=[dict(name=TAG+".tar."+suffix,browser_download_url="https://example.invalid/"+suffix,
                  size=len(content),digest="sha256:"+hashlib.sha256(content).hexdigest())
             for suffix,content in values.items()]
    monkeypatch.setattr(archive.urllib.request,"urlopen",
                        lambda *a,**k:io.BytesIO(json.dumps({"assets":records[::-1]}).encode()))
    partial=tmp_path/("."+TAG+".tar.aa.partial")
    partial.write_bytes(b"pa")
    calls=[]
    def curl(cmd,check):
        assert check and "-C" in cmd and cmd[cmd.index("-C")+1]=="-"
        target=Path(cmd[cmd.index("-o")+1])
        if target==partial:
            assert target.read_bytes()==b"pa"
        key=cmd[-1].split("/")[-1]
        calls.append(key)
        target.write_bytes(values[key])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(archive.subprocess,"run",curl)
    paths=archive.download_day(DAY,tmp_path)
    assert not partial.exists() and [str(p) for p in archive.parts_for(DAY,tmp_path)]==paths
    assert archive.download_day(DAY,tmp_path)==paths
    assert sorted(calls)==["aa","ab"]
    Path(paths[1]).write_bytes(b"Second part")
    with pytest.raises(ValueError,match="摘要"):
        archive.parts_for(DAY,tmp_path)
    Path(paths[1]).unlink()
    with pytest.raises(ValueError,match="清单"):
        archive.parts_for(DAY,tmp_path)
    (tmp_path/(TAG+".json")).unlink()
    assert archive.parts_for(DAY,tmp_path)==[Path(paths[0])]
    with pytest.raises(ValueError,match="清单"):
        archive.parts_for(DAY,tmp_path,require_manifest=True)
    (tmp_path/(TAG+".tar.ac")).write_bytes(b"extra")
    with pytest.raises(ValueError,match="不连续"):
        archive.parts_for(DAY,tmp_path)


def test_missing_first_part_and_untrusted_manifest(monkeypatch,tmp_path):
    doc={"assets":[dict(name=TAG+".tar.ab",size=13,browser_download_url="https://example.invalid/a")]}
    monkeypatch.setattr(archive.urllib.request,"urlopen",lambda *a,**k:io.BytesIO(json.dumps(doc).encode()))
    with pytest.raises(ValueError,match="连续"):
        archive.assets(DAY,"prod")
    for file in ("../secret","..",""):
        with pytest.raises(ValueError):
            archive.fetch(archive.Asset(file,"https://example.invalid/",42,None),tmp_path)
    with pytest.raises(ValueError):
        archive.tag_for("2026-02-29","prod")
    with pytest.raises(ValueError):
        archive.download_day(DAY,tmp_path,workers=0)


def test_failed_digest_is_not_published(monkeypatch,tmp_path):
    def bad(cmd,check):
        Path(cmd[cmd.index("-o")+1]).write_bytes(b"bad")
    monkeypatch.setattr(archive.subprocess,"run",bad)
    file=archive.Asset("payload","https://example.invalid/a",3,"sha256:"+"0"*64)
    with pytest.raises(OSError,match="SHA-256"):
        archive.fetch(file,tmp_path)
    assert not list(tmp_path.iterdir())


def test_stream_and_atomic_rebuild(tmp_path):
    name="traces/ff/trace_full_aa00ff.json"
    sample=_trace_json("aa00ff","C172",POINTS)
    for area in ((56.,-155.),(51.,179.9),(20.,-158.)):
        sample["trace"]=[*sample["trace"],[41.,*area,2500.,115.,120.,0,0]]
    parts=_tar_parts(tmp_path,{name:json.dumps(sample).encode(),"ignored.txt":b"not a track"})
    target=tmp_path/"days"/"day.parquet"
    flt=ExtractFilter(bbox=US50[0],extra_boxes=US50[1:])
    info=build_index(parts,target,flt,types=TABLE,batch_size=1,workers=1)
    assert info["files"]==1 and info["aircraft"]==1 and info["points"]==6
    assert pd.read_parquet(target).lat.max()==56.
    store=FlightStore(target)
    assert list(store.engine)==["P"]
    assert len(FlightStore(target,t_min=sy.REC_START+1e10))==0
    files=[target,target.with_name("day_aircraft.parquet"),target.with_suffix(".json")]
    baseline=[f.read_bytes() for f in files]
    invalid=_tar_parts(tmp_path,{name:b"bad trace"})
    with pytest.raises(ValueError,match="损坏"):
        build_index(invalid,target,flt,workers=1)
    assert [f.read_bytes() for f in files]==baseline
    assert sorted(target.parent.iterdir())==sorted(files)


def test_dateline_nearby_and_leg_gaps(tmp_path):
    t=sy.REC_START
    plane=sy.Plane("abc111",t,0.,0.,90.,100.,1000.)
    data=sy.adsb_frame(plane,t,t+40,step=4.,new_leg_at=[t+24])
    data["lon"]=(np.linspace(179.99,180.01,len(data))+180)%360-180
    data["gs_kt"]=np.nan
    store=FlightStore(sy.write_parquet(tmp_path/"test.parquet",[data]))
    point=store.leg(0,t,t+21)
    assert np.max(abs(point.ve)) < 190 and np.min(abs(point.lon)) > 179
    assert store.aircraft_near(t,t+4,sy.OBS_LAT,-179.999,2000).tolist()==[0]
    ss=store.samples(1.)
    assert np.min(abs(ss.lon))>179
    assert not np.any((ss.t>t+20)&(ss.t<t+24))


def test_single_archive_history_must_not_mix_with_parts(tmp_path,monkeypatch):
    old=archive.tag_for("2023-05-09","prod")
    raw=tmp_path/(old+".tar")
    raw.write_bytes(b"one")
    info=dict(name=raw.name,size=3,browser_download_url="https://example.invalid/single")
    monkeypatch.setattr(archive.urllib.request,"urlopen",
                        lambda *a,**k:io.BytesIO(json.dumps({"assets":[info]}).encode()))
    assert archive.assets("2023-05-09","prod")[0].name==raw.name
    assert archive.parts_for("2023-05-09",tmp_path)==[raw]
    (tmp_path/(old+".tar.aa")).write_bytes(b"part")
    with pytest.raises(ValueError,match="混用"):
        archive.parts_for("2023-05-09",tmp_path)


def test_empty_region_is_distinct_from_an_unreadable_archive(tmp_path):
    name="traces/ff/trace_full_aa00ff.json"
    trace=_trace_json("aa00ff","C172",POINTS)
    parts=_tar_parts(tmp_path,{name:json.dumps(trace).encode()})
    path=tmp_path/"unknown.parquet"
    filters=ExtractFilter(bbox=(-36.,-34.,137.5,140.))
    with pytest.raises(ValueError,match="范围内没有"):
        build_index(parts,path,filters,workers=1)
    assert not path.exists()
    info=build_index(parts,path,filters,workers=1,allow_empty=True)
    assert info["files"]==1 and info["aircraft"]==info["points"]==0
    assert len(FlightStore(path))==0
    parts=_tar_parts(tmp_path,{"README.txt":b"Metadata but no track files"})
    with pytest.raises(ValueError,match="没有可读"):
        build_index(parts,path,filters,workers=1,allow_empty=True)
