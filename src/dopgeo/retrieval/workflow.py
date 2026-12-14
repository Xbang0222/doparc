"""Input and output adapters for wide-area searches. All model code lives elsewhere."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from .. import __version__
from ..audio import load_audio
from ..backend import resolve
from ..dem import FlatDEM
from ..joint import Settings
from ..reporting.evidence import evidence_row, spectrum_evidence, trace_evidence
from ..reporting.study import SCHEMA, write_report
from ..spectral import audio_frames
from ..store import FlightStore
from ..timestamps import utc_seconds
from .grid import Grid
from .search import SearchPlan, retrieve
from .terrain import Terrain
from .trace import TraceFrames
from .tracks import time_slice


def _read_config(path):
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    with path.open("rb") as f:
        conf=tomllib.load(f)
    events=conf.get("event",[])
    if not isinstance(events,list) or len(events)!=2 or not all(isinstance(e,dict) for e in events):
        raise ValueError("请提供两条 [[event]]")
    return conf


def _check_keys(data,allowed):
    if not isinstance(data,dict):
        raise ValueError("配置段必须是 TOML 表")
    extra=set(data)-set(allowed)
    if extra:
        raise ValueError("无法识别的配置项："+", ".join(sorted(extra)))


def _terrain(root,conf):
    dem=conf.get("dem",{})
    _check_keys(dem,("cache","flat_m","workers"))
    if "flat_m" in dem:
        if not np.isfinite(dem["flat_m"]):
            raise ValueError("地面高度必须为有限数")
        fixed=FlatDEM(float(dem["flat_m"]))
        return fixed,fixed
    cache=str(root/dem.get("cache","terrain"))
    workers=dem.get("workers",12)
    return Terrain(cache,7,workers),Terrain(cache,10,workers)


def _settings(data):
    _check_keys(data,("profile","backend","spacing_m","radius_m","stages","low_hz","high_hz",
                      "observer_height","batch","motion","harmonic_weight","boundary_retries","c","max_range_m","speeds","transform"))
    profile=data.get("profile","v1")
    if profile not in ("v1","explore"):
        raise ValueError("profile 只能为 v1 或 explore")
    base=SearchPlan.exploratory() if profile=="explore" else SearchPlan()
    grid=Grid(data.get("spacing_m",base.grid.spacing),data.get("radius_m",base.grid.radius))
    fields=("batch","motion","harmonic_weight","low_hz","high_hz","observer_height","boundary_retries")
    options={k:data[k] for k in fields if k in data}
    if "stages" in data:
        options["stages"]=tuple(tuple(stage) for stage in data["stages"])
    plan=replace(base,grid=grid,**options)
    cfg=Settings(c=data.get("c",340.),max_range_m=data.get("max_range_m",25000.),delay_max_s=0.)
    return plan,cfg


def _day_settings(conf):
    _check_keys(conf,("event","dem","search","adsb","time","study"))
    _check_keys(conf.get("adsb",{}),("parquet",))
    _check_keys(conf.get("time",{}),("day","delta_s"))
    _check_keys(conf.get("search",{}),("backend","workers","full"))
    _check_keys(conf.get("study",{}),("suite","profile"))
    info=conf.get("time",{})
    dt=info.get("day")
    day=date.fromisoformat(dt) if isinstance(dt,str) else dt
    if type(day) is not date:
        raise ValueError("day 需为 YYYY-MM-DD")
    delta=info.get("delta_s")
    if type(delta) not in (int,float) or not 0<delta<86400:
        raise ValueError("delta_s 应为同一天两段首样本的正时间差，单位为秒")
    if not conf.get("adsb",{}).get("parquet"):
        raise ValueError("需要目标日期的航迹库 parquet")
    opts=conf.get("search",{})
    workers=opts.get("workers",1)
    full=opts.get("full",True)
    if not isinstance(full,bool) or type(workers) is not int or workers<1:
        raise ValueError("full 必须是布尔值，workers 必须是正整数")
    for entry in conf["event"]:
        _check_keys(entry,("trace",))
        if not isinstance(entry.get("trace"),str) or not entry["trace"]:
            raise ValueError("每段需要一个含 t,f 列的描线 CSV")
    return day,delta,workers,full


def _write(out,group,pred,save_private):
    out=Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("输出目录非空，请给本次实验使用新目录")
    study=dict(schema=SCHEMA,groups=[group])
    path=write_report(out,study)
    # A local gate was never calibrated against nationwide multiple comparisons.
    # Do not present the ranking or apparent gate success as a confirmed location.
    summary=dict(version=__version__,status="inconclusive",candidate=None,gate=pred["status"],
                 reasons=[*pred["reasons"],"uncalibrated_wide_search"],supported=group["cases"][0]["supported"],
                 stats=pred["stats"],profile=group["profile"])
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    if save_private:
        private=out/"private-ranking.json"
        with private.open("x") as f:
            private.chmod(0o600)
            json.dump(dict(ranked=pred["ranked"],checks=pred["checks"]),f,indent=2,allow_nan=False)
    print(f"STEP 报告 {path} · 研究排名，未经全国置信度校准")
    return summary


def search_wide(config,out,*,save_private=False):
    """Two raw waveforms or traces and UTC starts. Archives may differ by event."""
    path=Path(config)
    root=path.parent
    conf=_read_config(path)
    _check_keys(conf,("event","dem","search","study","adsb"))
    _check_keys(conf.get("adsb",{}),("parquet",))
    meta=conf.get("study",{})
    _check_keys(meta,("suite","profile"))
    opts=conf.get("search",{})
    plan,cfg=_settings(opts)
    speeds=tuple(opts.get("speeds",(20.,180.)))
    backend=resolve(opts.get("backend","auto"))
    banks,frames=[],[]
    traced=all("trace" in e for e in conf["event"])
    if any(("trace" in e)!=traced or ("audio" in e)==traced for e in conf["event"]):
        raise ValueError("两段都应提供 audio，或都提供 trace")
    transform=opts.get("transform","brightness")
    if traced and transform!="brightness":
        raise ValueError("只有原声音频支持训练谱变换")
    print(f"STEP {'描线' if traced else '原声'}检索 · {backend.describe()}",flush=True)
    h=hashlib.sha256()
    for i,entry in enumerate(conf["event"]):
        keys=("trace","start_utc","parquet") if traced else ("audio","start_utc","offset_s","duration_s","parquet")
        _check_keys(entry,keys)
        source=entry.get("parquet",conf.get("adsb",{}).get("parquet"))
        if not source:
            raise ValueError("每段需要相应的航迹库 parquet")
        offset=entry.get("offset_s",0.)
        duration=entry.get("duration_s")
        if (not np.isfinite(offset) or offset<0
                or duration is not None and (not np.isfinite(duration) or duration<10)):
            raise ValueError("offset_s 不能为负，duration_s 至少为 10 秒")
        epoch=utc_seconds(entry.get("start_utc"))+offset
        if traced:
            import pandas as pd

            df=pd.read_csv(root/entry["trace"],usecols=["t","f"])
            signal=TraceFrames.from_samples(df.t,df.f,cfg)
            frames.append(signal)
            span=signal.t[-1]
            h.update(np.asarray([len(df),epoch],dtype="<f8").tobytes())
            h.update(df[["t","f"]].to_numpy(dtype="<f8").tobytes())
        else:
            x,sr=load_audio(str(root/entry["audio"]),start=offset,duration=duration)
            frames.append(audio_frames(str(i),x,sr,cfg,transform=transform))
            h.update(np.asarray([len(x),sr,epoch],dtype="<f8").tobytes())
            h.update(np.asarray(x,dtype="<f4").tobytes())
            span=len(x)/sr
        store=FlightStore(str(root/source),epoch-cfg.max_range_m/cfg.c-3,epoch+span+3)
        banks.append(time_slice(store,epoch,span,c=cfg.c,max_range_m=cfg.max_range_m,speeds=speeds))
        del store
    if banks[0].epoch==banks[1].epoch:
        raise ValueError("两段录音不能使用相同的事件起点")
    terrain,fine=_terrain(root,conf)
    pred=retrieve(banks,frames,terrain,fine,cfg=cfg,plan=plan,backend=backend)
    charts=spectrum_evidence(pred,banks,frames,fine,cfg,plan)
    settings=dict(plan=asdict(plan),cfg=asdict(cfg),device=backend.device or backend.name,
                  speeds=speeds,transform=transform,input_sha256=h.hexdigest(),version=__version__,
                  terrain=conf.get("dem",{}).get("flat_m","Terrarium z7 / z10"))
    group=dict(suite=meta.get("suite","录音 "+h.hexdigest()[:8]),kind="utc",
               profile=meta.get("profile","trace" if traced else opts.get("profile","v1")),
               name="UTC 描线" if traced else "UTC 原声",
               note="未提供位置真值。原规则仅作诊断，全国检索未经可靠性校准，默认不输出确认位置。",
               cases=[evidence_row(1,pred,charts)],params=settings)
    return _write(out,group,pred,save_private)


def search_day(config,out,*,save_private=False):
    """Blind to absolute start time. Predict from two CSV traces on the same UTC date."""
    import pandas as pd

    from .day import Curve, day_seeds
    from .day_rank import STAGES, _track, solve_day

    path=Path(config)
    root=path.parent
    conf=_read_config(path)
    day,delta,workers,full=_day_settings(conf)
    epoch=datetime(day.year,day.month,day.day,tzinfo=timezone.utc).timestamp()
    opts=conf.get("search",{})
    backend=resolve(opts.get("backend","auto"))
    h=hashlib.sha256(str((day.isoformat(),delta)).encode())
    curves=[]
    for i,entry in enumerate(conf["event"]):
        _check_keys(entry,("trace",))
        df=pd.read_csv(root/entry["trace"],usecols=["t","f"])
        h.update(df[["t","f"]].to_numpy(dtype="<f8").tobytes())
        curves.append(Curve.from_trace(df.t,df.f,i*delta))
    store=FlightStore(str(root/conf["adsb"]["parquet"]))
    terrain,fine=_terrain(root,conf)
    seeds,stats=day_seeds(store,curves,epoch,terrain,limit=None if full else STAGES[0].count)
    stages=(replace(STAGES[0],count=len(seeds)),*STAGES[1:]) if full else STAGES
    pred=solve_day(store,curves,epoch,seeds,terrain,fine,backend,stages=stages,workers=workers)
    charts=[]
    if pred["ranked"]:
        w=pred["ranked"][0]
        height=float(fine.elevation(w["lat"],w["lon"])[0])+2
        for ev,check in zip(curves,pred["checks"],strict=False):
            ac,=np.flatnonzero(store.icao==check["track"])
            tr=_track(store,ac,w["epoch"],w["lat"],w["lon"],ev,0.,340.)
            charts.append(trace_evidence(ev,tr,w["epoch"],height,check["hz"],340.) if tr else None)
    profile="full" if full else "date"
    meta=conf.get("study",{})
    group=dict(suite=meta.get("suite","描线 "+h.hexdigest()[:8]),kind="day",
               profile=meta.get("profile",profile),name="日期与描线",
               note="只有日期、两段相对时间描线与共同间隔。没有位置真值，当前排名需要外部验证。",
               params=dict(c=340.,search=stats,stages=[asdict(s) for s in stages],delta_s=delta,
                           input_sha256=h.hexdigest(),version=__version__,device=backend.device or backend.name),
               cases=[evidence_row(1,pred,charts)])
    return _write(out,group,pred,save_private)
