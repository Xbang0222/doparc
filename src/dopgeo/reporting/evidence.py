"""Project frozen predictions into anonymized measurements for the offline viewer.

Never choose a peak, rerank candidates or run a new optimizer in this module.
The same whitened matrices used for scoring supply the heat maps.
"""

from __future__ import annotations

import base64

import numpy as np

from ..geo import haversine_m
from ..retrieval.endpoints import frequency as _norm_curve
from ..retrieval.endpoints import leg
from ..retrieval.trace import TraceFrames


def _heatmap(frames,model,columns=272,rows=120):
    """Quantize the scoring matrix for display only. No interpolation across split boundaries."""
    train,held=frames
    fmin,step=train.f0,train.df
    if (held.f0,held.df)!=(fmin,step):
        raise ValueError("频谱采样网格不一致")
    a,b=held.t[[0,-1]]
    guard=train.t[[0,-1]]
    dt=train.t[1]-train.t[0]
    n=round((b-a)/dt)+1
    size=min(n,columns)
    times=np.linspace(a,b,size)
    pitch=model(times)
    lo=max(0,int(np.floor((pitch.min()-fmin-38)/step)))
    hi=min(len(train.P)-1,int(np.ceil((pitch.max()-fmin+38)/step)))
    if lo>=hi:
        return None
    height=min(rows,hi-lo+1)
    indices=np.rint(np.linspace(hi,lo,height)).astype(int)
    data=np.zeros((height,size),np.float32)
    for part in (train,held):
        x=np.rint((part.t-a)*(size-1)/(b-a)).astype(int)
        # Max pooling in time keeps short lines visible; scores always use the original data.
        np.maximum.at(data.T,x,part.P[indices].T)
    levels=np.rint(np.clip(data,0.,15.)).astype(np.uint8).ravel()
    if len(levels)%2:
        levels=np.append(levels,np.uint8(0))
    packed=(levels[::2]<<4)|levels[1::2]
    k=int(np.argmax(np.diff(held.t)))
    return dict(width=size,height=height,pixels=base64.b64encode(packed.tobytes()).decode("ascii"),
                t0=float(a),t1=float(b),f0=float(fmin+lo*step),f1=float(fmin+hi*step),
                train=guard.tolist(),held=held.t[[k,k+1]].tolist(),model_hz=pitch.round(3).tolist())


def spectrum_evidence(pred,banks,frames,terrain,cfg,plan):
    if not pred["ranked"]:
        return []
    point=pred["ranked"][0]
    lat,lon=point["lat"],point["lon"]
    z=float(terrain.elevation(lat,lon)[0]+plan.observer_height)
    charts=[]
    for check,bank,split in zip(pred["checks"],banks,frames,strict=True):
        match=leg(bank,check["track"],split,(lat,lon,z),cfg,plan)
        if match is None:
            charts.append(None)
            continue
        tr,xyz=match
        if isinstance(split,TraceFrames):
            if split.power_frames is None:
                charts.append(trace_evidence(split,tr,bank.epoch,z,check["hz"],cfg.c,point=xyz,motion=plan.motion))
                continue
            split=split.power_frames

        def model(times,tr=tr,xyz=xyz,b=bank,hz=check["hz"]):
            return _norm_curve(tr,xyz,b.epoch+times,cfg.c,hz,plan.motion)

        charts.append(_heatmap(split,model))
    return charts


def trace_evidence(curve,track,epoch,height,hz,c,*,point=None,motion="reported"):
    """Use the original nonuniform timestamps, including both holdout segments."""
    xyz=np.array([[0.,0.,height]]) if point is None else point
    model=_norm_curve(track,xyz,epoch+curve.offset+curve.t,c,hz,motion)
    t=curve.t
    k=np.argmax(np.diff(t[curve.hold]))
    return dict(t0=float(t[0]),t1=float(t[-1]),t=t.tolist(),measured_hz=curve.f.round(4).tolist(),
                f0=float(min(model.min(),curve.f.min())-6),f1=float(max(model.max(),curve.f.max())+6),
                held=t[curve.hold][[k,k+1]].tolist(),train=t[curve.keep][[0,-1]].tolist(),
                model_hz=model.round(4).tolist())


def evidence_row(pair,pred,charts,*,grade=None):
    """Strict allowlist. Coordinates, epochs, file names and aircraft identifiers stay private."""
    ranks=pred["ranked"]
    rivals=[]
    if ranks:
        origin=ranks[0]
        for row in ranks:
            d=haversine_m(origin["lat"],origin["lon"],row["lat"],row["lon"])
            rival=dict(distance_m=round(float(d),1),value=row.get("loss",row.get("score")))
            if "epoch" in origin:
                rival["offset_s"]=round(row["epoch"]-origin["epoch"],4)
            rivals.append(rival)
    keys=("hz","train_db","holdout_excess_db","contrast","supported","train","holdout")
    checks=[{k:check[k] for k in keys if k in check} for check in pred["checks"]]
    result=dict(pair=pair,accepted=pred["status"]=="candidate",reasons=pred["reasons"],
                supported=sum(ch["supported"] for ch in checks),checks=checks,charts=charts,
                far_gap=pred.get("far_gap"),rivals=rivals,stats=pred["stats"])
    if grade:
        public=("same_site","error_m","best_20_m","time_error_s","matched","tracks_correct","audit","joint_hit","reused")
        result.update({k:grade[k] for k in public if k in grade})
    return result


def tone_chart(frames,ridge,*,times=None):
    """Training-only estimated ridge with explicit gaps in observation support."""
    train,_=frames
    observed_at=train.t if times is None else np.asarray(times)
    if (observed_at.shape!=ridge.hz.shape or len(observed_at)<2 or not np.isfinite(observed_at).all()
            or not np.all(np.diff(observed_at)>0) or observed_at[0]<train.t[0] or observed_at[-1]>train.t[-1]):
        raise ValueError("描线时间须在拟合区内按顺序对应")
    def model(t):
        return np.interp(t,observed_at,ridge.hz)
    chart=_heatmap(frames,model)
    if chart is None:
        return None
    t=np.linspace(chart["t0"],chart["t1"],chart["width"])
    # Do not draw an extrapolated observation in the held-out region.
    measured=np.interp(t,observed_at,ridge.observed.astype(float),left=0,right=0)
    chart["observed"]=(measured>=.5).tolist()
    return chart
