"""Waveform-only, fixed-window overflight screening. No flight or location metadata."""

from __future__ import annotations

import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import stft
from scipy.special import expit

SR=8000
SECONDS=5
LENGTH=SR*SECONDS
SCHEMA="dopgeo.screen/1"
EDGES=np.unique(np.rint(np.geomspace(5,480,37)).astype(int))
DIM=(len(EDGES)-1)*4+6


def features(samples):
    """Fixed-duration spectral envelope, modulation, flux and peak concentration."""
    x=np.asarray(samples,dtype=np.float64)
    if x.shape!=(LENGTH,) or not np.isfinite(x).all():
        raise ValueError("每个输入必须恰好为 5 秒、8 kHz 的单声道有限波形")
    x=x-x.mean()
    rms=np.sqrt(np.mean(x*x))
    level=20*np.log10(max(rms,1e-8))
    x=x/max(rms,1e-9)
    _,_,s=stft(x,fs=SR,window="hann",nperseg=1024,noverlap=768,boundary=None,padded=False)
    power=np.abs(s)**2
    total=power[EDGES[0]:EDGES[-1]].sum(axis=0)
    db=10*np.log10(total+1e-10)
    integral=np.vstack([np.zeros(power.shape[1]),np.cumsum(power,axis=0)])
    band=np.diff(integral[EDGES],axis=0)
    relative=10*np.log10((band+1e-10)/(total+1e-8))
    q10,q50,q90=np.percentile(relative,[10,50,90],axis=1)
    change=np.mean(abs(np.diff(relative,axis=1)),axis=1)
    peak=np.max(power[EDGES[0]:EDGES[-1]],axis=0)/(total+1e-8)
    flux=abs(np.diff(db))
    out=np.r_[q10,q50,q90,change,np.std(db),np.ptp(db),np.mean(peak),np.std(peak),np.mean(flux),np.std(flux)]
    return out,float(level)


@dataclass(frozen=True)
class Detector:
    """Portable affine logistic model. JSON only, no pickle or executable weights."""
    weights: np.ndarray
    bias: float

    def __post_init__(self):
        if self.weights.shape!=(DIM,) or not np.isfinite(self.weights).all() or not np.isfinite(self.bias):
            raise ValueError("筛选器参数无效")

    def score(self,vector):
        return expit(np.asarray(vector)@self.weights+self.bias)

    @classmethod
    def load(cls,path):
        data=json.loads(Path(path).read_text())
        if data.get("schema")!=SCHEMA:
            raise ValueError("不支持的筛选器格式")
        return cls(np.asarray(data["weights"],dtype=float),float(data["bias"]))

    def save(self,path,*,source):
        data=dict(schema=SCHEMA,weights=self.weights.tolist(),bias=self.bias,source=source)
        Path(path).write_text(json.dumps(data,indent=2,allow_nan=False))


def audio_windows(path):
    """Decode sequentially with constant memory; never pad a short final window."""
    command=["ffmpeg","-nostdin","-v","error","-i",str(path),"-ac","1","-ar",str(SR),"-f","f32le","-"]
    with subprocess.Popen(command,stdout=subprocess.PIPE) as proc:
        try:
            while True:
                raw=proc.stdout.read(4*LENGTH)
                if len(raw)<4*LENGTH:
                    break
                yield np.frombuffer(raw,dtype="<f4")
            if proc.wait():
                raise ValueError("FFmpeg 未能正常解码整段录音")
        finally:
            if proc.poll() is None:
                proc.terminate()


def segments(scores,threshold=.5):
    if not np.isfinite(threshold) or not 0<threshold<1:
        raise ValueError("阈值应在 0 与 1 之间")
    scores=np.asarray(scores,dtype=float)
    if scores.ndim!=1 or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():
        raise ValueError("需要有效的筛选分数")
    indices=np.flatnonzero(scores>=threshold)
    if not len(indices):
        return []
    return [dict(start_s=int(g[0])*SECONDS,end_s=int(g[-1]+1)*SECONDS,peak=float(scores[g].max()))
            for g in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)]


def screen(path,model_path,out,threshold=.5):
    detector=Detector.load(model_path)
    scores=[float(detector.score(features(x)[0])) for x in audio_windows(path)]
    if not scores:
        raise ValueError("音频至少需要 5 秒")
    rows=segments(scores,threshold)
    target=Path(out)
    target.mkdir(parents=True,exist_ok=True)
    with (target/"windows.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["start_s","end_s","score"])
        for i,score in enumerate(scores):
            writer.writerow([i*SECONDS,(i+1)*SECONDS,score])
    (target/"segments.json").write_text(json.dumps(dict(threshold=threshold,window_s=SECONDS,
        covered_s=len(scores)*SECONDS,segments=rows),indent=2,allow_nan=False))
    print(f"STEP {len(scores)} 个完整窗口 · {len(rows)} 段值得复核 · {target}")
    return rows
