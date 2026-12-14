"""DLR RECORD 139: test time-of-arrival geometry, with no location estimation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.distance import pdist, squareform

MD5="1fb08d67965550d26d5b35abaf71f3f3"


def disjoint_pairs(xyz):
    """Use spatial baselines of 1.5–5 m. No pressure data enter pair selection."""
    dist=squareform(pdist(xyz))
    ii,jj=np.nonzero(np.triu((dist>=1.5)&(dist<=5),k=1))
    used=set()
    pairs=[]
    for k in np.argsort(dist[ii,jj],kind="stable"):
        i,j=int(ii[k]),int(jj[k])
        if i not in used and j not in used:
            pairs.append((i,j))
            used.update((i,j))
    if not pairs:
        raise ValueError("没有合适的麦克风对")
    return np.array(pairs).T


def measure(data,center,fs,c,mics,i,j):
    # Band-limited, phase-only time delay. Search bound uses only the microphone baseline.
    half=round(fs*.1)
    chunk=data[:,center-half:center+half]
    n=1<<(4*half-1).bit_length()
    spec=np.fft.rfft(chunk*np.hanning(2*half),n=n)
    f=np.fft.rfftfreq(n,1/fs)
    cross=spec[j]*spec[i].conj()
    cross/=np.maximum(abs(cross),1.e-12)
    cross[:,(f<200)|(f>2300)]=0.
    corr=np.fft.fftshift(np.fft.irfft(cross,n),axes=1)
    lag=np.arange(-n//2,n//2)/fs
    max_lag=np.linalg.norm(mics[i]-mics[j],axis=1)/c
    corr[np.abs(lag)[None,:]>max_lag[:,None]+1/fs]=-np.inf
    return lag[corr.argmax(1)]


def verify(path):
    h=hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for part in iter(lambda:stream.read(1024**2),b""):
            h.update(part)
    if h.hexdigest()!=MD5:
        raise ValueError("RECORD 139 文件摘要不匹配")
    with h5py.File(path) as f:
        xyz=f["MetaData/ArrayAttributes/microphonePositionsM"][:].astype(float)
        speed=float(f["MeasurementData/speedOfSoundMPerS"][0])
        audio=f["MicrophoneData/microphoneDataPa"]
        sr=float(audio.attrs["sampleRateHz"])
        i,j=disjoint_pairs(xyz)
        expected=[]
        measured=[]
        angles=[]
        for key,group in f["Trajectories"].items():
            d=np.linalg.norm(xyz-group["ReferencePosition"][:],axis=1)/speed
            expected.append(d[j]-d[i])
            center=int(group["ReferenceSample"][()])+round(sr*np.mean(d))
            measured.append(measure(audio,center,sr,speed,xyz,i,j))
            angles.append(int(key[-3:]))
    measured,expected=np.asarray(measured),np.asarray(expected)
    def metrics(error):
        return dict(median_abs_ms=float(np.median(abs(error))*1000),
                    within_half_ms=int(np.sum(abs(error)<=.0005)),n=int(error.size))
    return dict(dataset="10.5281/zenodo.20494053",md5=MD5,microphones=len(xyz),sample_rate_hz=sr,
                independent_flights=1,disjoint_pairs=len(i),angles=angles,sound_speed_m_s=speed,
                matched=metrics(measured-expected),reversed=metrics(measured-expected[::-1]),
                zero_lag=metrics(measured),by_angle=[metrics(x) for x in measured-expected])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    result=verify(args.data)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(f"STEP DLR · {result['disjoint_pairs']} 对不重复麦克风 · 时差已核验",flush=True)
