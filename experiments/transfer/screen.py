"""Train only on labeled training clips; score disjoint clips and continuous sound separately."""

from __future__ import annotations

import argparse
import io
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from dopgeo.screening import LENGTH, SECONDS, SR, Detector, features
from experiments.transfer.aero_fetch import DIGESTS, md5

SOURCE="Blake Downward, AeroSonicDB YPAD-0523 v1.1.1 · 10.5281/zenodo.8371595 · CC BY-NC 4.0"


@lru_cache(maxsize=1)
def archive(path):
    return ZipFile(path)


def windows(audio,rate,start,end,*,centre=False):
    end=min(end,len(audio)/rate)
    if end-start<SECONDS:
        raise ValueError("标注区间短于一个窗口")
    if centre:
        starts=[(start+end-SECONDS)/2]
    else:
        starts=start+np.arange(int((end-start)//SECONDS))*SECONDS
    divisor=math.gcd(SR,rate)
    for a in starts:
        i=round(a*rate)
        x=audio[i:i+rate*SECONDS]
        if len(x)!=rate*SECONDS:
            raise ValueError("5 秒音频不足")
        # Resample each 5 s separately: no filter or normalization across adjacent labels.
        x=resample_poly(x,SR//divisor,rate//divisor)
        if x.shape!=(LENGTH,):
            raise ValueError("音频不是单通道")
        yield features(x)


def sample(job):
    path,name,offset,duration,centre=job
    data=archive(path).read(name)
    audio,rate=sf.read(io.BytesIO(data),dtype="float32")
    return list(windows(audio,rate,offset,offset+duration,centre=centre))


def fixed_inputs(root,df,workers):
    path=root/"audio.zip"
    with ZipFile(path) as z:
        files={Path(name).name:name for name in z.namelist() if name.lower().endswith(".wav")}
    jobs=[(path,files[row["filename"]],row["offset"],row["duration"],row["train-test"]=="test")
          for row in df.to_dict("records")]
    features_by_clip=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,rows in enumerate(pool.map(sample,jobs,chunksize=8),1):
            features_by_clip.append(rows)
            if i%100==0:
                print(f"STEP 录音特征 · {i}/{len(jobs)}",flush=True)
    return features_by_clip


def fit_model(x,y,weights):
    scale=StandardScaler().fit(x,sample_weight=weights)
    fit=LogisticRegression(C=.1,max_iter=1000,solver="lbfgs")
    fit.fit(scale.transform(x),y,sample_weight=weights)
    w=fit.coef_[0]/scale.scale_
    return w,float(fit.intercept_[0]-w@scale.mean_)


def stats(y,scores,*,threshold=.5):
    y=np.asarray(y,dtype=bool)
    scores=np.asarray(scores)
    yes=scores>=threshold
    tp=int((y&yes).sum())
    tn=int((~y&~yes).sum())
    fp=int((~y&yes).sum())
    fn=int((y&~yes).sum())
    return dict(n=len(y),tp=tp,tn=tn,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),balanced_accuracy=(tp/max(1,tp+fn)+tn/max(1,tn+fp))/2,
                auc=float(roc_auc_score(y,scores)) if y.any() and not y.all() else None)


def check_files(root,names):
    for name in names:
        if md5(root/name)!=DIGESTS[name]:
            raise ValueError(f"发布方摘要不符 {name}")


def train(root,out,workers):
    check_files(root,("sample_meta.csv","audio.zip"))
    df=pd.read_csv(root/"sample_meta.csv")
    train=df["train-test"]=="train"
    test=df["train-test"]=="test"
    if (not (train|test).all() or not df.filename.is_unique or
            set(df.session[train]).intersection(df.session[test])):
        raise ValueError("样本或录制会话存在划分重叠")
    rows=fixed_inputs(root,df,workers)
    groups=np.repeat(np.arange(len(df)),[len(v) for v in rows])
    x=np.array([np.r_[v,loudness] for clip in rows for v,loudness in clip])
    y=df["class"].to_numpy()[groups]
    mask=train.to_numpy()[groups]
    weights=1/np.bincount(groups)[groups]
    frequencies=np.bincount(df.loc[train,"class"])
    weights*=int(train.sum())/(2*frequencies[y])
    test_scores={}
    models={}
    for feature,sl in (("level",slice(-1,None)),("spectrum",slice(None,-1))):
        w,b=fit_model(x[mask,sl],y[mask],weights[mask])
        if feature=="spectrum":
            model=Detector(w,b)
            model.save(out/"detector.json",source=SOURCE)
            scores=model.score(x[~mask,sl])
        else:
            from scipy.special import expit

            scores=expit(x[~mask,sl]@w+b)
        models[feature]=dict(weights=w.tolist(),bias=b)
        test_scores[feature]=stats(y[~mask],scores)
    if (np.count_nonzero(~mask)!=test.sum() or len(rows)!=1895 or int(test.sum())!=416):
        raise ValueError("样本数与发布方不一致")
    result=dict(source=SOURCE,train_sources=int(train.sum()),train_windows=int(mask.sum()),
                train_sessions=int(df[train].session.nunique()),test_sessions=int(df[test].session.nunique()),
                test=test_scores,threshold=.5)
    (out/"level.json").write_text(json.dumps(models["level"]))
    (out/"clips.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)
    print("STEP 独立录音样本判分完成",flush=True)


def hour(job):
    index,path,labels,model,level=job
    from scipy.special import expit

    with ZipFile(path) as z:
        name=f"env_audio/{index+1}_AUDIO.wav"
        audio,rate=sf.read(io.BytesIO(z.read(name)),dtype="float32")
    rows=list(windows(audio,rate,0.,3600.))
    if len(rows)!=len(labels):
        raise ValueError(f"小时 {index+1} 长度不符，实际 {len(audio)/rate:.4f} s")
    values=np.stack([v[0] for v in rows])
    loudness=np.array([v[1] for v in rows])
    scores=model.score(values)
    baseline=expit(loudness*level["weights"][0]+level["bias"])
    return np.column_stack((labels,scores,baseline))


def continuous(root,out,workers):
    check_files(root,("environment_class_mappings.csv","env_audio.zip"))
    mapping=pd.read_csv(root/"environment_class_mappings.csv",dtype=str)
    if mapping.shape!=(720,6) or list(mapping.columns)!=list("012345"):
        raise ValueError("连续录音标签结构有变化")
    model=Detector.load(out/"detector.json")
    level=json.loads((out/"level.json").read_bytes())
    tasks=[(i,root/"env_audio.zip",mapping[str(i)].replace({"ignore":"-1"}).astype(int).to_numpy(),model,level)
           for i in range(6)]
    with ProcessPoolExecutor(max_workers=min(workers,6)) as pool:
        recordings=list(pool.map(hour,tasks))
    data=np.vstack(recordings)
    valid=data[:,0]!=-1
    y,p,q=data[valid].T
    result=dict(source=SOURCE,hours=6,ignored=int((~valid).sum()),threshold=.5,
                overall=dict(spectrum=stats(y,p),level=stats(y,q)),
                by_hour=[stats(*v[v[:,0]!=-1,:2].T) for v in recordings])
    (out/"stream.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result["overall"])
    print("STEP 连续环境音判分完成",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","continuous"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    (train if a.action=="train" else continuous)(a.root,a.out,a.workers)
