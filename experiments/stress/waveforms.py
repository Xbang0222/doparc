"""Reproducible transformations of real aircraft waveforms for paired ablations."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import resample_poly

from dopgeo.degrade import band_limit, codec_roundtrip, colored_noise

TAGS=("clean","telephone","aac_video","opus12","pink0","pink_minus10","speech","overlap","speech_only","pink_only")
MD5="42e2234ba48799c1f50f24a7926300a1"


def speech_input(path):
    import soundfile as sf

    h=hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for part in iter(lambda:stream.read(1<<20),b""):
            h.update(part)
    if h.hexdigest()!=MD5:
        raise ValueError("LibriSpeech 存档校验不通过")
    arrays=[]
    count=0
    with tarfile.open(path,"r|gz") as tar:
        for f in tar:
            if f.isfile() and f.name.endswith(".flac"):
                data,sr=sf.read(io.BytesIO(tar.extractfile(f).read()),dtype="float32")
                if sr!=16000 or data.ndim!=1:
                    raise ValueError("非预期的朗读语音格式")
                arrays.append(resample_poly(data,1,2))
                count+=len(arrays[-1])
                if count>=8000*600:
                    break
    return np.concatenate(arrays)


def _ffmpeg(args,raw=None):
    return subprocess.run(["ffmpeg","-v","error","-nostdin","-threads","1",*args],
                           input=raw,check=True,stdout=subprocess.PIPE).stdout


def transcode(x,video=False):
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/("video.mp4" if video else "phone.wav")
        base=["-f","f32le","-ar","8000","-ac","1","-i","pipe:0"]
        if video:
            base+=["-f","lavfi","-i","color=black:s=160x90:r=1","-shortest","-c:v","mpeg4",
                   "-c:a","aac","-b:a","24k","-ar","44100"]
        else:
            base+=["-c:a","pcm_mulaw"]
        _ffmpeg([*base,str(path)],x.astype("<f4").tobytes())
        raw=_ffmpeg(["-i",str(path),"-vn","-ar","8000","-ac","1","-f","f32le","pipe:1"])
    data=np.frombuffer(raw,dtype="<f4")[:len(x)]
    if len(data)<len(x)-1024:
        raise ValueError("转码后的音频截断")
    return np.pad(data,(0,len(x)-len(data)))


def variant(x,tag,number,speech,other):
    sr=8000
    if tag=="clean":
        return x
    if tag=="telephone":
        return transcode(band_limit(x,sr,300,3400))
    if tag=="aac_video":
        return transcode(x,True)
    if tag=="opus12":
        return codec_roundtrip(x,sr,"opus","12k")
    if tag in ("pink0","pink_minus10","pink_only"):
        z=colored_noise(len(x),"pink",np.random.default_rng(9281+number+(tag=="pink_only")*100))
    elif tag in ("speech","speech_only"):
        z=speech[(np.arange(len(x))+number*8000*13)%len(speech)]
    elif tag=="overlap":
        z=np.resize(other,len(x))
    else:
        raise ValueError("未知压力测试类型")
    z=z/max(1e-10,np.sqrt(np.mean(z**2)))
    if tag.endswith("_only"):
        y=.1*z
    else:
        y=x+z*np.sqrt(np.mean(x**2)*(10. if tag=="pink_minus10" else 1.))
    return (y/max(1.,np.max(abs(y))/.99)).astype(np.float32)


def build(root):
    from concurrent.futures import ThreadPoolExecutor

    src=root/"blinded/utc"
    target=root/"stress/audio"
    target.mkdir(exist_ok=True,parents=True)
    speech=speech_input(root/"speech/dev-clean.tar.gz")
    pairs=json.loads((src/"queries.json").read_bytes())
    names=[entry["name"] for pair in pairs for entry in pair]
    def one(i):
        with np.load(src/(names[i]+".npz")) as data,np.load(src/(names[(i+17)%len(names)]+".npz")) as alt:
            if int(data["sr"])!=8000:
                raise ValueError("需要 8 kHz 录音")
            x=data["x"]
            other=alt["x"]
        out={tag:variant(x,tag,i,speech,other) for tag in TAGS}
        if any(len(y)!=len(x) or not np.isfinite(y).all() for y in out.values()):
            raise ValueError("输出长度或内容异常")
        np.savez(target/(names[i]+".npz"),**out)
        return {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in out.items()}
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,row in enumerate(pool.map(one,range(len(names))),1):
            rows.append(row)
            print(f"STEP 生成声音对照 {i}/{len(names)}",flush=True)
    (target/"manifest.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    build(parser.parse_args().work)
