"""Decode the first audio stream of a local media file without trusting its file name or GPS tags."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .screening import SR
from .timestamps import utc_seconds

# Do not allow playlists, nested URLs, concat manifests or pipes in media inputs.
FORMATS = "wav,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac,mp3,flac,ogg,opus,aiff,asf,amr,caf,mpeg,mpegts,avi"
READ = ["-v", "error", "-protocol_whitelist", "file", "-format_whitelist", FORMATS]


@dataclass(frozen=True)
class Recording:
    number: int
    pcm: Path
    samples: int
    epoch: float | None
    clock: str
    video: bool
    channels: int
    rate: int
    codec: str

    def read(self, start, stop):
        if not 0 <= start < stop <= self.samples:
            raise ValueError("录音采样区间无效")
        samples = np.fromfile(self.pcm, dtype="<f4", count=stop-start, offset=4*start)
        if len(samples)!=stop-start or not np.isfinite(samples).all():
            raise ValueError("音频解码结果不完整或含有非有限数值")
        return samples

    def public(self):
        return dict(file=self.number, duration_s=self.samples/SR, clock=self.clock, video=self.video,
                    channels=self.channels, sample_rate=self.rate, codec=self.codec)


def _probe(path):
    cmd = ["ffprobe",*READ,"-show_entries",
           "format_tags=creation_time:stream=codec_type,codec_name,sample_rate,channels:stream_tags=creation_time",
           "-of","json", "-i",str(path)]
    try:
        data = json.loads(subprocess.check_output(cmd,timeout=45,stderr=subprocess.DEVNULL))
    except FileNotFoundError as err:
        raise RuntimeError("请先安装含 ffprobe 的 FFmpeg") from err
    except (subprocess.SubprocessError,json.JSONDecodeError) as err:
        raise ValueError("无法读取音频或视频，请检查文件是否完好且格式受支持") from err
    streams = data.get("streams",[])
    audio = next((s for s in streams if s.get("codec_type")=="audio"),None)
    if audio is None:
        raise ValueError("媒体文件不含音轨")
    timestamps = {obj.get("tags",{}).get("creation_time") for obj in (audio,data.get("format",{}))}
    epochs=set()
    for value in timestamps-{None}:
        try:
            epochs.add(utc_seconds(value))
        except (ValueError, OverflowError, OSError):
            return audio,streams,None
    return audio,streams,next(iter(epochs)) if len(epochs)==1 else None


def decode(path, folder, number, *, start=None, use_creation_time=False):
    """PCM stays in the caller's private temporary directory, even for an hour-long recording."""
    path=Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("只支持本地的普通媒体文件")
    if start is not None and use_creation_time:
        raise ValueError("不能同时指定录音时刻和媒体创建时间")
    audio,streams,embedded=_probe(path)
    epoch=utc_seconds(start) if start is not None else embedded if use_creation_time else None
    clock="supplied" if start is not None else "metadata" if epoch is not None else "unknown"
    pcm=Path(folder)/f"input-{number}.pcm"
    cmd=["ffmpeg","-nostdin",*READ,"-xerror","-i",str(path),"-map","0:a:0","-vn","-sn","-dn",
         "-ac","1","-ar",str(SR),"-f","f32le","pipe:1"]
    try:
        with pcm.open("xb") as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.DEVNULL,check=True)
    except FileNotFoundError as err:
        raise RuntimeError("找不到 FFmpeg，无法解码录音") from err
    except subprocess.CalledProcessError as err:
        raise ValueError("无法完整解码第一条音轨，请检查原始文件") from err
    size=pcm.stat().st_size
    if not size or size%4:
        raise ValueError("音轨为空或被截断")
    video=any(s.get("codec_type")=="video" for s in streams)
    return Recording(number,pcm,size//4,epoch,clock,video,int(audio.get("channels",0)),
                     int(audio.get("sample_rate",0)),audio.get("codec_name","unknown"))
