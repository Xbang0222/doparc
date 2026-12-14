"""Deterministic, waveform-only window selection, independent of any trajectory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..screening import LENGTH, SECONDS, SR, features, segments


@dataclass(frozen=True)
class Selection:
    start: int
    stop: int
    consecutive: int
    peak: float

    @property
    def detected(self):
        return self.consecutive>=2

    @property
    def start_s(self):
        return self.start/SR


def probabilities(x,detector):
    if x.ndim!=1 or not np.isfinite(x).all():
        raise ValueError("音频须为有限的单声道数据")
    n=len(x)//LENGTH
    if not n:
        return np.empty(0)
    return detector.score(np.asarray([features(block)[0] for block in x[:n*LENGTH].reshape(n,LENGTH)]))


def choose(values,length,*,seconds=30,threshold=.5):
    """Longest continuous run, peak confidence, then time. Report weak forced choices."""
    if type(length) is not int or length<LENGTH or type(seconds) is not int or seconds<SECONDS:
        raise ValueError("音频或窗口太短")
    if len(values)!=length//LENGTH:
        raise ValueError("筛选分数与波形时长不一致")
    spans=segments(values,threshold)
    if spans:
        best=max(spans,key=lambda r:(r["end_s"]-r["start_s"],r["peak"],-r["start_s"]))
        middle=(best["start_s"]+best["end_s"])*SR//2
        consecutive=(best["end_s"]-best["start_s"])//SECONDS
        peak=best["peak"]
    else:
        middle=int(np.argmax(values))*LENGTH+LENGTH//2
        consecutive=0
        peak=float(max(values))
    width=min(length,seconds*SR)
    start=max(0,min(middle-width//2,length-width))
    return Selection(start,start+width,consecutive,peak)
