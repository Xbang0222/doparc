"""Shared research profiles for standalone, distributed and grading code."""

from __future__ import annotations

from dataclasses import replace

from ..spectral import audio_frames
from .carrier import measure
from .search import SearchPlan
from .trace import TraceFrames


def profile(name):
    base = SearchPlan()
    other = SearchPlan.exploratory()
    return {
        "v1": base,
        "fine": SearchPlan.fine(),
        "carrier": base,
        "carrier-path": replace(base, motion="arrival"),
        "carrier-fine": replace(SearchPlan.fine(), motion="arrival"),
        "trace": base,
        "autotrace": base,
        "broad": base,
        "ridge": base,
        "coherent": base,
        "softcap": base,
        "partials": base,
        "adaptive": base,
        "uncapped": base,
        "explore": other,
        "motion": replace(base, motion=other.motion),
        "harmonic": replace(base, harmonic_weight=other.harmonic_weight),
        "dense": replace(base, grid=other.grid, stages=other.stages),
    }[name]


def waveform_frames(method, name, x, sr, cfg):
    """Build the same training/validation split regardless of where this task is scheduled."""
    if method == "trace":
        raise ValueError("人工描线需要时间和频率，不能从原始波形直接读取")
    # Reject misspelled profiles, rather than reverting to the baseline.
    profile(method)
    transform = (
        method if method in ("ridge", "coherent", "softcap", "partials", "adaptive", "uncapped") else "brightness"
    )
    pair = audio_frames(name, x, sr, cfg, transform=transform)
    if method in ("carrier", "carrier-path", "carrier-fine"):
        return measure(x, sr, cfg, frames=pair)
    if method == "autotrace":
        return TraceFrames.automatic(pair)
    return pair
