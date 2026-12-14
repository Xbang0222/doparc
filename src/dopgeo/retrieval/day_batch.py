"""Batch preparation for day search. Preserve the scalar leg model and fall back on irregular data.

Most candidate windows contain a short, complete, continuous sequence of reports. Generating
a DataFrame or interpolation object for every window dominates CPU time on a fast GPU.
Operate on contiguous arrays for ordinary windows. Hand off unusual windows to FlightStore.
"""

from __future__ import annotations

import numpy as np

from ..engine import Track
from ..joint import within_range
from .interpolate import _expand, _windows, interpolate, subsonic
from .tracks import METERS_PER_DEG, wrap


def tracks(store, ids, epochs, lat, lon, curve, margin, c, scalar):
    """Vectorize interpolation of complete 1 Hz legs without bridging new legs or data gaps."""
    begin = epochs + curve.offset + curve.t[0] - margin - 25000/c - 3
    end = epochs + curve.offset + curve.t[-1] + margin + 3
    core = epochs + curve.offset + curve.fit.t_cpa - curve.fit.d/c
    n = len(ids)
    result = [None] * n
    first, stop, regular = _windows(store, ids, begin, end)
    for i in np.flatnonzero(~regular):
        result[i] = scalar(store,ids[i],epochs[i],lat[i],lon[i],curve,margin,c)
    safe = np.flatnonzero(regular)
    if not len(safe):
        return result
    left = np.maximum(begin[safe], store.t[first[safe]])
    right = np.minimum(end[safe], store.t[stop[safe]-1])
    starts, ends = np.ceil(left), np.floor(right)
    ok = (right-left>=10) & (starts<=core[safe]+1) & (ends>=core[safe]-1)
    chosen = safe[ok]
    if not len(chosen):
        return result
    starts = starts[ok]
    length = (ends[ok]-starts+1).astype(np.int64)
    offsets = np.cumsum(length)-length
    rows, clock = _expand(np.arange(len(chosen)),starts,length)
    q = chosen[rows]

    la,lo,alt,ve,vn,vu = interpolate(store,first,stop,q,clock)
    x = wrap(lo-lon[q])*METERS_PER_DEG*np.cos(np.deg2rad(lat[q]))
    y = (la-lat[q])*METERS_PER_DEG
    pos = np.column_stack((x,y,alt))
    vel = np.column_stack((ve,vn,vu))
    valid = subsonic(pos,vel,offsets,c)
    for i in np.flatnonzero(valid):
        part = slice(offsets[i],offsets[i]+length[i])
        result[chosen[i]] = Track(clock[part],pos[part],vel[part])
    return result


def range_mask(legs, obs, start, end, c, radius=25000.):
    """Coverage and conservative ball bounds in blocks. Use the exact test for remaining points."""
    if not legs:
        return np.zeros(obs.shape[:2], dtype=bool)
    lo = np.asarray([t.t[0] for t in legs])[:,None]
    hi = np.asarray([t.t[-1] for t in legs])[:,None]
    a = np.array([t.P[0] for t in legs])[:,None,:]
    b = np.array([t.P[-1] for t in legs])[:,None,:]
    ok = ((start[:,None]>=lo+np.linalg.norm(obs-a,axis=2)/c)
          & (end[:,None]<=hi+np.linalg.norm(obs-b,axis=2)/c))
    offsets = np.cumsum([0]+[len(t.t) for t in legs[:-1]])
    p = np.concatenate([t.P for t in legs])
    lower = np.minimum.reduceat(p,offsets,axis=0)
    upper = np.maximum.reduceat(p,offsets,axis=0)
    far = np.maximum(np.abs(obs-lower[:,None,:]),np.abs(obs-upper[:,None,:]))
    exact = ok & (np.sum(far*far,axis=2)>=radius**2)
    for i in np.flatnonzero(exact.any(axis=1)):
        ok[i,exact[i]] = within_range(legs[i],obs[i,exact[i]],start[i:i+1],end[i:i+1],c,radius)[:,0]
    return ok
