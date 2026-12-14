"""Ragged 1 Hz interpolation shared by UTC retrieval and unknown-time day search.

Irregular legs are identified here and delegated to FlightStore.segments by
the caller. Never interpolate across missing reports, gaps, wraps or new legs.
"""
from __future__ import annotations

import numpy as np


def _lower_bound(times, left, right, value):
    """np.searchsorted(..., side='left') on many disjoint segments at once."""
    while np.any(left < right):
        mid = (left + right) // 2
        advance = (left < right) & (times[np.minimum(mid, len(times)-1)] < value)
        left = np.where(advance, mid + 1, left)
        right = np.where(advance, right, mid)
    return left


def _expand(indices, starts, size):
    """Ragged index expansion. No padding up to the longest track."""
    lengths = size[indices]
    rows = np.repeat(indices, lengths)
    offsets = np.cumsum(lengths) - lengths
    return rows, starts[rows] + np.arange(len(rows)) - np.repeat(offsets, lengths)


def _windows(store, ids, begin, end):
    lower, upper = store.start[ids], store.end[ids]
    first = np.maximum(lower, _lower_bound(store.t, lower, upper, begin)-1)
    stop = np.minimum(upper, _lower_bound(store.t, lower, upper, end)+1)
    size = stop-first
    usable = (size>=2) & (size<=4096) & (end-begin<=2048)
    rows, raw = _expand(np.flatnonzero(usable), first, size)
    cont = raw[raw!=first[rows]]
    dt = store.t[cont]-store.t[cont-1]
    cuts = ((dt<=0) | (dt>store.max_gap) | store.new_leg[cont]
            | (abs(store.lon[cont]-store.lon[cont-1])>180)
            | (abs(store.trk[cont]-store.trk[cont-1])>=179.9))
    usable[rows[raw!=first[rows]][cuts]] = False
    bad = ~(np.isfinite(store.alt_m[raw]) & np.isfinite(store.gs[raw])
            & np.isfinite(store.trk[raw]) & np.isfinite(store.vr[raw]))
    usable[rows[bad]] = False
    return first, stop, usable


def interpolate(store,first,stop,q,clock):
    # Every query lies within the measured window. Use the original Unix timestamps
    # for interpolation so that the operation order agrees with np.interp.
    lo = first[q]
    hi = stop[q]
    k = _lower_bound(store.t,lo,hi,clock)
    j = np.maximum(lo,k-1)
    same = store.t[k] == clock
    den = np.where(same,1.,store.t[k]-store.t[j])
    delta = clock-store.t[j]

    def interp(value, angular=False):
        a,b = value[j],value[k]
        if angular:
            a,b = np.radians(a),np.radians(b)
        a,b = a.astype(np.float64,copy=False),b.astype(np.float64,copy=False)
        return np.where(same,b,(b-a)/den*delta+a)

    speed = interp(store.gs)
    angle = np.radians(np.degrees(interp(store.trk, True)) % 360.)
    return (interp(store.lat),interp(store.lon),interp(store.alt_m),
            speed*np.sin(angle),speed*np.cos(angle),interp(store.vr))


def subsonic(pos,vel,offsets,c):
    jump = np.linalg.norm(np.diff(pos,axis=0),axis=1)
    jump[offsets[1:]-1] = 0
    return ((np.maximum.reduceat(np.r_[jump,0.],offsets)<c)
            & (np.maximum.reduceat(np.linalg.norm(vel,axis=1),offsets)<c))
