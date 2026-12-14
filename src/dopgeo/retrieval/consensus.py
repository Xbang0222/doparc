"""Compare disjoint recording pairs; never rerank with the true position."""

from __future__ import annotations

import numpy as np

from ..geo import haversine_m


def agree(first,second,*,radius_m=1000.):
    """Ask whether two independently trained leaders agree. No calibration implied."""
    if not np.isfinite(radius_m) or radius_m<=0:
        raise ValueError("一致性半径须为有限正数")
    if not first["ranked"] or not second["ranked"]:
        return dict(agreed=False,distance_m=None,distinct=False,midpoint=None)
    a,b=first["ranked"][0],second["ranked"][0]
    d=float(haversine_m(a["lat"],a["lon"],b["lat"],b["lon"]))
    tracks={r["track"] for p in (first,second) for r in p["checks"] if r.get("track")}
    ok=d<=radius_m and len(tracks)==4
    return dict(agreed=ok,distance_m=d,distinct=len(tracks)==4,midpoint=_midpoint(a,b) if ok else None)


def _midpoint(a, b):
    lat = np.deg2rad([a["lat"], b["lat"]])
    lon = np.deg2rad([a["lon"], b["lon"]])
    x = np.sum(np.cos(lat)*np.cos(lon))
    y = np.sum(np.cos(lat)*np.sin(lon))
    z = np.sum(np.sin(lat))
    return (float(np.rad2deg(np.arctan2(z,np.hypot(x,y)))),float(np.rad2deg(np.arctan2(y,x))))


def intersect_rankings(first, second, *, radius_m=1000., top=20):
    """Spatial repeatability across two independent pairs, not a four-track verification.

    Accept only a single cluster of intersections. Never fall back to one of the two leaders.
    """
    if type(top) is not int or not 1 <= top <= 20 or not np.isfinite(radius_m) or not 0 < radius_m <= 100000:
        raise ValueError("需要 1–20 个候选和 0–100 km 内的正距离")
    matches = []
    for rows in (first, second):
        for row in rows[:top]:
            if (not all(np.isfinite(row[k]) for k in ("lat", "lon", "score"))
                    or abs(row["lat"])>90 or abs(row["lon"])>180):
                raise ValueError("候选位置或打分无效")
    for i, a in enumerate(first[:top], 1):
        for j, b in enumerate(second[:top], 1):
            distance = float(haversine_m(a["lat"], a["lon"], b["lat"], b["lon"]))
            if distance <= radius_m:
                matches.append((-(a["score"] + b["score"]), distance, i, j, _midpoint(a, b)))
    result = dict(overlaps=len(matches), ambiguous=False, midpoint=None, ranks=None, distance_m=None)
    if matches:
        lat, lon = np.asarray([r[-1] for r in matches]).T
        diameter = haversine_m(lat[:, None], lon[:, None], lat, lon).max()
        if diameter > radius_m:
            result["ambiguous"] = True
        else:
            _, distance, i, j, point = min(matches)
            result.update(midpoint=point, ranks=[i, j], distance_m=distance)
    return result
