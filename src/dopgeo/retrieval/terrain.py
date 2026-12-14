"""Parallel, bounded tile reads for geographically scattered candidate points."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..dem import DEM


class Terrain(DEM):
    def __init__(self, cache, zoom, workers=12):
        if not isinstance(workers,int) or not 1<=workers<=64 or not isinstance(zoom,int) or not 0<=zoom<=15:
            raise ValueError("地形线程数须为 1 至 64，缩放级别须为 0 至 15")
        super().__init__(cache,zoom=zoom,fallback_m=None)
        self.workers=workers

    def elevation(self, lat, lon):
        lat,lon=np.broadcast_arrays(np.atleast_1d(lat),np.atleast_1d(lon))
        if (np.any(abs(lat)>85) or np.any(abs(lon)>180)
                or not np.isfinite(lat).all() or not np.isfinite(lon).all()):
            raise ValueError("查询点超出地形数据范围")
        n=2**self.zoom
        x=(lon.ravel()+180.)%360/360*n
        y=(1-np.arcsinh(np.tan(np.deg2rad(lat.ravel())))/np.pi)*n/2
        key=x.astype(np.int64)*n+y.astype(np.int64)
        order=np.argsort(key,kind="stable")
        out=np.empty(len(key))
        if not len(key):
            return out.reshape(lat.shape)
        blocks=np.split(order,np.flatnonzero(np.diff(key[order]))+1)

        def sample(indices):
            a,b=divmod(int(key[indices[0]]),n)
            tile=self._tile(a,b)
            px=np.clip((x[indices]-a)*256-.5,0,255)
            py=np.clip((y[indices]-b)*256-.5,0,255)
            i,j=np.minimum(px.astype(int),254),np.minimum(py.astype(int),254)
            u,v=px-i,py-j
            out[indices]=(tile[j,i]*(1-u)+tile[j,i+1]*u)*(1-v)+(tile[j+1,i]*(1-u)+tile[j+1,i+1]*u)*v

        with ThreadPoolExecutor(self.workers) as pool:
            for _ in pool.map(sample,blocks):
                pass
        return np.maximum(out.reshape(lat.shape),0.)
