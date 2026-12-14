"""Sparse periodic grid and top-k fusion across two flight windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backend import CPU
from ..geo import haversine_m
from .tracks import METERS_PER_DEG, wrap


@dataclass(frozen=True)
class Grid:
    spacing: float
    radius: float

    def __post_init__(self):
        if not 10<=self.spacing<=self.radius<=100000 or self.radius/self.spacing>200:
            raise ValueError("网格半径应在 1 到 200 个步长之间，最大 100 km")

    @property
    def step(self):
        return self.spacing/METERS_PER_DEG

    def width(self, row):
        return np.rint((360/self.step)*np.cos(np.deg2rad(row*self.step))).astype(np.int64)

    def around(self, lat, lon):
        """Encode candidates in row-major order, wrapping columns across the antimeridian."""
        lat,lon=np.asarray(lat),np.asarray(lon)
        if (np.any(np.abs(lat)>=84) or lat.shape!=lon.shape or lat.ndim!=1
                or not np.isfinite(lat).all() or not np.isfinite(lon).all()):
            raise ValueError("需要等长的纬度、经度向量，纬度绝对值小于 84 度")
        n=int(np.ceil(self.radius/self.spacing))
        # Bound the temporary square matrices independently of the number of tracks.
        batch=max(1,2_000_000//(2*n+1)**2)
        if len(lat)>batch:
            keys,origins=[],[]
            for start in range(0,len(lat),batch):
                k,i=self.around(lat[start:start+batch],lon[start:start+batch])
                keys.append(k)
                origins.append(i+start)
            return np.concatenate(keys),np.concatenate(origins)
        off=np.arange(-n,n+1)
        ri,ci=np.meshgrid(off,off,indexing="ij")
        mask=(ri**2+ci**2)<=(self.radius/self.spacing+0.72)**2
        ri,ci=ri[mask],ci[mask]
        row=np.rint(lat[:,None]/self.step).astype(np.int64)+ri
        size=self.width(row)
        col=(np.rint(((lon[:,None]+180.)/360)*size).astype(np.int64)+ci)%size
        valid=((row-lat[:,None]/self.step)**2 +
               (wrap(col*(360./size)-180-lon[:,None])*size/360)**2)<=(self.radius/self.spacing)**2
        ids,ix=np.nonzero(valid)
        return ((row[ids,ix]<<32)+col[ids,ix]),ids.astype(np.int32)

    def decode(self, cells):
        row=cells>>32
        return row*self.step, (cells & 0xffffffff)*(360./self.width(row))-180.


@dataclass(frozen=True)
class Source:
    ids: np.ndarray
    cells: np.ndarray

    def take(self, ix):
        return Source(self.ids[ix], self.cells[ix])


@dataclass(frozen=True)
class Ranking:
    lat: np.ndarray
    lon: np.ndarray
    ids: tuple[np.ndarray,...]
    scores: np.ndarray

    def __len__(self):
        return len(self.lat)

    def take(self, ix):
        return Ranking(self.lat[ix],self.lon[ix],tuple(ids[ix] for ids in self.ids),self.scores[ix])

    def leaders(self, count, separation):
        """One candidate per neighbourhood per aircraft pair, keeping competing tracks."""
        if count<1 or separation<0:
            raise ValueError("保留数量与间距无效")
        order=np.argsort(-self.scores,kind="stable")
        kept=[]
        chosen={}
        for i in order:
            key=tuple(int(col[i]) for col in self.ids)
            used=chosen.setdefault(key,[])
            if used and np.any(haversine_m(self.lat[used],self.lon[used],self.lat[i],self.lon[i])<separation):
                continue
            used.append(i)
            kept.append(i)
            if len(kept)==count:
                break
        return self.take(np.array(kept,dtype=int))


def _join(left,right,xp):
    """One stable integer sort, no Python hash table and no per-track binary searches.

    Keys from the first flight window precede the second one. In a stable sort
    a run is shared iff its first member is from the left and its last from the
    right. Unsort the compact cell numbers so ties see the original input order.
    """
    keys=xp.concatenate((xp.asarray(left),xp.asarray(right)))
    order=xp.argsort(keys,kind="stable")
    ordered=keys[order]
    start=xp.empty(len(keys),dtype=bool)
    start[0]=True
    start[1:]=ordered[1:]!=ordered[:-1]
    offsets=xp.flatnonzero(start)
    ends=xp.empty_like(offsets)
    ends[:-1]=offsets[1:]-1
    ends[-1]=len(keys)-1
    shared=(order[offsets]<len(left)) & (order[ends]>=len(left))
    cells=ordered[offsets[shared]]
    numbers=xp.where(shared,xp.cumsum(shared)-1,-1)
    inverse=xp.empty_like(order)
    inverse[order]=numbers[xp.cumsum(start)-1]
    return cells,inverse


def _shared_cells(left,right,backend):
    count=len(left)+len(right)
    if not len(left) or not len(right):
        return np.empty(0,np.int64),np.full(count,-1,np.int64)
    if backend.is_gpu and count>=65536:
        from ..gpu_engine import _cp
        cp=_cp()
        # Allow room for the stable radix sort, scratch and live CUDA libraries.
        free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
        if count*160<free*.75:
            try:
                keys,refs=_join(left,right,cp)
                return cp.asnumpy(keys),cp.asnumpy(refs)
            except cp.cuda.memory.OutOfMemoryError:
                pass
    return _join(left,right,np)


@dataclass(frozen=True)
class GridInputs:
    """Host-side neighbourhoods, bound to the exact banks and grid that produced them."""
    banks: tuple
    grid: Grid
    raw: tuple

    @classmethod
    def prepare(cls,banks,grid):
        if not 2<=len(banks)<=6:
            raise ValueError("必须提供 2 到 6 份航迹库")
        return cls(tuple(banks),grid,tuple(grid.around(b.lat,b.lon) for b in banks))


def intersect(banks,grid,backend=CPU,*,inputs=None):
    """Retain all aircraft in a common cell, including duplicates and competing flights."""
    inputs=inputs if inputs is not None else GridInputs.prepare(banks,grid)
    if inputs.grid!=grid or any(x is not y for x,y in zip(inputs.banks,banks,strict=True)):
        raise ValueError("预取网格与当前航迹库或网格参数不符")
    raw=inputs.raw
    shared,refs=_shared_cells(raw[0][0],raw[1][0],backend)
    sources=[]
    base=0
    for keys,ids in raw[:2]:
        segment=refs[base:base+len(keys)]
        valid=segment>=0
        sources.append(Source(ids[valid],segment[valid]))
        base+=len(keys)
    for keys,ids in raw[2:]:
        # Each reduction maps previous cell numbers, including every repeated
        # flight at a location. No Cartesian product of flight identifiers.
        cells,labels=_shared_cells(shared,keys,backend)
        remap=labels[:len(shared)]
        for j,src in enumerate(sources):
            index=remap[src.cells]
            keep=index>=0
            sources[j]=Source(src.ids[keep],index[keep])
        index=labels[len(shared):]
        keep=index>=0
        sources.append(Source(ids[keep],index[keep]))
        shared=cells
    return (*grid.decode(shared),sources)


def _best(cells,scores,n):
    """Segmented maximum with the earliest original index as the stable tie-break."""
    peaks=np.full(n,-np.inf)
    np.maximum.at(peaks,cells,scores)
    winners=np.flatnonzero(scores==peaks[cells])
    ids=np.full(n,len(cells),dtype=np.int64)
    np.minimum.at(ids,cells[winners],winners)
    ids[ids==len(cells)]=-1
    return ids


def _top_two(cells,scores,codes,n):
    first=_best(cells,scores,n)
    others=np.flatnonzero(codes!=codes[first[cells]])
    second=_best(cells[others],scores[others],n)
    keep=second>=0
    second[keep]=others[second[keep]]
    return first,second


def fuse(lat,lon,banks,sources,scores):
    """Exact best distinct-aircraft assignment per shared grid cell."""
    if len(banks)>2:
        return _fuse_many(lat,lon,banks,sources,scores)
    # Intern aircraft once per bank, instead of materialising millions of strings.
    all_codes=np.concatenate([b.code for b in banks])
    _,unit=np.unique(all_codes,return_inverse=True)
    split=len(banks[0].code)
    codes=[unit[:split][sources[0].ids],unit[split:][sources[1].ids]]
    (a,a2),(b,b2)=[_top_two(s.cells,v,c,len(lat)) for s,v,c in zip(sources,scores,codes,strict=True)]
    best=np.full(len(lat),-np.inf)
    ids=[np.full(len(lat),-1,dtype=np.int32) for _ in range(2)]
    for left,right in ((a,b),(a,b2),(a2,b)):
        i=np.flatnonzero((left>=0)&(right>=0))
        i=i[codes[0][left[i]]!=codes[1][right[i]]]
        score=(np.log1p(scores[0][left[i]])+np.log1p(scores[1][right[i]]))/2
        take=score>best[i]
        i=i[take]
        best[i]=score[take]
        ids[0][i]=sources[0].ids[left[i]]
        ids[1][i]=sources[1].ids[right[i]]
    keep=np.isfinite(best)
    return Ranking(lat[keep],lon[keep],tuple(v[keep] for v in ids),best[keep])


def _fuse_many(lat,lon,banks,sources,scores):
    """Fast per-window winners, then solve only cells with an identity conflict.

    A code may have several discontinuous legs in a bank. Each cell/aircraft
    retains its highest scoring leg. A rectangular linear assignment avoids
    counting that aircraft more than once over the entire recording.
    """
    from scipy.optimize import linear_sum_assignment

    n=len(lat)
    first=np.asarray([_best(s.cells,v,n) for s,v in zip(sources,scores,strict=True)])
    valid=np.flatnonzero(np.all(first>=0,axis=0))
    chosen=first[:,valid]
    flights=np.concatenate([b.code for b in banks])
    _,code=np.unique(flights,return_inverse=True)
    labels=[part[src.ids] for part,src in zip(np.split(code,np.cumsum([len(b.code) for b in banks[:-1]])),
                                              sources,strict=True)]
    top=np.stack([table[idx] for table,idx in zip(labels,chosen,strict=True)])
    repeated=np.flatnonzero(np.any(np.diff(np.sort(top,axis=0),axis=0)==0,axis=0))
    possible=np.ones(len(valid),dtype=bool)
    if len(repeated):
        orders=[]
        spans=[]
        for src in sources:
            order=np.argsort(src.cells,kind="stable")
            sorted_cells=src.cells[order]
            q=valid[repeated]
            spans.append(np.column_stack((sorted_cells.searchsorted(q),sorted_cells.searchsorted(q,"right"))))
            orders.append(order)
        weights=[np.log1p(values) for values in scores]
        for j,k in enumerate(repeated):
            groups=[order[bounds[j,0]:bounds[j,1]] for order,bounds in zip(orders,spans,strict=True)]
            names=np.unique(np.concatenate([ids[g] for ids,g in zip(labels,groups,strict=True)]))
            if len(names)<len(banks):
                possible[k]=False
                continue
            cost=np.full((len(groups),len(names)),np.inf)
            legs=np.full(cost.shape,-1,dtype=int)
            for u,g in enumerate(groups):
                for ix,col in zip(g,names.searchsorted(labels[u][g]),strict=True):
                    v=-weights[u][ix]
                    if v<cost[u,col]:
                        cost[u,col]=v
                        legs[u,col]=ix
            try:
                rows,cols=linear_sum_assignment(cost)
            except ValueError:
                possible[k]=False
            else:
                chosen[rows,k]=legs[rows,cols]
    cells=valid[possible]
    indices=chosen[:,possible]
    ids=tuple(s.ids[k] for s,k in zip(sources,indices,strict=True))
    strength=np.mean([np.log1p(v[k]) for v,k in zip(scores,indices,strict=True)],axis=0)
    return Ranking(lat[cells],lon[cells],ids,strength)
