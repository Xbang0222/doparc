"""Host preprocessing overlapped with one GPU owner. No CUDA in worker threads."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

from .grid import GridInputs
from .search import prepare_grid, retrieve


def prefetch(iterable, prepare, *, depth=1):
    """Produce in input order and bound the number of in-flight host buffers.

    An empty queue never causes work to be submitted twice. Failures are raised
    when consuming their item. Always close when breaking early to cancel pending work.
    """
    if type(depth) is not int or not 0<=depth<=4:
        raise ValueError("预取深度应为 0 至 4 的整数")
    if depth==0:
        for item in iterable:
            yield item,prepare(item)
        return
    stream=iter(iterable)
    pending=deque()
    with ThreadPoolExecutor(max_workers=depth,thread_name_prefix="dopgeo-input") as pool:
        def enqueue():
            try:
                item=next(stream)
            except StopIteration:
                return
            pending.append((item,pool.submit(prepare,item)))
        try:
            for _ in range(depth):
                enqueue()
            while pending:
                item,future=pending.popleft()
                prepared=future.result()
                enqueue()
                yield item,prepared
                del future,prepared
        finally:
            for _,f in pending:
                f.cancel()


@dataclass(frozen=True)
class BatchInput:
    banks: tuple
    frames: tuple
    grid: GridInputs
    host_s: float

    @classmethod
    def load(cls,reader,plan):
        start=perf_counter()
        banks,frames=reader()
        return cls(tuple(banks),tuple(frames),GridInputs.prepare(banks,plan.grid),perf_counter()-start)

    def predict(self,terrain,fine,cfg,plan,backend,log=None):
        start=perf_counter()
        prepared=prepare_grid(self.banks,self.frames,terrain,cfg,plan,backend=backend,inputs=self.grid)
        built=perf_counter()-start
        pred=retrieve(self.banks,self.frames,terrain,fine,cfg=cfg,plan=plan,backend=backend,prepared=prepared,log=log)
        stats=pred["stats"]
        stats["coarse_s"]+=built
        stats["seconds"]=self.host_s+perf_counter()-start
        stats["timings"]=dict(host_s=self.host_s,geometry_s=built)
        return pred
