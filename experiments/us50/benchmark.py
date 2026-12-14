"""Interleaved batch test using anonymized audio and synthetic flight paths."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dopgeo.engine import ScoreJob, Track
from dopgeo.gpu_engine import spectral_bank
from dopgeo.joint import Settings
from dopgeo.spectral import audio_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    import cupy as cp

    with np.load(args.wav) as audio:
        scorer, _ = audio_frames("bench", audio["x"], int(audio["sr"]), Settings())
    rng = np.random.default_rng(481)
    t = np.arange(-90., 240.)
    freq = np.arange(80., 1251.)
    jobs = []
    for _ in range(512):
        vel = np.array([rng.uniform(40,140), rng.uniform(-50,50),0])
        p = (t[:,None]-34)*vel + [0,0,rng.uniform(500,5000)]
        tr = Track(t,p,np.tile(vel,(len(t),1)))
        pts = rng.uniform(-12000,12000,(512,3))
        pts[:,2] = 100.
        jobs.append(ScoreJob((tr,tr),pts,np.zeros(len(pts)),340.))
    pool = cp.get_default_memory_pool()
    rows = []
    ref = None
    if args.compare:
        print("STEP 核对通用与专用内核 · 262,144 行", flush=True)
        a,b=spectral_bank(jobs,scorer,freq,specialized=False)
        v,i=spectral_bank(jobs,scorer,freq,specialized=True)
        report=dict(points=len(a),pitch_disagreements=int((b!=i).sum()),
                    max_abs_db=float(np.max(abs(a-v))),score_disagreements=int((a!=v).sum()))
        args.output.write_text(json.dumps(report,indent=2))
        np.testing.assert_array_equal(b,i)
        np.testing.assert_array_equal(a,v)
        print("STEP 262,144 行主频与分数逐位相同",flush=True)
        return
    for r in range(4):
        for cap in np.roll([4096, 32768, 131072, 262144],r):
            cap = int(cap)
            print(f"STEP GPU 计算 · {r*4+len(rows)%4+1}/16 · 每批 {cap:,} 个点", flush=True)
            pool.free_all_blocks()
            cp.cuda.Stream.null.synchronize()
            start = perf_counter()
            val, idx = spectral_bank(jobs,scorer,freq,limit=cap,specialized=not args.reference)
            elapsed = perf_counter()-start
            if ref is None:
                ref = val,idx
            np.testing.assert_array_equal(idx,ref[1])
            np.testing.assert_allclose(val,ref[0],rtol=1e-6)
            rows.append(dict(repeat=r,batch=cap,seconds=elapsed,pool_bytes=pool.total_bytes()))
            args.output.write_text(json.dumps(dict(jobs=len(jobs),cells=len(val),frames=len(scorer.t),
                                                 frequencies=len(freq),runs=rows),indent=2))
    print("STEP 16/16 · 频率与分数一致",flush=True)


if __name__ == "__main__":
    main()
