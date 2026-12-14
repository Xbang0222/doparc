"""校准山谷容差：大量随机场景（和 bench make 同一个抽样器），看真值的描线误差比最佳多多少。

输出每个事件一行：最佳 rms、真值处 rms（声速换算到 c_ref）、超出量、真值曲线偏离直线模型的程度。
用法（仓库根目录）：python3 scripts/calib_band.py SEED N WORKERS OUT.csv（结果用 scripts/calib_report.py 汇总）
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from dopgeo.bench import BenchParams, Sampler, load_toml, model_misfit_hz, open_sampler, stage_sampler, synth_trace
from dopgeo.dem import DEM
from dopgeo.doppler import band_from_profile, fit_straight_line, vd_profile
from dopgeo.pipeline import build_search_config
from dopgeo.store import FlightStore
from dopgeo.worker_arrays import ordered_map

TOLS = (0.3, 0.5, 1.0)
FLOORS = (0.15, 0.3, 0.5, 1.0, 2.0)
_state = None


def _initialize(seed, p, sampler, c):
    global _state
    _state = seed, p, open_sampler(sampler), c


def one(k):
    seed, p, sampler, C = _state
    rng = np.random.default_rng([seed, 10_000 + k])
    sc = None
    for _ in range(p.max_tries):
        sc = sampler.sample(rng)
        if sc is not None:
            break
    if sc is None:
        return []
    rows = []
    for j, ev in enumerate((sc["ev1"], sc["ev2"])):
        f0 = float(rng.uniform(*p.f0_range))
        mis = model_misfit_hz(sc, ev, f0, C, p.vis_half_range[1])
        t, f, _, info = synth_trace(sc, ev, f0, p, rng)
        r = fit_straight_line(t, f, c=C, n_boot=0)
        prof = vd_profile(t, f, C, t_cpa=r.t_cpa)
        kk = sc["c"] / C
        # 真值处的精确 rms（不插值）：声速换算到 C 后在单点网格上做剖面拟合
        pt = vd_profile(t, f, C, t_cpa=r.t_cpa, v_grid=[ev.v / kk], d_grid=[ev.d / kk])
        rt = float(pt["rms"][0, 0])
        rmin = float(prof["rms"].min())
        row = dict(k=k, ev=j + 1, v=ev.v, d=ev.d, agl=ev.agl, c=sc["c"], f0=f0, span=t[-1] - t[0],
                   n=len(t), model_rms=mis, rms_min=rmin, rms_fit=r.rms_hz, rms_truth=rt, fit_v=r.v,
                   fit_d=r.d, excess=rt - rmin, ratio=rt / rmin if rmin > 0 else np.inf)
        for tol in TOLS:
            for fl in FLOORS:
                b = band_from_profile(prof, tol=tol, floor_hz=fl, c_range=(325.0, 355.0))
                row[f"in_{tol}_{fl}"] = bool(b.contains(ev.v, ev.d))
                lo, hi = b.d_range if np.isfinite(b.d_lo).any() else (np.nan, np.nan)
                row[f"dspan_{tol}_{fl}"] = hi / lo
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("n", type=int)
    parser.add_argument("workers", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--template", default="configs/ref_pair_hq.toml")
    parser.add_argument("--parquet", default="data/adsb/2026-09-08_conus.parquet")
    parser.add_argument("--terrain", default="data/dem_cache")
    args = parser.parse_args()
    if min(args.n, args.workers) < 1 or args.seed < 0:
        parser.error("场景数和进程数必须为正，种子应为非负整数")
    p = BenchParams(seed=args.seed, max_model_rms_ratio=0)
    scfg = build_search_config(load_toml(args.template)["search"])
    scfg.obs_height_m = p.obs_height_m
    dem_c, dem_t = DEM(args.terrain, zoom=10), DEM(args.terrain, zoom=13)
    start = time.time()
    store = FlightStore(args.parquet)
    sampler = Sampler(store, dem_c, dem_t, scfg, p)
    print(f"store {len(store)} ac, {time.time() - start:.0f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = []
    workers = min(args.n, args.workers)
    with TemporaryDirectory(prefix="dopgeo-calibration-") as folder:
        state = args.seed, p, stage_sampler(sampler, folder), scfg.c
        with ProcessPoolExecutor(
            workers, mp_context=get_context("spawn"), initializer=_initialize, initargs=state
        ) as pool:
            for i, rows in enumerate(ordered_map(pool, one, range(args.n), limit=3 * workers)):
                out += rows
                if (i + 1) % 20 == 0:
                    print(f"{i + 1}/{args.n} scenes, {time.time() - t0:.0f}s", flush=True)
                    pd.DataFrame(out).to_csv(args.out, index=False)
    df = pd.DataFrame(out)
    df.to_csv(args.out, index=False)
    print(f"done {len(df)} events {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
