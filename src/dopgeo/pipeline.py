"""把各个模块串起来：读配置 → 搜索 → 细化 → 出报告（图、地图、摘要）。"""

from __future__ import annotations

import glob
import json
import os
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import backend
from .audio import Spectrogram, compute_spectrogram, load_audio
from .dem import DEM, FlatDEM
from .doppler import VDBand
from .score import BrightnessScorer, EventSpec, ScoreGrid, TraceScorer
from .search import (
    SearchConfig,
    _init_globals,
    confidence_region,
    find_pairs,
    group_pairs,
    polish_pairs,
    refine_pairs,
    run_groups,
    run_single_groups,
)
from .store import FlightStore

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 的标准库还没有 tomllib，用同接口的第三方包 tomli
    import tomli as tomllib


def _utc(s: str) -> float:
    from .timestamps import utc_seconds

    return utc_seconds(s)


def fmt_utc(t: float) -> str:
    return datetime.fromtimestamp(float(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def load_config(path: str) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_dir"] = os.path.dirname(os.path.abspath(path))
    return cfg


GATES = ("box", "band")


def build_event(e: dict) -> EventSpec:
    """事件参数：可以直接写在配置里，也可以引用 fit 步骤输出的 JSON（配置里写的优先）。

    gate（漏斗 ②④⑤ 怎么判断"速度、斜距合不合理"）：
      "box"  （默认）：v_range × d_range 的矩形，两个范围都要写在配置里；
      "band"：速度–斜距山谷（doppler.VDBand），来自 fit JSON 的 "vd_band"（dopgeo fit 会写）或配置里的
              vd_band 表。这时 v_range / d_range 可以不写；写了就再额外限制一次（两个条件都要满足）。
    """
    d = {}
    fit = None
    if "fit" in e:
        with open(e["fit"]) as f:
            fit = json.load(f)
        d.update(t_cpa=fit["t_cpa"], f0=fit["f0"])
    d.update({k: e[k] for k in ("t_cpa", "f0") if k in e})
    gate = e.get("gate", "box")
    if gate not in GATES:
        raise ValueError(f"事件 {e.get('name')}：gate 只能是 {GATES}，不是 {gate!r}")
    vd = None
    if gate == "band":
        raw = e.get("vd_band") or (fit or {}).get("vd_band")
        if raw is None:
            raise ValueError(f"事件 {e.get('name')}：gate = \"band\" 需要 fit = \"…_fit.json\"（由 dopgeo fit 生成，"
                             "里面有 vd_band），或者在配置里直接写 vd_band")
        vd = VDBand.from_dict(raw)
        if not np.isfinite(vd.d_lo).any():
            raise ValueError(f"事件 {e.get('name')}：vd_band 是空的（没有任何速度被允许）")
    v_range = tuple(e["v_range"]) if "v_range" in e else (vd.v_range if vd is not None else None)
    d_range = tuple(e["d_range"]) if "d_range" in e else (vd.d_range if vd is not None else None)
    if v_range is None or d_range is None:
        raise ValueError(f"事件 {e.get('name')}：gate = \"box\" 需要 v_range 和 d_range")
    ev = EventSpec(name=e.get("name", "event"), t_cpa=float(d["t_cpa"]), f0=float(d["f0"]),
                   v_range=v_range, d_range=d_range,
                   window=tuple(e["window"]), band=tuple(e["band"]),
                   harmonics=[float(h) for h in e.get("harmonics", [1.0])],
                   vd_band=vd, f0_range=(vd.f0_lo, vd.f0_hi) if vd is not None else None)
    if "trace" in e:
        tr = pd.read_csv(e["trace"])
        ev.trace_t, ev.trace_f = tr["t"].to_numpy(), tr["f"].to_numpy()
    return ev


def provenance(cfg: dict, t_start: float) -> dict:
    """可复现性记录：代码版本、配置全文、运行环境、耗时。写进 summary.json。"""
    import platform

    from . import __version__
    from .provenance import recorded_revision
    from .search import _G
    b = _G.get("backend")
    return {"dopgeo_version": __version__, "git_rev": recorded_revision(), "python": platform.python_version(),
            "numpy": np.__version__, "cpu_count": os.cpu_count(),
            "backend": b.to_dict() if b is not None else {"name": "cpu", "reason": "未设置"},
            "started_utc": fmt_utc(t_start), "elapsed_s": round(time.time() - t_start, 1), "config": cfg}


def build_search_config(s: dict) -> SearchConfig:
    cfg = SearchConfig()
    for k, v in s.items():
        if k in ("score_grid", "coarse_grid"):
            setattr(cfg, k, ScoreGrid(**v))
        elif hasattr(cfg, k):
            setattr(cfg, k, v)
        else:
            raise ValueError(f"[search] 里有不认识的参数 {k!r}（拼写错误？）。可用参数见 SearchConfig")
    return cfg


def _spectrogram_for(cfg: dict, events: list[EventSpec]) -> Spectrogram:
    a = cfg["audio"]
    t0 = min(e.window[0] for e in events) - 20
    t1 = max(e.window[1] for e in events) + 20
    fmax = max(e.band[1] * max(e.harmonics) for e in events) * 1.2
    fmin = max(10.0, min(e.band[0] for e in events) * 0.8)
    x, sr = load_audio(a["path"], sr=a.get("sr", 8000), start=max(0.0, t0), duration=t1 - max(0.0, t0))
    return compute_spectrogram(x, sr, win_s=a.get("win_s", 1.0), hop_s=a.get("hop_s", 0.125),
                               fmin=fmin, fmax=fmax, t_offset=max(0.0, t0))


def _setup(cfg: dict, events: list[EventSpec], scfg: SearchConfig, log=print, t_window=None):
    ad = cfg["adsb"]
    t_min = _utc(ad["utc_start"]) if "utc_start" in ad else None
    t_max = _utc(ad["utc_end"]) if "utc_end" in ad else None
    if t_window is not None:  # 已知时间时只读这个时间段的航班，内存占用小几十倍
        t_min = t_window[0] if t_min is None else max(t_min, t_window[0])
        t_max = t_window[1] if t_max is None else min(t_max, t_window[1])
    t0 = time.time()
    store = FlightStore(ad["parquet"], t_min=t_min, t_max=t_max, bbox=ad.get("bbox"),
                        geoid_offset_m=ad.get("geoid_offset_m", 0.0))
    log(f"读取航班数据：{len(store):,} 架飞机，{len(store.t):,} 个点（{time.time() - t0:.0f}s）")
    dcfg = cfg.get("dem", {})
    dem = FlatDEM(dcfg["flat_m"]) if "flat_m" in dcfg else DEM(dcfg.get("cache", "data/dem_cache"),
                                                                 zoom=dcfg.get("zoom", 10))
    spec = _spectrogram_for(cfg, events)
    fine = {f"e{i + 1}": BrightnessScorer(spec, e) for i, e in enumerate(events)}
    coarse = {f"e{i + 1}": BrightnessScorer(spec, e, frame_step=0.5, freq_tol_bins=3)
              for i, e in enumerate(events)}
    tracers = {f"e{i + 1}": TraceScorer(e, fs_max=scfg.score_grid.fs_max, step=scfg.score_grid.dt_step)
               for i, e in enumerate(events) if e.trace_t is not None}
    be = backend.resolve(scfg.backend)
    log(f"计算后端：{be.describe()}")
    _init_globals(store=store, dem=dem, ev1=events[0], ev2=events[-1], cfg=scfg, scorers=fine,
                  scorers_coarse=coarse, tracers=tracers, backend=be)
    return store, spec


# ---------------------------------------------------------------------------
# 双事件搜索（视频主线）
# ---------------------------------------------------------------------------

def shard_of(groups: pd.DataFrame, store, n: int) -> np.ndarray:
    """每个配对组属于哪个分片（0..n-1）。

    用 (icao1, icao2, 起始秒) 的 CRC32 决定，只依赖数据本身，不依赖飞机在内存里的编号——
    不同机器上各自解包的 parquet，飞机编号可能不一样，但分片结果一样，保证不漏不重。
    """
    import zlib

    keys = [f"{store.icao[int(a)]}|{store.icao[int(b)]}|{int(t)}"
            for a, b, t in zip(groups["ac1"], groups["ac2"], groups["t1min"])]
    return np.array([zlib.crc32(k.encode()) % n for k in keys], dtype=np.int64)


def _load_shards(shard_dir: str, store, log=print) -> tuple[pd.DataFrame, dict]:
    """合并各分片的候选点。飞机编号按 icao 重新映射到本机的 store。"""
    metas = sorted(glob.glob(os.path.join(shard_dir, "funnel_*_of_*.json")))
    if not metas:
        raise FileNotFoundError(f"{shard_dir} 里没有分片结果（先用 --shard I/N 跑各分片）")
    infos = [json.load(open(m)) for m in metas]
    n = infos[0]["shard_n"]
    got = sorted(j for i in infos for j in i["shard_i"])
    if got != list(range(n)) or any(i["shard_n"] != n for i in infos):
        raise RuntimeError(f"分片不完整或重复：需要 0..{n - 1} 各一次，现有 {got}")
    frames = [pd.read_parquet(os.path.join(shard_dir, i["file"])) for i in infos]
    cands = pd.concat([f for f in frames if len(f)], ignore_index=True)
    idx = {k: i for i, k in enumerate(store.icao)}
    cands["ac1"] = cands["icao1"].map(idx).astype(int)
    cands["ac2"] = cands["icao2"].map(idx).astype(int)
    n0 = len(cands)
    key = "rms" if "rms" in cands and cands["rms"].notna().any() else "score"
    cands = (cands.sort_values(key, ascending=(key == "rms"), na_position="last", kind="stable")
             .drop_duplicates(["ac1", "ac2", "row", "col"]).reset_index(drop=True))
    funnel = {k: int(sum(i["funnel"].get(k, 0) for i in infos))
              for k in ("pair_groups", "placed", "offset_ok", "silence_ok", "duplicates_removed")}
    funnel["duplicates_removed"] += n0 - len(cands)
    funnel["unique_candidates"] = len(cands)
    funnel["shards"] = n
    funnel["shard_elapsed_s"] = {"+".join(map(str, i["shard_i"])): i["elapsed_s"] for i in infos}
    log(f"合并 {n} 个分片：{len(cands):,} 个候选点（去重 {n0 - len(cands):,}）")
    return cands, funnel


def run_pair_search(config_path: str, log=print, shard: tuple[list[int], int] | None = None,
                    merge: bool = False) -> dict:
    """双事件搜索。

    shard=([i, ...], n)：只跑这几个分片（共 n 个）的 ①–⑦，候选点写到 <dir>/shards/ 后退出。
    多台机器各跑几片；机器快就多分几片（比如 12 核跑 0,1,2/5，8 核跑 3,4/5）。
    merge=True：不搜索，读 <dir>/shards/ 里全部分片的候选点，接着做排名、细化、连续优化、出图。
    """
    cfg = load_config(config_path)
    events = [build_event(e) for e in cfg["event"]]
    assert len(events) == 2, "双事件搜索需要恰好两个 [[event]]"
    ev1, ev2 = events
    scfg = build_search_config(cfg.get("search", {}))
    out_dir = cfg.get("output", {}).get("dir", "runs/out")
    os.makedirs(out_dir, exist_ok=True)
    t_run0 = time.time()
    log(f"事件1 CPA@{ev1.t_cpa:.1f}s，事件2 CPA@{ev2.t_cpa:.1f}s，时间差 {ev2.t_cpa - ev1.t_cpa:.1f}s")

    store, spec = _setup(cfg, events, scfg, log)
    shard_dir = os.path.join(out_dir, "shards")
    if merge:
        cands, funnel = _load_shards(shard_dir, store, log)
        funnel = {"aircraft": len(store), **funnel}
    else:
        funnel = {"aircraft": len(store)}
        t0 = time.time()
        pairs = find_pairs(store, ev1, ev2, scfg, log)
        groups = group_pairs(pairs, max_span_s=scfg.group_max_span_s)
        if shard is not None:
            si, sn = shard
            groups = groups[np.isin(shard_of(groups, store, sn), si)].reset_index(drop=True)
            log(f"   分片 {','.join(map(str, si))}/{sn}：本机负责 {len(groups):,} 个配对组")
        funnel["pair_groups"] = len(groups)
        log(f"   合并成 {len(groups):,} 个配对组（{time.time() - t0:.0f}s）")
        log("④⑤⑥⑦ 逐组布点、精确时间差过滤、静音过滤、建模打分……")
        cands, tot = run_groups(groups, log, workers=scfg.workers)
        funnel.update(tot)
        log(f"   布点 {tot['placed']:,} → 时间差/斜距/速度通过 {tot['offset_ok']:,} "
            f"→ 静音过滤通过 {tot['silence_ok']:,}")
        if shard is not None:
            os.makedirs(shard_dir, exist_ok=True)
            si, sn = shard
            tag = f"{'-'.join(map(str, si))}_of_{sn}"
            cands.to_parquet(os.path.join(shard_dir, f"cands_{tag}.parquet"), index=False)
            meta = {"shard_i": list(si), "shard_n": sn, "file": f"cands_{tag}.parquet", "funnel": funnel,
                    **provenance(cfg, t_run0)}
            with open(os.path.join(shard_dir, f"funnel_{tag}.json"), "w") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
            log(f"分片 {tag} 完成：{len(cands):,} 个候选点 → {shard_dir}（{time.time() - t_run0:.0f}s）")
            return {"funnel": funnel}
    if cands.empty:
        log("没有任何候选点通过过滤。试试放宽速度/斜距范围或时间差容差。")
        return {"funnel": funnel}
    cands.to_parquet(os.path.join(out_dir, "candidates.parquet"), index=False)

    # 每对航班只取最高分的点（视频："group them by flight pair, take the highest-scoring point"）
    # 排名指标：有描线时用"描线误差 rms"（越小越好，区分度最高），否则用亮度分 score（越大越好）
    scored = cands.dropna(subset=["score"])
    use_rms = "rms" in scored and scored["rms"].notna().any()
    key, asc = ("rms", True) if use_rms else ("score", False)
    dkey = "delta_rms" if use_rms else "delta"
    best = (scored.sort_values(key, ascending=asc)
            .groupby(["ac1", "ac2"], as_index=False).head(1).reset_index(drop=True))
    best["t_start_utc"] = best["T1"] - ev1.t_cpa - best[dkey]
    best.to_csv(os.path.join(out_dir, "best_per_pair.csv"), index=False)
    log(f"⑦ 打分完成：{len(scored):,} 个点精细打分，{len(best):,} 对航班（排名指标：{key}）")

    # ⑧ 细化前几名（高精度模式下用更细的地形）
    ocfg = cfg.get("output", {})
    dcfg = cfg.get("dem", {})
    dem_fine = None
    if "zoom_refine" in dcfg and "flat_m" not in dcfg:
        dem_fine = DEM(dcfg.get("cache", "data/dem_cache"), zoom=int(dcfg["zoom_refine"]))
    n_ref = ocfg.get("refine_top", 5)
    refined = []
    t_ref0 = time.time()
    ref_rows = [SimpleNamespace(**r) for r in best.head(n_ref).to_dict("records")]
    outs = refine_pairs(ref_rows, ev1, ev2, scfg, workers=scfg.workers,
                        half_m=ocfg.get("refine_half_m", 600), step_m=ocfg.get("refine_step_m", 50), dem=dem_fine)
    for i, r in enumerate(outs):
        if len(r):
            r["rank"] = i + 1
            refined.append(r)
    ref = pd.concat(refined, ignore_index=True) if refined else pd.DataFrame()
    if len(ref):
        ref.to_parquet(os.path.join(out_dir, "refined.parquet"), index=False)
        top = ref.sort_values(key, ascending=asc).groupby("rank").head(1).sort_values(key, ascending=asc)
    else:
        top = best.head(n_ref)
    log(f"⑧ 细化前 {n_ref} 对航班（{ocfg.get('refine_step_m', 50)} 米网格，{time.time() - t_ref0:.0f}s）")

    # ⑨ 高精度收尾：连续优化位置 + 声速，算 95% 置信区域
    polished = None
    ci_info = None
    if use_rms and ocfg.get("polish", False):
        t9 = time.time()
        pol_rows = [SimpleNamespace(**r) for r in top.head(ocfg.get("polish_top", 5)).to_dict("records")]
        rows = polish_pairs(pol_rows, ev1, ev2, scfg, workers=scfg.workers, dem=dem_fine)
        polished = pd.DataFrame([r for r in rows if r]).sort_values("rms").reset_index(drop=True)
        polished["t_start_utc"] = polished["T1"] - ev1.t_cpa - polished["delta_rms"]
        polished.to_csv(os.path.join(out_dir, "polished.csv"), index=False)
        ci_df, ci_info = confidence_region(polished.iloc[0].to_dict(), ev1, ev2, scfg, dem=dem_fine,
                                           half_m=ocfg.get("ci_half_m", 400), step_m=ocfg.get("ci_step_m", 10),
                                           win_s=cfg["audio"].get("win_s", 1.0),
                                           c_span=ocfg.get("ci_c_span", 6.0), c_step=ocfg.get("ci_c_step", 1.0),
                                           workers=scfg.workers)
        ci_df.to_parquet(os.path.join(out_dir, "confidence.parquet"), index=False)
        from . import report as _report
        _report.confidence_report(out_dir, ci_df, ci_info)
        cr = ci_info["c_range_95"] or [float("nan")] * 2
        log(f"⑨ 连续优化 + 置信区域（{time.time() - t9:.0f}s）：声速拟合 {polished.iloc[0]['c']:.1f} m/s"
            f"（95% 范围 {cr[0]:.1f}–{cr[1]:.1f}），95% 区域面积 {ci_info['area_m2']:,.0f} m²"
            f"（等效半径 {ci_info['radius_equiv_m']:.0f} m，东西 {ci_info['extent_ew_m']:.0f} m × "
            f"南北 {ci_info['extent_ns_m']:.0f} m）")
        if ci_info["touches_edge"] or ci_info["touches_c_edge"]:
            log("   ⚠️ 置信区域碰到了计算范围的边缘，实际区域可能更大：调大 ci_half_m / ci_c_span")
        top = polished

    winner = top.iloc[0]
    t_start = float(winner["T1"] - ev1.t_cpa - winner[dkey])
    # "第二名"用和第一名同样处理过（细化/连续优化）的另一对航班，公平比较；细化前的数字另存一份
    second = float(top.iloc[1][key]) if len(top) > 1 else float("nan")
    second_pre = float(best.iloc[1][key]) if len(best) > 1 else float("nan")
    cols = ("lat", "lon", "score", "s1", "s2", "rms", "rms1", "rms2", "icao1", "icao2", "d1", "d2", "c")
    summary = {
        "best_lat": float(winner["lat"]), "best_lon": float(winner["lon"]),
        "rank_metric": key,
        "score": float(winner["score"]), "s1": float(winner["s1"]), "s2": float(winner["s2"]),
        "rms_hz": float(winner.get("rms", float("nan"))),
        "runner_up_metric": second,
        "runner_up_ratio": (second / float(winner[key])) if use_rms else (float(winner[key]) / second),
        "runner_up_pair_metric_prerefine": second_pre,
        "icao1": str(winner["icao1"]), "icao2": str(winner["icao2"]),
        "recording_start_utc": fmt_utc(t_start), "recording_start_unix": t_start,
        "event1_cpa_utc": fmt_utc(winner["T1"]), "event2_cpa_utc": fmt_utc(winner["T2"]),
        "funnel": funnel,
        "c_fit": float(winner["c"]) if "c" in winner else None,
        "confidence95": ci_info,
        "top": [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items() if k in cols}
                for r in top.head(10).to_dict("records")],
    }
    summary["provenance"] = provenance(cfg, t_run0)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log(f"\n🎯 最佳位置：{summary['best_lat']:.5f}, {summary['best_lon']:.5f}")
    if use_rms:
        log(f"   描线误差 {summary['rms_hz']:.3f} Hz（第二名 {second:.3f} Hz，是第一名的 "
            f"{summary['runner_up_ratio']:.2f} 倍），亮度分 {summary['score']:.2f}")
    else:
        log(f"   亮度分 {summary['score']:.2f}（第二名航班对 {second:.2f}）")
    log(f"   飞机：{summary['icao1']} / {summary['icao2']}")
    log(f"   推算录音开始时间：{summary['recording_start_utc']}")

    from . import report
    report.pair_report(out_dir, spec, ev1, ev2, scfg, best, ref, top, key=key, asc=asc,
                       refine_step_m=ocfg.get("refine_step_m", 50))
    return summary


def rerender_pair_report(config_path: str, log=print) -> None:
    """只重画图，不重新搜索：读 <dir> 里已有的 best_per_pair.csv / refined.parquet / polished.csv /
    confidence.parquet，重新生成 scatter / overlays / heatmap / map / confidence 图。

    用途：换了字体（服务器上中文显示成方框）、改了画图代码之后，不用再跑一遍几十分钟的搜索。
    飞机编号按 icao 重新对应到本机的航班数据，所以结果可以拿到别的机器上重画。
    """
    cfg = load_config(config_path)
    events = [build_event(e) for e in cfg["event"]]
    ev1, ev2 = events[0], events[-1]
    scfg = build_search_config(cfg.get("search", {}))
    ocfg = cfg.get("output", {})
    out_dir = ocfg.get("dir", "runs/out")
    best = pd.read_csv(os.path.join(out_dir, "best_per_pair.csv"))
    p_ref, p_pol = os.path.join(out_dir, "refined.parquet"), os.path.join(out_dir, "polished.csv")
    ref = pd.read_parquet(p_ref) if os.path.exists(p_ref) else pd.DataFrame()
    use_rms = "rms" in best and best["rms"].notna().any()
    key, asc = ("rms", True) if use_rms else ("score", False)
    if os.path.exists(p_pol):
        top = pd.read_csv(p_pol).sort_values("rms").reset_index(drop=True)
    elif len(ref):
        top = ref.sort_values(key, ascending=asc).groupby("rank").head(1).sort_values(key, ascending=asc)
    else:
        top = best.head(ocfg.get("refine_top", 5))
    store, spec = _setup(cfg, events, scfg, log)
    idx = {ic: i for i, ic in enumerate(store.icao)}

    def with_aircraft(df):
        if not len(df) or "icao1" not in df:
            return df
        return df.assign(
            ac1=df["icao1"].astype(str).map(idx), ac2=df["icao2"].astype(str).map(idx)
        ).dropna(subset=["ac1", "ac2"])

    best, ref, top = map(with_aircraft, (best, ref, top))
    from . import report

    report.pair_report(out_dir, spec, ev1, ev2, scfg, best, ref, top, key=key, asc=asc,
                       refine_step_m=ocfg.get("refine_step_m", 50))
    p_ci, p_sum = os.path.join(out_dir, "confidence.parquet"), os.path.join(out_dir, "summary.json")
    if os.path.exists(p_ci) and os.path.exists(p_sum):
        with open(p_sum) as f:
            info = json.load(f).get("confidence95") or {}
        report.confidence_report(out_dir, pd.read_parquet(p_ci), info)
    log(f"已重画 {out_dir} 里的图")


# ---------------------------------------------------------------------------
# 单事件 + 已知时间
# ---------------------------------------------------------------------------

def run_single_search(config_path: str, log=print) -> dict:
    cfg = load_config(config_path)
    ev = build_event(cfg["event"][0])
    scfg = build_search_config(cfg.get("search", {}))
    out_dir = cfg.get("output", {}).get("dir", "runs/single")
    os.makedirs(out_dir, exist_ok=True)
    t_abs = _utc(cfg["time"]["cpa_utc"]) if "cpa_utc" in cfg["time"] else \
        _utc(cfg["time"]["recording_start_utc"]) + ev.t_cpa
    tol = float(cfg["time"].get("tol_s", 10.0))
    # cpa_tol_s：CPA 时刻本身的不确定度。只描到半条曲线时（没听到飞机最近的那一刻），拟合出的 t_cpa 可能差几十秒，
    # 但录音开始时间仍然精确：这时 tol_s 写时钟误差（小，曲线照样钉在绝对时间上），cpa_tol_s 写 CPA 可能的范围（大）
    cpa_tol = max(tol, float(cfg["time"].get("cpa_tol_s", tol)))
    log(f"已知：事件 CPA 约在 {fmt_utc(t_abs)}（±{cpa_tol:g}s）" + (f"，时钟误差 ±{tol:g}s" if cpa_tol > tol else ""))
    pad = cpa_tol + ev.d_range[1] / scfg.c + 600
    store, spec = _setup(cfg, [ev], scfg, log, t_window=(t_abs - pad, t_abs + pad))
    _init_globals(**{**_G_snapshot(), "ev1": ev})

    keep = np.array([e not in scfg.exclude_engines for e in store.engine])
    S = store.samples(2.0, keep)
    win = (S.t >= t_abs - cpa_tol - ev.d_range[1] / scfg.c - 30) & (S.t <= t_abs + cpa_tol + 30)
    m = win & ev.v_ok(S.gs)
    S = S.mask(m)
    log(f"时间窗口 + 速度过滤后：{len(np.unique(S.ac))} 架飞机")
    g = pd.DataFrame({"ac": S.ac, "t": S.t}).groupby("ac").agg(tmin=("t", "min"), tmax=("t", "max")).reset_index()
    t_s = time.time()
    # 航迹越长候选点越多：长的先跑（LPT 调度），最后不会剩一个大任务让其他进程空等
    g = g.assign(span=g.tmax - g.tmin).sort_values("span", ascending=False, kind="stable").drop(columns="span")
    rows = [SimpleNamespace(**row) for row in g.to_dict("records")]
    outs = run_single_groups(rows, ev, t_abs, tol, scfg, cpa_tol, log)
    score_s = time.time() - t_s
    frames = [r for r in outs if len(r)]
    log(f"布点 + 精确时间过滤 + 打分：{len(frames)} 架飞机有候选点（{scfg.workers} 个进程，{time.time() - t_s:.0f}s）")
    if not frames:
        log("没有候选点。")
        return {}
    c = pd.concat(frames, ignore_index=True)
    c.to_parquet(os.path.join(out_dir, "candidates.parquet"), index=False)
    key = "rms" if "rms" in c else "bright"
    asc = key == "rms"
    best = c.sort_values(key, ascending=asc).groupby("ac", as_index=False).head(1)
    best = best.sort_values(key, ascending=asc).reset_index(drop=True)
    best.to_csv(os.path.join(out_dir, "best_per_flight.csv"), index=False)
    w = best.iloc[0]
    shift = (w["T"] - t_abs) if tol <= scfg.score_grid.dt_max else 0.0
    t_start = float(w["T"] - ev.t_cpa - shift - w.get("delta", 0.0))
    second = float(best.iloc[1][key]) if len(best) > 1 else float("nan")
    summary = {"best_lat": float(w.lat), "best_lon": float(w.lon), "icao": str(w.icao),
               "type": str(w["type"]), "metric": key, "value": float(w[key]),
               "runner_up_flight_value": second, "n_candidates": len(c),
               "backend": _G_snapshot()["backend"].to_dict(), "geometry_and_scoring_s": score_s,
               "recording_start_utc": fmt_utc(t_start), "event_cpa_utc": fmt_utc(w["T"]),
               # 描线覆盖了多少个整秒 ≈ 有效独立点数（combine-single 的似然要用）
               "trace_seconds": int(len(np.unique(np.floor(ev.trace_t)))) if ev.trace_t is not None else None,
               "top": best.head(10)[["lat", "lon", "icao", "type", key]].to_dict("records")}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log(f"\n🎯 最佳位置：{w.lat:.5f}, {w.lon:.5f}（{key}={w[key]:.3f}，第二名飞机 {second:.3f}；"
        f"飞机 {w.icao} {w['type']}）")
    log(f"   推算录音开始时间：{summary['recording_start_utc']}")
    from . import report
    report.single_report(out_dir, spec, ev, scfg, best, t_abs, tol)
    return summary


def _G_snapshot():
    from .search import _G
    return dict(_G)
