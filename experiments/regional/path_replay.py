"""同一对近飞，更改声程的插值和描线的测量方式。研究协议见 PROPELLER.md。

评分端只输出波形与频率。检索端先封存各级入选飞机组合，再由评分端核对。
"""

from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from dopgeo.geo import haversine_m
from dopgeo.retrieval.profiles import profile, waveform_frames
from dopgeo.retrieval.search import prepare_grid, retrieve
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.trace import TraceFrames
from dopgeo.retrieval.tracks import time_slice
from dopgeo.spectral import audio_frames
from dopgeo.store import FlightStore
from experiments.regional.common import save_once, sha256
from experiments.regional.paired import SR, N, digest, grade
from experiments.regional.park_injection import CFG, CLOCKS, PLAN, options, read, select
from experiments.us50.cache import date
from experiments.us50.injection import emit, normalize
from experiments.us50.predict import freeze

PROFILES = ("power", "carrier", "ideal", "carrier-fine", "ideal-fine")
WAVES = ("original", "knots", "dense")
COUNT = 16


def fill(t, positions, step=0.01):
    """按轨迹点分段，保留原始采样时刻，在三维空间插值后再求斜距。"""
    if (
        not np.isfinite(step)
        or not 0 < step <= 1
        or len(t) < 2
        or positions.shape != (len(t), 3)
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(t).all()
        or not np.isfinite(positions).all()
    ):
        raise ValueError("插值范围无效")
    ticks = [np.linspace(a, b, math.ceil((b - a) / step), endpoint=False) for a, b in zip(t[:-1], t[1:], strict=True)]
    u = np.concatenate([*ticks, t[-1:]])
    return u, np.stack([np.interp(u, t, p) for p in positions.T], axis=1)


def generate(t, xyz, hz, centers, *, dense, n=60 * SR):
    """独立发声，求每个傅里叶窗内相位跨过的周数，不调用检索端预测函数。"""
    if dense:
        t, xyz = fill(t, xyz)
    distance = np.linalg.norm(xyz, axis=1)
    recv = t + distance / CFG.c
    times = np.arange(n, dtype=float) / SR
    if recv[0] > 0 or recv[-1] < max(times[-1], centers[-1] + 0.25) or not np.all(np.diff(recv) > 0):
        raise ValueError("模拟声程不覆盖音频")
    te = np.interp(times, recv, t)
    phase = 2 * np.pi * (hz * (te - te[0]))
    wave = np.sin(phase) + 0.5 * np.sin(2 * phase + 0.7) + 0.2 * np.sin(3 * phase + 0.4)
    wave *= 1.0 / np.maximum(20.0, np.interp(te, t, distance))
    a, b = [np.interp(centers + edge, recv, t) for edge in (-0.25, 0.25)]
    return normalize(wave), hz * (b - a) / 0.5


def roots(source):
    return read(source / "source.json"), read(source / "paired/metrics.json")


def prepare(root, out, terrain, source):
    meta, paired = roots(source)
    q = root / "input/queries.json"
    selection = root / "selection.json"
    if sha256(q) != meta["inputs_sha256"] or sha256(selection) != meta["extra"]["selection_sha256"]:
        raise ValueError("录音时间或样本清单有变化")
    queries = read(q)[:COUNT]
    refs = np.array([r["point"] for r in read(selection)])
    if len(queries) != COUNT or refs.shape != (COUNT, 2):
        raise ValueError("实录分母错误")
    levels = Terrain(str(terrain), 10).elevation(*refs.T) + PLAN.observer_height
    positions = np.column_stack((refs, levels))
    bank_cache = {}
    package = out / "packet"
    package.mkdir(parents=True, exist_ok=True)
    clips = {}
    truth = {}
    for i, (point, entries) in enumerate(zip(positions, queries, strict=True)):
        banks = []
        for e in entries:
            day = date(e["epoch"])
            if day not in bank_cache:
                bank_cache[day] = FlightStore(root / "compact" / (day + ".parquet"))
            banks.append(time_slice(bank_cache[day], e["epoch"], 60, c=CFG.c, max_range_m=CFG.max_range_m))
        pool = [[r for r in options(b, point, (0.25, 59.75)) if r["distance"] <= 3000] for b in banks]
        if not any(a["code"] != b["code"] for a in pool[0] for b in pool[1]):
            continue
        rows = select(*pool)
        for j, (e, b, r) in enumerate(zip(entries, banks, rows, strict=True)):
            name = e["name"]
            tr = b.track(r["index"])
            pos = b.xyz(np.array([r["index"]]), *point)[0]
            hz = 160 + 20 * ((2 * i + j + 1) % 5)
            old, cover = emit(tr, b.epoch, pos, 60 * SR, SR, hz, sound_speed=340)
            centers = audio_frames(name, old, SR, CFG)[0].t
            a, f = generate(tr.t - b.epoch, tr.P - pos, hz, centers, dense=False)
            w, g = generate(tr.t - b.epoch, tr.P - pos, hz, centers, dense=True)
            if cover != 1 or not np.array_equal(old, a):
                raise ValueError("未重现原发声器")
            path = package / (name + ".npz")
            payload = dict(t=centers, dense=w, ideal_dense=g, ideal_knots=f)
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    if set(z.files) != set(payload) or any(not np.array_equal(z[k], v) for k, v in payload.items()):
                        raise ValueError("已有模拟音内容不同")
            else:
                with path.with_suffix(".partial").open("wb") as stream:
                    np.savez(stream, **payload)
                path.with_suffix(".partial").replace(path)
            clips[name] = dict(wave=sha256(path), prior=digest(old))
            truth[name] = dict(code=r["code"], relative_rms=float(np.sqrt(np.mean(((f - g) / hz) ** 2))))
        print("STEP 声程对照 · 准备", len(truth) // 2, "/", N, flush=True)
    if len(clips) != 2 * N:
        raise ValueError("模拟输入缺失")
    save_once(package / "manifest.json", dict(entries=clips, previous=paired["packet"], queries=sha256(q)))
    save_once(out / "truth.json", dict(clips=truth, refs=refs.tolist(), packet=sha256(package / "manifest.json")))


def ideal(carrier, t, f):
    """保留原录音的首尾和信号质量门槛，只把拟合频率换成理想频率。"""
    if (
        not isinstance(carrier, TraceFrames)
        or not np.array_equal(carrier.t, t)
        or f.shape != t.shape
        or not np.isfinite(f).all()
        or not (f > 0).all()
    ):
        raise ValueError("理想频率和拟合帧不匹配")
    return replace(carrier, f=f.copy(), keep=np.ones_like(carrier.keep))


def variants(method, simulated):
    labels = WAVES if simulated else WAVES[:1]
    return [label for label in labels if not (label == "original" and method.startswith("ideal"))]


def frames_for(name, root, out, prior, manifest):
    """匿名封包内没有参考点和航班。轨迹与声音进入检索的顺序固定。"""
    entry = manifest["entries"].get(name)
    with np.load(root / "input" / (name + ".npz"), allow_pickle=False) as z:
        x = z["x"]
        if int(z["sr"]) != SR or x.shape != (60 * SR,):
            raise ValueError("实录格式错误")
    rows = {
        "original": dict(
            power=audio_frames(name, x, SR, CFG), carrier=waveform_frames("carrier-path", name, x, SR, CFG)
        )
    }
    if not entry:
        return rows
    path = out / "packet" / (name + ".npz")
    old = prior / "packet" / (name + ".npz")
    old_info = read(prior / "packet/manifest.json")["entries"][name]
    if sha256(path) != entry["wave"] or old_info != dict(generated=sha256(old), original=digest(x)):
        raise ValueError("前轮波形或模拟输入校验失败")
    with np.load(path, allow_pickle=False) as z, np.load(old, allow_pickle=False) as v:
        if digest(v["clean"]) != entry["prior"]:
            raise ValueError("清晰合成音没有重现")
        for label, w in (("knots", v["clean"]), ("dense", z["dense"])):
            c = waveform_frames("carrier-path", name, w, SR, CFG)
            rows[label] = dict(power=c.power_frames, carrier=c, ideal=ideal(c, z["t"], z["ideal_" + label]))
    return rows


def configuration(method):
    if method not in PROFILES:
        raise ValueError("未知的对照方法")
    if method == "power":
        return profile("v1")
    if method.endswith("-fine"):
        return replace(profile("fine"), motion="arrival")
    return profile("carrier-path")


def signature(out, i, clock):
    return dict(packet=sha256(out / "packet/manifest.json"), code=sha256(Path(__file__)), site=i, clock=clock)


def conditions(manifest, i):
    include = [f"event_{i * 2 - j:03}" in manifest["entries"] for j in (1, 0)]
    if include[0] != include[1]:
        raise ValueError("两段模拟音不完整")
    return [(m, w) for m in PROFILES for w in variants(m, include[0])]


def token(codes):
    """保留有序组合，摘要只在评分端使用，不公开。"""
    return hashlib.sha256("\0".join(codes).encode()).hexdigest()


def ranked(runner, banks, rows):
    results = {}
    for m in ("power", "carrier", "carrier-fine"):
        plan = configuration(m)
        methods = [m] if m == "power" else [m, m.replace("carrier", "ideal")]
        first = [r["original"][m.split("-")[0]] for r in rows]
        grid = prepare_grid(banks, first, runner.terrain, CFG, plan, backend=runner.backend)
        for method in methods:
            key = method.split("-")[0]
            for label in variants(method, "knots" in rows[0]):
                inputs = [r[label][key] for r in rows]
                log = []

                def stage(idx, rank, seeds, log=log):
                    if idx != len(log):
                        raise ValueError("细化阶段次序错误")
                    kept = set()
                    for ids in zip(*seeds.ids, strict=True):
                        kept.add(token([str(b.code[k]) for b, k in zip(banks, ids, strict=True)]))
                    log.append(
                        dict(pairs=sorted(kept), count=len(seeds), ties=int(np.sum(rank.scores == rank.scores.max())))
                    )

                p = retrieve(
                    banks,
                    inputs,
                    runner.terrain,
                    runner.fine,
                    cfg=CFG,
                    plan=plan,
                    backend=runner.backend,
                    prepared=grid,
                    on_stage=stage,
                )
                results[method + "/" + label] = dict(
                    top=p["ranked"][:1],
                    ids=[c["track"] for c in p["checks"]],
                    accepted=p["status"] == "candidate",
                    supported=sum(c["supported"] for c in p["checks"]),
                    seeds=log,
                )
        del grid
    return results


def predict(root, out, terrain, prior, part, parts):
    from scripts.rank_worker import Runtime

    if not 0 <= part < parts:
        raise ValueError("任务分片设置错误")
    manifest = read(out / "packet/manifest.json")
    if (
        manifest["queries"] != sha256(root / "input/queries.json")
        or manifest["previous"] != sha256(prior / "packet/manifest.json")
        or len(manifest["entries"]) != 2 * N
    ):
        raise ValueError("录音来源不符")
    runner = Runtime(root, terrain, "v1", "gpu", 2)
    if not runner.continuous:
        raise ValueError("需跨日轨迹")
    folder = out / "predictions"
    folder.mkdir(exist_ok=True)
    for i in range(1, COUNT + 1):
        clocks = [c for j, c in enumerate(CLOCKS) if ((i - 1) * len(CLOCKS) + j) % parts == part]
        if not clocks:
            continue
        rows = [frames_for(e["name"], root, out, prior, manifest) for e in runner.queries[i - 1]]
        for clock in clocks:
            dst = folder / f"{i:02}-{clock}.json"
            sig = signature(out, i, clock)
            if dst.exists():
                if read(dst)["signature"] != sig:
                    raise ValueError("预测断点不同")
                continue
            banks, _ = runner.load(i, clock)
            results = ranked(runner, banks, rows)
            if set(results) != {m + "/" + w for m, w in conditions(manifest, i)}:
                raise ValueError("缺少检索条件")
            freeze(dst, dict(signature=sig, results=results))
            print(
                f"STEP 声程对照 · 全国 · {len(list(folder.glob('*.json')))}/{2 * COUNT} · {len(results)} 项", flush=True
            )


def seal(out):
    manifest = read(out / "packet/manifest.json")
    sums = {}
    for i in range(1, COUNT + 1):
        for clock in CLOCKS:
            dst = out / "predictions" / f"{i:02}-{clock}.json"
            row = read(dst)
            if row["signature"] != signature(out, i, clock) or set(row["results"]) != {
                m + "/" + w for m, w in conditions(manifest, i)
            }:
                raise ValueError("对应输入、代码或实验组合不符")
            sums[dst.name] = sha256(dst)
    save_once(out / "checksums.json", sums)


def previous_result(real, paired, method, wave, clock, i):
    if method not in ("power", "carrier") or wave == "dense":
        return None
    prior = "v1" if method == "power" else "carrier-path"
    if wave == "knots":
        rows = paired["results"][prior][clock]["clean"]["rows"]
        return next(row for row in rows if row["site"] == i)
    return real[prior]["subsets"]["center"][clock]["rows"][i - 1]


def summarize(rows, n):
    if len(rows) != n or len({v["site"] for v in rows}) != n:
        raise ValueError("分母或重复站点错误")
    summary = dict(n=len(rows))
    for key in ("near", "both", "joint", "accepted", "wrong_pass"):
        summary[key] = None if rows[0][key] is None else sum(x[key] for x in rows)
    if rows[0]["both"] is not None:
        summary["kept"] = [sum(x["kept"][j] for x in rows) for j in range(3)]
        summary["lost_with_both"] = sum(x["both"] and not x["near"] for x in rows)
        summary["tied"] = sum(x["tied"] for x in rows)
    return summary


def score(out, source):
    seal(out)
    key = read(out / "truth.json")
    manifest = read(out / "packet/manifest.json")
    if (
        key["packet"] != sha256(out / "packet/manifest.json")
        or set(key["clips"]) != set(manifest["entries"])
        or len(key["refs"]) != COUNT
        or len(key["clips"]) != 2 * N
    ):
        raise ValueError("模拟输入与复核表不符")
    _, paired = roots(source)
    if paired["packet"] != manifest["previous"] or sha256(source / "paired/seal.json") != paired["seal"]:
        raise ValueError("前轮模拟来源不符")
    real = {"v1": read(source / "metrics.json"), "carrier-path": read(source / "carrier-path/metrics.json")}
    seen = 0
    metrics = {}
    profiles = [(m, w) for m in PROFILES for w in variants(m, True)]
    for clock in CLOCKS:
        table = {m + "/" + w: [] for m, w in profiles}
        for i in range(1, COUNT + 1):
            pred = read(out / "predictions" / f"{i:02}-{clock}.json")["results"]
            expected = [
                key["clips"][f"event_{n:03}"]["code"] for n in (2 * i - 1, 2 * i) if f"event_{n:03}" in key["clips"]
            ]
            for m, w in conditions(manifest, i):
                tag = m + "/" + w
                p = pred[tag]
                top = next(iter(p["top"]), None)
                distance = None if not top else float(haversine_m(*key["refs"][i - 1], top["lat"], top["lon"]))
                row = grade(p, distance, expected, clock, w)
                old = previous_result(real, paired, m, w, clock, i)
                if old is not None:
                    if (
                        (old["error_m"] is None) != (distance is None)
                        or (
                            distance is not None and not math.isclose(distance, old["error_m"], abs_tol=0.01, rel_tol=0)
                        )
                        or old["accepted"] != row["accepted"]
                        or (w == "knots" and old["joint"] != row["joint"])
                    ):
                        raise ValueError(f"原对照结果不符 {m} {w} {clock} {i}")
                    seen += 1
                if row["both"] is not None:
                    if len(expected) != 2 or len(p["seeds"]) > 3:
                        raise ValueError("验证阶段不完整")
                    kept = [token(expected) in s["pairs"] for s in p["seeds"]]
                    row.update(kept=kept + [False] * (3 - len(kept)), tied=any(s["ties"] > 1 for s in p["seeds"]))
                    if row["both"] and not all(row["kept"]):
                        raise ValueError("最终航班与候选集矛盾")
                table[tag].append(dict(site=i, **row))
        metrics[clock] = {}
        for tag, rows in table.items():
            summary = summarize(rows, COUNT if tag.endswith("/original") else N)
            metrics[clock][tag] = dict(summary=summary, rows=rows)
            print("STEP 声程复核", clock, tag, summary, flush=True)
    if seen != 4 * (COUNT + N):
        raise ValueError("重放核对数量错误")
    err = [r["relative_rms"] for r in key["clips"].values()]
    report = dict(
        schema="dopgeo.path-replay/1",
        parent=paired["seal"],
        packet=key["packet"],
        prior_matches=seen,
        seals=sha256(out / "checksums.json"),
        delta_rms_median=float(np.median(err)),
        delta_rms_max=max(err),
        results=metrics,
    )
    save_once(out / "metrics.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "predict", "seal", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prior", type=Path, default=Path("/content/matched"))
    p.add_argument("--terrain", type=Path, default=Path("/content/terrain"))
    p.add_argument("--source", type=Path, default=Path("results/regional/newfield"))
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.root, a.out, a.terrain, a.source)
    elif a.action == "predict":
        predict(a.root, a.out, a.terrain, a.prior, a.part, a.parts)
    elif a.action == "seal":
        seal(a.out)
    else:
        score(a.out, a.source)
