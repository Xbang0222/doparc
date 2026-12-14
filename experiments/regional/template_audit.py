"""Can a site beat other equally time-centred flight templates at a known location?

No location search. The candidates are defined by proximity, not verified
identities. This post-hoc control never feeds any selection or release rule.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from dopgeo.audio import compute_spectrogram
from dopgeo.doppler import modeled_curve
from dopgeo.retrieval.arrival import ratio
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from experiments.regional.common import save_once, sha256
from experiments.regional.park_injection import CFG, PLAN, options, read, select
from experiments.us50.injection import emit, normalize, surrogate

SR = 8000
TIMES = np.arange(0.25, 60, 0.5)
DELAY = np.array(sorted(range(-30, 31), key=lambda x: (abs(x), x)))
STAMPS = TIMES[None, :] + 60 + DELAY[:, None]
CLOCKS = ("fixed", "shared", "transfer")
WAVES = ("real", "phase", "injected")
MOTIONS = ("reported", "arrival")
CHECKS = np.r_[1.0, np.linspace(0.75, 0.94, 24), np.linspace(1.06, 1.25, 24)]


def masks(t):
    # Full 0.5 s frames with an unused 0.5 s between train and validation blocks.
    phase = t % 4
    return (phase >= 0.25) & (phase <= 1.25), (phase >= 2.25) & (phase <= 3.25)


def observe(x):
    if x.shape != (180 * SR,) or not np.isfinite(x).all():
        raise ValueError("期望 180 秒母录音")
    s = compute_spectrogram(x, SR, win_s=0.5, hop_s=0.25, fmin=25, fmax=2600, whiten=False)
    out = np.zeros((len(s.t), len(s.f)), np.float32)
    for keep in masks(s.t):
        db = s.db[:, keep]
        db = db - np.median(db, axis=1, keepdims=True)
        db -= gaussian_filter1d(db, 45 / s.df, axis=0)
        out[keep] = np.minimum(20, gaussian_filter1d(np.clip(db, 0, 30), 2.5 / s.df, axis=0).T)
    return out, float(s.f[0]), s.df


def indices(mask):
    if not np.all(mask.sum(axis=1) == 45):
        raise ValueError("每次偏移应有 45 个不重叠的频谱帧")
    q = np.nonzero(mask)[1].reshape(len(DELAY), -1)
    target = (np.take_along_axis(STAMPS, q, axis=1) * 4 - 1).astype(np.int32)
    return q, target


TRAIN, HOLD = map(indices, masks(STAMPS))


def lookup(obs, relative):
    """Independent per-delay pitch search, followed by evaluation at a locked pitch."""
    power, lo, step = obs
    allowed = PLAN.freqs
    bins = np.rint((relative[:, None] * allowed[None, :] - lo) / step).astype(np.int32)
    # This diagnostic is restricted to slow, close passes. Never wrap out-of-band indices.
    if bins.min() < 0 or bins.max() >= power.shape[1]:
        raise ValueError("多普勒曲线超出观测带宽")
    q, j = TRAIN
    score = np.empty((len(q), len(allowed)))
    for i in range(0, len(q), 6):
        block = slice(i, i + 6)
        score[block] = power[j[block, :, None], bins[q[block]]].mean(axis=1, dtype=float)
    k = score.argmax(axis=1)
    fit = score[np.arange(len(k)), k]
    hz = allowed[k]
    q, j = HOLD
    b = np.rint((relative[q, None] * hz[:, None, None] * CHECKS - lo) / step).astype(np.int32)
    if b.min() < 0 or b.max() >= power.shape[1]:
        raise ValueError("对照音调超出频段")
    energy = power[j[:, :, None], b].mean(axis=1, dtype=float)
    excess = energy[:, 0] - np.median(energy[:, 1:], axis=1)
    contrast = excess / np.maximum(0.1, np.std(energy[:, 1:], axis=1))
    return np.log1p(fit), np.log1p(energy[:, 0]), (excess >= 1) & (contrast >= 2.5)


def compare(a, b):
    x, y = a[0], b[0]
    out = {}
    for key, idx in (("fixed", 0), ("shared", (x + y).argmax()), ("transfer", x.argmax())):
        out[key] = dict(
            shift=int(DELAY[idx]),
            fit=float((x[idx] + y[idx]) / 2),
            check=float(b[1][idx] if key == "transfer" else (a[1][idx] + b[1][idx]) / 2),
            both=bool(a[2][idx] and b[2][idx]),
            second=bool(b[2][idx]),
        )
    return out


def rank(row, i, k):
    # Strict wins only. A tie cannot be credited to the correct site.
    return 1 + sum(r[k] >= row[i][k] for j, r in enumerate(row) if j != i)


def task(job):
    root, i, templates, clean = job
    waves = []
    for j in (0, 1):
        k = 2 * i + j
        with np.load(root / "clips" / f"clip_{k:02}.npz", allow_pickle=False) as z:
            x = z["x"]
        with np.load(root / "input" / f"event_{k + 1:03}.npz", allow_pickle=False) as z:
            if not np.array_equal(x[60 * SR : 120 * SR], z["x"]):
                raise ValueError("居中录音不匹配")
        if hashlib.sha256(x.tobytes()).hexdigest() != read(root / "source.json")["windows"][i][j]["original"]:
            raise ValueError("母录音摘要不匹配")
        phase = normalize(surrogate(x, np.random.default_rng(67102 + k)))
        added = phase.copy()
        added[67 * SR : 127 * SR] += clean[j] * 10 ** (-5 / 20)
        waves.append(dict(real=x, phase=phase, injected=added))
    result = {}
    for name in WAVES:
        observations = [observe(w[name]) for w in waves]
        for motion in MOTIONS:
            scores = []
            for pair in templates:
                a, b = [lookup(obs, e[motion]) for obs, e in zip(observations, pair, strict=True)]
                scores.append(compare(a, b))
            result[name, motion] = scores
    return result


def inputs(root, terrain):
    refs = np.asarray(read(root / "key/reference.json")[:16])
    points = np.column_stack((refs, Terrain(str(terrain), 10).elevation(*refs.T) + PLAN.observer_height))
    source = read(root / "source.json")
    queries = read(root / "input/queries.json")
    if source["inputs_sha256"] != sha256(root / "input/queries.json") or len(queries) != 32 or len(refs) != 16:
        raise ValueError("匿名输入目录不匹配")
    evidence = read(root / "predictions/reference-check.json")
    if evidence["seal_sha256"] != sha256(root / "predictions/sha256.json"):
        raise ValueError("未封存的参考点诊断")
    sites, templates, signals = [], [], []
    for i, point in enumerate(points):
        pair = [Bank.load(root / "banks/utc" / (q["name"] + ".npz")) for q in queries[i]]
        candidates = [[x for x in options(b, point, (0.25, 59.75)) if x["distance"] <= 3000] for b in pair]
        if not any(x["code"] != y["code"] for x in candidates[0] for y in candidates[1]):
            continue
        selected = select(*candidates)
        curves = []
        clean = []
        for j, (b, r) in enumerate(zip(pair, selected, strict=True)):
            if b.epoch != queries[i][j]["epoch"] or b.duration != 60:
                raise ValueError("时钟不一致")
            tr = b.track(r["index"])
            pos = b.xyz(np.array([r["index"]]), *point)[0]
            t = b.epoch + TIMES
            curves.append(
                dict(
                    reported=modeled_curve(t, tr.t, tr.P, tr.V, pos, 1.0, CFG.c)[0], arrival=ratio(t, tr, pos, CFG.c)[0]
                )
            )
            wave, _ = emit(tr, b.epoch, pos, 60 * SR, SR, 160 + 20 * ((2 * i + j + 1) % 5))
            clean.append(wave)
        sites.append(i)
        templates.append(curves)
        signals.append(clean)
    if len(sites) != evidence["subsets"]["center"]["utc"]["summary"]["near_3km"] or len(sites) < 2:
        raise ValueError("与主实验覆盖诊断不一致")
    return sites, templates, signals


def summarize(outputs, sites):
    result = {}
    for wave in WAVES:
        result[wave] = {}
        for motion in MOTIONS:
            result[wave][motion] = {}
            for clock in CLOCKS:
                rows = []
                for i, trial in enumerate(outputs):
                    vals = [s[clock] for s in trial[wave, motion]]
                    other = [v for j, v in enumerate(vals) if j != i]
                    rows.append(
                        dict(
                            site=sites[i] + 1,
                            fit_rank=rank(vals, i, "fit"),
                            hold_rank=rank(vals, i, "check"),
                            shift_s=vals[i]["shift"],
                            both=vals[i]["both"],
                            second=vals[i]["second"],
                            cross_both=sum(v["both"] for v in other),
                            cross_second=sum(v["second"] for v in other),
                        )
                    )
                stats = dict(
                    n=len(rows),
                    fit_first=sum(r["fit_rank"] == 1 for r in rows),
                    hold_first=sum(r["hold_rank"] == 1 for r in rows),
                    wrong_pairs=len(rows) * (len(rows) - 1),
                    both=sum(r["both"] for r in rows),
                    wrong_both=sum(r["cross_both"] for r in rows),
                    second=sum(r["second"] for r in rows),
                    wrong_second=sum(r["cross_second"] for r in rows),
                    shift_within_1s=sum(abs(r["shift_s"] - 7) <= 1 for r in rows) if wave == "injected" else None,
                )
                result[wave][motion][clock] = dict(rows=rows, summary=stats)
                print("STEP", wave, motion, clock, stats, flush=True)
    return result


def run(root, terrain, out, workers):
    sites, templates, signals = inputs(root, terrain)
    jobs = [(root, i, templates, clean) for i, clean in zip(sites, signals, strict=True)]
    outputs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, values in enumerate(pool.map(task, jobs), 1):
            outputs.append(values)
            print(f"STEP 交换航迹 · {j}/{len(jobs)}", flush=True)
    save_once(
        out,
        dict(
            schema="dopgeo.template-audit/1",
            posthoc=True,
            locations_known=True,
            labeled_aircraft=False,
            sites=16,
            eligible=len(sites),
            source_sha256=sha256(root / "source.json"),
            seal=sha256(root / "predictions/sha256.json"),
            code=sha256(Path(__file__)),
            results=summarize(outputs, sites),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("terrain", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    a = p.parse_args()
    run(a.root, a.terrain, a.out, a.workers)
