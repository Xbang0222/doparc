"""Paired factorial check of motion assumptions, at known public reference sites."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from experiments.regional.common import save_once, sha256
from experiments.regional.park_injection import PLAN, options, read, select
from experiments.regional.template_audit import SR, compare, inputs, lookup, observe, rank
from experiments.us50.injection import emit, normalize, surrogate

CONDITIONS = tuple(product((5, 15), (340, 343), (False, True)))


def name(level, c, changing):
    return f"minus{level}_{c}_" + ("varying" if changing else "fixed")


def job(data):
    root, idx, own, point, templates, baseline = data
    noisy = []
    signals = []
    banks = [Bank.load(root / "banks/utc" / f"event_{idx * 2 + j + 1:03}.npz") for j in (0, 1)]
    selected = select(*[[r for r in options(b, point, (0.25, 59.75)) if r["distance"] <= 3000] for b in banks])
    for j, (b, r) in enumerate(zip(banks, selected, strict=True)):
        k = 2 * idx + j
        with np.load(root / "clips" / f"clip_{k:02}.npz", allow_pickle=False) as z:
            x = z["x"]
        if hashlib.sha256(x.tobytes()).hexdigest() != read(root / "source.json")["windows"][idx][j]["original"]:
            raise ValueError("原始背景已改变")
        noisy.append(normalize(surrogate(x, np.random.default_rng(67102 + k))))
        pos = b.xyz(np.array([r["index"]]), *point)[0]
        tr = b.track(r["index"])
        examples = {
            (c, d): emit(tr, b.epoch, pos, 60 * SR, SR, 160 + 20 * ((k + 1) % 5), drift=d, sound_speed=c)[0]
            for c, d in product((340, 343), (False, True))
        }
        if not np.array_equal(examples[340, False], baseline[j]):
            raise ValueError("基准声音不一致")
        signals.append(examples)
    result = {}
    for level, c, changing in CONDITIONS:
        spectra = []
        for background, a in zip(noisy, signals, strict=True):
            y = background.copy()
            y[67 * SR : 127 * SR] += a[c, changing] * 10 ** (-level / 20)
            spectra.append(observe(y))
        answers = [
            compare(*[lookup(s, e["arrival"]) for s, e in zip(spectra, candidate, strict=True)])["shared"]
            for candidate in templates
        ]
        result[name(level, c, changing)] = dict(
            site=idx + 1,
            shift_s=answers[own]["shift"],
            hold_rank=rank(answers, own, "check"),
            fit_rank=rank(answers, own, "fit"),
            both=answers[own]["both"],
            other=sum(x["both"] for j, x in enumerate(answers) if j != own),
        )
    return result


def run(root, terrain, original, out, workers):
    prior = read(original)
    sites, templates, signals = inputs(root, terrain)
    refs = np.asarray(read(root / "key/reference.json")[:16])
    points = np.column_stack((refs, Terrain(str(terrain), 10).elevation(*refs.T) + PLAN.observer_height))
    if prior["source_sha256"] != sha256(root / "source.json") or prior["eligible"] != len(sites):
        raise ValueError("实验条件与上一轮不同")
    baseline = prior["results"]["injected"]["arrival"]["shared"]["rows"]
    jobs = [(root, i, k, points[i], templates, signals[k]) for k, i in enumerate(sites)]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, value in enumerate(pool.map(job, jobs)):
            old = value[name(5, 340, False)]
            if any(old[a] != baseline[k][a] for a in ("site", "shift_s", "hold_rank", "fit_rank", "both")):
                raise ValueError("基准条件未能逐一重现")
            results.append(value)
            print(f"STEP 转速与声速 · {len(results)}/{len(jobs)}", flush=True)
    doc = dict(
        schema="dopgeo.sensitivity/1",
        simulated=True,
        sites=len(sites),
        known_locations=True,
        parent_sha256=sha256(original),
        replayed=len(results),
        offset_s=7,
        methods=[],
    )
    for level, c, changing in CONDITIONS:
        rows = [v[name(level, c, changing)] for v in results]
        summary = dict(
            n=len(rows),
            fit=sum(x["fit_rank"] == 1 for x in rows),
            hold=sum(x["hold_rank"] == 1 for x in rows),
            timing=sum(abs(x["shift_s"] - 7) <= 1 for x in rows),
            both=sum(x["both"] for x in rows),
            wrong_both=sum(x["other"] for x in rows),
            alternatives=len(rows) * (len(rows) - 1),
        )
        doc["methods"].append(dict(snr_db=-level, sound_speed=c, varying=changing, rows=rows, summary=summary))
        print("STEP", name(level, c, changing), summary, flush=True)
    save_once(out, doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("root", "terrain", "original", "out"):
        p.add_argument(x, type=Path)
    p.add_argument("--workers", default=6, type=int, choices=range(1, 9))
    a = p.parse_args()
    run(a.root, a.terrain, a.original, a.out, a.workers)
