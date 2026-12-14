"""Run the same all-US grid for every transformed real recording. No access to labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dopgeo.backend import resolve
from dopgeo.joint import Settings
from dopgeo.retrieval.batch import BatchInput, prefetch
from dopgeo.retrieval.search import SearchPlan, prepare_grid, retrieve
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.trace import TraceFrames
from dopgeo.retrieval.tracks import Bank
from dopgeo.spectral import audio_frames
from experiments.stress.waveforms import TAGS
from experiments.us50.predict import freeze
from experiments.us50.verify_replay import digest


def predict(root, method="v1"):
    terrain, fine = Terrain(str(root / "terrain"), 7), Terrain(str(root / "terrain"), 10)
    cfg = Settings(delay_max_s=0, c=340.0, max_range_m=25000.0)
    plan = SearchPlan()
    backend = resolve("gpu")
    out = root / "stress" / ("predictions" if method == "v1" else method)
    reference = {"v1": "frozen/utc", "coherent": "tonality/clean/utc", "autotrace": "autotrace/clean/utc"}[method]
    out.mkdir(parents=True, exist_ok=True)
    audio = root / "stress/audio"
    hashes = json.loads((audio / "manifest.json").read_bytes())
    queries = json.loads((root / "blinded/utc/queries.json").read_bytes())
    start = perf_counter()

    def read(i):
        banks = []
        frames = {k: [] for k in TAGS}
        for j, item in enumerate(queries[i]):
            name = item["name"]
            bank = Bank.load(root / "banks/utc" / (name + ".npz"))
            if bank.epoch != item["epoch"]:
                raise ValueError("时间不匹配")
            banks.append(bank)
            with np.load(audio / (name + ".npz")) as z:
                for tag in TAGS:
                    samples = z[tag]
                    if hashlib.sha256(samples.tobytes()).hexdigest() != hashes[2 * i + j][tag]:
                        raise ValueError("波形被修改")
                    spectrum = audio_frames(
                        name, samples, 8000, cfg, transform="coherent" if method == "coherent" else "brightness"
                    )
                    frames[tag].append(TraceFrames.automatic(spectrum) if method == "autotrace" else spectrum)
        return BatchInput.load(lambda: (banks, frames["clean"]), plan), frames

    ids = [i for i in range(len(queries)) if not (out / f"{i + 1:02}.json").exists()]
    for i, (item, variants) in prefetch(ids, read):
        grid = prepare_grid(item.banks, item.frames, terrain, cfg, plan, backend=backend, inputs=item.grid)
        result = {}
        for j, tag in enumerate(TAGS, 1):
            result[tag] = retrieve(
                item.banks, variants[tag], terrain, fine, cfg=cfg, plan=plan, backend=backend, prepared=grid
            )
            print(f"STEP 手机音频 · {method} · 第 {i + 1}/{len(queries)} 对 · {tag} · {j}/{len(TAGS)}", flush=True)
        freeze(out / f"{i + 1:02}.json", dict(pair=i + 1, variants=result))
    seal = {}
    for i in range(1, len(queries) + 1):
        path = out / f"{i:02}.json"
        data = json.loads(path.read_bytes())
        baseline = json.loads((root / reference / path.name).read_bytes())["prediction"]
        if (
            data["pair"] != i
            or set(data["variants"]) != set(TAGS)
            or digest(data["variants"]["clean"]) != digest(baseline)
        ):
            raise ValueError(f"第 {i} 对复现与首轮不同")
        seal[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    freeze(out / "sha256.json", seal)
    print(f"STEP 复现无误 · 已冻结 {len(seal) * len(TAGS)} 条 · {perf_counter() - start:.2f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--method", choices=("v1", "coherent", "autotrace"), default="v1")
    a = p.parse_args()
    predict(a.work, a.method)
