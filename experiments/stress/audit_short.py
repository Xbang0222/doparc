"""After scoring, verify UTC, waveform identity and oracle neighbourhood scores for short clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dopgeo.backend import resolve
from dopgeo.joint import Settings
from dopgeo.retrieval.search import SearchPlan, evaluate
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import METERS_PER_DEG, Bank
from dopgeo.spectral import audio_frames
from experiments.us50.cache import date
from experiments.us50.prepare import KEY_MD5, check
from experiments.us50.score import scan


def run(work):
    check(work / "key.csv", KEY_MD5)
    key = pd.read_csv(work / "key.csv").set_index("case")
    cases = json.loads((work / "blinded/key/mapping.json").read_bytes())["pairs"]
    cfg = Settings(delay_max_s=0, c=340, max_range_m=25000)
    plan = SearchPlan()
    gpu = resolve("gpu")
    terrain = Terrain(str(work / "terrain"), 10)
    report = {}
    for n in (10, 20, 30):
        root = work / "short" / str(n)
        sealed = root / "predictions"
        if scan(sealed, paired_only=True) != json.loads((sealed / "sha256.json").read_bytes()):
            raise ValueError("预测记录已改变")
        rows = []
        for i, names in enumerate(cases, 1):
            top = json.loads((sealed / "utc" / f"{i:02}.json").read_bytes())["prediction"]["ranked"][0]
            truth = key.loc[names]
            same = truth.observer_lat.nunique() == 1 and truth.observer_lon.nunique() == 1
            lat, lon = truth.iloc[0].observer_lat, truth.iloc[0].observer_lon
            x, y = np.meshgrid(*(np.arange(-1200, 1201, 50),) * 2)
            la = lat + y.ravel() / METERS_PER_DEG
            lo = lon + x.ravel() / (METERS_PER_DEG * np.cos(np.deg2rad(lat)))
            z = terrain.elevation(la, lo) + 2.0
            peaks = []
            for j, name in enumerate(names):
                file = f"event_{2 * i - 1 + j:02}.npz"
                bank = Bank.load(root / "banks/utc" / file)
                full = Bank.load(work / "banks/utc" / file)
                with np.load(root / "input" / file) as small, np.load(work / "blinded/utc" / file) as orig:
                    sr = int(orig["sr"])
                    start = (len(orig["x"]) - n * sr) // 2
                    if (
                        not np.array_equal(orig["x"][start : start + n * sr], small["x"])
                        or full.epoch + start / sr != bank.epoch
                        or bank.duration != n
                    ):
                        raise ValueError("样本内容或采样时钟不一致")
                    frames = audio_frames("short", small["x"], sr, cfg)
                meta = pd.read_parquet(
                    work / "days" / (date(bank.epoch) + "_aircraft.parquet"), columns=["icao", "reg"]
                )
                codes = meta.loc[meta.reg == name.split("_")[0], "icao"].tolist()
                ids = np.flatnonzero(np.isin(bank.code, codes))
                if same and len(ids) == 1:
                    tr = np.full(len(la), ids[0])
                    power, _ = evaluate(bank, frames, tr, bank.xyz(tr, la, lo, z), cfg, plan, gpu)
                    peaks.append(power)
            valid = len(peaks) == 2 and np.isfinite(peaks).all(axis=0).any()
            gap = None
            if valid:
                scores = np.log1p(np.asarray(peaks)[:, np.isfinite(peaks).all(axis=0)]).mean(axis=0)
                gap = float(scores.max() - top["score"])
            rows.append(dict(pair=i, same_site=bool(same), reference_usable=bool(valid), oracle_minus_winner=gap))
        summary = dict(
            clock_and_samples_identical=40,
            same_site=sum(r["same_site"] for r in rows),
            usable=sum(r["reference_usable"] for r in rows),
            outscored=sum(r["oracle_minus_winner"] is not None and r["oracle_minus_winner"] <= 0 for r in rows),
        )
        print("STEP 短片复核", n, summary, flush=True)
        report[str(n)] = dict(rows=rows, summary=summary)
    (work / "short/audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    run(p.parse_args().work)
