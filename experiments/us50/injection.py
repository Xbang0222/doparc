"""Matched-scene positive and negative controls. Never independent field estimates.

Supply the real geometry only to the emitter and the post-hoc single-track
diagnostic. The ordinary ranker still sees every eligible flight in the US.
Changing the waveform alone holds duration, time and search volume constant.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dopgeo.backend import CPU, resolve
from dopgeo.joint import Settings
from dopgeo.retrieval.search import SearchPlan, check_power, evaluate, prepare_grid, retrieve
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import Bank
from dopgeo.spectral import AudioEvent, audio_frames
from experiments.us50.cache import date
from experiments.us50.predict import freeze
from experiments.us50.score import make_grader

SEED = 91705
NULLS = 5
MODES = ("real", "reversed", "random_phase", "clean", "snr_minus5", "snr_minus15", "snr_minus30", "drift")


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    scale = np.sqrt(np.mean(x * x))
    if not np.isfinite(scale) or scale <= 1.0e-12:
        raise ValueError("静音或无效波形")
    return x / scale


def surrogate(x, rng):
    """Preserve magnitudes, length, DC and (for even lengths) Nyquist exactly up to rounding."""
    spec = np.fft.rfft(x)
    last = len(spec) - int(len(x) % 2 == 0)
    spec[1:last] *= np.exp(2j * np.pi * rng.random(last - 1))
    return np.fft.irfft(spec, n=len(x))


def emit(track, epoch, xyz, n, sr, hz, *, drift=False, sound_speed=None):
    # Invert emission time + geometric path delay directly, independent of the
    # retrieval code and recorded velocities. No extrapolated power outside support.
    t = track.t - epoch
    distance = np.linalg.norm(track.P - xyz, axis=1)
    if sound_speed is None:
        sound_speed = 343.0 if drift else 340.0
    if not np.isfinite(sound_speed) or sound_speed <= 0:
        raise ValueError("模拟声速必须是有限正数")
    arrival = t + distance / sound_speed
    if not np.all(np.diff(arrival) > 0):
        raise ValueError("到达时刻不单调")
    clock = np.arange(n, dtype=float) / sr
    valid = (clock >= arrival[0]) & (clock <= arrival[-1])
    te = np.interp(clock, arrival, t)
    dt = te - te[0]
    cycles = hz * dt
    if drift:
        # A specified 4% end-to-end linear RPM increase plus small periodic modulation.
        span = max(1.0, float(dt[-1]))
        cycles += hz * (0.02 * dt * (dt / span - 1) + 0.003 * 3 / (2 * np.pi) * np.sin(2 * np.pi * dt / 3))
    phi = 2 * np.pi * cycles
    wave = np.sin(phi) + 0.5 * np.sin(2 * phi + 0.7) + 0.2 * np.sin(3 * phi + 0.4)
    wave *= valid / np.maximum(20.0, np.interp(te, t, distance))
    return normalize(wave), float(valid.mean())


def oracle(bank, index, xyz, frames, cfg, plan):
    pos = xyz[None, :]
    power, pitch = evaluate(bank, frames, np.array([index]), pos, cfg, plan, CPU)
    if not np.isfinite(power[0]):
        return None
    event = AudioEvent("test", bank.epoch, "", bank.track(index), *frames)
    check = check_power(event, pos, pitch[0], power[0], cfg, plan)
    return {k: v for k, v in check.items() if k != "track"}


def probe(bank, source, case, point, number, cfg, plan, days, *, transform="brightness"):
    with np.load(source) as data:
        x, sr = data["x"], int(data["sr"])
    df = pd.read_parquet(days / (date(bank.epoch) + "_aircraft.parquet"), columns=["icao", "reg"])
    codes = df.loc[df.reg == case.split("_")[0], "icao"].to_numpy()
    ids = np.flatnonzero(np.isin(bank.code, codes))
    row = dict(clip=number, in_bank=bool(len(ids)), eligible=False)
    base = audio_frames("clip", x, sr, cfg, transform=transform)
    for ix in ids:
        xyz = bank.xyz(np.array([ix]), *point)[0]
        real = oracle(bank, ix, xyz, base, cfg, plan)
        if real is not None:
            break
    else:
        return row, {}
    rng = np.random.default_rng(SEED + number)
    freq = 160 + 20 * (number % 5)
    signal, fraction = emit(bank.track(ix), bank.epoch, xyz, len(x), sr, freq)
    drifting, _ = emit(bank.track(ix), bank.epoch, xyz, len(x), sr, freq, drift=True)
    noise = normalize(surrogate(x, rng))
    waves = dict(
        reversed=x[::-1],
        random_phase=noise,
        clean=signal,
        snr_minus5=noise + signal * 10 ** (-5 / 20),
        snr_minus15=noise + signal * 10 ** (-15 / 20),
        snr_minus30=noise + signal * 10 ** (-30 / 20),
        drift=noise + drifting * 10 ** (-15 / 20),
    )
    frames = {"real": base}
    metrics = {"real": real}
    for mode, wave in waves.items():
        frames[mode] = audio_frames("clip", wave, sr, cfg, transform=transform)
        metrics[mode] = oracle(bank, ix, xyz, frames[mode], cfg, plan)
    nulls = [metrics["random_phase"]]
    for _ in range(NULLS - 1):
        f = audio_frames("clip", surrogate(x, rng), sr, cfg, transform=transform)
        nulls.append(oracle(bank, ix, xyz, f, cfg, plan))
    row.update(
        eligible=True,
        coverage=fraction,
        nominal_hz=freq,
        metrics=metrics,
        null_supported=sum(t["supported"] for t in nulls),
        original_beats_all_phase_controls=all(real["holdout_excess_db"] > r["holdout_excess_db"] for r in nulls),
    )
    return row, frames


def retention(history, banks, names, days):
    """Which real track combinations survived? Read after ranking, never change the seeds."""
    labels = []
    for bank, key in zip(banks, names, strict=True):
        df = pd.read_parquet(days / (date(bank.epoch) + "_aircraft.parquet"), columns=["icao", "reg"])
        labels.append(np.isin(bank.code, df.loc[df.reg == key.split("_")[0], "icao"].to_numpy()))

    def matches(rank):
        return np.logical_and.reduce([v[i] for v, i in zip(labels, rank.ids, strict=True)])

    result = []
    for stage, rank, seeds in history:
        correct = matches(rank)
        right = rank.scores[correct]
        best = float(rank.scores.max())
        result.append(
            dict(
                stage=stage,
                scored=len(rank),
                correct=bool(len(right)),
                correct_survives=bool(matches(seeds).any()),
                tied_best=int(np.count_nonzero(rank.scores == best)),
                above_best_correct=int(np.count_nonzero(rank.scores > right.max())) if len(right) else None,
            )
        )
    return result


def summarize(clips, groups):
    eligible = [r for r in clips if r["eligible"]]
    both = [r for r in groups if r["paired"]]
    summaries = {}
    for mode in MODES:
        rows = [r["tests"][mode] for r in both]
        hits = [r for r in rows if r["error_m"] is not None and r["error_m"] <= 1000]
        joint = [r for r in hits if r["matched"] == 2]
        summaries[mode] = dict(
            clips=len(eligible),
            at_reference=sum(r["metrics"][mode]["supported"] for r in eligible),
            pairs=len(rows),
            both=sum(r["matched"] == 2 for r in rows),
            within_1km=len(hits),
            within_250m=sum(r["error_m"] <= 250 for r in hits),
            joint=len(joint),
            accepted=sum(r["accepted"] for r in rows),
            wrong_pass=sum(r["accepted"] and (r not in joint or mode in {"random_phase", "reversed"}) for r in rows),
        )
    return dict(
        total_clips=len(clips),
        in_bank=sum(r["in_bank"] for r in clips),
        eligible=len(eligible),
        all_pairs=len(groups),
        same_site=sum(r["same"] for r in groups),
        paired=len(both),
        null_trials=len(eligible) * NULLS,
        null_supported=sum(r["null_supported"] for r in eligible),
        beats_all=sum(r["original_beats_all_phase_controls"] for r in eligible),
        modes=summaries,
    )


def run(root, out, transform="brightness", *, part=0, parts=1, merge=False):
    out.mkdir(exist_ok=True, parents=True)
    one, queries, mapping, _ = make_grader(root / "blinded", root / "key.csv", root / "days")
    with (root / "key.csv").open() as f:
        points = {r["case"]: (float(r["observer_lat"]), float(r["observer_lon"])) for r in csv.DictReader(f)}
    coarse, fine = Terrain(str(root / "terrain"), 7), Terrain(str(root / "terrain"), 10)
    cfg = Settings(c=340, max_range_m=25000, delay_max_s=0)
    plan = SearchPlan()
    gpu = resolve("gpu")
    clips = []
    groups = []
    digest = hashlib.sha256(Path(__file__).read_bytes() + transform.encode()).hexdigest()
    for num, (names, pair) in enumerate(zip(mapping["pairs"], queries, strict=True), 1):
        if not merge and (num - 1) % parts != part:
            continue
        dest = out / f"scene{num:02}.json"
        locations = [points[k] for k in names]
        if not dest.exists() and not merge:
            banks = []
            views = []
            rows = []
            for j, (k, loc, q) in enumerate(zip(names, locations, pair, strict=True)):
                file = q["name"] + ".npz"
                bank = Bank.load(root / "banks/utc" / file)
                if abs(q["epoch"] - bank.epoch) > 1.0e-6:
                    raise ValueError("非原时钟")
                height = float(fine.elevation(*map(np.atleast_1d, loc))[0]) + plan.observer_height
                item, v = probe(
                    bank,
                    root / "blinded/utc" / file,
                    k,
                    (*loc, height),
                    2 * num - 1 + j,
                    cfg,
                    plan,
                    root / "days",
                    transform=transform,
                )
                banks.append(bank)
                views.append(v)
                rows.append(item)
            same = locations[0] == locations[1]
            paired = same and all(views)
            scores = {}
            if paired:
                grid = prepare_grid(banks, [v["real"] for v in views], coarse, cfg, plan, backend=gpu)
                for mode in MODES:
                    # Keep the ranks unchanged. Consult the answer key only after the decision.
                    history = []
                    pred = retrieve(
                        banks,
                        [v[mode] for v in views],
                        coarse,
                        fine,
                        cfg=cfg,
                        plan=plan,
                        backend=gpu,
                        prepared=grid,
                        on_stage=lambda s, r, k, saved=history: saved.append((s, r, k)),
                    )
                    scores[mode] = one(pred, num)
                    scores[mode]["stages"] = retention(history, banks, names, root / "days")
                    scores[mode]["train_max"] = pred["ranked"][0]["score"] if pred["ranked"] else None
                    scores[mode]["reference_score"] = float(
                        np.mean(np.log1p([row["metrics"][mode]["train_db"] for row in rows]))
                    )
                    del history
                    print(f"STEP 同场景替换声音 · {num}/20 · {mode} · 航班匹配 {scores[mode]['matched']}/2", flush=True)
            freeze(dest, dict(script=digest, clips=rows, group=dict(pair=num, same=same, paired=paired, tests=scores)))
        data = json.loads(dest.read_bytes())
        if data["script"] != digest:
            raise ValueError("上次运行的代码有变化，请使用新目录")
        clips.extend(data["clips"])
        groups.append(data["group"])
    if parts > 1 and not merge:
        return
    summary = summarize(clips, groups)
    freeze(
        out / "metrics.json",
        dict(
            dataset="10.5281/zenodo.24075029",
            seed=SEED,
            nulls=NULLS,
            diagnostic=True,
            simulated_waveforms=True,
            transform=transform,
            script=digest,
            clips=clips,
            groups=groups,
            summary=summary,
        ),
    )
    print("STEP 同场景校准完成", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--transform", choices=("brightness", "softcap", "partials", "adaptive", "uncapped"), default="brightness"
    )
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--merge", action="store_true")
    a = parser.parse_args()
    if not 0 <= a.part < a.parts:
        parser.error("无效分片")
    run(a.root, a.out, a.transform, part=a.part, parts=a.parts, merge=a.merge)
