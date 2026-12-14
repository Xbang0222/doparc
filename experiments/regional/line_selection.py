"""Exploratory Vireo replay. Rank every clip by the internal waveform alone.

Do not read the reference table, flight archive, prior votes or previous results
until all per-recorder selections have been frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from dopgeo.joint import Settings
from dopgeo.spectral import audio_frames
from dopgeo.tones import survey
from experiments.regional.common import prepare, save_once, sha256
from experiments.regional.vireo_select import CREDIT, reference


def one(item):
    folder, row = item
    source = Path(row["member"])
    site = (source.parts[-3].split()[0], source.parent.name[-1])
    when = datetime.strptime(source.stem, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    x = np.load(folder / "clips" / (str(row["offset"]) + ".npy"), allow_pickle=False)
    if hashlib.sha256(x.tobytes()).hexdigest() != row["sha256"] or len(x) != 240000:
        raise ValueError("源波形与已登记摘要不一致")
    cfg = Settings(delay_max_s=0, c=340.0, max_range_m=25000.0)
    train, _ = audio_frames("screen", x, 8000, cfg)
    _, descriptor = survey(train, c=cfg.c)[0]
    return dict(site=site, epoch=when, offset=row["offset"], waveform_sha256=row["sha256"], **descriptor)


def build(raw, dest, workers):
    groups = defaultdict(list)
    records = json.loads((raw / "inventory.json").read_bytes())
    included = [r for r in records if r["status"] == "complete"]
    dest.mkdir(exist_ok=True, parents=True)
    descriptors = dest / "private-lines.json"
    if not descriptors.is_file():
        all_rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, r in enumerate(pool.map(one, ((raw, r) for r in included), chunksize=3), 1):
                all_rows.append(r)
                if i % 25 == 0:
                    print(f"STEP 过飞曲线筛查 · {i}/{len(included)}", flush=True)
        save_once(descriptors, all_rows)
    rows = json.loads(descriptors.read_bytes())
    if [r["waveform_sha256"] for r in rows] != [r["sha256"] for r in included]:
        raise ValueError("筛选结果与录音不一致")
    for row in rows:
        groups[tuple(row["site"])].append(row)
    if len(groups) != 18 or min(map(len, groups.values())) < 4:
        raise ValueError("缺少站点或独立录音")
    top = []
    for key in sorted(groups):
        picks = []
        for r in sorted(groups[key], key=lambda r: (-r["curve_quality"], -r["quality"], r["epoch"])):
            if all(abs(r["epoch"] - v["epoch"]) >= 120 for v in picks):
                picks.append(r)
            if len(picks) == 4:
                break
        if len(picks) != 4:
            raise ValueError("站点缺少四段不重叠的录音")
        top.append(picks)
    pairs = [sorted(p[i : i + 2], key=lambda r: r["epoch"]) for i in (0, 2) for p in top]
    save_once(dest / "chosen.json", pairs)
    print("STEP 已固定每站四段录音 · 共", len(pairs), "对", flush=True)
    refs = reference(raw)

    def entry(r):
        x = np.load(raw / "clips" / (str(r["offset"]) + ".npy"), allow_pickle=False)
        digest = hashlib.sha256(x.tobytes()).hexdigest()
        if digest != r["waveform_sha256"]:
            raise ValueError("筛查后波形变化")
        return (
            refs[tuple(r["site"])],
            r["epoch"],
            x,
            dict(
                waveform_sha256=digest,
                detected=r["curve_quality"] >= 2.0,
                curve_quality=r["curve_quality"],
                continuity=r["continuity"],
                fall=r["fall"],
                harmonic_fraction=r["harmonic_fraction"],
            ),
        )

    counts = {str(q): sum(r["curve_quality"] >= q for r in rows) for q in (1, 2, 3, 4)}
    prepare(
        dest,
        [[entry(a), entry(b)] for a, b in pairs],
        credits=CREDIT,
        extra=dict(
            inventory=len(records),
            complete=len(rows),
            algorithm="training centre only, two descending paths, robust straight pass",
            thresholds=counts,
            threshold=2.0,
            labels_available=False,
            selection_sha256=sha256(dest / "chosen.json"),
        ),
    )
    print("STEP 每档达标片段数", counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    build(a.raw, a.dest, a.workers)
