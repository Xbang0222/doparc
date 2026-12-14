"""Paired public-park clips. Preselected on licensed files and possible nearby traffic only."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from dopgeo.audio import load_audio
from dopgeo.screening import SR, Detector
from experiments.field.catalog import REVISION, metadata
from experiments.regional.arctic import stats
from experiments.regional.common import prepare, select, sha256
from experiments.regional.xeno import XC_PAIRS, fetch

PUBLIC_PAIRS = (
    ("XC1022078", "XC1022072"),  # 2025-07-26
    ("XC1047654", "XC1047655"),  # 2025-10-12
    ("XC930142", "XC930645"),  # 2024-05-07
    ("XC1001803", "XC1001801"),  # 2025-05-24
    ("XC940528", "XC940535"),  # 2023-06-16
    ("XC898078", "XC898080"),  # 2024-03-04
    ("XC1089594", "XC1089598"),  # 2026-03-19
    ("XC878007", "XC878014"),  # 2024-02-23
    ("XC902664", "XC902707"),  # 2024-04-23
    ("XC1094472", "XC1094466"),  # 2026-03-23
    ("XC1032183", "XC1032182"),  # 2025-08-12
    ("XC878337", "XC878338"),  # 2023-05-20
)


def build(root, model):
    (root / "clips").mkdir(parents=True, exist_ok=True)
    detector = Detector.load(model)
    records = {r["recording_id"]: r for r in metadata(root, "recordings.csv")}
    ids = [v for pair in PUBLIC_PAIRS for v in pair]
    if len(set(ids)) != 24 or set(ids).intersection(v for pair in XC_PAIRS for v in pair):
        raise ValueError("样本重复")

    def one(key):
        row = records[key]
        path = fetch(root, row)
        x, sr = load_audio(str(path))
        if abs(len(x) / sr - float(row["duration_s"])) > 1 or len(x) < 30 * SR or sr != SR:
            raise ValueError("录音与预检时长不符 " + key)
        epoch = datetime.fromisoformat(row["utc_start"].replace("Z", "+00:00")).timestamp()
        point = (float(row["public_latitude"]), float(row["public_longitude"]))
        details = dict(source=key, credit=row["credit"], original_sha256=sha256(path), duration_s=len(x) / sr)
        y, meta = select(x, detector)
        primary = (point, epoch + meta["start"] / sr, y, dict(meta, **details))
        size = 30 * sr
        options = [dict(start=i, **stats(x[i : i + size])) for i in range(0, len(x) - size + 1, size)]
        win = min(options, key=lambda w: (-w["curve_quality"], -w["quality"], w["start"]))
        start = win["start"]
        return primary, (point, epoch + start / sr, x[start : start + size], dict(win, **details))

    with ThreadPoolExecutor(max_workers=3) as pool:
        data = []
        for k, r in enumerate(pool.map(one, ids), 1):
            print(f"STEP 公园录音核验 · {k}/24", flush=True)
            data.append(r)
    pairs = []
    for col in (0, 1):
        pairs.extend([[data[i][col], data[i + 1][col]] for i in range(0, len(ids), 2)])
    if len({p[0][0] for p in pairs}) != 12:
        raise ValueError("地点并非十二个")
    prepare(
        root,
        pairs,
        credits="xeno-canto · CC BY-NC-SA 4.0 · mono 8 kHz excerpts · see individual credits",
        extra=dict(
            index_revision=REVISION,
            files=24,
            sites=12,
            time_precision_s=60,
            conditional=True,
            detector_sha256=sha256(model),
            distinct_days=12,
            selection="Two waveform-only selectors per file",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    build(args.root, args.model)
