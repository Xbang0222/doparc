"""After sealing the 30s blind results, compare published passes inside each parent and cut."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.field.audit_field import PASSES_SHA256, category, external
from experiments.forest.prepare_forest import recordings
from experiments.regional.common import save_once, sha256


def run(root, catalog):
    fixed = root / "predictions"
    seal = json.loads((fixed / "sha256.json").read_bytes())
    grade = json.loads((fixed / "metrics.json").read_bytes())
    source = json.loads((root / "source.json").read_bytes())
    if (
        grade["seal_sha256"] != sha256(fixed / "sha256.json")
        or seal["source_sha256"] != sha256(root / "source.json")
        or len(seal["entries"]) != 104
        or any(sha256(fixed / k) != v for k, v in seal["entries"].items())
    ):
        raise ValueError("缺少完整的既有盲测记录")
    published = external(catalog, source=None)
    pairs, _ = recordings(root)
    results = {}
    for limit in (3000, 6000, 10000, 15000):
        stats = {k: Counter() for k in ("whole_600s", "cut_30s", "cut_with_clock_padding", "selected_with_detection")}
        seen = 0
        for recordings_pair, windows in zip(pairs, source["windows"], strict=True):
            flags = {k: [] for k in stats}
            for (t, name, *_), meta in zip(recordings_pair, windows, strict=True):
                start = t + meta["start"] / 8000
                passes = published[name]
                seen += bool(passes)

                def selected(a, b, passes=passes, limit=limit):
                    return {ac for at, d, ac in passes if a <= at < b and d <= limit}

                flags["whole_600s"].append(selected(t, t + 600))
                flags["cut_30s"].append(selected(start, start + 30))
                flags["cut_with_clock_padding"].append(selected(start - 30, start + 60))
                flags["selected_with_detection"].append(selected(start, start + 30) if meta["detected"] else set())
            for k, v in flags.items():
                stats[k][category(*v)] += 1
        results[str(limit)] = {k: dict(v) for k, v in stats.items()}
        print("STEP 事后复核", limit, results[str(limit)], flush=True)
    save_once(
        fixed / "coverage.json",
        dict(
            posthoc=True,
            uses_reference=True,
            estimates_audibility=False,
            records_with_published_airborne_observation=seen,
            total_records=2 * len(pairs),
            sealed_sha256=grade["seal_sha256"],
            published_passes_sha256=PASSES_SHA256,
            description="Closest published aircraft observation by slant range (m). Raw UTC and +/-30 s "
                        "sensitivity only. No propagation model. Missing observations are not evidence of silence.",
            by_distance_m=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("catalog", type=Path)
    a = p.parse_args()
    run(a.root, a.catalog)
