"""Secondary sensitivity only. Compare the optional coarse elevation model with the original predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.paired.grade import individual, labels, sealed
from experiments.paired.matched import MODES, inputs, read
from experiments.paired.scorecard import totals
from experiments.regional.common import save_once, sha256


def secondary(root, answer, dataset):
    other = root / "height"
    engine = "dopplerprint"
    journal, pred = sealed(other, dataset, engine)
    folder = root / "paired" / dataset
    original = read(folder / "public/metrics.json")
    if journal["version"] != read(folder / "public/sha256.json")[engine]["version"]:
        raise ValueError("两次测量使用的输入或版本不符")
    jobs = list(inputs(folder / "blind", dataset))
    source, keys = labels(root, dataset, jobs, answer)
    if source != original["source"]:
        raise ValueError("站点不符")
    results = {}
    for mode in MODES:
        rows = [individual(i, r, k) for i, (r, k) in enumerate(zip(pred[mode], keys, strict=True))]
        base = original["results"][mode][engine]["rows"]
        if any(a["events"] != b["events"] for a, b in zip(base, rows, strict=True)):
            raise ValueError("地形不应改变自动检出")
        summary = totals(rows, dataset, mode)
        results[mode] = dict(rows=rows, summary=summary)
        print("STEP 高程对照", dataset, mode, summary, flush=True)
    return dict(parent=sha256(folder / "public/metrics.json"), seal=journal, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("answer", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    path = a.root / "height/dpdata/dem/5070"
    files = {k: sha256(path / ("conus_1000m." + k)) for k in ("json", "u16")}
    save_once(
        a.out,
        dict(
            schema="dopgeo.height/1",
            exploratory=True,
            terrain=files,
            results={k: secondary(a.root, a.answer, k) for k in ("phone", "field")},
        ),
    )
