"""Combine multiple verified anonymous study exports into a standalone offline report."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from dopgeo.reporting.study import SCHEMA, validate, write_report


def assemble(paths):
    groups = []
    credits = []
    initial = None
    for path in paths:
        with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as file:
            data = validate(json.load(file))
        if not groups:
            initial = data.get("initial_pair")
        groups.extend(data["groups"])
        credits.extend(data.get("sources", []))
    combined = dict(schema=SCHEMA, groups=groups, sources=list(dict.fromkeys(credits)))
    if initial and any(x["pair"] == initial for x in groups[0]["cases"]):
        combined["initial_pair"] = initial
    return validate(combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    study = assemble(a.sources)
    write_report(a.out, study)
    total = sum(len(g["cases"]) for g in study["groups"])
    print(f"STEP 共 {len(study['groups'])} 组实验 · {total} 条实验记录")
