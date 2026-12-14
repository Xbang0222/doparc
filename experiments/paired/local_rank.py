"""Frozen protocol adapter. All media handling and ranking live in the application package."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from dopgeo.api import Area, ClockPlan, analyze


def run(path, center, epoch, archive, terrain, method):
    with TemporaryDirectory() as folder:
        report = analyze(
            path,
            folder,
            starts=[datetime.fromtimestamp(epoch, timezone.utc)],
            near=Area(*center),
            clock=ClockPlan(-2, 2, step=1, fine=0.5),
            archive=archive,
            terrain=terrain,
            backend="gpu",
            profile=method,
            recover_short=True,
            save_private=True,
        )
        if report["missing_dates"] or "missing_clock" in report["reasons"]:
            raise ValueError("单段对照缺少航迹或录音时钟")
        target = Path(folder) / "private-ranking.json"
        if target.exists() != (report["search"] is not None):
            raise ValueError("缺少检索结果")
        p = json.loads(target.read_bytes()) if target.exists() else {}
    rank = next(iter(p.get("ranked", [])), None)
    selected = report["selected"]
    return dict(
        status="diagnostic" if rank else "no_coverage" if selected else "not_selected",
        events=selected,
        used=selected,
        point=[rank["lat"], rank["lon"]] if rank else None,
        tracks=[check["track"] for check in p.get("checks", [])],
        offset=-p["ranked_lag_s"] if rank else None,
        passed=p.get("status") == "candidate",
        reported=report["candidate"] is not None,
        checks=sum(c["supported"] for c in p.get("checks", [])),
    )
