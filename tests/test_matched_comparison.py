"""Matched comparisons must retain refusals, validate sealed inputs and distinguish unknown IDs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.paired import matched, scorecard
from experiments.paired.grade import individual
from experiments.paired.provenance import V1_ADAPTER, V1_INTERNAL, V1_RUNNER, compatible, core_digest


def external():
    return dict(
        status="inconclusive",
        start={"nominal": 70, "lo": 68, "hi": 72},
        terrain="DEM 10",
        area=dict(radius_km=4),
        tracks_considered=2,
        location=dict(lat=0, lon=1),
        events_found=2,
        events_used=1,
        clock=None,
        aircraft=[dict(icao24="123abc"), dict(icao24="")],
        decoy=False,
        cells_scored=42,
    )


def test_no_empty_id_and_no_treating_missing_input_as_refusal():
    doc = external()
    r = matched.unbox(doc, True, 70)
    assert r["tracks"] == ["123abc"] and r["unexplained"] == 1 and not r["passed"]
    with pytest.raises(ValueError, match="时间"):
        matched.unbox(doc, True, 74)
    with pytest.raises(ValueError, match="区域"):
        matched.unbox(dict(doc, area=dict(radius_km=5)), True, 70)
    with pytest.raises(RuntimeError):
        matched.unbox(dict(doc, status="needs_input", message="file missing"), False, 70)
    declined = dict(
        doc, status="needs_input", message="Searched the whole country: provide a hint", location=None, aircraft=[]
    )
    assert matched.unbox(declined, False, 70)["point"] is None
    with pytest.raises(RuntimeError):
        matched.unbox(declined, True, 70)
    with pytest.raises(ValueError):
        matched.verify(dict(r, point=None))


def test_all_planned_queries_and_wrong_clock_stay_in_denominator():
    label = ((0, 1), ["N1"], {"123abc": "N1", "abcd00": "N2"})
    match = matched.unbox(external(), True, 70)
    rows = [
        individual(i, trial, label)
        for i, trial in enumerate(
            [
                match,
                dict(match, passed=True, tracks=["123abc", "abcd00"]),
                dict(match, point=None, tracks=[], reported=False),
            ]
        )
    ]
    assert rows[1]["contains"] and not rows[1]["exact"]
    counts = scorecard.totals(rows, "single", "utc")
    assert (counts["n"], counts["positioned"], counts["primary"], counts["correct_tracks"]) == (3, 2, 2, 1)
    wrong = scorecard.totals(rows, "single", "control")
    assert wrong["wrong_pass"] == 1 and wrong["primary"] == wrong["accepted_hit"] == 0
    assert scorecard.totals(rows, "phone", "utc")["primary"] == 1
    with pytest.raises(ValueError):
        scorecard.totals(rows[::-1], "single", "utc")
    with pytest.raises(ValueError):
        scorecard.totals([*rows[:2], dict(rows[-1], passed=True)], "single", "utc")


def test_legacy_is_read_only_and_specific_to_engine_and_dataset(tmp_path):
    source = tmp_path / "core.py"
    source.write_text("first")
    a = core_digest(tmp_path)
    source.write_text("second")
    assert core_digest(tmp_path) != a
    current = dict(
        schema="dopgeo.matched/2",
        code="modern",
        runtime=a,
        dataset="single",
        engine="dopgeo",
        index=2,
        input="sealed",
        mode="utc",
        adapter="current",
    )
    previous = dict(current, schema="dopgeo.matched/1", code=V1_RUNNER, adapter=V1_ADAPTER)
    previous.pop("runtime")
    assert compatible(previous, current) and compatible(dict(previous, code=V1_INTERNAL), current)
    assert not compatible(dict(previous, mode="control"), current)
    assert not compatible(dict(previous, adapter="different"), current)
    assert not compatible(dict(current, runtime="another"), current)
    assert not compatible(dict(previous, code=V1_INTERNAL, engine="carrier-path"), dict(current, engine="carrier-path"))
    assert not compatible(current, previous)


@pytest.mark.parametrize("name,n", [("phone", 10), ("field", 10), ("single", 40)])
def test_published_anonymous_rows_reproduce_scores(name, n):
    root = Path(__file__).resolve().parents[1] / "results" / "paired" / name
    record = json.loads((root / "metrics.json").read_bytes())
    journal = json.loads((root / "sha256.json").read_bytes())
    assert record["n"] == n
    for mode in ("utc", "control"):
        for engine, group in record["results"][mode].items():
            assert len(group["rows"]) == n
            assert len(journal[engine]["files"]) == 2 * n
            assert scorecard.totals(group["rows"], name, mode) == group["summary"]
    assert scorecard.contrast(record["results"]["utc"], name) == record["paired"]
