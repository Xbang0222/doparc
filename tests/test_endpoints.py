"""局部频率验证只可增加拒绝，不能用留出帧重排。"""

from dataclasses import replace

import numpy as np
import pytest

from dopgeo.backend import CPU
from dopgeo.dem import FlatDEM
from dopgeo.joint import Settings
from dopgeo.reporting.evidence import spectrum_evidence
from dopgeo.retrieval.demo import scene
from dopgeo.retrieval.endpoints import additional_support, check_ends, inspect
from dopgeo.retrieval.grid import Grid
from dopgeo.retrieval.profiles import profile, waveform_frames
from dopgeo.retrieval.search import retrieve
from dopgeo.retrieval.trace import TraceFrames


def test_peak_must_follow_both_unseen_ends():
    sr = 8000
    t = np.arange(12 * sr) / sr
    x = np.sin(2 * np.pi * 198 * t)
    times = np.r_[np.arange(0.25, 2, 0.25), np.arange(10, 12, 0.25)]
    correct = check_ends(x, sr, times, np.full_like(times, 198))
    assert correct["1"] == dict(hits=[7, 8], counts=[7, 8], supported=True)
    shifted = check_ends(x, sr, times, np.where(times < 3, 198, 201))
    assert not shifted["2"]["supported"] and shifted["4"]["supported"]
    assert shifted["2"]["hits"] == [7, 0]
    middle = x.copy()
    middle[3 * sr : 9 * sr] = 0.0
    assert check_ends(middle, sr, times, np.full_like(times, 198)) == correct
    assert not check_ends(x * 0, sr, times, np.full_like(times, 198))["4"]["supported"]
    assert not check_ends(x, sr, times, np.full_like(times, 2))["2"]["supported"]
    for broken in (times + 0.01, times[::-1], times * 0, times[:6]):
        with pytest.raises(ValueError):
            check_ends(x, sr, broken, np.full_like(broken, 198))


def test_no_new_votes_from_a_repeated_track_or_an_abstention():
    item = {"2": {"supported": True}}
    pred = dict(status="candidate", checks=[dict(track=k, supported=True) for k in ("x", "y", "x")])
    assert additional_support(pred, [item] * 3, 2)
    assert not additional_support(pred, [item] * 3, 3)
    assert not additional_support(pred, [item, None, item], 2)
    pred["checks"][1]["supported"] = False
    assert not additional_support(pred, [item] * 3, 2)
    pred["status"] = "inconclusive"
    assert not additional_support(pred, [item] * 3, 2)
    with pytest.raises(ValueError):
        additional_support(pred, [item] * 3, 1)


@pytest.mark.parametrize("method", ["v1", "fine", "carrier-fine"])
def test_display_and_peak_audit_use_frozen_winner_without_reranking(method):
    banks, signals, _, sr, _ = scene()
    terrain = FlatDEM()
    cfg = Settings(delay_max_s=0, c=340, max_range_m=25000.0)
    plan = replace(
        profile(method),
        grid=Grid(400, 2400),
        stages=((10, 400, 100), (4, 120, 30), (3, 40, 10)),
        low_hz=180,
        high_hz=310,
    )
    inputs = [waveform_frames(method, str(i), s, sr, cfg) for i, s in enumerate(signals)]
    assert all(isinstance(v, TraceFrames) == (method == "carrier-fine") for v in inputs)
    pred = retrieve(banks, inputs, terrain, terrain, cfg=cfg, plan=plan, backend=CPU)
    assert len(pred["checks"]) == 2
    frozen = [v.copy() for v in pred["ranked"]]
    charts = spectrum_evidence(pred, banks, inputs, terrain, cfg, plan)
    assert all("pixels" in c and len(c["model_hz"]) == c["width"] for c in charts)
    checks = inspect(pred, banks, inputs, [(x, sr) for x in signals], terrain, cfg, plan)
    assert all(set(v) == {"1", "2", "4"} for v in checks)
    assert pred["ranked"] == frozen
    missing = dict(pred, checks=[dict(check, track="unknown") for check in pred["checks"]])
    assert inspect(missing, banks, inputs, [(x, sr) for x in signals], terrain, cfg, plan) == [None, None]
    assert spectrum_evidence(missing, banks, inputs, terrain, cfg, plan) == [None, None]
    assert inspect(dict(ranked=[]), banks, (), (), terrain, cfg, plan) == [None, None]
