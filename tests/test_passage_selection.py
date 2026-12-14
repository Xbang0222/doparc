"""用合成标注验证真实导入筛选试验的统计口径。"""

from importlib import import_module

import pytest


@pytest.fixture
def audit():
    return import_module("experiments.transfer.passages")


def test_transitions_and_isolated_positives_are_not_background(audit):
    assert audit.reference(["0"] * 6) == "negative"
    assert audit.reference(["0", "1", "1", "ignore"]) == "positive"
    assert audit.reference(["0", "1", "ignore", "1"]) == "unclear"
    assert audit.reference(["ignore"] * 6) == "unclear"
    with pytest.raises(ValueError):
        audit.reference(["0", "missing"])


def test_screening_never_forms_adjacent_pairs_across_recordings(audit):
    a = dict(quality=2, scores=[0.3, 0.5], selected=True)
    b = dict(quality=1.9999, scores=[0.8, 0.2], selected=False)
    c = dict(quality=2, scores=[0.5, 0.5], selected=False)
    assert audit.scores([a, b, c]) == dict(n=3, curve=2, selected=1, adjacent=1, both=1)
    with pytest.raises(ValueError):
        audit.scores([dict(b, selected=True)])
    with pytest.raises(ValueError):
        audit.scores([dict(a, scores=[0.8])])
    assert "both" not in audit.scores([dict(a, scores=[])], short=True)


def test_hour_boundaries_and_ambiguous_denominators(audit):
    span = 90 * audit.SR
    rows = [dict(first=j * span, stop=(j + 1) * span, quality=2, scores=[0.7, 0.9], selected=j < 4) for j in range(40)]
    labels = ["0"] * 720
    labels[17:19] = ["1", "1"]
    labels[36:38] = ["1", "1"]
    group = dict(one=dict(series={"90": rows}))
    result = audit.stream_report(group, {"one": "0"}, {"0": labels}, 90)
    assert result["positive"]["n"] == 1
    assert result["unclear"]["n"] == 2
    assert result["negative"]["n"] == 37
    assert result["recommended"] == 4 and result["two_or_more"] == 0
    assert result["one_or_more_blocks"]["selected"] == 3
    rows[-1]["first"] += 1
    with pytest.raises(ValueError, match="时间轴"):
        audit.stream_report(group, {"one": "0"}, {"0": labels}, 90)


def test_seal_checked_before_opening_answer_key(audit, tmp_path):
    audit.publish(tmp_path / "predictions.json", {})
    audit.publish(tmp_path / "seal.json", dict(predictions="changed", detector=audit.MODEL, group="clips"))
    with pytest.raises(ValueError, match="封存"):
        audit.grade(tmp_path / "missing", tmp_path, "clips")


def test_checked_pair_preserves_strong_rows_and_reference(audit):
    def sample(quality, selected, seconds=60, wave="same"):
        row = dict(first=0, stop=seconds * audit.SR, quality=quality, scores=[0.3, 0.5], selected=selected)
        return {"one": dict(wave=wave, series={"full": [row]})}

    audit.verify_pair(sample(1, False), sample(2, True))
    for old, new in (
        (sample(2, True), sample(3, True)),
        (sample(1, False, 30), sample(2, True, 30)),
        (sample(2, True), sample(2, False)),
        (sample(1, False), sample(2, True, wave="new")),
    ):
        with pytest.raises(ValueError):
            audit.verify_pair(old, new)
