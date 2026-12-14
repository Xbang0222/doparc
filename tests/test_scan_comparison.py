"""The speed study measures selection agreement without any position labels."""

import pytest

from experiments.paired.compare_native import difference


def row(idx, selected, score):
    return dict(file=idx, start_s=0, duration_s=30, local_start_s=None, quality=score, candidate=selected,
                tracks=[{"first_hz": 300, "last_hz": 235}])


def test_no_selected_or_dropped_inputs_are_hidden():
    left = [row(i, i < 2, i) for i in range(4)]
    right = [row(i, i % 2 == 0, i + 0.5) for i in range(4)]
    delta = difference(left, right)
    assert set(delta["candidates"].values()) == {1}
    assert sum(delta["candidates"].values()) == len(left)
    assert delta["max_abs_score_delta"] == 0.5
    with pytest.raises(ValueError, match="number"):
        difference(left, right[1:])
    with pytest.raises(ValueError, match="boundaries"):
        difference(left, right[::-1])
