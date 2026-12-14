"""非商业筛查研究的离线回归。所有波形与类别均构造于测试内部。"""

from __future__ import annotations

import numpy as np
import pytest


def test_source_group_weights_and_folds():
    from experiments.transfer import transfer_eval as m

    v = m.group_weights(np.asarray([7, 7, 7, 10]))
    np.testing.assert_allclose(v, [1 / 6, 1 / 6, 1 / 6, 0.5])
    with pytest.raises(ValueError):
        m.group_weights(np.array([]))
    data = dict(
        source=np.array([70, 70, 80, 90, 40]),
        fold=np.array([2, 3, 1, 4, 3]),
        label=np.array(["clock_tick", "clock_alarm", "airplane", "helicopter", "wind"]),
    )
    np.testing.assert_array_equal(m.negatives(data, 2), [False, False, False, False, True])
    np.testing.assert_array_equal(m.negatives(data, None), [True, True, False, False, True])


def test_immutable_predictions_and_competing_labels(tmp_path):
    from experiments.transfer import esc50 as esc

    data = esc.compare(["airplane", "helicopter", "wind", "engine"], [0.51, 0.5, 0.3, 0.9])
    assert (data["fixed"]["n"], data["fixed"]["tp"], data["fixed"]["fp"]) == (3, 1, 1)
    assert data["aircraft"]["tp"] == 2
    path = tmp_path / "scores.json"
    digest = esc.publish(path, data)
    assert esc.publish(path, data) == digest
    with pytest.raises(ValueError):
        esc.publish(path, dict(x=1))
    for bad in ([0.5], [np.nan, 0.3], [-0.1, 0.3]):
        with pytest.raises(ValueError):
            esc.compare(["airplane", "train"], bad)


def test_sources_excluded_once_before_labels():
    from experiments.transfer import fsd

    samples = [
        "Aircraft",
        "Aircraft,Fixed-wing_aircraft_and_airplane",
        "Train",
        "Fixed-wing_aircraft_and_airplane",
        "Air",
    ]
    rows = [dict(fname=str(k), labels=s) for k, s in enumerate(samples)]
    info = {str(k): dict(license=next(iter(fsd.ALLOWED))) for k in range(5)}
    info["0"] = info["2"] = dict(license="unlisted")
    selected, counts = fsd.filter_sources(rows, info, {"0"})
    assert counts == dict(overlap=1, license=1)
    assert [c for _, c, _ in selected] == [2, 2, 0]
    with pytest.raises(ValueError):
        fsd.filter_sources(rows + rows[:1], info, {"0"})


def test_no_event_can_cross_files_and_promotion_needs_all_checks():
    from experiments.transfer import transfer_eval as m

    hits = m.phone_hits(np.array([0.1, 0.8, 0.95, 0.1]), [2, 2])
    assert hits == dict(n=2, middle=1, adjacent=0, any_window=2)
    with pytest.raises(ValueError):
        m.phone_hits(np.ones(3), [1, 1])
    old = dict(fp=60, tn=140, recall=0.75)
    new = dict(fp=15, tn=85, recall=0.69)
    ref = dict(stream=dict(recall=0.9), phone=dict(adjacent=39, n=40))
    test = dict(stream=dict(recall=0.9), phone=dict(adjacent=36, n=40))
    assert m.permitted(old, new, ref, test) == dict(
        at_least_half_reduction=True, external_recall=False, continuous_recall=True, phone_adjacent=False
    )


def test_look_for_two_adjacent_five_second_blocks_only_in_interior():
    from experiments.regional import reselect as r

    assert r.GRID == tuple(range(0, 121, 15)) and len(r.GRID[1:-1]) == 7
    views = {t: dict(curve_quality=1, quality=1) for t in r.GRID}
    views[120]["curve_quality"] = 4
    assert r.choose_curve(views, r.GRID) == 120
    assert r.choose_curve(views, r.GRID[1:-1]) == 15
    v = np.zeros(36)
    v[:2] = 1
    v[-2:] = 1
    assert r.choose_scores(v) == 0
    v[18] = 1
    v[26:28] = 0.8
    assert r.choose_scores(v) == 90
    with pytest.raises(ValueError):
        r.choose_scores(v[:-1])
    v[-1] = np.nan
    with pytest.raises(ValueError):
        r.choose_scores(v)


def test_fixed_embedding_windows_do_not_leak_between_records():
    from experiments.transfer import representations as r

    class Prediction:
        device = "fake"

        def __init__(self, values):
            self.values = values

        def numpy(self):
            return self.values

    def model(wave):
        # 这里用同样帧长的滑窗积分替代网络，故意读取每帧最后一个样本。
        length = 15600
        n = 1 + int(np.ceil((len(wave) - length) / r.STRIDE))
        x = np.pad(wave, (0, (n - 1) * r.STRIDE + length - len(wave)))
        slices = np.lib.stride_tricks.sliding_window_view(x, length)[:: r.STRIDE]
        y = np.repeat(slices[:, ::16].sum(axis=1)[:, None], 1024, axis=1)
        return None, Prediction(y), None

    data = np.random.default_rng(100).normal(size=(3, 40000))
    feats = r.embedding(model, data, verify=True)
    data[1] = 0
    updated = r.embedding(model, data)
    assert (feats[1] != updated[1]).any()
    np.testing.assert_array_equal(feats[[0, 2]], updated[[0, 2]])


def test_group_calibration_no_overlap_and_threshold_ties():
    from experiments.transfer import thresholds as t

    data = dict(
        count=np.array([1, 1, 0, 1, 1]),
        group=np.array([0, 1, 1, 2, 2]),
        calibration=np.array([True, True, False, False, False]),
        label=np.array([1, 0, 0, 2, 0]),
    )
    y, c, g = t.groups(data)
    assert y.tolist() == [True, False, True, False]
    assert not set(g[c]) & set(g[~c])
    data["count"][2] = 1
    with pytest.raises(ValueError, match="重叠"):
        t.groups(data)
    assert t.highest([0.1, 0.1, 0.4, 0.7, 0.7, 0.9], 0.5) == 0.7
    assert t.highest([0.1, 0.1, 0.4, 0.7, 0.7, 0.9]) == 0.1
    for bad in ([], [[1]], [np.inf], [0.7, -2]):
        with pytest.raises(ValueError):
            t.highest(bad)


def test_exclude_previous_uploaders_before_calibration():
    from experiments.transfer import fsd as f

    people = ["A", " b", "B ", " C", None, " z"]
    rows = [(str(i), 1, "CC0") for i in range(len(people))]
    info = {str(i): dict(uploader=v) for i, v in enumerate(people)}
    kept, counts = f.contributor_check(rows, info, {"9": dict(uploader="a"), "3": dict(uploader="other")})
    assert [k[0] for k in kept] == ["1", "2", "5"]
    assert kept[0][3:] == kept[1][3:] and kept[1][-1] != kept[2][-1]
    assert counts == dict(previous=2, missing=1)


def test_phone_loader_accepts_both_frozen_numberings_without_mixing(tmp_path):
    from experiments.transfer import representations as r

    for width in (2, 3):
        path = tmp_path / str(width)
        path.mkdir()
        for index in range(1, 41):
            (path / f"event_{index:0{width}d}.npz").touch()
        jobs, _ = r.phone(path, 40)
        assert len(jobs) == 40 and jobs[-1][2] == f"event_{40:0{width}d}.npz"
        (path / "event_01.npz" if width == 3 else path / "event_001.npz").touch()
        with pytest.raises(ValueError):
            r.phone(path, 40)
