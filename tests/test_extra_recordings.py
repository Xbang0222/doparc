"""人工构造测试数据，防止跨录音比较、分母变化或混用真实与模拟时间。"""

import pytest


def test_datasec_duration_and_labels():
    from experiments.transfer import datasec as m

    assert m.label("DATASEC/Propeller aircrafts/Helicopters/item.wav") == "helicopter"
    assert m.label("DATASEC/Propeller aircrafts/Airplanes/item.wav") == "propeller"
    assert m.label("DATASEC/Vehicle pass-by/car pass-by/item.wav") == "vehicle"
    with pytest.raises(ValueError):
        m.label("DATASEC/Propeller aircrafts/unknown/item.wav")
    short = dict(samples=4 * m.SR)
    mid = dict(samples=5 * m.SR, classifier=0.5)
    basic = dict(mid, samples=10 * m.SR, original=2, recovered=2, center=0.8)
    extra = dict(basic, samples=40 * m.SR, original=1.5)
    outcome = m.counts([short, mid, basic, extra])
    assert outcome["files"] == 4 and outcome["short"] == 2
    assert outcome["five"] == dict(n=3, hit=3)
    assert outcome["eligible"] == dict(n=2, original=1, recovered=2, center=0)
    assert outcome["long"] == dict(n=1, original=0, recovered=1, center=0)
    for wrong in (
        dict(extra, samples=39 * m.SR),
        dict(extra, recovered=1.4),
        dict(basic, recovered=0),
        dict(mid, samples=1),
    ):
        with pytest.raises(ValueError):
            m.counts([wrong])


def test_quartets_reject_reuse_and_close_times():
    from experiments.regional import quartets as m

    block = [
        dict(
            pass_id=i,
            aircraft_hash=i,
            slant_distance_m=i + 4,
            delta=i,
            closest_approach_utc=f"2025-01-01T00:{4 * i:02}:00Z",
        )
        for i in range(4)
    ]
    assert len(list(m.priority_quartets(block))) == 1
    assert not list(m.priority_quartets(block[:3] + [dict(block[-1], aircraft_hash=1)]))
    assert not list(m.priority_quartets(block[:3] + [dict(block[-1], closest_approach_utc="2025-01-01T00:11:59Z")]))


def test_maximum_different_assignments_and_refusal_denominator():
    from experiments.regional import quartet_search as m

    assert m.distinct([{"a", "b"}, {"a"}, {"c"}, {"a", "c"}]) == 3
    assert m.distinct([set(), set()]) == 0
    assert m.distinct([{"a", "b"}, {"a"}, {"c"}, {"d"}]) == 4
    assert m.selections([[0, 2], [0, 0], [2, 2], [3, 3]]) == dict(
        original=[2, 3], recovered=[0, 2, 3], all=[0, 1, 2, 3]
    )
    with pytest.raises(ValueError):
        m.selections([[0, 2], [0, 0], [2, 3], [3, 3]])
    refused = m.metrics(None, [0], (0, 0), 1)
    far = dict(status="candidate", checks=[], ranked=[dict(lat=1, lon=1), dict(lat=0, lon=0)])
    row = m.metrics(far, [0, 2], (0, 0), 2)
    assert row["top20"] and not m.hit(row)
    hit = m.metrics(far, [0, 2], (1, 1), 3)
    regular = m.summary([refused, row, hit], "utc")
    assert regular["n"] == 3 and regular["within_1km"] == 1 and regular["top20"] == 2 and regular["wrong_pass"] == 1
    assert m.summary([refused, row, hit], "control")["wrong_pass"] == 2


def test_live_scoring_needs_all_selected_aircraft_and_shared_clock():
    from experiments.us50 import media_live as m

    x = dict(
        selected=3,
        same_site=True,
        searched=True,
        error_m=50,
        matched=3,
        accepted=True,
        public_candidate=False,
        ranked_error_s=-2,
        clock_error_s=2,
    )
    rows = [
        x,
        dict(x, matched=2),
        dict(x, accepted=False, clock_error_s=None),
        dict(x, clock_error_s=3),
        dict(x, same_site=False, error_m=None),
    ]
    result = m.score_clock(rows, "utc")
    assert result["same"] == 4 and result["planned"] == 5 and result["joint"] == 3
    assert result["ranked_joint"] == 3 and result["released_joint"] == 1 and result["wrong_with_clock"] == 3
    assert m.score_clock(rows, "control")["wrong_with_clock"] == 4


def test_fixed_media_requires_corresponding_control():
    from experiments.us50 import ingest as m

    row = dict(group=1, same_site=True, selected=3, error_m=0.1, matched=3, accepted=True)

    def pack(item):
        return dict(results={"wav": dict(rows=[item])})

    m.verify_parent(pack(dict(row, selected=4)), pack(row))
    for change in (dict(accepted=False), dict(selected=2), dict(error_m=0.2), dict(group=2)):
        with pytest.raises(ValueError):
            m.verify_parent(pack(dict(row, **change)), pack(row))


def test_local_check_grid_and_exclusive_buckets():
    import numpy as np

    from experiments.regional import local_check as m

    point = (45.0, 179.999)
    lat, lon = m.neighborhood(point)
    assert (lat[0], lon[0]) == point and lon.min() < -179
    assert np.all(m.haversine_m(*point, lat, lon) <= m.RADIUS)
    assert sum((lat == point[0]) & (lon == point[1])) == 1
    winner = {
        "ranked": [dict(lat=0, lon=0, score=float(np.log(2)))],
        "checks": [dict(track="a", train_db=1), dict(track="b", train_db=1)],
    }
    rows = [
        m.compare(None, None, None, point, 1),
        m.compare(winner, None, None, (0, 0), 2),
        m.compare(winner, None, None, point, 2),
        m.compare(dict(ranked=[]), 0, 1, point, 2),
        m.compare(winner, 0.8, 1, point, 2),
        m.compare(winner, 0.6, float(np.log(2)) + 1e-7, point, 2),
    ]
    tally = m.aggregate(rows)
    assert all(tally[k] == 1 for k in m.BUCKETS)
    assert tally["exact_wins_on_miss"] == 1 and tally["exact"] == 3
    with pytest.raises(ValueError):
        m.compare(winner, 0.8, 0.5, point, 2)
    winner["checks"][1]["track"] = "a"
    with pytest.raises(ValueError):
        m.compare(winner, 0.8, 1, point, 2)


def test_local_check_grid_requires_different_aircraft(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from experiments.regional import local_check as m

    def event(bank, frames, lat, lon, z, device):
        return m.Source(np.array([0]), np.array([0])), np.array([3.0])

    monkeypatch.setattr(m, "event_scores", event)
    terrain = SimpleNamespace(elevation=lambda x, y: np.zeros_like(x))
    a = SimpleNamespace(code=np.array(["a"]))
    b = SimpleNamespace(code=np.array(["b"]))
    c = SimpleNamespace(code=np.array(["c"]))
    d = SimpleNamespace(code=np.array(["d"]))
    scores = m.local_scores((20, 0), [a, a, b, c, d], range(5), terrain, None)
    assert scores([0, 1]) == (None, None)
    assert scores([0, 1, 2, 3]) == (None, None)
    assert scores([0, 2, 3, 4]) == pytest.approx((np.log(4), np.log(4)))


def test_alternatives_rank_by_quality_without_check_scores():
    from experiments.regional import subsets as m

    scores = [[1, 2], [1, 1], [2, 2], [2, 2]]
    assert m.options(scores)[m.TWO] == [2, 3]
    assert m.options(scores)[m.THREE] == [0, 2, 3]
    groups = m.variants(scores)
    assert len(groups) == 6 and all(a in groups for a in m.TRIPLES)

    def make(picks, x, power, offset=0):
        return dict(
            ranked=[dict(lat=x, lon=1, score=power)], checks=[dict(track=offset + i, supported=False) for i in picks]
        )

    table = {m.key(p): make(p, 10 * i, 0.5 + i) for i, p in enumerate(m.TRIPLES)}
    table["0123"] = make([0, 1, 2, 3], 70, 50)
    assert m.choose(table) == ([0, 1, 2, 3], 0)
    table["012"] = make([0, 1, 2], 20.001, 83, offset=20)
    assert m.choose(table) == ([0, 1, 2, 3], 0)
    table["012"] = make([0, 1, 2], 20.001, 83)
    assert m.choose(table) == ([0, 1, 2], 1)
    table["0123"] = make([0, 1, 2, 3], 20.001, 0.2)
    assert m.choose(table) == ([0, 1, 2, 3], 2)
    for item in table.values():
        item["status"] = "candidate"
        for check in item["checks"]:
            check["supported"] = True
    assert m.choose(table) == ([0, 1, 2, 3], 2)
    table["0123"]["ranked"] = []
    assert m.choose(table) == ([0, 1, 2], 1)
    table["012"]["checks"][1]["track"] = 0
    with pytest.raises(ValueError):
        m.choose(table)


def test_nearest_quartet_matches_exhaustive_selection():
    from experiments.regional import cohorts as m

    rows = [
        dict(
            pass_id=i,
            aircraft_hash=i % 5,
            delta=i + 1,
            slant_distance_m=d,
            closest_approach_utc=f"2025-01-01T00:{5 * i:02}:00Z",
        )
        for i, d in enumerate([16, 12, 14, 12, 16, 18, 14, 15, 12, 13])
    ]
    for banned in ({3}, {4, 8}, {0, 1, 2, 3, 4, 6}, set()):

        def allowed(r, banned=banned):
            return r["pass_id"] not in banned

        expected = min(
            (p for p in m.priority_quartets(rows) if all(allowed(r) for r in p[1])), key=lambda r: r[0], default=None
        )
        assert m.best_available(rows, allowed) == expected
