import csv
import json

import numpy as np
import pytest

from parakh.simulate import early_stops
from parakh.speed import passes
from parakh.conflicts import walking_times
from parakh.trial import check_views, collect
from parakh.verdict import UNPROVEN, near_miss_verdict, stop_early, trial_verdict
from test_conflicts import path
from test_verdict import blocks

GATE = [[(200, 200), (200, 400)], [(600, 200), (600, 400)]]


def speeds(before, after, n=20):
    rng = np.random.default_rng(1)
    return [dict(arm="treated", period=p, speed=s) for p, m in (("before", before), ("after", after))
            for s in rng.normal(m, 2, n)]


def recheck(rows, events):
    return rows + [dict(arm=a, period="recheck", events=e, exposure=1000)
                   for a, e in (("treated", events), ("comparison", 20)) for _ in range(7)]


@pytest.mark.parametrize("x0, x1", [(0, 1000), (1000, 0)])
def test_speed_between_two_lines(x0, x1):
    bike = path(1, "two-wheeler", 0, 10, (x0, 300), (x1, 300), 40, 60)      # 400 px = 20 m in 4 s
    assert passes([bike], GATE, 20)[0]["speed"] == pytest.approx(18, abs=0.2)


def test_only_vehicles_crossing_both_lines_are_timed():
    walker = path(1, "pedestrian", 0, 10, (0, 300), (1000, 300), 20, 60)
    half = path(2, "vehicle", 0, 10, (0, 300), (400, 300), 40, 60)
    beside = path(3, "vehicle", 0, 10, (0, 600), (1000, 600), 40, 60)
    assert passes([walker, half, beside], GATE, 20) == []


def test_speed_trial_verdicts():
    unchanged = [{**r, "arm": "comparison"} for r in speeds(25, 25)]
    assert trial_verdict(speeds(25, 18) + unchanged).decision == "KEEP"
    assert trial_verdict(speeds(25, 18)).decision == UNPROVEN
    assert trial_verdict(speeds(18, 25)).decision == "REMOVE"


def test_too_few_vehicles_is_an_error():
    with pytest.raises(ValueError, match="at least 5"):
        trial_verdict(speeds(25, 18, n=4))


def test_recheck_overrules_a_good_first_week():
    first = blocks(30, 10)
    assert trial_verdict(recheck(first, 10)).decision == "KEEP"
    assert trial_verdict(recheck(first, 30)).decision == "NOT ENOUGH DATA"      # back to normal
    assert trial_verdict(recheck(first, 50)).decision == "REMOVE"


def test_harmful_trial_is_stopped_early():
    assert stop_early(blocks(20, 60)) < 7
    assert stop_early(blocks(20, 20)) is None


def test_safety_check_rarely_stops_a_harmless_trial():
    assert early_stops(n=1000, effect=1.0)["STOPPED EARLY"] < 0.04


def test_blocks_with_nobody_walking_are_skipped():
    empty = dict(arm="treated", period="after", events=0, exposure=0)
    assert near_miss_verdict(blocks(30, 10) + [empty]) == near_miss_verdict(blocks(30, 10))


def test_missing_period_is_explained():
    rows = [r for r in blocks(30, 10) if (r["arm"], r["period"]) != ("comparison", "after")]
    with pytest.raises(ValueError, match="'after' rows for the comparison"):
        near_miss_verdict(rows)


def test_refused_camera_cannot_enter_a_trial(tmp_path):
    (tmp_path / "bad").mkdir()
    with open(tmp_path / "bad" / "blocks.csv", "w", newline="") as f:
        csv.writer(f).writerows([["block", "events", "exposure"], [1, "", 3.2]])
    with pytest.raises(SystemExit, match="refused"):
        collect({("treated", "before"): ["bad"]}, results=tmp_path)


def test_waiting_does_not_count_as_walking():
    walk, wait = path(1, "pedestrian", 0, 10, (0, 300), (500, 300), 20, 60), path(1, "pedestrian", 10, 30, (500, 300), (501, 300), 20, 60)
    both = {**walk, "t": np.r_[walk["t"], wait["t"]], "boxes": np.r_[walk["boxes"], wait["boxes"]]}
    assert len(walking_times(both)) / 2 == pytest.approx(10, abs=0.6)


def test_broken_track_is_still_timed():
    bike = path(1, "two-wheeler", 0, 10, (0, 300), (1000, 300), 40, 60)
    cut = lambda i, j, id: {**bike, "id": id, "t": bike["t"][i:j], "boxes": bike["boxes"][i:j]}
    found = passes([cut(0, 45, 1), cut(50, 100, 2)], GATE, 20)
    assert len(found) == 1 and found[0]["speed"] == pytest.approx(18, abs=0.3)
    elsewhere = {**cut(50, 100, 2), "boxes": cut(50, 100, 2)["boxes"] + [0, 90, 0, 90]}
    assert passes([cut(0, 45, 1), elsewhere], GATE, 20) == []


@pytest.mark.parametrize("after, ok", [(0.05, True), (0.09, False)])
def test_changed_view_is_refused(tmp_path, after, ok):
    for name, blocked in (("b", 0.02), ("a", after)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text(json.dumps(dict(blocked=blocked)))
    videos = {("treated", "before"): ["b"], ("treated", "after"): ["a"]}
    if ok:
        check_views(videos, tmp_path)
    else:
        with pytest.raises(SystemExit, match="view changed"):
            check_views(videos, tmp_path)
